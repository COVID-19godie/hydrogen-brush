"""Automatic tool-call logging for agent CLIs (brush_cli.py / brush-task).

Every wrapped CLI invocation appends to ``logs/<ai>/<name>.md`` (human-readable,
append-only) and ``logs/<ai>/<name>.jsonl`` (structured), then regenerates
``logs/<ai>/<name>.status.md`` — what has been done, what is still open
(manual todos + missing standard steps), and the last actions.
Logging never raises: a logging failure must not break the tool itself.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

LOG_ROOT = Path(os.environ.get("BRUSH_LOGS_DIR", str(Path(__file__).resolve().parent.parent / "logs")))

# Core painting lifecycle checkpoints; analysis/QA/experience steps are optional and LLM-driven.
PAINT_STEPS = [
    ("init", "初始化画布 init"),
    ("finish", "收尾导出 finish"),
]
READONLY_CMDS = {"health", "techniques", "layers", "todo", "show", "list", "status", "exp_search", "exp_show", "exp_list"}


def _safe(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", str(value).strip()).strip("._-")
    return (name or "unnamed")[:64]


def log_dir(ai: str) -> Path:
    return LOG_ROOT / _safe(ai)


def _paths(ai: str, name: str) -> tuple[Path, Path, Path, Path]:
    d = log_dir(ai)
    n = _safe(name)
    return d / f"{n}.md", d / f"{n}.jsonl", d / f"{n}.status.md", d / f"{n}.todo.json"


def _oneline(text: str, limit: int = 300) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------- todos ----------

def _load_todos(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def todo(ai: str, name: str, action: str, text: str = "") -> list[dict]:
    _, _, _, tpath = _paths(ai, name)
    items = _load_todos(tpath)
    if action == "add" and text:
        items.append({"id": max([i["id"] for i in items], default=0) + 1, "text": text, "done": False,
                      "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    elif action == "done":
        for i in items:
            if str(i["id"]) == str(text) or i["text"] == text:
                i["done"] = True
                i["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if action in ("add", "done"):
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return items


# ---------- recording ----------

def record(ai: str, name: str, tool: str, cmd: str, argv: list[str], ok: bool, summary: str,
           elapsed: float = 0.0, paint: bool = False) -> None:
    try:
        md, jl, st, tp = _paths(ai, name)
        md.parent.mkdir(parents=True, exist_ok=True)
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = {"time": now, "ai": ai, "name": name, "tool": tool, "cmd": cmd,
                 "args": _oneline(" ".join(argv), 400), "ok": ok, "summary": _oneline(summary),
                 "elapsed_s": round(elapsed, 2)}
        with jl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if not md.exists():
            md.write_text(f"# 工具调用日志：{ai} / {name}\n\n（由工具自动追加，只追加不覆盖；当前状态见 {st.name}）\n\n", encoding="utf-8")
        line = f"- {now}｜`{tool} {entry['args']}`｜{'成功' if ok else '**失败**'}｜{entry['summary'] or '（无输出）'}"
        if not ok:
            line += "｜失败原因见上，需修正或回退"
        with md.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        _write_status(ai, name, paint)
    except Exception:
        pass


def _write_status(ai: str, name: str, paint: bool) -> None:
    md, jl, st, tp = _paths(ai, name)
    entries = []
    for ln in jl.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(ln))
        except Exception:
            pass
    ok_cmds = Counter(e["cmd"] for e in entries if e["ok"])
    failed = [e for e in entries if not e["ok"]]
    # a failure is "unresolved" if the same cmd has not succeeded after it
    unresolved = []
    for i, e in enumerate(entries):
        if not e["ok"] and not any(x["ok"] and x["cmd"] == e["cmd"] for x in entries[i + 1:]):
            unresolved.append(e)
    todos = _load_todos(tp)
    open_todos = [t for t in todos if not t["done"]]
    lines = [f"# 状态：{ai} / {name}", "", f"更新：{time.strftime('%Y-%m-%d %H:%M:%S')}｜共 {len(entries)} 次调用，失败 {len(failed)} 次", "",
             "## 已完成（成功调用次数）", ""]
    lines += [f"- {c} × {n}" for c, n in ok_cmds.most_common()] or ["- 暂无"]
    lines += ["", "## 未完成 / 待办", ""]
    pending = False
    for t in open_todos:
        lines.append(f"- [ ] #{t['id']} {t['text']}（手动待办，`todo done {t['id']}` 勾掉）")
        pending = True
    for e in unresolved:
        lines.append(f"- [ ] 未解决的失败：{e['time']} `{e['cmd']}` — {e['summary']}")
        pending = True
    if paint:
        for cmd, label in PAINT_STEPS:
            if not ok_cmds.get(cmd):
                lines.append(f"- [ ] 尚未执行：{label}")
                pending = True
    if not pending:
        lines.append("- 无")
    done = [t for t in todos if t["done"]]
    if done:
        lines += ["", "## 已勾掉的待办", ""] + [f"- [x] #{t['id']} {t['text']}" for t in done]
    lines += ["", "## 最近 8 次调用", ""]
    for e in entries[-8:]:
        lines.append(f"- {e['time']}｜`{e['tool']} {e['cmd']}`｜{'成功' if e['ok'] else '失败'}｜{e['summary']}")
    st.write_text("\n".join(lines) + "\n", encoding="utf-8")


class _Tee(io.TextIOBase):
    def __init__(self, real):
        self.real, self.buf = real, []

    def write(self, s):
        self.buf.append(s)
        return self.real.write(s)

    def flush(self):
        self.real.flush()

    def isatty(self):
        return self.real.isatty()

    def text(self) -> str:
        return "".join(self.buf)


@contextmanager
def capture():
    """Tee stdout/stderr so the wrapped CLI behaves identically while we keep a copy."""
    out, err = _Tee(sys.stdout), _Tee(sys.stderr)
    sys.stdout, sys.stderr = out, err
    try:
        yield out, err
    finally:
        sys.stdout, sys.stderr = out.real, err.real


def summarize(out: str, err: str, ok: bool) -> str:
    text = out if ok and out.strip() else (err or out)
    text = text.strip()
    if ok:
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                keep = {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool)) or v is None}
                return _oneline(json.dumps(keep, ensure_ascii=False))
        except Exception:
            pass
    return _oneline(text)
