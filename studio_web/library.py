import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import threading
import time
import urllib.request
import uuid
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Literal

from archive_store import build, category, unpack
from artwork import index_work
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

REPO_SESSIONS = Path(__file__).resolve().parents[1] / "sessions"
RELEASE_SESSIONS = Path("/Users/zmg/Documents/brush_studio/sessions")
MODEL_COLORS = {
    "gemini": "#0284c7",
    "codex": "#d97706",
    "minimax": "#7c3aed",
    "qcoder": "#0d9488",
    "chatgpt": "#10b981",
    "gpt6.3astra": "#e11d48",
}


_FP_CACHE: dict[tuple[str, int, int], tuple[str, bool, str, int, str, str]] = {}
_COVER_CACHE: dict[tuple[str, int], tuple[bytes, str]] = {}
_ATTACHED_PREVIEWS: set[tuple[int, str]] = set()


def _detect_fingerprint(work_dir: Path, paths: dict, owner_name: str):
    fp_file = work_dir / "final" / "fingerprint.json"
    tr_file = work_dir / "final" / "trace.json"
    fp_m = fp_file.stat().st_mtime_ns if fp_file.is_file() else 0
    tr_m = tr_file.stat().st_mtime_ns if tr_file.is_file() else 0
    cache_key = (str(work_dir), fp_m, tr_m)
    if cache_key in _FP_CACHE:
        return _FP_CACHE[cache_key]
    try:
        import sys
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from engine.fingerprint import verify_painting
        res = verify_painting(work_dir)
        ai_name = str(res.get("ai_name") or owner_name or "").strip().lower()
        status = res.get("status", "unverified")
        strokes = int(res.get("stroke_events") or 0)
        kind = str(res.get("kind") or ("legacy_trace" if status == "legacy_trace" else "unverified"))
        ref_source = str(res.get("ref_source") or "")
        out = (ai_name, status in ("verified", "legacy_trace"), status, strokes, kind, ref_source)
    except Exception:
        ai_name = str(owner_name or "").strip().lower()
        authentic = any(
            n.endswith(("trace.json", "qa_history.json", "project.ora"))
            for n in paths
        )
        out = (ai_name, authentic, ("legacy_trace" if authentic else "unverified"), 0, ("legacy_trace" if authentic else "unverified"), "")
    if len(_FP_CACHE) > 512:
        _FP_CACHE.clear()
    _FP_CACHE[cache_key] = out
    return out


def _ensure_model(db, name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "", name.strip().lower())
    if not clean:
        return ""
    row = db.execute("SELECT id FROM models WHERE lower(name)=?", (clean,)).fetchone()
    if row:
        return row["id"]
    key = uid()
    color = MODEL_COLORS.get(clean, "#64748b")
    pos = db.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM models").fetchone()[0]
    db.execute("INSERT INTO models VALUES(?,?,?,?,?)", (key, clean, "", color, pos))
    return key


class Model(BaseModel):
    id: str = Field(default="", pattern="^(?:[0-9a-f]{32})?$")
    name: str = Field(min_length=1, max_length=80)
    version: str = Field(default="", max_length=80)
    color: str = Field(pattern="^#[a-fA-F0-9]{6}$")
    position: int = Field(ge=0, le=99999)
    remove: bool = False


class Operation(BaseModel):
    action: Literal[
        "assign", "scan", "preview", "commit", "cancel", "trash", "restore", "purge"
    ]
    ids: list[str] = Field(default_factory=list, max_length=500)
    model: str = ""
    mode: Literal["full", "lean", "final"] = "full"
    ora: bool = True
    video: bool = True
    crf: Literal[0, 24, 28, 32] = 28
    ticket: str = Field(default="", max_length=64)
    confirm: bool = False


def uid():
    return uuid.uuid4().hex


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


_DAEMON_CMD_RE = re.compile(
    r"(?:^|\s)(?:\S*python[\d.]*\s+-m\s+(?:engine\.daemon|uvicorn\s+engine\.daemon:app)|(?:\S*/)?uvicorn\s+engine\.daemon:app)(?:\s|$)",
    re.IGNORECASE,
)


def _session_preview_file(out_dir: Path):
    """Find the most recently modified preview image in a session directory."""
    if not out_dir.is_dir():
        return None, 0.0, False
    has_final = (out_dir / "final" / "final.png").is_file()
    candidates = []
    for p in (out_dir / "checkpoint.png", out_dir / "final" / "final.png"):
        if p.is_file() and not p.is_symlink():
            candidates.append(p)
    for folder in (out_dir, out_dir / "intermediate", out_dir / "batches"):
        if not folder.is_dir():
            continue
        try:
            for p in folder.iterdir():
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
                    candidates.append(p)
        except OSError:
            continue
    best = None
    best_mtime = 0.0
    for p in candidates:
        try:
            mt = p.stat().st_mtime
            if mt > best_mtime:
                best_mtime = mt
                best = p
        except OSError:
            continue
    if best_mtime == 0.0:
        try:
            best_mtime = out_dir.stat().st_mtime
        except OSError:
            pass
    return best, best_mtime, has_final


def discover_daemons(with_health: bool = True):
    """Discover all local painting daemon processes (engine.daemon and uvicorn)."""
    try:
        processes = subprocess.check_output(
            ["ps", "-axo", "pid=,pcpu=,rss=,etime=,command="],
            text=True,
            timeout=4,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    procs = {}
    for line in processes.splitlines():
        m = re.match(r"^\s*(\d+)\s+([\d.]+)\s+(\d+)\s+(\S+)\s+(.+)$", line)
        if not m:
            continue
        pid_str, cpu_str, rss_str, elapsed, cmd = m.groups()
        if "studio_web" in cmd or not _DAEMON_CMD_RE.search(cmd):
            continue
        pid = int(pid_str)
        procs[pid] = {
            "pid": pid,
            "cpu": float(cpu_str),
            "memMb": round(int(rss_str) / 1024.0, 1),
            "elapsed": elapsed,
            "cmd": cmd,
            "port": None,
            "ok": False,
            "idle": True,
            "sessions": [],
        }

    if not procs:
        return []

    if Path("/usr/sbin/lsof").exists():
        try:
            listeners = subprocess.check_output(
                [
                    "/usr/sbin/lsof",
                    "-nP",
                    "-a",
                    "-p",
                    ",".join(str(p) for p in procs),
                    "-iTCP",
                    "-sTCP:LISTEN",
                    "-Fpn",
                ],
                text=True,
                timeout=4,
            )
            cur_pid = None
            for line in listeners.splitlines():
                if line.startswith("p"):
                    cur_pid = int(line[1:])
                elif cur_pid in procs and line.startswith(("n127.0.0.1:", "n*:", "n0.0.0.0:")):
                    procs[cur_pid]["port"] = int(line.rsplit(":", 1)[1])
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    now = time.time()
    result = []
    for d in sorted(procs.values(), key=lambda x: (x["port"] or 99999, x["pid"])):
        if with_health and d["port"]:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{d['port']}/health", timeout=1.2
                ) as res:
                    info = json.load(res)
                d["ok"] = bool(info.get("ok"))
                for s in info.get("sessions", []):
                    out_dir = Path(s["out_dir"]).resolve()
                    preview_file, mtime, has_final = _session_preview_file(out_dir)
                    d["sessions"].append(
                        {
                            "sessionId": s.get("session_id", out_dir.name),
                            "outDir": str(out_dir),
                            "frames": s.get("frames", 0),
                            "mtime": mtime,
                            "activeDrawing": (now - mtime) < 60 if mtime else False,
                            "hasFinal": has_final,
                            "previewName": preview_file.name if preview_file else "",
                        }
                    )
                d["idle"] = (not d["ok"]) or (len(d["sessions"]) == 0) or all(
                    s["hasFinal"] and not s["activeDrawing"] for s in d["sessions"]
                )
            except (OSError, ValueError, KeyError, TypeError):
                d["ok"] = False
                d["idle"] = True
        result.append(d)
    return result


def _kill_daemon_pid(pid: int):
    """Terminate a verified painting daemon process safely."""
    daemons = discover_daemons(with_health=False)
    if not any(d["pid"] == pid for d in daemons):
        raise HTTPException(404, "未找到对应的画室后端进程")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return {"ok": True, "pid": pid, "alreadyExited": True}
    for _ in range(10):
        time.sleep(0.1)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return {"ok": True, "pid": pid, "signal": "SIGTERM"}
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return {"ok": True, "pid": pid, "signal": "SIGKILL"}


def daemon_ports():
    """Identify local painting daemons only, including non-default ports on macOS."""
    configured = os.getenv("BRUSH_WEB_PORTS") or os.getenv("BRUSH_DAEMON_PORT", "")
    ports = {int(v) for v in configured.split(",") if v}
    for d in discover_daemons(with_health=False):
        if d["port"]:
            ports.add(d["port"])
    return ports or {18923}


def active_paths():
    paths = set()
    for port in daemon_ports():
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=1.5
            ) as res:
                info = json.load(res)
                if info.get("ok"):
                    paths.update(Path(s["out_dir"]).resolve() for s in info.get("sessions", []))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return paths


def tree(root):
    if root.is_symlink() or root.resolve() != root or not root.is_dir():
        raise ValueError("目录不可用或存在链接")
    result = {}

    def walk(d):
        for p in sorted(d.iterdir()):
            if p.is_symlink() or not (p.is_file() or p.is_dir()):
                raise ValueError("含链接或特殊文件，已保护")
            st = p.stat()
            result[str(p.relative_to(root))] = (
                st.st_size if p.is_file() else -1,
                st.st_mtime_ns,
                st.st_ino,
                st.st_mode,
            )
            if p.is_dir():
                walk(p)

    walk(root)
    return result


def stats(paths):
    counts = Counter()
    kinds = set()
    for name, (n, *_) in paths.items():
        if n >= 0:
            counts[Path(name).suffix.lower() or "无扩展名"] += n
            kinds.add(category(name))
    return {
        "types": dict(counts),
        "size": counts.total(),
        "count": sum(v[0] >= 0 for v in paths.values()),
        "time": max((v[1] for v in paths.values()), default=0) / 1e9,
        "test": not any(
            k in counts
            for k in (
                ".png",
                ".jpg",
                ".jpeg",
                ".gif",
                ".webp",
                ".mp4",
                ".ora",
                ".mov",
                ".npz",
            )
        )
        and not any(k.endswith(".json") or "trace" in k for k in paths),
        "final": "成品" in kinds,
    }


class Library:
    def __init__(self, root):
        if root.is_symlink():
            raise ValueError("会话根目录不能是链接")
        self.root = root.resolve()
        self.store = self.root / ".studio-private"
        if self.store.is_symlink():
            raise ValueError("存储目录不能是链接")
        self.store.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = {}
        self.pending = {}
        self.worker = threading.Lock()
        with closing(self.db()) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS covers(work TEXT PRIMARY KEY, name TEXT);
            CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY,name TEXT,version TEXT,color TEXT,position INTEGER);
            CREATE TABLE IF NOT EXISTS works(id TEXT PRIMARY KEY,source TEXT,model TEXT DEFAULT '',
              state TEXT DEFAULT 'active',trash INTEGER DEFAULT 0,info TEXT DEFAULT '{}',checksum TEXT DEFAULT '');
            CREATE UNIQUE INDEX IF NOT EXISTS active_source ON works(source) WHERE state='active' AND trash=0;
            CREATE TABLE IF NOT EXISTS moving(id TEXT PRIMARY KEY,action TEXT,inode INTEGER);
            CREATE TABLE IF NOT EXISTS events(at REAL,action TEXT,work TEXT,note TEXT);
            """)
            self.recover(db)

    def db(self):
        conn = sqlite3.connect(
            self.store / "library.sqlite", timeout=10, isolation_level=None
        )
        conn.row_factory = sqlite3.Row
        return conn

    def path(self, row):
        if row["trash"]:
            return self.store / (row["id"] + ".trash")
        if row["state"] == "archive":
            return self.store / (row["id"] + ".pack")
        return self.root / row["source"]

    def recover(self, db):
        # A crash between a filesystem rename and the SQLite commit leaves the
        # original intact. Never overwrite a path reused by a new painting.
        for row in db.execute("SELECT * FROM works"):
            here = self.path(row)
            move = db.execute(
                "SELECT * FROM moving WHERE id=?", (row["id"],)
            ).fetchone()
            base = self.store / row["id"]
            backup = base.with_suffix(".original")
            trash = base.with_suffix(".trash")
            live = self.root / row["source"]
            pack = base.with_suffix(".pack")
            if not here.exists() and here.parent.resolve() == here.parent:
                if here == live and backup.exists():
                    backup.rename(here)
                elif not row["trash"] and trash.exists():
                    trash.rename(here)
                elif row["trash"] and move and move["action"] == "restore":
                    src = pack if row["state"] == "archive" else live
                    if (
                        src.exists()
                        and src.stat().st_ino == move["inode"]
                        and src.resolve() == src
                    ):
                        src.rename(here)
            if move and here.exists():
                db.execute("DELETE FROM moving WHERE id=?", (row["id"],))
        for folder in self.store.glob("stage-*"):
            if folder.is_dir() and not folder.is_symlink():
                shutil.rmtree(folder, ignore_errors=True)

    def model(self, m):
        with self.lock, closing(self.db()) as db:
            key = m.id or uid()
            if not m.name.strip():
                raise HTTPException(422, "请输入模型名")
            db.execute("BEGIN IMMEDIATE")
            if m.remove:
                db.execute("UPDATE works SET model='' WHERE model=?", (key,))
                db.execute("DELETE FROM models WHERE id=?", (key,))
            else:
                db.execute(
                    "INSERT OR REPLACE INTO models VALUES(?,?,?,?,?)",
                    (key, m.name.strip(), m.version.strip(), m.color, m.position),
                )
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?)",
                (time.time(), "model", key, m.name),
            )
            db.commit()
            return key

    def catalog(self):
        try:
            active = active_paths()
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            active = None
        with self.lock, closing(self.db()) as db:
            for owner in self.root.iterdir():
                if (
                    owner.name.startswith(".")
                    or owner.is_symlink()
                    or not owner.is_dir()
                ):
                    continue
                for p in owner.iterdir():
                    if p.is_dir() and not p.is_symlink() and not p.name.startswith("."):
                        if not any(p.rglob("*")):
                            continue
                        rel_src = str(p.relative_to(self.root))
                        exists = db.execute("SELECT 1 FROM works WHERE source=? AND state='active' AND trash=0", (rel_src,)).fetchone()
                        if not exists:
                            fp_label, _, _, _, _, _ = _detect_fingerprint(p, {}, owner.name)
                            auto_id = _ensure_model(db, fp_label) if fp_label else ""
                            db.execute(
                                "INSERT OR IGNORE INTO works(id,source,model) VALUES(?,?,?)",
                                (uid(), rel_src, auto_id),
                            )
            works = []
            for row in db.execute("SELECT * FROM works"):
                p = self.path(row)
                if not p.exists():
                    continue
                item = dict(row)
                info = json.loads(item.pop("info"))
                try:
                    authentic = False
                    fp_label = ""
                    auth_status = "unverified"
                    stroke_events = 0
                    work_kind = "unverified"
                    ref_source = ""
                    if row["state"] == "active" and not row["trash"]:
                        paths = tree(p)
                        info = stats(paths)
                        view = index_work(p, paths, self.manual(db, row["id"]))
                        info.update(
                            {k: view[k] for k in ("cover", "coverTime", "previewOnly", "hasReport")}
                        )
                        info["final"] = bool(view["finals"])
                        owner_name = Path(row["source"]).parts[0] if Path(row["source"]).parts else ""
                        fp_label, authentic, auth_status, stroke_events, work_kind, ref_source = _detect_fingerprint(p, paths, owner_name)
                        info["test"] = info["test"] or (
                            not view["finals"]
                            and not view["steps"]
                            and (
                                p.name.lower().startswith(
                                    ("brushtest", "test_", "probe", "gtest")
                                )
                                or not any(
                                    n.endswith(
                                        (
                                            ".ora",
                                            ".mp4",
                                            ".png",
                                            ".jpg",
                                            ".webp",
                                            ".jpeg",
                                        )
                                    )
                                    for n in paths
                                )
                            )
                        )
                        info["time"] = max(info["time"], p.stat().st_mtime)
                    status = (
                        "回收站"
                        if row["trash"]
                        else "已归档"
                        if row["state"] == "archive"
                        else (
                            "绘制中"
                            if time.time() - info.get("time", 0) < 60
                            else "会话开启"
                        )
                        if (
                            active is not None
                            and self.busy(p, active)
                            and time.time() - info.get("time", 0) < 10800
                        )
                        else "测试记录"
                        if info.get("test")
                        else "已完成"
                        if info.get("final")
                        else "未完成"
                    )
                except (ValueError, OSError):
                    status = "受保护"
                works.append({**item, **info, "status": status, "authentic": authentic, "authStatus": auth_status, "strokeEvents": stroke_events, "workKind": work_kind, "refSource": ref_source, "fingerprint": fp_label})
            if self.root.resolve() == REPO_SESSIONS.resolve() and RELEASE_SESSIONS.is_dir():
                def _is_work_dir(d: Path) -> bool:
                    return any(
                        (d / sub).is_dir() for sub in ("final", "intermediate", "layers")
                    ) or any(
                        f.is_file() and f.suffix.lower() in (".png", ".jpg", ".webp", ".ora", ".mp4")
                        for f in d.iterdir()
                    )

                rel_targets = []
                for entry in RELEASE_SESSIONS.iterdir():
                    if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                        continue
                    if _is_work_dir(entry):
                        rel_targets.append(("studio", entry, entry.name))
                    else:
                        for p in entry.iterdir():
                            if p.is_dir() and not p.is_symlink() and not p.name.startswith("."):
                                rel_targets.append((entry.name, p, f"{entry.name}/{p.name}"))

                for owner_label, p, rel_source in rel_targets:
                    try:
                        paths = tree(p)
                        info = stats(paths)
                        if info.get("count", 0) == 0 or info.get("size", 0) == 0:
                            continue
                        view = index_work(p, paths, "")
                        info.update({k: view[k] for k in ("cover", "coverTime", "previewOnly", "hasReport")})
                        info["final"] = bool(view["finals"])
                        fp_label, authentic, auth_status, stroke_events, work_kind, ref_source = _detect_fingerprint(p, paths, owner_label)
                        auto_id = _ensure_model(db, fp_label) if fp_label else ""
                        works.append({
                            "id": f"rel:{rel_source}",
                            "source": f"rel:{rel_source}",
                            "model": auto_id,
                            "state": "active",
                            "trash": 0,
                            "title": f"{p.name} (发布版)",
                            **info,
                            "status": "已完成" if info.get("final") else "未完成",
                            "authentic": authentic,
                            "authStatus": auth_status,
                            "strokeEvents": stroke_events,
                            "workKind": work_kind,
                            "refSource": ref_source,
                            "fingerprint": fp_label,
                            "readonly": True,
                        })
                    except (ValueError, OSError):
                        continue
            db.commit()
            return {
                "works": works,
                "models": [
                    dict(m)
                    for m in db.execute("SELECT * FROM models ORDER BY position,name")
                ],
                "health": active is not None,
            }

    @staticmethod
    def busy(p, active):
        return any(p.is_relative_to(a) or a.is_relative_to(p) for a in active)

    def guard(self, row, expected=None):
        p = self.path(row)
        original = self.root / row["source"]
        try:
            active = active_paths()
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            raise ValueError("无法确认画室状态，已暂停文件操作") from exc
        if self.busy(original, active):
            raise ValueError("画室会话仍开启")
        if p.resolve() != p or original.resolve() != original or not p.is_dir():
            raise ValueError("目录发生变化")
        paths = tree(p)
        if row["state"] == "active":
            latest = max([p.stat().st_mtime] + [v[1] / 1e9 for v in paths.values()])
            if time.time() - latest < 60:
                raise ValueError("最近一分钟有写入，稍后再试")
        if expected is not None and paths != expected:
            raise ValueError("预览后文件已变化，请重新预览")
        return paths

    def manual(self, db, key):
        row = db.execute("SELECT name FROM covers WHERE work=?", (key,)).fetchone()
        return row[0] if row else ""

    def lookup(self, db, key):
        r = db.execute("SELECT * FROM works WHERE id=?", (key,)).fetchone()
        if not r:
            raise ValueError("作品不存在")
        return dict(r)

    def prepare(self, db, row, opts, folder):
        if row["state"] != "active" or row["trash"]:
            raise ValueError("只能归档在库作品")
        paths = self.guard(row)
        src = self.path(row)
        folder.mkdir()
        pack = folder / "data.zip"
        manifest = build(src, paths, pack, opts)
        view = index_work(src, paths, self.manual(db, row["id"]))
        for n in view["finals"] or view["steps"][::-1]:
            try:
                with Image.open(src / n) as im:
                    im.thumbnail((480, 480))
                    im.save(folder / "cover.webp", "WEBP")
                break
            except OSError:
                continue
        info = stats(paths)
        final = stats(tree(folder))
        info.update(
            original=info["size"],
            size=final["size"],
            types=final["types"],
            mode=opts.mode,
        )
        return {
            "id": row["id"],
            "source": row["source"],
            "paths": paths,
            "info": info,
            "checksum": sha(pack),
            "removed": manifest["removed"],
            "changed": manifest["changed"],
        }

    def switch(self, db, row, changes, action, steps):
        completed = []
        db.execute(
            "INSERT OR REPLACE INTO moving VALUES(?,?,?)",
            (row["id"], action, steps[0][0].stat().st_ino),
        )
        db.execute("BEGIN IMMEDIATE")
        try:
            for src, dst in steps:
                if (
                    dst.exists()
                    or dst.is_symlink()
                    or dst.parent.resolve() != dst.parent
                ):
                    raise ValueError("目标位置已有文件或目录，未覆盖")
                if not dst.parent.is_dir():
                    raise ValueError("原目录的上级不存在")
                src.rename(dst)
                completed.append((src, dst))
            new = {**row, **changes}
            db.execute(
                "UPDATE works SET state=:state,trash=:trash,info=:info,checksum=:checksum WHERE id=:id",
                new,
            )
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?)",
                (time.time(), action, row["id"], new["state"]),
            )
            db.execute("DELETE FROM moving WHERE id=?", (row["id"],))
            db.commit()
        except BaseException:
            db.rollback()
            for src, dst in reversed(completed):
                if not src.exists():
                    dst.rename(src)
            raise

    def commit(self, db, row, record, folder):
        if (
            row["state"] != "active"
            or row["trash"]
            or sha(folder / "data.zip") != record["checksum"]
        ):
            raise ValueError("归档预览失效")
        src = self.path(row)
        backup = self.store / (row["id"] + ".original")
        target = self.store / (row["id"] + ".pack")
        self.guard(row, record["paths"])
        self.switch(
            db,
            row,
            {
                "state": "archive",
                "info": json.dumps(record["info"]),
                "checksum": record["checksum"],
            },
            "archive",
            [(src, backup), (folder, target)],
        )
        if tree(backup) == record["paths"] and not src.exists():
            shutil.rmtree(backup)
        else:
            raise ValueError("原文件发生变化，已保留原始备份")

    def change(self, db, row, action):
        p = self.path(row)
        key = row["id"]
        paths = self.guard(row)
        if action == "trash" and not row["trash"]:
            info = stats(paths) if row["state"] == "active" else json.loads(row["info"])
            self.switch(
                db,
                row,
                {"trash": 1, "info": json.dumps(info)},
                action,
                [(p, self.store / (key + ".trash"))],
            )
        elif action == "restore" and row["trash"]:
            self.switch(
                db, row, {"trash": 0}, action, [(p, self.path({**row, "trash": 0}))]
            )
        elif action == "restore" and row["state"] == "archive":
            pack = p / "data.zip"
            if sha(pack) != row["checksum"]:
                raise ValueError("归档校验失败，原包已保留")
            stage = self.store / ("stage-" + uid())
            stage.mkdir()
            try:
                with zipfile.ZipFile(pack) as z:
                    unpack(z, stage)
                self.guard(row, paths)
                for directory in (v for v in stage.rglob("*") if v.is_dir()):
                    stamp = json.loads(row["info"]).get("time", time.time())
                    os.utime(directory, (stamp, stamp))
                stamp = json.loads(row["info"]).get("time", time.time())
                os.utime(stage, (stamp, stamp))
                self.switch(
                    db,
                    row,
                    {"state": "active", "info": "{}", "checksum": ""},
                    action,
                    [(stage, self.root / row["source"])],
                )
                shutil.rmtree(p)
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
        elif action == "purge" and row["trash"]:
            shutil.rmtree(p)
            db.execute("DELETE FROM covers WHERE work=?", (key,))
            db.execute("DELETE FROM works WHERE id=?", (key,))
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?)",
                (time.time(), action, key, row["source"]),
            )
        else:
            raise ValueError("此状态不支持该操作")

    def scan(self):
        groups = {}
        for owner in self.root.iterdir():
            if not owner.is_dir() or owner.is_symlink() or owner.name.startswith("."):
                continue
            for p in owner.rglob("*"):
                if (
                    p.is_file()
                    and p.resolve() == p
                    and p.stat().st_size
                    and not any(
                        part.startswith(".") for part in p.relative_to(self.root).parts
                    )
                ):
                    groups.setdefault((p.stat().st_size, sha(p)), []).append(
                        str(p.relative_to(self.root))
                    )
        return {
            "duplicates": [names for names in groups.values() if len(names) > 1],
            "recoverable": sum(
                n * (len(names) - 1) for (n, _), names in groups.items()
            ),
        }

    def run(self, opts, local, job):
        with closing(self.db()) as db:
            if opts.action == "scan":
                job.update(self.scan())
                return
            token = uid()
            folder = self.store / ("stage-" + token)
            records = {}
            ids = list(dict.fromkeys(opts.ids))
            if opts.action in ("commit", "cancel"):
                pending = self.pending.get(opts.ticket)
                if not pending or pending["local"] != local:
                    raise ValueError("预览已失效，请重新预览")
                self.pending.pop(opts.ticket)
                folder = pending["folder"]
                records = pending["records"]
                ids = list(records) if opts.action == "commit" else []
            if opts.action == "preview":
                folder.mkdir()
            job.update(total=len(ids), done=0, errors=[], results=[])
            for key in ids:
                try:
                    row = self.lookup(db, key)
                    job["current"] = row["source"]
                    if opts.action == "preview":
                        record = self.prepare(db, row, opts, folder / key)
                        records[key] = record
                        job["results"].append(
                            {
                                k: v
                                for k, v in record.items()
                                if k not in ("paths", "checksum")
                            }
                        )
                    else:
                        with self.lock:
                            if opts.action == "assign":
                                if (
                                    opts.model
                                    and not db.execute(
                                        "SELECT 1 FROM models WHERE id=?", (opts.model,)
                                    ).fetchone()
                                ):
                                    raise ValueError("模型不存在")
                                db.execute(
                                    "UPDATE works SET model=? WHERE id=?",
                                    (opts.model, key),
                                )
                                db.execute(
                                    "INSERT INTO events VALUES(?,?,?,?)",
                                    (time.time(), "assign", key, opts.model),
                                )
                            elif opts.action == "commit":
                                self.commit(db, row, records[key], folder / key)
                            else:
                                self.change(db, row, opts.action)
                except Exception as exc:  # noqa: BLE001 - isolate per-work failures
                    job["errors"].append(f"{job.get('current', key)} · {exc}")
                job["done"] += 1
            if opts.action == "preview" and records:
                self.pending[token] = {
                    "folder": folder,
                    "local": local,
                    "records": records,
                    "expires": time.time() + 1800,
                }
                job["ticket"] = token
                timer = threading.Timer(1800, self.expire, args=(token,))
                timer.daemon = True
                timer.start()
            elif opts.action in ("preview", "commit", "cancel"):
                shutil.rmtree(folder, ignore_errors=True)

    def expire(self, token):
        with self.worker:
            item = self.pending.pop(token, None)
            if item:
                shutil.rmtree(item["folder"], ignore_errors=True)

    def submit(self, opts, local):
        if not local and (opts.action == "purge" or opts.mode != "full"):
            raise HTTPException(403, "仅限 Mac 本机")
        if opts.action in ("commit", "purge") and not opts.confirm:
            raise HTTPException(409, "需要再次确认")
        if not self.worker.acquire(blocking=False):
            raise HTTPException(409, "已有任务正在执行")
        token = uid()
        job = {"finished": False}
        for key in list(self.jobs)[:-64]:
            if self.jobs[key]["finished"]:
                self.jobs.pop(key, None)
        self.jobs[token] = job

        def execute():
            try:
                self.run(opts, local, job)
            except Exception as exc:  # noqa: BLE001 - report worker failure to the client
                job["errors"] = [str(exc)]
            finally:
                self.worker.release()
                job["finished"] = True

        threading.Thread(target=execute, daemon=True).start()
        return token

    def auto_archive(self, max_age_hours: float = 72.0):
        cat = self.catalog()
        cutoff = time.time() - max_age_hours * 3600.0
        eligible = [
            w["id"]
            for w in cat["works"]
            if w.get("state") == "active"
            and not w.get("trash")
            and not w.get("readonly")
            and w.get("status") == "已完成"
            and w.get("time", 0) > 0
            and w.get("time", 0) <= cutoff
        ]
        if not eligible:
            return {"archived": 0}
        if not self.worker.acquire(blocking=False):
            return {"archived": 0, "busy": True}
        try:
            job = {}
            self.run(
                Operation(action="commit", ids=eligible, mode="lean", confirm=True),
                True,
                job,
            )
            return {"archived": len(eligible), "errors": job.get("errors", [])}
        finally:
            self.worker.release()


def install(app, root):
    # A second process must not clean the first process's pending previews.
    lockfile = root.parent / "studio_web" / "__pycache__"
    lockfile.mkdir(exist_ok=True)
    guard = (lockfile / "library.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lib = Library(root)
    lib.process_lock = guard

    @app.get("/library")
    def catalog(req: Request):
        return {**lib.catalog(), "local": req.state.local}

    @app.get("/library/daemons")
    def list_daemons(req: Request):
        return {"daemons": discover_daemons(with_health=True), "local": req.state.local}

    @app.get("/library/daemon-preview")
    def daemon_preview(pid: int, session_id: str):
        for d in discover_daemons(with_health=True):
            if d["pid"] != pid:
                continue
            for s in d["sessions"]:
                if s["sessionId"] != session_id:
                    continue
                port = d.get("port")
                if port:
                    base = f"http://127.0.0.1:{port}/sessions/{urllib.request.quote(session_id, safe='')}"
                    key = (pid, session_id)
                    try:
                        if key not in _ATTACHED_PREVIEWS:
                            with urllib.request.urlopen(f"{base}/preview/status", timeout=1.0) as res:
                                st = json.load(res)
                            if int(st.get("watchers", 0)) <= 0:
                                req_attach = urllib.request.Request(f"{base}/preview/attach", data=b"", method="POST")
                                urllib.request.urlopen(req_attach, timeout=1.0).close()
                            _ATTACHED_PREVIEWS.add(key)
                        with urllib.request.urlopen(f"{base}/preview/frame", timeout=1.5) as res:
                            if res.status == 200:
                                data = res.read()
                                if data:
                                    return Response(
                                        data,
                                        media_type="image/jpeg",
                                        headers={"Cache-Control": "no-store"},
                                    )
                    except (OSError, ValueError, KeyError, TypeError):
                        _ATTACHED_PREVIEWS.discard(key)
                preview_file, _, _ = _session_preview_file(Path(s["outDir"]))
                if preview_file and preview_file.is_file():
                    return FileResponse(
                        preview_file,
                        headers={"Cache-Control": "no-store"},
                    )
                raise HTTPException(404, "暂无预览图")
        raise HTTPException(404, "未找到画室会话")

    @app.get("/library/daemon-frames")
    def daemon_frames(pid: int, session_id: str):
        for d in discover_daemons(with_health=True):
            if d["pid"] != pid:
                continue
            for s in d["sessions"]:
                if s["sessionId"] != session_id:
                    continue
                out_dir = Path(s["outDir"]).resolve()
                if not out_dir.is_dir():
                    return {"frames": [], "session": s}
                imgs = []
                for p in out_dir.rglob("*"):
                    if (
                        p.is_file()
                        and not p.is_symlink()
                        and p.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg")
                        and not any(part.startswith(".") for part in p.relative_to(out_dir).parts)
                    ):
                        try:
                            st = p.stat()
                            imgs.append(
                                {
                                    "rel": str(p.relative_to(out_dir)),
                                    "mtime": st.st_mtime,
                                    "size": st.st_size,
                                }
                            )
                        except OSError:
                            continue
                imgs.sort(key=lambda x: (x["mtime"], x["rel"]))
                return {"frames": imgs, "session": s}
        raise HTTPException(404, "未找到画室会话")

    @app.get("/library/daemon-frame-file")
    def daemon_frame_file(pid: int, session_id: str, rel: str):
        for d in discover_daemons(with_health=True):
            if d["pid"] != pid:
                continue
            for s in d["sessions"]:
                if s["sessionId"] != session_id:
                    continue
                out_dir = Path(s["outDir"]).resolve()
                target = (out_dir / rel).resolve()
                if (
                    not target.is_relative_to(out_dir)
                    or not target.is_file()
                    or target.is_symlink()
                    or target.suffix.lower() not in (".png", ".webp", ".jpg", ".jpeg")
                ):
                    raise HTTPException(404)
                return FileResponse(target, headers={"Cache-Control": "no-store"})
        raise HTTPException(404, "未找到画室会话")

    @app.post("/library/daemons/kill-idle")
    def kill_idle_daemons(req: Request):
        if not req.state.local:
            raise HTTPException(403, "仅限 Mac 本机")
        killed = []
        for d in discover_daemons(with_health=True):
            if d["idle"]:
                killed.append(_kill_daemon_pid(d["pid"]))
        return {"ok": True, "killed": killed}

    @app.post("/library/daemons/{pid}/kill")
    def kill_daemon(req: Request, pid: int):
        if not req.state.local:
            raise HTTPException(403, "仅限 Mac 本机")
        return _kill_daemon_pid(pid)

    @app.post("/library/model")
    def models(m: Model):
        return lib.model(m)

    @app.post("/library/jobs")
    def submit(req: Request, opts: Operation):
        return lib.submit(opts, req.state.local)

    @app.post("/library/auto-archive")
    def trigger_auto_archive(req: Request, max_age_hours: float = 72.0):
        if not req.state.local:
            raise HTTPException(403, "仅限 Mac 本机")
        return lib.auto_archive(max_age_hours=max_age_hours)

    def _import_archiver():
        import sys
        tdir = str(Path(__file__).resolve().parents[1] / "tools")
        if tdir not in sys.path:
            sys.path.insert(0, tdir)
        import archive_by_artwork
        return archive_by_artwork

    @app.get("/library/archives")
    def list_archives():
        arch = _import_archiver()
        idx_file = arch.ARCHIVE_ROOT / "index.json"
        if idx_file.is_file():
            try:
                data = json.loads(idx_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "artworks" in data:
                    return data
            except Exception:
                pass
        return arch.build_archive_index()

    @app.post("/library/smart-archive")
    def smart_archive(req: Request, dry_run: bool = False, min_age_hours: float = 1.0):
        if not req.state.local:
            raise HTTPException(403, "仅限 Mac 本机")
        arch = _import_archiver()
        try:
            act = active_paths()
        except Exception:
            act = []
        summary = arch.archive_works(
            prune_sessions=True,
            dry_run=dry_run,
            move_to_archive=True,
            min_age_hours=min_age_hours,
            active_paths=act,
        )
        if not dry_run:
            with lib.lock, closing(lib.db()) as db:
                for row in db.execute("SELECT id, source FROM works WHERE state='active' AND trash=0").fetchall():
                    if not (lib.root / row["source"]).exists():
                        db.execute("DELETE FROM works WHERE id=?", (row["id"],))
                db.commit()
        return summary

    @app.get("/library/archive-report/{rel_path:path}")
    def archive_report(rel_path: str):
        arch = _import_archiver()
        arch_root = arch.ARCHIVE_ROOT.resolve()
        target = (arch_root / rel_path).resolve()
        if not target.is_relative_to(arch_root) or not target.is_file() or target.suffix.lower() != ".md":
            raise HTTPException(404)
        return {"report": target.read_text(encoding="utf-8", errors="replace")}

    @app.get("/library/archive-cover/{rel_path:path}")
    def archive_cover(rel_path: str):
        arch = _import_archiver()
        arch_root = arch.ARCHIVE_ROOT.resolve()
        target = (arch_root / rel_path).resolve()
        if not target.is_relative_to(arch_root) or not target.is_file():
            raise HTTPException(404)
        mtime_ns = target.stat().st_mtime_ns
        ck = (f"arch:{rel_path}", mtime_ns)
        if ck in _COVER_CACHE:
            data, mime = _COVER_CACHE[ck]
            return Response(data, media_type=mime, headers={"Cache-Control": "private, max-age=300"})
        import io, zipfile
        from PIL import Image, ImageOps
        src = target
        if target.suffix.lower() == ".ora":
            with zipfile.ZipFile(target) as z:
                member = "Thumbnails/thumbnail.png" if "Thumbnails/thumbnail.png" in z.namelist() else "mergedimage.png"
                src = io.BytesIO(z.read(member))
        with Image.open(src) as im:
            im.thumbnail((480, 480))
            out = io.BytesIO()
            ImageOps.exif_transpose(im).save(out, "WEBP")
            raw = out.getvalue()
            if len(_COVER_CACHE) > 256:
                _COVER_CACHE.clear()
            _COVER_CACHE[ck] = (raw, "image/webp")
            return Response(raw, media_type="image/webp", headers={"Cache-Control": "private, max-age=300"})

    if root.resolve() == REPO_SESSIONS.resolve():
        def _auto_archive_loop():
            time.sleep(10)
            while True:
                try:
                    lib.auto_archive(max_age_hours=72.0)
                    arch = _import_archiver()
                    arch.archive_works(
                        prune_sessions=True,
                        dry_run=False,
                        move_to_archive=False,
                        min_age_hours=72.0,
                        active_paths=active_paths(),
                    )
                except Exception:
                    pass
                time.sleep(1800)

        threading.Thread(target=_auto_archive_loop, daemon=True).start()

    @app.get("/library/jobs/{key}")
    def progress(key: str):
        if key not in lib.jobs:
            raise HTTPException(404)
        return dict(lib.jobs[key])

    @app.get("/library/cover/{key:path}")
    def cover(key: str, auto: int = 0):
        if key.startswith("rel:"):
            rel_sub = key[4:]
            folder = (RELEASE_SESSIONS / rel_sub).resolve()
            if not folder.is_relative_to(RELEASE_SESSIONS.resolve()) or not folder.is_dir():
                raise HTTPException(404)
            manual_cover = ""
        else:
            with closing(lib.db()) as db:
                row = lib.lookup(db, key)
                folder = lib.path(row)
                if row["state"] == "archive":
                    p = folder / "cover.webp"
                    if p.is_file() and p.resolve() == p:
                        return Response(p.read_bytes(), media_type="image/webp")
                manual_cover = lib.manual(db, key)
        paths = tree(folder)
        view = index_work(folder, paths, manual_cover)
        rel = view.get("cover")
        if not rel:
            imgs = [
                n for n in paths
                if n.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".ora"))
                and not n.startswith(".")
            ]
            imgs.sort(key=lambda n: (
                0 if "final" in n.lower() else 1 if "review" in n.lower() else 2,
                -paths[n][1],
            ))
            rel = imgs[0] if imgs else ""
        if not rel:
            svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" width="220" height="165" viewBox="0 0 220 165">'
                '<rect width="220" height="165" fill="#f5f5f4"/>'
                '<text x="110" y="86" text-anchor="middle" fill="#a8a29e" font-size="12" font-family="sans-serif">暂无图像文件</text>'
                '</svg>'
            )
            return Response(svg, media_type="image/svg+xml")
        target = (folder / rel).resolve()
        if not target.is_relative_to(folder.resolve()) or not target.is_file():
            raise HTTPException(404)
        mtime_ns = target.stat().st_mtime_ns
        ck = (key, mtime_ns)
        if ck in _COVER_CACHE:
            data, mime = _COVER_CACHE[ck]
            return Response(data, media_type=mime, headers={"Cache-Control": "private, max-age=300"})
        import io, zipfile
        from PIL import Image, ImageOps
        src = target
        if target.suffix.lower() == ".ora":
            with zipfile.ZipFile(target) as z:
                member = "Thumbnails/thumbnail.png" if "Thumbnails/thumbnail.png" in z.namelist() else "mergedimage.png"
                src = io.BytesIO(z.read(member))
        with Image.open(src) as im:
            im.thumbnail((480, 480))
            out = io.BytesIO()
            ImageOps.exif_transpose(im).save(out, "WEBP")
            raw = out.getvalue()
            if len(_COVER_CACHE) > 256:
                _COVER_CACHE.clear()
            _COVER_CACHE[ck] = (raw, "image/webp")
            return Response(raw, media_type="image/webp", headers={"Cache-Control": "private, max-age=300"})

    return lib
