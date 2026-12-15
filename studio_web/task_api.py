"""Explicit human decisions via the paired studio. No background Git push or AI calls."""

import hashlib
import hmac
import os
import secrets
import subprocess
import threading
import time
from pathlib import Path

from fastapi import HTTPException, Request
from tasks import BRANCH, Board, TaskError, git, require


class Owner:
    def __init__(self, common):
        self.file = common / "brush-owner"
        self.lock = threading.Lock()
        self.failed = []

    def verify(self, pin, local):
        with self.lock:
            self.failed = [t for t in self.failed if time.monotonic() - t < 120]
            require(len(self.failed) < 5, "验证失败次数较多，请两分钟后重试")
            require(isinstance(pin, str) and 6 <= len(pin) <= 128, "管理口令至少 6 位")
            if not self.file.exists():
                require(local, "请先在 Mac 本机研发中心设置管理口令")
                salt = secrets.token_bytes(16)
                stored = hashlib.scrypt(
                    pin.encode(), salt=salt, n=16384, r=8, p=1, dklen=32
                )
                with os.fdopen(
                    os.open(self.file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                    "wb",
                ) as f:
                    f.write(salt + stored)
            saved = self.file.read_bytes()
            match = hashlib.scrypt(
                pin.encode(), salt=saved[:16], n=16384, r=8, p=1, dklen=32
            )
            if not hmac.compare_digest(match, saved[16:]):
                self.failed.append(time.monotonic())
                raise TaskError("管理口令不正确")
            self.failed.clear()


def install_tasks(app):
    owners = {}
    rd_cache = {"at": 0.0, "data": None}

    def invalidate_cache():
        rd_cache["at"] = 0.0
        rd_cache["data"] = None

    def cached_snapshot(b):
        now_ts = time.monotonic()
        if rd_cache["data"] is not None and now_ts - rd_cache["at"] < 5.0:
            return rd_cache["data"]
        snap = b.snapshot()
        rd_cache["data"] = snap
        rd_cache["at"] = now_ts
        return snap

    def board():
        b = Board()
        return b, owners.setdefault(b.common, Owner(b.common))

    SUITED_MODULES = {
        "gemini": {"OIL", "COPY", "TRAIN", "BRUSH", "WEB", "VISION", "REL"},
        "codex": {"DOC"},
        "minimax": {"DATA"},
        "qcoder": {"TEST", "BRUSH"},
    }

    def _ready_tasks(b, actor: str):
        snap = b.snapshot()
        norm = actor.strip().lower()
        suited = SUITED_MODULES.get(norm, set())
        ready = [
            t
            for t in snap["tasks"]
            if t["status"] == "待办" and not t["missing"] and not t["overlaps"]
        ]
        ready.sort(
            key=lambda t: (
                0 if t["module"] in suited else 1,
                t["priority"],
                t["id"],
            )
        )
        return ready

    @app.get("/rd/agent/next")
    def agent_next(req: Request, actor: str = "Gemini"):
        try:
            b, _ = board()
            snap = cached_snapshot(b)
            norm = actor.strip().lower()
            suited = SUITED_MODULES.get(norm, set())
            ready = [
                t
                for t in snap["tasks"]
                if t["status"] == "待办" and not t["missing"] and not t["overlaps"]
            ]
            ready.sort(key=lambda t: (0 if t["module"] in suited else 1, t["priority"], t["id"]))
            return {
                "actor": actor,
                "count": len(ready),
                "recommended": ready[0] if ready else None,
                "ready": ready[:20],
            }
        except TaskError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/rd/agent/claim")
    def agent_claim(req: Request, data: dict):
        try:
            b, _ = board()
            actor = str(data.get("actor") or "").strip()
            require(actor and "\n" not in actor, "请提供有效的 actor 名称")
            task_id = str(data.get("id") or "").strip()
            if not task_id:
                ready = _ready_tasks(b, actor)
                require(ready, f"暂无适合 {actor} 的可认领待办任务")
                task_id = ready[0]["id"]
            snap = b.snapshot()
            target = next((t for t in snap["tasks"] if t["id"] == task_id), None)
            require(target, f"任务不存在：{task_id}")
            slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in actor.lower()).strip("-") or "agent"
            branch = str(data.get("branch") if data.get("branch") is not None else f"{slug}/{task_id}").strip()
            assigned = b.change(
                {
                    "action": "assign",
                    "id": task_id,
                    "revision": target["revision"],
                    "assignee": actor,
                    "branch": branch,
                    "note": f"{actor} 自助认领任务",
                    "override": True,
                },
                worker=False,
            )
            started = b.change(
                {
                    "action": "start",
                    "id": task_id,
                    "actor": actor,
                    "revision": assigned["task"]["revision"],
                    "note": f"{actor} 自动建分支并开工",
                },
                worker=True,
            )
            invalidate_cache()
            return started
        except TaskError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/rd/agent/dispatch")
    def agent_dispatch(req: Request, data: dict):
        try:
            require(req.state.local, "仅 Mac 本机可派发主窗口任务")
            b, _ = board()
            actor = str(data.get("actor") or "").strip()
            require(actor in ("Gemini", "Codex", "MiniMax", "qcoder"), "不支持的 Agent")
            task_id = str(data.get("id") or "").strip()
            mode = str(data.get("mode") or "new")  # "new" | "continue"
            auto_paste = bool(data.get("autoPaste", True))

            snap = b.snapshot()
            if not task_id:
                ready = _ready_tasks(b, actor)
                require(ready, f"暂无适合 {actor} 的可认领待办任务")
                task_id = ready[0]["id"]
            target = next((t for t in snap["tasks"] if t["id"] == task_id), None)
            require(target, f"任务不存在：{task_id}")

            if target["status"] == "待办":
                slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in actor.lower()).strip("-") or "agent"
                branch = f"{slug}/{task_id}"
                assigned = b.change(
                    {
                        "action": "assign",
                        "id": task_id,
                        "revision": target["revision"],
                        "assignee": actor,
                        "branch": branch,
                        "note": f"{actor} 主窗口派发认领",
                        "override": True,
                    },
                    worker=False,
                )
                started = b.change(
                    {
                        "action": "start",
                        "id": task_id,
                        "actor": actor,
                        "revision": assigned["task"]["revision"],
                        "note": f"{actor} 主窗口开工",
                    },
                    worker=True,
                )
                target = started["task"]

            presets = {
                "Gemini": ("Hydrogen（推理强度：中）", "gemini", "Antigravity"),
                "Codex": ("gpt6.3astra（推理强度：低）", "gpt6.3astra", "Codex"),
                "MiniMax": ("MiniMax M4（推理强度：低）", "minimax-m4", "MiniMax Code"),
                "qcoder": ("MiniMax M4（推理强度：低）", "qcoder-m4", "Qoder CN"),
            }
            model_spec, ai_slug, app_name = presets[actor]
            custom_prompt = str(data.get("prompt") or "").strip()
            prompt = custom_prompt or "\n".join(
                [
                    "【主窗口任务派发】请在主对话窗口直接执行（严禁委托子代理，必须使用完整画室工具与视觉核验能力；直接使用当前窗口实际模型即可，在 --ai 中如实记录身份）。",
                    f"任务编号：{target['id']} · {target['title']}",
                    f"开发分支：{target.get('branch') or '无'}（若分支尚未包含最新引擎或指纹模块，先合并 main 后再开工）",
                    f"任务目标：{target.get('goal')}",
                    f"验收条件：{target.get('acceptance')}",
                    f"允许修改范围：{', '.join(target.get('scope') or []) or '无'}",
                    f"禁止修改：{target.get('forbidden') or '无'}",
                    f"模型指纹要求：调用 brush_cli.py init 时必须显式传入 --ai {ai_slug}",
                    "日志规范：brush_cli.py / brush-task 调用会自动写入 logs/<ai>/<会话或任务ID>.md 并刷新 .status.md；用 brush_cli.py todo add/done 登记待办与遗留问题；工具外操作（git、脚本、目检决定）手动追加一行；收尾写总结并随提交保存。",
                    f"完成后请自测并交接（P1/P2/P3 无遗留问题且验证通过将自动审批）：./brush-task submit {target['id']} --actor {actor} --commit \"<提交号>\" --summary \"<摘要>\" --tests \"<验证结果>\" --issues \"无\"",
                ]
            )

            subprocess.run(["pbcopy"], input=prompt, text=True, check=True, timeout=5)
            subprocess.run(["open", "-a", app_name], check=False, timeout=5)

            pasted = False
            model_switched = False
            auto_switch_model = bool(data.get("autoSwitchModel", False))
            hint = f"已复制到剪贴板并切换至 {app_name} 主窗口。"
            if auto_paste:
                switch_block = ""
                if auto_switch_model:
                    target_kw = {"Gemini": "Hydrogen", "Codex": "gpt", "MiniMax": "M4", "qcoder": "M4"}[actor]
                    switch_block = (
                        f'  try\n'
                        f'    tell process "{app_name}"\n'
                        f'      set btns to (every UI element of window 1 whose description contains "{target_kw}" or name contains "{target_kw}")\n'
                        f'      if (count of btns) > 0 then\n'
                        f'        click item 1 of btns\n'
                        f'        delay 0.3\n'
                        f'      end if\n'
                        f'    end tell\n'
                        f'  end try\n'
                    )
                new_cmd = 'keystroke "n" using command down\ndelay 0.5\n' if mode == "new" else ""
                script = (
                    f'tell application "{app_name}" to activate\n'
                    f'delay 0.6\n'
                    f'tell application "System Events"\n'
                    f'{switch_block}'
                    f'  {new_cmd}'
                    f'  keystroke "v" using command down\n'
                    f'end tell\n'
                )
                ar = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=8)
                if ar.returncode == 0:
                    pasted = True
                    hint = f"已自动粘贴到 {app_name} 主窗口输入框，请确认后手动回车发送。"
                else:
                    hint = f"已复制到剪贴板并切换至 {app_name}，请按 ⌘V 粘贴后确认发送（如需自动粘贴，请在 系统设置 → 隐私与安全性 → 辅助功能 勾选允许终端/氢画室）。"

            invalidate_cache()
            return {"ok": True, "pasted": pasted, "app": app_name, "hint": hint, "prompt": prompt, "task": target}
        except TaskError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/rd")
    def overview(req: Request):
        try:
            b, owner = board()
            touchid_bin = Path(__file__).with_name("macos_app") / "touchid_auth"
            return {
                **cached_snapshot(b),
                "local": req.state.local,
                "hasOwner": owner.file.exists() or (req.state.local and touchid_bin.is_file()),
                "touchId": req.state.local and touchid_bin.is_file(),
            }
        except TaskError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/rd")
    def update(req: Request, data: dict):
        try:
            b, owner = board()
            action = data.get("action")
            require(isinstance(action, str), "无效操作")
            if action in ("planPreview", "planSync"):
                require(req.state.local, "仅 Mac 本机可同步规划")
                if action == "planPreview":
                    return b.plans()
                require(
                    data.get("confirm") is True and data.get("digest"), "请先查看差异"
                )
                return b.plans(data["digest"])
            if action == "setup":
                require(
                    req.state.local and not owner.file.exists(),
                    "只能在 Mac 本机首次设置",
                )
                owner.verify(data.pop("pin", ""), True)
                invalidate_cache()
                return True
            if action in ("approve", "rework", "push"):
                touchid_bin = Path(__file__).with_name("macos_app") / "touchid_auth"
                if req.state.local and touchid_bin.is_file() and not data.get("pin"):
                    label = {"approve": "验收通过", "rework": "退回返工", "push": "推送管理分支"}[action]
                    res = subprocess.run(
                        [str(touchid_bin), f"氢画室：{label}"],
                        capture_output=True,
                        text=True,
                        timeout=65,
                    )
                    require(res.returncode == 0, "Mac 指纹验证未通过或已取消")
                    data.pop("pin", None)
                else:
                    require(owner.file.exists(), "请先在 Mac 本机设置验收口令")
                    owner.verify(data.pop("pin", ""), False)
            if action == "push":
                require(
                    req.state.local and data.get("confirm") is True,
                    "远程同步须在 Mac 本机手动确认",
                )
                with b.lock():
                    require(
                        data.get("head") == git(b.dir, "rev-parse", "HEAD"),
                        "管理记录已更新，请核对后再同步",
                    )
                    require(
                        not git(b.dir, "status", "--porcelain"),
                        "管理区有未提交变更，请检查后再试",
                    )
                    ref = "refs/heads/" + BRANCH
                    git(
                        b.dir,
                        "-c",
                        "push.followTags=false",
                        "push",
                        "--no-force",
                        "--no-recurse-submodules",
                        "origin",
                        ref + ":" + ref,
                        timeout=90,
                    )
                    invalidate_cache()
                    return True
            res = b.change(data)
            invalidate_cache()
            return res
        except TaskError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (KeyError, TypeError, OverflowError) as exc:
            raise HTTPException(422, "输入数据格式有误") from exc
