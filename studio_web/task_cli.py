"""Local worker commands. Review decisions are deliberately not CLI actions."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import agent_log  # noqa: E402

from tasks import WORKER, Board, TaskError, missing


def main():
    parser = argparse.ArgumentParser(
        prog="brush-task", description="Hydrogen Brush 任务与交接"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ["list", "show", "status", "claim", *sorted(WORKER)]:
        p = sub.add_parser(name)
        if name == "show" or name in WORKER:
            p.add_argument("id")
        elif name in ("status", "claim"):
            p.add_argument("id", nargs="?")
        if name == "claim":
            p.add_argument("--branch", default=None)
        if name in ("progress", "block"):
            p.add_argument("note")
        elif name in WORKER:
            p.add_argument("--note", default="")
        if name != "show":
            p.add_argument("--actor", default=os.getenv("BRUSH_TASK_ACTOR", ""))
        if name == "submit":
            p.add_argument("--commit", default="")
            p.add_argument("--artifact", default="")
            p.add_argument("--summary", required=True)
            p.add_argument("--tests", required=True)
            p.add_argument("--issues", required=True)
            p.add_argument(
                "--issue-kind",
                default="",
                choices=["", "none", "followup", "rework"],
                help="遗留问题性质：none(无)/followup(非阻塞，可先通过后续再解)/rework(阻塞验收，需返工)",
            )
            for flag in (
                "input-tokens",
                "output-tokens",
                "cost",
                "estimate",
                "quality",
            ):
                p.add_argument(
                    "--" + flag,
                    type=float,
                    help="费用为人民币。所有指标均填本任务累计值",
                )
    args = vars(parser.parse_args())
    board = Board()
    if args["action"] == "claim":
        actor = args["actor"].strip()
        if not actor:
            raise TaskError("请传入 --actor <模型名>")
        snap = board.snapshot()
        task_id = args.get("id")
        if not task_id:
            ready = [
                t
                for t in snap["tasks"]
                if t["status"] == "待办" and not t["missing"] and not t["overlaps"]
            ]
            if not ready:
                raise TaskError("暂无可认领的待办任务")
            ready.sort(key=lambda t: (t["priority"], t["id"]))
            task_id = ready[0]["id"]
        target = next((t for t in snap["tasks"] if t["id"] == task_id), None)
        if not target:
            raise TaskError(f"任务不存在：{task_id}")
        slug = "".join(c if c.isalnum() or c in "._-" else "-" for c in actor.lower()).strip("-") or "agent"
        branch = args.get("branch") if args.get("branch") is not None else f"{slug}/{task_id}"
        assigned = board.change(
            {
                "action": "assign",
                "id": task_id,
                "revision": target["revision"],
                "assignee": actor,
                "branch": branch,
                "note": f"{actor} 自助认领",
                "override": True,
            },
            worker=False,
        )
        result = board.change(
            {
                "action": "start",
                "id": task_id,
                "actor": actor,
                "revision": assigned["task"]["revision"],
                "note": f"{actor} 自动建分支并开工",
            },
            worker=True,
        )
        print(json.dumps(result["task"], ensure_ascii=False, indent=2))
        return
    if args["action"] in WORKER:
        if args["action"] == "submit":
            args["note"] = args.pop("summary")
        result = board.change(args, worker=True)
        t = result["task"]
        print(t["id"], t["status"], result["sha"])
        return
    with board.lock():
        tasks = board.read()
    if args.get("id"):
        t = tasks.get(args["id"])
        if not t:
            raise TaskError("未找到任务")
        print(
            json.dumps(
                {**t, "missing": missing(t, tasks)}, ensure_ascii=False, indent=2
            )
        )
        return
    for t in tasks.values():
        if args.get("actor") and t["assignee"] != args["actor"]:
            continue
        if args["action"] == "list" and t["status"] in ("已完成", "取消"):
            continue
        print(
            t["id"],
            t["priority"],
            t["status"],
            t["assignee"] or "未分配",
            t["title"],
            t["branch"],
        )


def _logged_main():
    """Run brush-task and automatically log the call (logs/<actor>/<task id>.md)."""
    argv = sys.argv[1:]
    t0, ok = time.time(), True
    with agent_log.capture() as (out, err):
        try:
            main()
        except TaskError as e:
            ok = False
            print(str(e), file=sys.stderr)
            raise
        except SystemExit as e:
            ok = e.code in (None, 0)
            raise
        except BaseException as e:
            ok = False
            print(f"{type(e).__name__}: {e}", file=sys.stderr)
            raise
        finally:
            action = argv[0] if argv else "?"
            if action not in agent_log.READONLY_CMDS:
                actor = os.getenv("BRUSH_TASK_ACTOR", "")
                task_id = ""
                for i, a in enumerate(argv):
                    if a == "--actor" and i + 1 < len(argv):
                        actor = argv[i + 1]
                    elif a.startswith("--actor="):
                        actor = a.split("=", 1)[1]
                rest = [a for a in argv[1:] if not a.startswith("-")]
                if rest and re.match(r"^[A-Za-z0-9_.-]+$", rest[0]) and action != "progress" and action != "block":
                    task_id = rest[0]
                elif rest:
                    task_id = rest[0] if re.match(r"^[A-Za-z0-9_.-]+$", rest[0]) else ""
                agent_log.record(actor or "unknown", task_id or "tasks", "brush-task", action, argv, ok,
                                 agent_log.summarize(out.text(), err.text(), ok), time.time() - t0, paint=False)


if __name__ == "__main__":
    try:
        _logged_main()
    except TaskError as e:
        sys.exit(str(e))
