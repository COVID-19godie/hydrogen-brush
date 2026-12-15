#!/Users/zmg/Documents/brush/.venv/bin/python
"""Thin CLI entrypoint for Hydrogen Brush daemon."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine import agent_log  # noqa: E402
from engine.cli_dispatch import current_session, dispatch, ensure_daemon, http_json  # noqa: E402
from engine.cli_parser import build_parser  # noqa: E402

SESSIONS_ROOT = Path(os.environ.get("BRUSH_SESSIONS_DIR", str(ROOT_DIR / "sessions"))).resolve()
DAEMON_LOG = SESSIONS_ROOT / ".daemon.log"
HOST = os.environ.get("BRUSH_DAEMON_HOST", "127.0.0.1")
PORT = int(os.environ.get("BRUSH_DAEMON_PORT", "18923"))
BASE_URL = f"http://{HOST}:{PORT}"

_CTX: dict[str, Any] = {}


def _http_json(method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    return http_json(BASE_URL, method, path, body, timeout=timeout)


def _ensure_daemon() -> None:
    ensure_daemon(ROOT_DIR, SESSIONS_ROOT, DAEMON_LOG, HOST, PORT, BASE_URL)


def main() -> None:
    """Run the CLI and automatically log what the agent did (see engine/agent_log.py)."""
    if len(sys.argv) > 1 and sys.argv[1] in ("anatomy", "pose"):
        from anatomy.cli import main as anatomy_main  # noqa: E402

        anatomy_main(sys.argv[1:])
        return

    ai_guess = os.environ.get("BRUSH_AI_NAME", "chatgpt")
    before = current_session(SESSIONS_ROOT, ai_guess)
    ok, t0 = True, time.time()
    with agent_log.capture() as (out, err):
        try:
            parser = build_parser()
            args = parser.parse_args()
            _CTX.update(ai=args.ai, cmd=args.cmd, session=args.session)
            dispatch(
                args,
                parser,
                _CTX,
                root_dir=ROOT_DIR,
                sessions_root=SESSIONS_ROOT,
                daemon_log=DAEMON_LOG,
                host=HOST,
                port=PORT,
                base_url=BASE_URL,
                ensure_daemon_fn=lambda: _ensure_daemon(),
                http_json_fn=lambda method, path, body=None, timeout=60.0: _http_json(method, path, body, timeout=timeout),
            )
        except SystemExit as exc:
            ok = exc.code in (None, 0)
            if not ok and exc.code not in (1, 2):
                print(str(exc.code), file=sys.stderr)
            raise
        except BaseException as exc:
            ok = False
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
            raise
        finally:
            ai = _CTX.get("ai") or ai_guess
            cmd = _CTX.get("cmd") or "?"
            if cmd not in agent_log.READONLY_CMDS:
                name = _CTX.get("session") or current_session(SESSIONS_ROOT, ai) or before or "unnamed"
                if cmd == "init":
                    try:
                        name = json.loads(out.text()).get("session_id") or name
                    except Exception:
                        pass
                agent_log.record(
                    ai,
                    name,
                    "brush_cli.py",
                    cmd,
                    sys.argv[1:],
                    ok,
                    agent_log.summarize(out.text(), err.text(), ok),
                    time.time() - t0,
                    paint=True,
                )


if __name__ == "__main__":
    main()
