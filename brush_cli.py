#!/Users/zmg/Documents/brush/.venv/bin/python
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.style_loader import list_styles
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
SESSIONS_ROOT = Path(os.environ.get("BRUSH_SESSIONS_DIR", str(ROOT_DIR / "sessions"))).resolve()
CURRENT_SESSION_FILE = SESSIONS_ROOT / ".current_session"
DAEMON_LOG = SESSIONS_ROOT / ".daemon.log"

HOST = os.environ.get("BRUSH_DAEMON_HOST", "127.0.0.1")
PORT = int(os.environ.get("BRUSH_DAEMON_PORT", "18923"))
BASE_URL = f"http://{HOST}:{PORT}"


def _http_json(method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        print(json.dumps({"error": f"HTTP {e.code}", "detail": err_body}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)


def _ensure_daemon() -> None:
    try:
        _http_json("GET", "/health", timeout=1.0)
        return
    except Exception:
        pass

    SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
    log_f = open(DAEMON_LOG, "ab")
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("WORKBUDDY")}
    subprocess.Popen(
        [sys.executable, "-m", "engine.daemon"],
        cwd=str(ROOT_DIR),
        env=clean_env,
        stdout=log_f,
        stderr=log_f,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(50):
        time.sleep(0.12)
        try:
            _http_json("GET", "/health", timeout=1.0)
            return
        except Exception:
            continue
    print(json.dumps({"error": "Failed to start brush daemon", "log": str(DAEMON_LOG)}), file=sys.stderr)
    sys.exit(1)


def _resolve_session(sid: str | None) -> str:
    if sid:
        return sid
    if CURRENT_SESSION_FILE.exists():
        val = CURRENT_SESSION_FILE.read_text(encoding="utf-8").strip()
        if val:
            return val
    print(json.dumps({"error": "No active session. Run 'brush_cli.py init' first or pass --session."}), file=sys.stderr)
    sys.exit(1)


def _load_payload(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "json", None):
        return json.loads(args.json)
    if getattr(args, "file", None):
        if args.file == "-":
            return json.load(sys.stdin)
        return json.loads(Path(args.file).read_text(encoding="utf-8"))
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            return json.loads(raw)
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(prog="brush_cli", description="CLI for MyPaintCanvas daemon")
    parser.add_argument("--session", "-s", help="Session ID (defaults to last initialized session)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # health
    tech = sub.add_parser("techniques", help="List painting techniques or show one guide")
    tech.add_argument("name", nargs="?")
    sub.add_parser("health", help="Check daemon health and active sessions")

    # init
    p_init = sub.add_parser("init", help="Initialize a new painting session")
    p_init.add_argument("--id", dest="session_id", help="Custom session ID")
    p_init.add_argument("--out-dir", help="Custom output directory")
    p_init.add_argument("--width", type=int, default=1024)
    p_init.add_argument("--height", type=int, default=1024)
    p_init.add_argument("--bg", help="Background RGB as R,G,B (default 244,240,232)")
    p_init.add_argument("--grain", type=float, default=0.25, help="Canvas linen/paper grain 0..1 (default 0.25)")
    p_init.add_argument("--style", choices=list_styles(), default=None, help="Curated art style preset")
    p_init.add_argument("--from-ora", default=None, help="Resume/load a multi-layer .ora project edited by a human artist")
    p_init.add_argument("--mode", dest="workflow_mode", default="free", help="Workflow mode (free/lineart/photo/copy/sketch_refine/relight/style_transfer)")
    p_init.add_argument("--instruction", default=None, help="Optional natural-language creative instruction for the workflow mode")

    # layers
    sub.add_parser("layers", help="List layers in current session")

    # layer (create or update)
    p_layer = sub.add_parser("layer", help="Create or configure a layer")
    p_layer.add_argument("action", choices=["create", "props", "clear"])
    p_layer.add_argument("--name", required=True)
    p_layer.add_argument("--mix-mode", default=None)
    p_layer.add_argument("--opacity", type=float, default=None)
    p_layer.add_argument("--visible", type=str, default=None, help="true/false")
    p_layer.add_argument("--clip", type=str, default=None, help="true/false")
    p_layer.add_argument("--below", default=None)
    p_layer.add_argument("--above", default=None)
    p_layer.add_argument("--note", default="")

    # JSON-driven drawing commands
    for name in (
        "guides",
        "wash",
        "stroke",
        "hatch",
        "strands",
        "dabs",
        "smudge",
        "selection",
        "palette",
        "fill_shape",
        "light_volume",
        "set_light",
        "shade_region",
        "shade_regions",
        "glow",
        "mode",
        "impasto",
        "watercolor_bleed",
        "ink_wash",
        "reference",
        "mix",
        "batch_script",
        "paint_underlay",
        "pt_paint",
        "sketch_underdrawing",
        "paint_watercolor_wash",
    ):
        p = sub.add_parser(name, help=f"Execute {name} (pass --json, --file, or stdin)")
        p.add_argument("--json", "-j", help="Inline JSON payload")
        p.add_argument("--file", "-f", help="Path to JSON payload (or '-' for stdin)")

    # undo
    p_ckpt = sub.add_parser("checkpoint", help="Save stage summary to progress.md for context compaction")
    p_ckpt.add_argument("--stage", default="stage")
    p_ckpt.add_argument("--note", default="")

    p_undo = sub.add_parser("undo", help="Undo last N operations")
    p_undo.add_argument("--count", type=int, default=1)
    p_undo.add_argument("--note", default="")

    # analyze-ref / segment-ref / photo-lighting
    p_aref = sub.add_parser("analyze-ref", help="Extract limited OIL_PIGMENTS palette & structural contours from reference")
    p_aref.add_argument("--colors", type=int, default=8)
    p_aref.add_argument("--contours", type=int, default=24)
    p_aref.add_argument("--method", default="auto", choices=["auto", "trapped_ball", "color_regions", "sam2", "legacy_cv"])
    p_aref.add_argument("--max-regions", type=int, default=240)

    p_lc = sub.add_parser("lineart-check", help="Diagnose broken strokes / leak risk of the loaded lineart (read-only)")
    p_lc.add_argument("--max-gap", type=float, default=None, help="Max endpoint distance (px) treated as a gap")

    sub.add_parser("photo-lighting", help="Decompose loaded photo into Albedo, Shading, and 4 Notan lighting zones")

    p_sref = sub.add_parser("segment-ref", help="Run FastSAM-s ONNX on reference to get semantic foreground/midground masks")
    p_sref.add_argument("--conf", type=float, default=0.35)
    p_sref.add_argument("--max-masks", type=int, default=14)

    # inspect
    p_insp = sub.add_parser("inspect", help="Render full canvas PNG and print path")
    p_insp.add_argument("--guides", action="store_true", help="Force include construction guides")
    p_insp.add_argument("--no-guides", action="store_true", help="Force hide construction guides")
    p_insp.add_argument("--grayscale", action="store_true", help="Render grayscale value-check image")
    p_insp.add_argument("--grid", action="store_true", help="Overlay 0..1 coordinate ruler grid")
    p_insp.add_argument("--compare-ref", action="store_true", help="Render side-by-side [Reference | Canvas]")
    p_insp.add_argument("--overlay-ref", type=float, default=0.0, help="Blend reference over canvas (0..1)")
    p_insp.add_argument("--out", help="Custom PNG output path")

    # region
    p_reg = sub.add_parser("region", help="Render zoomed crop PNG and print path")
    p_reg.add_argument("--x0", type=float)
    p_reg.add_argument("--y0", type=float)
    p_reg.add_argument("--x1", type=float)
    p_reg.add_argument("--y1", type=float)
    p_reg.add_argument("--region-id", type=int, help="Auto-crop to analyzed region mask ID (e.g. 5)")
    p_reg.add_argument("--guides", action="store_true")
    p_reg.add_argument("--grid", action="store_true", help="Overlay 0..1 coordinate ruler grid")
    p_reg.add_argument("--out-dim", type=int, default=768)
    p_reg.add_argument("--out", help="Custom PNG output path")

    # qa-log
    p_qa = sub.add_parser("qa-log", help="Log critic verdict & repair action into qa_history.jsonl")
    p_qa.add_argument("--verdict", choices=["pass", "warn", "fail"], default="pass")
    p_qa.add_argument("--issue", default="", help="Detected visual defect")
    p_qa.add_argument("--repair", default="", help="Planned or applied repair action")
    p_qa.add_argument("--score", type=float, help="Optional critic score (0..100)")
    p_qa.add_argument("--region-id", type=int, help="Optional region ID")
    p_qa.add_argument("--stage", help="Optional painting stage name")

    # finish
    p_fin = sub.add_parser("finish", help="Export final.png, with_guides.png, timelapse.mp4, trace.json")
    p_fin.add_argument("--title", default="artwork")
    p_fin.add_argument("--fps", type=int, default=10)
    p_fin.add_argument("--hold", type=float, default=2.5)
    p_fin.add_argument("--close", action="store_true", help="Close session after export")

    args = parser.parse_args()
    if args.cmd == "techniques":
        from engine.techniques import describe
        try:
            print(describe(args.name))
        except ValueError as exc:
            parser.error(str(exc))
        return
    _ensure_daemon()

    if args.cmd == "health":
        res = _http_json("GET", "/health")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "init":
        bg = [int(v) for v in args.bg.split(",")] if args.bg else [244, 240, 232]
        res = _http_json(
            "POST",
            "/sessions/init",
            {
                "session_id": args.session_id,
                "out_dir": args.out_dir,
                "width": args.width,
                "height": args.height,
                "bg_color": bg,
                "grain": args.grain,
                "style": args.style,
                "from_ora": args.from_ora,
                "workflow_mode": args.workflow_mode,
                "instruction": args.instruction,
            },
        )
        SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
        CURRENT_SESSION_FILE.write_text(res["session_id"], encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    sid = _resolve_session(args.session)

    if args.cmd == "layers":
        res = _http_json("GET", f"/sessions/{sid}/layers")
    elif args.cmd == "layer":
        if args.action == "create":
            res = _http_json(
                "POST",
                f"/sessions/{sid}/layers",
                {
                    "name": args.name,
                    "below_layer": args.below,
                    "above_layer": args.above,
                    "mix_mode": args.mix_mode or "normal",
                    "opacity": args.opacity if args.opacity is not None else 1.0,
                    "has_clipping": (args.clip.lower() == "true") if args.clip else False,
                },
            )
        elif args.action == "props":
            res = _http_json(
                "POST",
                f"/sessions/{sid}/layer_props",
                {
                    "layer": args.name,
                    "visible": (args.visible.lower() == "true") if args.visible else None,
                    "opacity": args.opacity,
                    "mix_mode": args.mix_mode,
                    "has_clipping": (args.clip.lower() == "true") if args.clip else None,
                    "note": args.note,
                },
            )
        else:
            res = _http_json("POST", f"/sessions/{sid}/clear_layer", {"layer": args.name, "note": args.note})
    elif args.cmd in (
        "guides",
        "wash",
        "stroke",
        "hatch",
        "strands",
        "dabs",
        "smudge",
        "selection",
        "palette",
        "fill_shape",
        "light_volume",
        "set_light",
        "shade_region",
        "shade_regions",
        "glow",
        "mode",
        "impasto",
        "watercolor_bleed",
        "ink_wash",
        "reference",
        "mix",
        "batch_script",
        "paint_underlay",
        "pt_paint",
        "sketch_underdrawing",
        "paint_watercolor_wash",
    ):
        payload = _load_payload(args)
        res = _http_json("POST", f"/sessions/{sid}/{args.cmd}", payload, timeout=180.0)
    elif args.cmd == "analyze-ref":
        res = _http_json(
            "POST",
            f"/sessions/{sid}/analyze_ref",
            {"n_colors": args.colors, "n_contours": args.contours, "method": args.method, "max_regions": args.max_regions},
        )
    elif args.cmd == "lineart-check":
        res = _http_json("POST", f"/sessions/{sid}/lineart_check", {"max_gap_px": args.max_gap})
    elif args.cmd == "photo-lighting":
        res = _http_json("POST", f"/sessions/{sid}/photo_lighting", {}, timeout=120.0)
    elif args.cmd == "segment-ref":
        res = _http_json("POST", f"/sessions/{sid}/segment_ref", {"conf_thresh": args.conf, "max_masks": args.max_masks})
    elif args.cmd == "checkpoint":
        res = _http_json("POST", f"/sessions/{sid}/checkpoint", {"stage": args.stage, "note": args.note})
    elif args.cmd == "undo":
        res = _http_json("POST", f"/sessions/{sid}/undo", {"count": args.count, "note": args.note})
    elif args.cmd == "inspect":
        inc = True if args.guides else (False if args.no_guides else None)
        res = _http_json(
            "POST",
            f"/sessions/{sid}/inspect",
            {
                "include_guides": inc,
                "grayscale": args.grayscale,
                "grid": args.grid,
                "compare_ref": args.compare_ref,
                "overlay_alpha": args.overlay_ref,
                "out_path": args.out,
            },
        )
    elif args.cmd == "region":
        res = _http_json(
            "POST",
            f"/sessions/{sid}/region",
            {
                "x0": args.x0,
                "y0": args.y0,
                "x1": args.x1,
                "y1": args.y1,
                "region_id": args.region_id,
                "include_guides": args.guides,
                "out_dim": args.out_dim,
                "grid": args.grid,
                "out_path": args.out,
            },
        )
    elif args.cmd == "qa-log":
        res = _http_json(
            "POST",
            f"/sessions/{sid}/qa-log",
            {
                "verdict": args.verdict,
                "issue": args.issue,
                "repair": args.repair,
                "score": args.score,
                "region_id": args.region_id,
                "stage": args.stage,
            },
        )
    elif args.cmd == "finish":
        res = _http_json(
            "POST",
            f"/sessions/{sid}/finish",
            {
                "title": args.title,
                "fps": args.fps,
                "hold_final_sec": args.hold,
                "close_session": args.close,
            },
            timeout=120.0,
        )
    else:
        raise RuntimeError(f"Unknown command: {args.cmd}")

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
