"""HTTP client helpers and command dispatch for brush_cli."""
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
from typing import Any

from engine import agent_log


def http_json(base_url: str, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {path}: {detail}") from e


def safe_folder_name(value: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(value).strip()).strip("._")
    if not cleaned:
        raise ValueError("Invalid --ai name")
    return cleaned


def current_session(sessions_root: Path, ai: str) -> str:
    try:
        return (sessions_root / safe_folder_name(ai) / ".current_session").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def ensure_daemon(root_dir: Path, sessions_root: Path, daemon_log: Path, host: str, port: int, base_url: str) -> None:
    try:
        res = http_json(base_url, "GET", "/health", timeout=2.0)
        if res.get("ok"):
            return
    except Exception:
        pass

    sessions_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("BRUSH_SESSIONS_DIR", str(sessions_root))
    env.setdefault("BRUSH_DAEMON_PORT", str(port))
    with open(daemon_log, "ab") as log_f:
        subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "engine.daemon:app", "--host", host, "--port", str(port)],
            cwd=str(root_dir),
            env=env,
            stdout=log_f,
            stderr=log_f,
            start_new_session=True,
        )

    for _ in range(40):
        time.sleep(0.25)
        try:
            res = http_json(base_url, "GET", "/health", timeout=2.0)
            if res.get("ok"):
                return
        except Exception:
            continue
    raise RuntimeError(f"Failed to start brush daemon on {base_url}; check {daemon_log}")


def resolve_session(sessions_root: Path, sid: str | None, ai_name: str) -> str:
    if sid:
        return sid
    ai_file = sessions_root / safe_folder_name(ai_name) / ".current_session"
    if ai_file.exists():
        val = ai_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    legacy = sessions_root / ".current_session"
    if legacy.exists():
        val = legacy.read_text(encoding="utf-8").strip()
        if val:
            return val
    raise RuntimeError("No active session. Run `brush_cli init` first or pass --session <id>.")


def load_payload(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "json", None):
        return json.loads(args.json)
    if getattr(args, "file", None):
        if args.file == "-":
            return json.loads(sys.stdin.read())
        return json.loads(Path(args.file).read_text(encoding="utf-8"))
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            return json.loads(raw)
    return {}


_JSON_PASSTHROUGH_CMDS = {
    "guides", "wash", "stroke", "hatch", "strands", "dabs", "smudge",
    "selection", "palette", "fill_shape", "light_volume", "set_light",
    "shade_region", "shade_regions", "glow", "mode", "impasto",
    "watercolor_bleed", "ink_wash", "reference", "mix", "batch_script",
    "paint_underlay", "pt_paint", "sketch_underdrawing", "paint_watercolor_wash",
}


def dispatch(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    ctx: dict[str, Any],
    *,
    root_dir: Path,
    sessions_root: Path,
    daemon_log: Path,
    host: str,
    port: int,
    base_url: str,
    ensure_daemon_fn=None,
    http_json_fn=None,
) -> None:
    _http = http_json_fn or (lambda method, path, body=None, timeout=60.0: http_json(base_url, method, path, body, timeout=timeout))
    _ensure = ensure_daemon_fn or (lambda: ensure_daemon(root_dir, sessions_root, daemon_log, host, port, base_url))
    if args.cmd == "todo":
        sid = resolve_session(sessions_root, args.session, args.ai)
        ctx["session"] = sid
        print(json.dumps(agent_log.todo(args.ai, sid, args.action, args.text), ensure_ascii=False, indent=2))
        return

    if args.cmd == "exp":
        from engine import experience as exp_mod
        act = args.exp_action
        if act == "search":
            ctx["cmd"] = "exp_search"
            res = exp_mod.search_cards(args.query, medium=args.medium, category=args.category, limit=args.limit, include_deprecated=args.include_deprecated)
        elif act == "show":
            ctx["cmd"] = "exp_show"
            try:
                res = exp_mod.show_card(args.card_id)
            except FileNotFoundError as exc:
                print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
                sys.exit(1)
        elif act == "list":
            ctx["cmd"] = "exp_list"
            res = exp_mod.list_cards(category=args.category, medium=args.medium, status=args.status)
        elif act == "reindex":
            ctx["cmd"] = "exp_list"
            r = exp_mod.rebuild_index()
            res = {"ok": True, "count": r["count"], "updated": r["updated"]}
        elif act == "add":
            ctx["cmd"] = "exp_add"
            payload = load_payload(args) if (args.json or args.file or not sys.stdin.isatty()) else {}
            title = args.title or payload.get("title")
            trigger = args.trigger or payload.get("trigger")
            suggestion = args.suggestion or payload.get("suggestion")
            if not title or not trigger or not suggestion:
                parser.error("exp add requires --title, --trigger, and --suggestion (or JSON payload)")
            raw_tags = payload.get("tags") if isinstance(payload.get("tags"), list) else [t.strip() for t in (args.tags or "").split(",") if t.strip()]
            sid = args.session or current_session(sessions_root, args.ai) or "general"
            ctx["session"] = sid
            res = exp_mod.add_card(
                title=title, trigger=trigger, suggestion=suggestion,
                category=payload.get("category") or args.category, medium=payload.get("medium") or args.medium,
                tags=raw_tags, conditions=payload.get("conditions") or args.conditions,
                boundaries=payload.get("boundaries") or args.boundaries, author_ai=args.ai,
                source_session=sid, card_id=args.card_id or payload.get("id"),
                sessions_root=sessions_root, draft_only=args.draft,
            )
        elif act == "skip":
            ctx["cmd"] = "exp_skip"
            sid = args.session or current_session(sessions_root, args.ai) or "general"
            ctx["session"] = sid
            res = {"ok": True, "skipped": True, "reason": args.reason, "session": sid}
        elif act == "feedback":
            ctx["cmd"] = "exp_feedback"
            try:
                res = exp_mod.record_feedback(args.card_id, helpful=bool(args.helpful))
            except FileNotFoundError as exc:
                print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
                sys.exit(1)
        else:
            raise RuntimeError(f"Unknown exp action: {act}")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "techniques":
        from engine.techniques import describe
        try:
            print(describe(args.name))
        except ValueError as exc:
            parser.error(str(exc))
        return

    _ensure()

    if args.cmd == "health":
        print(json.dumps(_http("GET", "/health"), ensure_ascii=False, indent=2))
        return

    if args.cmd == "init":
        try:
            ai_name = safe_folder_name(args.ai)
        except ValueError as exc:
            parser.error(str(exc))
        out_dir = (args.out_dir or str(sessions_root / ai_name / (args.session_id or ""))) if args.session_id else None
        bg = [int(v) for v in args.bg.split(",")] if args.bg else [244, 240, 232]
        res = _http(
            "POST", "/sessions/init",
            {
                "session_id": args.session_id, "out_dir": out_dir, "ai_name": ai_name,
                "width": args.width, "height": args.height, "bg_color": bg, "grain": args.grain,
                "style": args.style, "from_ora": args.from_ora, "workflow_mode": args.workflow_mode,
                "instruction": args.instruction, "title": args.title, "source": args.source,
                "model_name": args.model_name, "stage": args.stage, "version": args.version,
                "external_image": args.external_image, "allow_overwrite": args.allow_overwrite,
            },
        )
        sessions_root.mkdir(parents=True, exist_ok=True)
        cur_file = sessions_root / ai_name / ".current_session"
        cur_file.parent.mkdir(parents=True, exist_ok=True)
        cur_file.write_text(res["session_id"], encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    sid = resolve_session(sessions_root, args.session, args.ai)
    ctx["session"] = sid

    if args.cmd == "layers":
        res = _http("GET", f"/sessions/{sid}/layers")
    elif args.cmd == "layer":
        if args.action == "create":
            res = _http(
                "POST", f"/sessions/{sid}/layers",
                {
                    "name": args.name, "below_layer": args.below, "above_layer": args.above,
                    "mix_mode": args.mix_mode or "normal",
                    "opacity": args.opacity if args.opacity is not None else 1.0,
                    "has_clipping": (args.clip.lower() == "true") if args.clip else False,
                },
            )
        elif args.action == "props":
            res = _http(
                "POST", f"/sessions/{sid}/layer_props",
                {
                    "layer": args.name, "visible": (args.visible.lower() == "true") if args.visible else None,
                    "opacity": args.opacity, "mix_mode": args.mix_mode,
                    "has_clipping": (args.clip.lower() == "true") if args.clip else None, "note": args.note,
                },
            )
        else:
            res = _http("POST", f"/sessions/{sid}/clear_layer", {"layer": args.name, "note": args.note})
    elif args.cmd in _JSON_PASSTHROUGH_CMDS:
        res = _http("POST", f"/sessions/{sid}/{args.cmd}", load_payload(args), timeout=180.0)
    elif args.cmd == "analyze-ref":
        res = _http("POST", f"/sessions/{sid}/analyze_ref", {"n_colors": args.colors, "n_contours": args.contours, "method": args.method, "max_regions": args.max_regions})
    elif args.cmd == "lineart-check":
        res = _http("POST", f"/sessions/{sid}/lineart_check", {"max_gap_px": args.max_gap})
    elif args.cmd == "photo-lighting":
        res = _http("POST", f"/sessions/{sid}/photo_lighting", {}, timeout=120.0)
    elif args.cmd == "segment-ref":
        res = _http("POST", f"/sessions/{sid}/segment_ref", {"conf_thresh": args.conf, "max_masks": args.max_masks})
    elif args.cmd == "direction-map":
        res = _http("POST", f"/sessions/{sid}/direction_map", {"source": args.source, "cells": args.cells}, timeout=120.0)
    elif args.cmd == "checkpoint":
        res = _http("POST", f"/sessions/{sid}/checkpoint", {"stage": args.stage, "note": args.note})
    elif args.cmd == "undo":
        res = _http("POST", f"/sessions/{sid}/undo", {"count": args.count, "note": args.note})
    elif args.cmd == "inspect":
        inc = True if args.guides else (False if args.no_guides else None)
        res = _http("POST", f"/sessions/{sid}/inspect", {
            "include_guides": inc, "grayscale": args.grayscale, "grid": args.grid,
            "compare_ref": args.compare_ref, "overlay_alpha": args.overlay_ref, "delta": args.delta, "out_path": args.out,
        })
    elif args.cmd == "region":
        res = _http("POST", f"/sessions/{sid}/region", {
            "x0": args.x0, "y0": args.y0, "x1": args.x1, "y1": args.y1,
            "region_id": args.region_id, "include_guides": args.guides,
            "out_dim": args.out_dim, "grid": args.grid, "delta": args.delta, "out_path": args.out,
        })
    elif args.cmd == "trial-region":
        payload: dict[str, Any] = {
            "action": args.action, "layer": args.layer, "techniques": args.techniques or ["flat"],
            "x0": args.x0, "y0": args.y0, "x1": args.x1, "y1": args.y1,
            "region_id": args.region_id, "goal": args.goal, "retry": args.retry,
        }
        if args.action == "preview":
            paths = load_payload(args)
            if not isinstance(paths, list):
                parser.error("trial-region preview needs a JSON array of stroke paths (--json, --file or stdin)")
            payload["paths"] = paths
        res = _http("POST", f"/sessions/{sid}/trial_region", payload, timeout=300.0)
    elif args.cmd == "plan-strokes":
        res = _http("POST", f"/sessions/{sid}/plan_strokes", {
            "layer": args.layer, "stage": args.stage, "technique": args.technique, "goal": args.goal,
            "x0": args.x0, "y0": args.y0, "x1": args.x1, "y1": args.y1, "region_id": args.region_id,
            "budget": args.budget, "size_px": args.size_px, "seed": args.seed, "apply": args.apply,
        }, timeout=120.0)
    elif args.cmd == "qa-log":
        res = _http("POST", f"/sessions/{sid}/qa-log", {
            "verdict": args.verdict, "issue": args.issue, "repair": args.repair,
            "score": args.score, "region_id": args.region_id, "stage": args.stage,
        })
    elif args.cmd == "finish":
        res = _http("POST", f"/sessions/{sid}/finish", {
            "title": args.title, "fps": args.fps, "hold_final_sec": args.hold,
            "close_session": args.close, "force": args.force,
        }, timeout=120.0)
        if args.close and res.get("frames") == "closed":
            cur = sessions_root / safe_folder_name(args.ai) / ".current_session"
            try:
                if cur.read_text(encoding="utf-8").strip() == sid:
                    cur.unlink()
            except FileNotFoundError:
                pass
    else:
        raise RuntimeError(f"Unknown command: {args.cmd}")

    print(json.dumps(res, ensure_ascii=False, indent=2))
