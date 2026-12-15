"""Argument parser for brush_cli."""
from __future__ import annotations

import argparse
import os

from engine.style_loader import list_styles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brush_cli", description="CLI for MyPaintCanvas daemon")
    parser.add_argument("--session", "-s", help="Session ID (defaults to last initialized session)")
    parser.add_argument(
        "--ai",
        "--ai-name",
        dest="ai",
        default=os.environ.get("BRUSH_AI_NAME", "chatgpt"),
        help="AI/agent label used to keep artwork in sessions/<ai>/<session> (default: chatgpt or BRUSH_AI_NAME)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    tech = sub.add_parser("techniques", help="List painting techniques or show one guide")
    tech.add_argument("name", nargs="?")
    sub.add_parser("health", help="Check daemon health and active sessions")

    p_init = sub.add_parser("init", help="Initialize a new painting session")
    p_init.add_argument("--ai", "--ai-name", dest="ai", default=argparse.SUPPRESS, help="AI/agent label for sessions/<ai>/<session>")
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
    p_init.add_argument("--title", default=None, help="Human-readable artwork title")
    p_init.add_argument("--source", default=None, help="Reference/origin source (e.g. open_oil:202128558, original, external)")
    p_init.add_argument("--model-name", dest="model_name", default=None, help="Exact underlying model name")
    p_init.add_argument("--stage", default="sketch", help="Artwork stage (sketch/underpaint/detail/final)")
    p_init.add_argument("--version", default="v1", help="Artwork version label (e.g. v1, v2)")
    p_init.add_argument("--external-image", dest="external_image", action="store_true", help="Mark as externally generated/imported image")
    p_init.add_argument("--allow-overwrite", dest="allow_overwrite", action="store_true", help="Allow overwriting an existing work directory")

    sub.add_parser("layers", help="List layers in current session")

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

    for name in (
        "guides", "wash", "stroke", "hatch", "strands", "dabs", "smudge",
        "selection", "palette", "fill_shape", "light_volume", "set_light",
        "shade_region", "shade_regions", "glow", "mode", "impasto",
        "watercolor_bleed", "ink_wash", "reference", "mix", "batch_script",
        "paint_underlay", "pt_paint", "sketch_underdrawing", "paint_watercolor_wash",
    ):
        p = sub.add_parser(name, help=f"Execute {name} (pass --json, --file, or stdin)")
        p.add_argument("--json", "-j", help="Inline JSON payload")
        p.add_argument("--file", "-f", help="Path to JSON payload (or '-' for stdin)")

    p_ckpt = sub.add_parser("checkpoint", help="Save lossless full-res PNG checkpoint and stage note")
    p_ckpt.add_argument("--stage", default="stage")
    p_ckpt.add_argument("--note", default="")

    p_undo = sub.add_parser("undo", help="Undo last N operations")
    p_undo.add_argument("--count", type=int, default=1)
    p_undo.add_argument("--note", default="")

    p_aref = sub.add_parser("analyze-ref", help="Extract palette & structural summary from reference")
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

    p_dir = sub.add_parser("direction-map", help="Render stroke direction flow field and per-region direction/reliability")
    p_dir.add_argument("--source", default="reference", choices=["reference", "canvas"])
    p_dir.add_argument("--cells", type=int, default=16, help="Grid resolution of the direction summary")

    p_insp = sub.add_parser("inspect", help="Render full canvas PNG and print path")
    p_insp.add_argument("--delta", action="store_true", help="Return QA changes and omit unchanged previews")
    p_insp.add_argument("--guides", action="store_true", help="Force include construction guides")
    p_insp.add_argument("--no-guides", action="store_true", help="Force hide construction guides")
    p_insp.add_argument("--grayscale", action="store_true", help="Render grayscale value-check image")
    p_insp.add_argument("--grid", action="store_true", help="Overlay 0..1 coordinate ruler grid")
    p_insp.add_argument("--compare-ref", action="store_true", help="Render side-by-side [Reference | Canvas]")
    p_insp.add_argument("--overlay-ref", type=float, default=0.0, help="Blend reference over canvas (0..1)")
    p_insp.add_argument("--out", help="Custom PNG output path")

    p_reg = sub.add_parser("region", help="Render region crop PNG and print path")
    p_reg.add_argument("--delta", action="store_true", help="Return QA changes and omit unchanged previews")
    p_reg.add_argument("--x0", type=float)
    p_reg.add_argument("--y0", type=float)
    p_reg.add_argument("--x1", type=float)
    p_reg.add_argument("--y1", type=float)
    p_reg.add_argument("--region-id", type=int, help="Auto-crop to analyzed region mask ID (e.g. 5)")
    p_reg.add_argument("--guides", action="store_true")
    p_reg.add_argument("--grid", action="store_true", help="Overlay 0..1 coordinate ruler grid")
    p_reg.add_argument("--out-dim", type=int, default=0, help="Target max edge px (0 = native resolution, no scaling)")
    p_reg.add_argument("--out", help="Custom PNG output path")

    p_trial = sub.add_parser("trial-region", help="Preview a region trial on a mirrored canvas, then accept or roll it back")
    p_trial.add_argument("action", choices=["preview", "accept", "rollback"])
    p_trial.add_argument("--layer", default="paint")
    p_trial.add_argument("--json", "-j", help="Inline JSON array of candidate stroke paths (preview only)")
    p_trial.add_argument("--file", "-f", help="Path to JSON array of candidate stroke paths, or '-' for stdin (preview only)")
    p_trial.add_argument("--technique", action="append", dest="techniques", help="Technique to compete (repeatable, default: flat)")
    p_trial.add_argument("--x0", type=float)
    p_trial.add_argument("--y0", type=float)
    p_trial.add_argument("--x1", type=float)
    p_trial.add_argument("--y1", type=float)
    p_trial.add_argument("--region-id", type=int, help="Use an analyzed region mask ID instead of a bbox")
    p_trial.add_argument("--goal", default="balanced", choices=["balanced", "contours", "texture"])
    p_trial.add_argument("--retry", action="store_true", help="Retry once on the most promising subset when no candidate wins")

    p_plan = sub.add_parser("plan-strokes", help="Plan executable oil strokes for a region (optionally apply directly)")
    p_plan.add_argument("--layer", default="paint")
    p_plan.add_argument("--stage", default="detail")
    p_plan.add_argument("--technique", default="auto", help="Oil technique (auto or one of the 7 planners)")
    p_plan.add_argument("--goal", default="balanced", choices=["balanced", "contours", "texture"])
    p_plan.add_argument("--x0", type=float)
    p_plan.add_argument("--y0", type=float)
    p_plan.add_argument("--x1", type=float)
    p_plan.add_argument("--y1", type=float)
    p_plan.add_argument("--region-id", type=int, help="Use an analyzed region mask ID instead of a bbox")
    p_plan.add_argument("--budget", type=int, default=32)
    p_plan.add_argument("--size-px", type=float, default=4.0)
    p_plan.add_argument("--seed", type=int, default=0)
    p_plan.add_argument("--apply", action="store_true", help="Draw planned strokes directly onto the layer")

    p_qa = sub.add_parser("qa-log", help="Log critic verdict & repair action into qa_history.jsonl")
    p_qa.add_argument("--verdict", choices=["pass", "warn", "fail"], default="pass")
    p_qa.add_argument("--issue", default="", help="Detected visual defect")
    p_qa.add_argument("--repair", default="", help="Planned or applied repair action")
    p_qa.add_argument("--score", type=float, help="Optional critic score (0..100)")
    p_qa.add_argument("--region-id", type=int, help="Optional region ID")
    p_qa.add_argument("--stage", help="Optional painting stage name")

    p_fin = sub.add_parser("finish", help="Export final.png, with_guides.png, timelapse.mp4, trace.json")
    p_fin.add_argument("--title", default="artwork")
    p_fin.add_argument("--fps", type=int, default=10)
    p_fin.add_argument("--hold", type=float, default=2.5)
    p_fin.add_argument("--force", action="store_true", help="Bypass detail-completeness gate and force export")
    lifetime = p_fin.add_mutually_exclusive_group()
    lifetime.add_argument("--close", dest="close", action="store_true", help="Release canvas after successful export (default)")
    lifetime.add_argument("--keep-open", dest="close", action="store_false", help="Keep the canvas open for further editing")
    p_fin.set_defaults(close=True)

    p_todo = sub.add_parser("todo", help="Manage this session's open to-do list (shown in logs/<ai>/<session>.status.md)")
    p_todo.add_argument("action", choices=["add", "done", "list"])
    p_todo.add_argument("text", nargs="?", default="", help="to-do text (add) or id (done)")

    p_exp = sub.add_parser("exp", help="Search, read, or distill on-demand painting experience cards")
    exp_sub = p_exp.add_subparsers(dest="exp_action", required=True)
    p_es = exp_sub.add_parser("search", help="Search experience cards (returns top-K summaries only)")
    p_es.add_argument("query", help="Symptom, technique, or subject keywords")
    p_es.add_argument("--medium", default=None, help="Filter/boost by medium (e.g. oil, watercolor, ink, all)")
    p_es.add_argument("--category", default=None, choices=["technique", "troubleshooting", "subject", "composition"])
    p_es.add_argument("--limit", type=int, default=5)
    p_es.add_argument("--include-deprecated", action="store_true")

    p_eshow = exp_sub.add_parser("show", help="Read full content of one experience card")
    p_eshow.add_argument("card_id", help="Card ID from exp search")

    p_elist = exp_sub.add_parser("list", help="List experience cards")
    p_elist.add_argument("--category", default=None, choices=["technique", "troubleshooting", "subject", "composition"])
    p_elist.add_argument("--medium", default=None)
    p_elist.add_argument("--status", default=None, choices=["draft", "active", "deprecated"])

    p_eadd = exp_sub.add_parser("add", help="Distill a valuable experience card after painting")
    p_eadd.add_argument("--json", "-j", default=None, help="JSON payload with title, trigger, suggestion, etc.")
    p_eadd.add_argument("--file", "-f", default=None, help="JSON file path or '-' for stdin")
    p_eadd.add_argument("--id", dest="card_id", default=None)
    p_eadd.add_argument("--title", default=None)
    p_eadd.add_argument("--category", default="troubleshooting", choices=["technique", "troubleshooting", "subject", "composition"])
    p_eadd.add_argument("--medium", default="all")
    p_eadd.add_argument("--tags", default="", help="Comma-separated tags")
    p_eadd.add_argument("--trigger", default=None)
    p_eadd.add_argument("--conditions", default="通用")
    p_eadd.add_argument("--suggestion", default=None)
    p_eadd.add_argument("--boundaries", default="仅作参考建议，画师可根据画面需要自由取舍。")
    p_eadd.add_argument("--draft", action="store_true", help="Force writing to sessions/<ai>/<session>/exp_drafts/")

    p_eskip = exp_sub.add_parser("skip", help="Mark post-finish experience distillation as skipped")
    p_eskip.add_argument("--reason", default="本次无新增可复用经验", help="Brief reason for skipping")

    p_efb = exp_sub.add_parser("feedback", help="Record whether a retrieved card was helpful")
    p_efb.add_argument("card_id", help="Card ID")
    fb_grp = p_efb.add_mutually_exclusive_group(required=True)
    fb_grp.add_argument("--helpful", action="store_true")
    fb_grp.add_argument("--not-helpful", dest="not_helpful", action="store_true")

    exp_sub.add_parser("reindex", help="Rebuild experience/index.json from cards/*.md")
    return parser
