"""Session lifecycle, layers, checkpoints, undo, finish, and live preview routes."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
import numpy as np

from engine.mypaint_canvas import BRUSH_PRESETS, OIL_PRESETS, STYLE_PRESETS, MyPaintCanvas
from engine.qa_metrics import append_qa_history, compute_canvas_qa, mask_to_norm_bbox
from engine.style_loader import get_style_guide_path, get_style_preset_compat, list_styles
from engine.timelapse import export_timelapse_mp4
from engine.daemon_schemas import *  # noqa: F403
import engine.daemon_state as state
from engine.daemon_state import (
    DEFAULT_SESSIONS_ROOT,
    MEMORY_ONLY_INTERMEDIATES,
    SessionState,
    _CRITIQUE_CHECKLIST,
    _cancel_daemon_shutdown,
    _compute_session_qa,
    _get_session,
    _maybe_push_preview,
    _preview_load_dict,
    _prune_idle_sessions,
    _record,
    _schedule_daemon_shutdown,
    _selection_snapshot,
    sessions_map,
)

router = APIRouter()
@router.get("/health")
def health() -> dict[str, Any]:
    from engine.capabilities import probe

    _prune_idle_sessions()
    caps = probe()
    return {
        "ok": not caps["core_missing"],
        "capabilities": caps,
        "presets": list(BRUSH_PRESETS) + list(OIL_PRESETS),
        "sessions": [
            {"session_id": s.session_id, "out_dir": str(s.out_dir), "frames": len(s.canvas.timeline)}
            for s in sessions_map().values()
        ],
    }


@router.post("/sessions/init")
def init_session(req: InitReq) -> dict[str, Any]:
    _cancel_daemon_shutdown()
    sid = req.session_id or f"paint_{time.strftime('%Y%m%d_%H%M%S')}"
    if sid in sessions_map():
        sessions_map()[sid].canvas.close()
    if req.out_dir:
        out_dir = Path(req.out_dir).resolve()
        meta_file = out_dir / "work_meta.json"
        if meta_file.exists() and not req.allow_overwrite:
            try:
                existing = json.loads(meta_file.read_text(encoding="utf-8"))
                if existing.get("session_id") and existing.get("session_id") != sid:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Work directory conflict: '{out_dir}' belongs to '{existing.get('session_id')}'.",
                    )
            except HTTPException:
                raise
            except Exception:
                pass
    else:
        import re

        ai_name = re.sub(r"[^A-Za-z0-9._-]+", "_", req.ai_name.strip()).strip("._-")[:64]
        if not ai_name:
            raise HTTPException(status_code=400, detail="ai_name must contain at least one letter or number")
        out_dir = DEFAULT_SESSIONS_ROOT / ai_name / sid
        if out_dir.exists() and any(out_dir.iterdir()) and not req.allow_overwrite:
            raise HTTPException(
                status_code=409,
                detail=f"Work ID conflict: '{sid}' already exists at {out_dir}. Pass a new session_id/version or allow_overwrite=true.",
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "intermediate").mkdir(exist_ok=True)
    (out_dir / "final").mkdir(exist_ok=True)
    available_styles = list_styles()
    if req.style and req.style not in available_styles:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown style '{req.style}'. Available: {available_styles}",
        )
    bg = (int(req.bg_color[0]), int(req.bg_color[1]), int(req.bg_color[2]))
    if req.from_ora:
        try:
            canvas = MyPaintCanvas.from_ora(req.from_ora, style=req.style)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        canvas = MyPaintCanvas(width=req.width, height=req.height, bg_color=bg, grain=req.grain, style=req.style)
    work_meta = {
        "schema": "work_meta_v1",
        "session_id": sid,
        "title": req.title or sid,
        "source": req.source or ("external" if req.external_image else "studio"),
        "ai_name": req.ai_name.strip() or "chatgpt",
        "model_name": req.model_name or (req.ai_name.strip() or "chatgpt"),
        "stage": req.stage,
        "version": req.version,
        "external_image": bool(req.external_image),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out_dir / "work_meta.json").write_text(
        json.dumps(work_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    st = SessionState(
        session_id=sid,
        out_dir=out_dir,
        canvas=canvas,
        ai_name=req.ai_name.strip() or "chatgpt",
        work_meta=work_meta,
    )
    _record(st, "init", req.model_dump())
    if req.workflow_mode and req.workflow_mode != "free":
        canvas.set_workflow_mode(req.workflow_mode, instruction=req.instruction)
    sessions_map()[sid] = st
    style_cfg = get_style_preset_compat(req.style) if req.style else None
    resp: dict[str, Any] = {
        "session_id": sid,
        "out_dir": str(out_dir),
        "work_meta": work_meta,
        "width": canvas.width,
        "height": canvas.height,
        "style": req.style,
        "workflow_mode": canvas.workflow_mode,
        "from_ora": req.from_ora,
        "layers": canvas.list_layers(),
        "presets": style_cfg["allowed_brushes"] if style_cfg else list(BRUSH_PRESETS) + list(OIL_PRESETS),
        "styles": available_styles,
    }
    if req.style and style_cfg:
        resp["style_guide"] = {
            "label": style_cfg["label"],
            "bg_color": style_cfg["bg_color"],
            "paper_style": style_cfg["paper_style"],
            "grain": style_cfg["grain"],
            "allowed_brushes": style_cfg["allowed_brushes"],
            "palette": style_cfg["palette"],
        }
        style_rule_path = get_style_guide_path(req.style)
        if style_rule_path and style_rule_path.is_file():
            resp["style_rule_file"] = str(style_rule_path)
    return resp


@router.get("/sessions/{sid}/layers")
def list_layers(sid: str) -> dict[str, Any]:
    st = _get_session(sid)
    return {"session_id": sid, "layers": st.canvas.list_layers()}


@router.post("/sessions/{sid}/layers")
def create_layer(sid: str, req: LayerCreateReq) -> dict[str, Any]:
    st = _get_session(sid)
    layers = st.canvas.create_layer(
        name=req.name,
        below_layer=req.below_layer,
        above_layer=req.above_layer,
        mix_mode=req.mix_mode,
        opacity=req.opacity,
        has_clipping=req.has_clipping,
    )
    _record(st, "create_layer", req.model_dump())
    return {"session_id": sid, "created": req.name, "total_layers": len(layers)}


@router.post("/sessions/{sid}/layer_props")
def set_layer_props(sid: str, req: LayerPropsReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        layer = st.canvas.set_layer_props(
            layer=req.layer,
            visible=req.visible,
            opacity=req.opacity,
            mix_mode=req.mix_mode,
            has_clipping=req.has_clipping,
            note=req.note,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "set_layer_props", req.model_dump())
    return {"session_id": sid, "layer": layer}


@router.post("/sessions/{sid}/clear_layer")
def clear_layer(sid: str, req: ClearLayerReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        st.canvas.clear_layer(req.layer, note=req.note)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "clear_layer", req.model_dump())
    return {"session_id": sid, "cleared": req.layer}




@router.post("/sessions/{sid}/checkpoint")
def checkpoint(sid: str, req: CheckpointReq) -> dict[str, Any]:
    st = _get_session(sid)
    img = st.canvas.render(include_guides=False)
    snap_path = st.intermediate_dir / "checkpoint.png"
    img.save(snap_path, "PNG")
    st.memory_snapshots.clear()
    qa_metrics = _compute_session_qa(st, np.array(img.convert("RGB")))
    layer_summary = ", ".join(
        f"{l['name']}({'off' if not l['visible'] else l['mix_mode']})" for l in st.canvas.list_layers()
    )
    entry = f"- **[{req.stage}]** (frames={len(st.canvas.timeline)}): {req.note or 'stage complete'}\n  - Layers: {layer_summary}\n  - Snapshot: `{snap_path}`\n"
    st.progress_notes.append(entry)
    return {
        "session_id": sid,
        "stage": req.stage,
        "progress_md": "memory://progress.md",
        "snapshot_png": str(snap_path),
        "detail_score": qa_metrics.get("detail_score"),
        "min_detail_score": qa_metrics.get("min_detail_score"),
        "under_detailed_regions": (qa_metrics.get("under_detailed_regions") or [])[:3],
        "hint": "Lossless full-resolution PNG checkpoint saved. Continue with --session " + sid,
    }


@router.get("/sessions/{sid}/memory/{name}")
def get_memory_snapshot(sid: str, name: str):
    st = _get_session(sid)
    key = name.removesuffix(".png")
    data = st.memory_snapshots.get(key)
    if not data:
        raise HTTPException(404, "No in-memory snapshot")
    return Response(content=data, media_type="image/png")


@router.post("/sessions/{sid}/undo")
def undo(sid: str, req: UndoReq) -> dict[str, Any]:
    st = _get_session(sid)
    st.review_state.reset()
    n = st.canvas.undo(count=req.count, note=req.note)
    _record(st, "undo", req.model_dump())
    return {"session_id": sid, "undone": n}



@router.post("/sessions/{sid}/finish")
def finish_painting(sid: str, req: FinishReq) -> dict[str, Any]:
    st = _get_session(sid)
    final_img = st.canvas.render(include_guides=False)
    qa_metrics = _compute_session_qa(st, np.array(final_img.convert("RGB")))

    drawing_actions = {
        "stroke", "hatch", "dabs", "wash", "strands", "smudge", "technique",
        "impasto", "paint_underlay", "batch_script", "pt_paint",
        "sketch_underdrawing", "paint_watercolor_wash", "ink_wash", "trial_accept",
    }
    stroke_events = sum(1 for e in st.trace if e.get("action") in drawing_actions)
    min_detail = float(
        req.min_detail_score
        if req.min_detail_score is not None
        else qa_metrics.get("min_detail_score", 58.0)
    )
    detail_score = float(qa_metrics.get("detail_score", 100.0))

    if stroke_events > 0 and not req.force and detail_score < min_detail:
        under_regions = qa_metrics.get("under_detailed_regions") or []
        append_qa_history(
            st.intermediate_dir,
            {
                "ts": round(time.time() - st.created_at, 3),
                "event": "finish_blocked",
                "detail_score": detail_score,
                "min_detail_score": min_detail,
                "detail_metrics": qa_metrics.get("detail_metrics", {}),
                "under_detailed_regions": under_regions,
                "trace_len": len(st.trace),
            },
        )
        raise HTTPException(
            status_code=422,
            detail={
                "error": "detail_insufficient",
                "message": (
                    f"细节评分不足 ({detail_score:.1f} < {min_detail:.1f})，已拦截过早退出。"
                    "请先对欠细化区域补充笔触细节后重试 finish（如确系极简/抽象风格可加 --force）。"
                ),
                "detail_score": detail_score,
                "min_detail_score": min_detail,
                "detail_scorer": qa_metrics.get("detail_scorer"),
                "detail_metrics": qa_metrics.get("detail_metrics", {}),
                "under_detailed_regions": under_regions,
                "hint": "Use `brush_cli.py region --x0 ... --y0 ... --x1 ... --y1 ...` to inspect and refine under-detailed regions.",
            },
        )

    guides_img = st.canvas.render(include_guides=True)

    final_path = st.final_dir / "final.png"
    guides_path = st.final_dir / "with_guides.png"
    mp4_path = st.final_dir / "timelapse.mp4"
    trace_path = st.final_dir / "trace.json"

    if not MEMORY_ONLY_INTERMEDIATES:
        guides_img.save(guides_path)
    if not st.canvas.timeline:
        st.canvas.capture_frame("final", "all", req.title)
    export_fn = getattr(sys.modules.get("engine.daemon"), "export_timelapse_mp4", export_timelapse_mp4)
    export_fn(
        st.canvas.timeline,
        np.array(final_img),
        mp4_path,
        fps=req.fps,
        hold_final_sec=req.hold_final_sec,
    )
    trace_path.write_text(
        json.dumps(
            {
                "session_id": sid,
                "title": req.title,
                "width": st.canvas.width,
                "height": st.canvas.height,
                "frames": len(st.canvas.timeline),
                "trace": st.trace,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    from engine.fingerprint import sign_painting

    ref_event = next((e for e in st.trace if e.get("action") == "reference"), None)
    ref_source = str((ref_event or {}).get("args", {}).get("path", "")) if ref_event else ""
    is_copy = bool(ref_event) or any(
        e.get("action") == "mode" and (e.get("args") or {}).get("mode") == "copy"
        for e in st.trace
    )
    work_kind = "engine_test" if stroke_events == 0 else ("ai_copy" if is_copy else "ai_original")
    watermarked_img, fp_meta = sign_painting(
        session_id=sid,
        ai_name=st.ai_name,
        stroke_events=stroke_events,
        trace_events=len(st.trace),
        final_img=final_img,
        trace_path=trace_path,
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        work_kind=work_kind,
        ref_source=ref_source,
    )
    watermarked_img.save(final_path)
    (st.final_dir / "fingerprint.json").write_text(
        json.dumps(fp_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if st.work_meta:
        done_meta = {**st.work_meta, "stage": "final", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (st.out_dir / "work_meta.json").write_text(
            json.dumps(done_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    ora_info = st.canvas.export_ora(
        st.final_dir / "project.ora",
        layers_dir=None if MEMORY_ONLY_INTERMEDIATES else (st.final_dir / "layers"),
    )

    qa_warnings: list[str] = []
    if stroke_events > 0 and req.force and detail_score < min_detail:
        qa_warnings.append(
            f"forced_finish_low_detail: 已使用 --force 跳过细节门控 (detail_score={detail_score:.1f} < {min_detail:.1f})"
        )
    if st.inspect_seq == 0:
        qa_warnings.append("skipped_inspect: 结束导出前未调用 inspect 审稿")
    if st.qa_log_count == 0:
        qa_warnings.append("skipped_qa_log: 结束导出前未记录 qa-log 审稿结论")
    append_qa_history(
        st.intermediate_dir,
        {
            "ts": round(time.time() - st.created_at, 3),
            "event": "finish",
            "inspect_seq": st.inspect_seq,
            "qa_log_count": st.qa_log_count,
            "qa_metrics": qa_metrics,
            "qa_warnings": qa_warnings,
            "trace_len": len(st.trace),
        },
    )

    if req.close_session and sessions_map().get(sid) is st:
        st.canvas.close()
        sessions_map().pop(sid, None)
        if not sessions_map():
            _schedule_daemon_shutdown()

    return {
        "session_id": sid,
        "final_png": str(final_path),
        "with_guides_png": str(guides_path),
        "project_ora": ora_info["ora_path"],
        "layers_dir": ora_info["layers_dir"],
        "timelapse_mp4": str(mp4_path),
        "trace_json": str(trace_path),
        "frames": len(st.canvas.timeline) if sid in sessions_map() else "closed",
        "qa_metrics": qa_metrics,
        "qa_warnings": qa_warnings,
    }


@router.post("/sessions/{sid}/preview/attach")
def attach_preview_watcher(sid: str) -> dict[str, Any]:
    st = _get_session(sid)
    st.preview_watchers += 1
    return {"session_id": sid, **_preview_load_dict(st)}


@router.post("/sessions/{sid}/preview/detach")
def detach_preview_watcher(sid: str) -> dict[str, Any]:
    st = _get_session(sid)
    st.preview_watchers = max(0, st.preview_watchers - 1)
    if st.preview_watchers == 0:
        st.preview_latest_jpeg = None
    return {"session_id": sid, **_preview_load_dict(st)}


@router.get("/sessions/{sid}/preview/status")
def preview_status(sid: str) -> dict[str, Any]:
    st = _get_session(sid)
    return {"session_id": sid, **_preview_load_dict(st)}


@router.get("/sessions/{sid}/preview/frame")
def preview_frame(sid: str):
    from fastapi.responses import Response

    st = _get_session(sid)
    if st.preview_watchers <= 0:
        return Response(status_code=204)
    if st.preview_latest_jpeg is None:
        _maybe_push_preview(st)
    return Response(content=st.preview_latest_jpeg or b"", media_type="image/jpeg")


