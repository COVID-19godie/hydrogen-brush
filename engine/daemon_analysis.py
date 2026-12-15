"""Reference analysis, inspection, region crop, and QA logging routes."""
from __future__ import annotations

import json
import os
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
@router.post("/sessions/{sid}/reference")
def load_reference(sid: str, req: ReferenceReq) -> dict[str, Any]:
    st = _get_session(sid)
    st.review_state.reset()
    try:
        res = st.canvas.load_reference(**req.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    _record(st, "reference", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/analyze_ref")
def analyze_ref(sid: str, req: AnalyzeRefReq) -> dict[str, Any]:
    st = _get_session(sid)
    preview_path = st.intermediate_dir / "ref_structure.png"
    try:
        res = st.canvas.analyze_reference(
            n_colors=req.n_colors,
            n_contours=req.n_contours,
            preview_path=str(preview_path),
            method=req.method,
            max_regions=req.max_regions,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    analysis_json = st.intermediate_dir / "ref_analysis.json"
    analysis_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"session_id": sid, "analysis_json": str(analysis_json), **res}


@router.post("/sessions/{sid}/lineart_check")
def lineart_check(sid: str, req: LineartCheckReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.diagnose_lineart(out_dir=st.intermediate_dir, max_gap_px=req.max_gap_px)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    (st.intermediate_dir / "lineart_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/photo_lighting")
def photo_lighting_ep(sid: str) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.analyze_photo_lighting(out_dir=st.intermediate_dir)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "photo_lighting", {})
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/segment_ref")
def segment_ref(sid: str, req: SegmentRefReq) -> dict[str, Any]:
    from engine.hybrid_painter import segment_reference_fastsam

    st = _get_session(sid)
    if st.canvas._ref_rgb is None:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    preview_path = st.intermediate_dir / "ref_segments.png"
    res = segment_reference_fastsam(
        st.canvas._ref_rgb,
        conf_thresh=req.conf_thresh,
        iou_thresh=req.iou_thresh,
        max_masks=req.max_masks,
        preview_path=str(preview_path),
    )
    res.pop("_masks", None)
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/direction_map")
def direction_map(sid: str, req: DirectionMapReq) -> dict[str, Any]:
    from PIL import Image

    from engine.techniques.direction import direction_report, flow_field_rgb

    st = _get_session(sid)
    if req.source not in ("reference", "canvas"):
        raise HTTPException(status_code=400, detail="source must be 'reference' or 'canvas'.")
    if req.source == "reference":
        if st.canvas._ref_rgb is None:
            raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
        rgb = st.canvas._ref_rgb
    else:
        rgb = np.array(st.canvas.render(include_guides=False, grayscale=False, grid=False))
    report = direction_report(rgb, cells=req.cells)
    out_path = (
        Path(f"/tmp/brush_preview/{sid}/direction_map_{req.source}.png")
        if MEMORY_ONLY_INTERMEDIATES
        else st.intermediate_dir / f"direction_map_{req.source}.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(flow_field_rgb(rgb, report["grid"])).save(out_path)
    regions_path = out_path.with_suffix(".json")
    res = {
        "session_id": sid,
        "source": req.source,
        "flow_path": str(out_path),
        "regions_path": str(regions_path),
        "cells": req.cells,
        "summary": report["summary"],
    }
    regions_path.write_text(
        json.dumps({**res, "regions": report["regions"]}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return res




@router.post("/sessions/{sid}/inspect")
def inspect_canvas(sid: str, req: InspectReq) -> dict[str, Any]:
    st = _get_session(sid)
    st.inspect_seq += 1
    out_path = (
        Path(req.out_path).resolve()
        if req.out_path
        else (
            Path(f"/tmp/brush_preview/{sid}/inspect.png")
            if MEMORY_ONLY_INTERMEDIATES
            else (st.intermediate_dir / "inspect.png")
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_img = st.canvas.render(include_guides=False, grayscale=False, grid=False)
    qa_metrics = _compute_session_qa(st, np.array(clean_img))
    if req.compare_ref or req.overlay_alpha > 0.0:
        img = st.canvas.render_compare_ref(
            include_guides=req.include_guides,
            grayscale=req.grayscale,
            grid=req.grid,
            overlay_alpha=req.overlay_alpha,
        )
    else:
        img = st.canvas.render(include_guides=req.include_guides, grayscale=req.grayscale, grid=req.grid)
    img.save(out_path)
    append_qa_history(
        st.intermediate_dir,
        {
            "ts": round(time.time() - st.created_at, 3),
            "event": "inspect",
            "inspect_seq": st.inspect_seq,
            "image_path": str(out_path),
            "qa_metrics": qa_metrics,
            "trace_len": len(st.trace),
        },
    )
    if req.delta:
        scope = ("inspect", req.model_dump(exclude={"out_path", "delta"}), img.size)
        summary = st.review_state.compare(scope, img, qa_metrics, out_path)
        return {"session_id": sid, **summary}
    st.review_state.reset()
    return {
        "session_id": sid,
        "image_path": str(out_path),
        "inspect_seq": st.inspect_seq,
        "layers": st.canvas.list_layers(),
        "frames": len(st.canvas.timeline),
        "qa_metrics": qa_metrics,
        "critique_checklist": _CRITIQUE_CHECKLIST,
    }


@router.post("/sessions/{sid}/region")
def inspect_region(sid: str, req: RegionReq) -> dict[str, Any]:
    st = _get_session(sid)
    x0, y0, x1, y1 = req.x0, req.y0, req.x1, req.y1
    if req.region_id is not None:
        rmask = st.canvas._region_masks.get(req.region_id)
        if rmask is None:
            raise HTTPException(status_code=404, detail=f"Region mask R{req.region_id} not found. Run analyze-ref first.")
        bbox = mask_to_norm_bbox(rmask)
        if bbox is None:
            raise HTTPException(status_code=400, detail=f"Region mask R{req.region_id} is empty.")
        x0, y0, x1, y1 = bbox
    elif None in (x0, y0, x1, y1):
        raise HTTPException(status_code=400, detail="Provide either region_id or all of x0, y0, x1, y1.")

    out_path = (
        Path(req.out_path).resolve()
        if req.out_path
        else (
            Path(f"/tmp/brush_preview/{sid}/region.png")
            if MEMORY_ONLY_INTERMEDIATES
            else (st.intermediate_dir / "region.png")
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_crop = st.canvas.render_region(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        include_guides=False,
        out_dim=req.out_dim,
        grid=False,
    )
    qa_metrics = compute_canvas_qa(np.array(clean_crop), style=st.canvas.style)
    img = st.canvas.render_region(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        include_guides=req.include_guides,
        out_dim=req.out_dim,
        grid=req.grid,
    )
    img.save(out_path)
    append_qa_history(
        st.intermediate_dir,
        {
            "ts": round(time.time() - st.created_at, 3),
            "event": "region",
            "region_id": req.region_id,
            "bbox": [x0, y0, x1, y1],
            "image_path": str(out_path),
            "qa_metrics": qa_metrics,
            "trace_len": len(st.trace),
        },
    )
    if req.delta:
        scope = ("region", req.model_dump(exclude={"out_path", "delta"}), img.size, (x0, y0, x1, y1))
        summary = st.review_state.compare(scope, img, qa_metrics, out_path)
        return {"session_id": sid, "region_id": req.region_id, "bbox": [x0, y0, x1, y1], **summary}
    st.review_state.reset()
    return {
        "session_id": sid,
        "image_path": str(out_path),
        "region_id": req.region_id,
        "bbox": [x0, y0, x1, y1],
        "qa_metrics": qa_metrics,
        "critique_checklist": _CRITIQUE_CHECKLIST,
    }




@router.post("/sessions/{sid}/qa-log")
def log_qa_feedback(sid: str, req: QALogReq) -> dict[str, Any]:
    st = _get_session(sid)
    st.qa_log_count += 1
    log_path = append_qa_history(
        st.intermediate_dir,
        {
            "ts": round(time.time() - st.created_at, 3),
            "event": "critic_feedback",
            "inspect_seq": st.inspect_seq,
            "verdict": req.verdict,
            "issue": req.issue,
            "repair": req.repair,
            "score": req.score,
            "region_id": req.region_id,
            "bbox": req.bbox,
            "stage": req.stage,
            "trace_len": len(st.trace),
        },
    )
    return {"session_id": sid, "logged": True, "log_path": str(log_path)}


