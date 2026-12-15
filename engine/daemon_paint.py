"""Drawing, shading, wash, smudge, selection, and script routes."""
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
@router.post("/sessions/{sid}/guides")
def draw_guides(sid: str, req: GuidesReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_guides(req.guides, note=req.note)
    _record(st, "guides", req.model_dump())
    return {"session_id": sid, "guides_drawn": n}


@router.post("/sessions/{sid}/wash")
def draw_wash(sid: str, req: WashReq) -> dict[str, Any]:
    st = _get_session(sid)
    st.canvas.draw_wash_gradient(
        layer=req.layer,
        stage=req.stage,
        x0=req.x0,
        y0=req.y0,
        x1=req.x1,
        y1=req.y1,
        color0=req.color0,
        color1=req.color1,
        alpha0=req.alpha0,
        alpha1=req.alpha1,
        radial=req.radial,
        note=req.note,
    )
    _record(st, "wash", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/stroke")
def draw_stroke(sid: str, req: StrokeReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        n = st.canvas.draw_brush_strokes(
            layer=req.layer,
            stage=req.stage,
            brush_type=req.brush_type,
            strokes=req.strokes,
            color=req.color,
            size_px=req.size_px,
            opacity=req.opacity,
            note=req.note,
            capture_every=req.capture_every,
            role=req.role,
            sketch=req.sketch,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "stroke", req.model_dump())
    out: dict[str, Any] = {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/hatch")
def draw_hatch(sid: str, req: HatchReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_hatch(**req.model_dump())
    _record(st, "hatch", req.model_dump())
    out: dict[str, Any] = {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/strands")
def draw_strands(sid: str, req: StrandsReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_strands(**req.model_dump())
    _record(st, "strands", req.model_dump())
    out: dict[str, Any] = {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/dabs")
def draw_dabs(sid: str, req: DabsReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_dab_cluster(**req.model_dump())
    _record(st, "dabs", req.model_dump())
    out: dict[str, Any] = {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}
    if warns := st.canvas.pop_brush_warnings():
        out["warnings"] = warns
    return out


@router.post("/sessions/{sid}/smudge")
def draw_smudge(sid: str, req: SmudgeReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_smudge(**req.model_dump())
    _record(st, "smudge", req.model_dump())
    return {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/selection")
def manage_selection(sid: str, req: SelectionReq) -> dict[str, Any]:
    st = _get_session(sid)
    if req.action == "clear":
        res = st.canvas.clear_selection()
    elif req.action == "invert":
        res = st.canvas.invert_selection()
    elif req.action == "zone":
        res = st.canvas.set_selection_zone(name=req.shape, feather_px=req.feather_px)
    else:
        res = st.canvas.set_selection(
            points=req.points,
            shape=req.shape,
            x=req.x,
            y=req.y,
            w=req.w,
            h=req.h,
            smooth=req.smooth,
            feather_px=req.feather_px,
        )
    _record(st, "selection", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/palette")
def set_palette(sid: str, req: PaletteReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.set_palette(**req.model_dump())
    _record(st, "palette", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/fill_shape")
def fill_shape(sid: str, req: FillShapeReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="fill_shape is disabled to prevent flat vector cutouts. Use directional brush strokes (`dabs` or `stroke`) instead.",
    )


@router.post("/sessions/{sid}/light_volume")
def light_volume(sid: str, req: LightVolumeReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="light_volume is disabled to prevent 3D plastic shading. Use /set_light + /shade_region or /shade_regions.",
    )


@router.post("/sessions/{sid}/mode")
def set_mode_ep(sid: str, req: ModeReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.set_workflow_mode(req.mode, instruction=req.instruction)
    _record(st, "mode", req.model_dump())
    return {"session_id": sid, **res}


@router.post("/sessions/{sid}/set_light")
def set_light_ep(sid: str, req: SetLightReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.set_light(**req.model_dump())
    _record(st, "set_light", req.model_dump())
    return {"session_id": sid, "light": res}


@router.post("/sessions/{sid}/shade_region")
def shade_region_ep(sid: str, req: ShadeRegionReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.shade_region(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "shade_region", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/shade_regions")
def shade_regions_ep(sid: str, req: ShadeRegionsReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.shade_regions(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "shade_regions", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/glow")
def glow_ep(sid: str, req: GlowReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.apply_glow(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "glow", req.model_dump())
    return {"session_id": sid, **res, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/impasto")
def impasto(sid: str, req: ImpastoReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="impasto filter is disabled to prevent Sobel plastic emboss artifacts. Build texture with real `dry_brush` / `imp_details` strokes.",
    )


@router.post("/sessions/{sid}/watercolor_bleed")
def watercolor_bleed(sid: str, req: WatercolorBleedReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        st.canvas.apply_watercolor_bleed(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "watercolor_bleed", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "frames": len(st.canvas.timeline)}


@router.post("/sessions/{sid}/ink_wash")
def ink_wash(sid: str, req: InkWashReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        st.canvas.ink_wash(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "ink_wash", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "frames": len(st.canvas.timeline)}




@router.post("/sessions/{sid}/paint_underlay")
def paint_underlay(sid: str, req: PaintUnderlayReq) -> dict[str, Any]:
    from engine.hybrid_painter import paint_layered_oil_underpainting

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    res = paint_layered_oil_underpainting(
        canvas=st.canvas,
        ref_path=st.canvas._ref_path,
        fg_ids=req.fg_ids,
        mid_ids=req.mid_ids,
        max_layers=req.max_layers,
        max_size=req.max_size,
        bg_brush=req.bg_brush,
        mid_brush=req.mid_brush,
        fg_brush=req.fg_brush,
    )
    _record(st, "paint_underlay", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/pt_paint")
def pt_paint(sid: str, req: PtPaintReq) -> dict[str, Any]:
    from engine.hybrid_painter import paint_pt_region

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    try:
        res = paint_pt_region(
            canvas=st.canvas,
            ref_path=st.canvas._ref_path,
            **req.model_dump(),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "pt_paint", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/sketch_underdrawing")
def sketch_underdrawing_ep(sid: str, req: SketchUnderdrawingReq) -> dict[str, Any]:
    from engine.hybrid_painter import sketch_underdrawing

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    res = sketch_underdrawing(
        canvas=st.canvas,
        ref_path=st.canvas._ref_path,
        **req.model_dump(),
    )
    _record(st, "sketch_underdrawing", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/paint_watercolor_wash")
def paint_watercolor_wash_ep(sid: str, req: WatercolorWashReq) -> dict[str, Any]:
    from engine.hybrid_painter import paint_watercolor_wash

    st = _get_session(sid)
    if not st.canvas._ref_path:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    res = paint_watercolor_wash(
        canvas=st.canvas,
        ref_path=st.canvas._ref_path,
        **req.model_dump(),
    )
    _record(st, "paint_watercolor_wash", req.model_dump())
    return {"session_id": sid, "frames": len(st.canvas.timeline), **res}


@router.post("/sessions/{sid}/mix")
def mix_pigments(sid: str, req: MixReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        rgb = st.canvas.mix_pigments(req.recipe)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"session_id": sid, "rgb": rgb, "recipe": req.recipe}




@router.post("/sessions/{sid}/batch_script")
def batch_script(sid: str, req: BatchScriptReq) -> dict[str, Any]:
    import hashlib
    import re

    st = _get_session(sid)
    undo_before = len(st.canvas._undo_stack)
    sel_before_mask = st.canvas.selection_mask.copy() if st.canvas.selection_mask is not None else None
    sel_before = _selection_snapshot(st.canvas)
    code_sha256 = hashlib.sha256(req.code.encode("utf-8")).hexdigest()[:16]
    seeds = sorted({int(m.group(1)) for m in re.finditer(r"seed\s*[:=]\s*(-?\d+)", req.code)})
    try:
        res = st.canvas.run_paint_script(req.code)
    except Exception as e:
        undo_delta = len(st.canvas._undo_stack) - undo_before
        if undo_delta > 0:
            st.canvas.undo(undo_delta)
        st.canvas.selection_mask = sel_before_mask
        _record(
            st,
            "batch_script",
            {
                "status": "rolled_back",
                "error": str(e),
                "lines": len(req.code.splitlines()),
                "code_sha256": code_sha256,
                "seeds": seeds,
                "selection_before": sel_before,
                "selection_after": _selection_snapshot(st.canvas),
                "undo_before": undo_before,
                "undo_after": len(st.canvas._undo_stack),
            },
        )
        raise HTTPException(status_code=400, detail=str(e))
    _record(
        st,
        "batch_script",
        {
            "status": "ok",
            "lines": len(req.code.splitlines()),
            "code_sha256": code_sha256,
            "seeds": seeds,
            "selection_before": sel_before,
            "selection_after": _selection_snapshot(st.canvas),
            "undo_before": undo_before,
            "undo_after": len(st.canvas._undo_stack),
            "result": res,
        },
    )
    return {"session_id": sid, **res}


