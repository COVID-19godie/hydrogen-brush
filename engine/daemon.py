from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel

from engine.mypaint_canvas import BRUSH_PRESETS, STYLE_PRESETS, MyPaintCanvas
from engine.timelapse import export_timelapse_mp4

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SESSIONS_ROOT = Path(os.environ.get("BRUSH_SESSIONS_DIR", str(ROOT_DIR / "sessions"))).resolve()

app = FastAPI(title="Brush MyPaint Daemon", version="2.0.0")


@dataclass
class SessionState:
    session_id: str
    out_dir: Path
    canvas: MyPaintCanvas
    created_at: float = field(default_factory=time.time)
    trace: list[dict[str, Any]] = field(default_factory=list)
    inspect_seq: int = 0


_SESSIONS: dict[str, SessionState] = {}


def _get_session(sid: str) -> SessionState:
    st = _SESSIONS.get(sid)
    if st is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {sid}. Call 'init' first.")
    return st


def _record(st: SessionState, action: str, payload: dict[str, Any]) -> None:
    st.trace.append({"ts": round(time.time() - st.created_at, 3), "action": action, "args": payload})


class InitReq(BaseModel):
    session_id: str | None = None
    out_dir: str | None = None
    width: int = 1024
    height: int = 1024
    bg_color: list[int] = [244, 240, 232]
    grain: float = 0.25
    style: str | None = None
    from_ora: str | None = None


class LayerCreateReq(BaseModel):
    name: str
    below_layer: str | None = None
    above_layer: str | None = None
    mix_mode: str = "normal"
    opacity: float = 1.0
    has_clipping: bool = False


class LayerPropsReq(BaseModel):
    layer: str
    visible: bool | None = None
    opacity: float | None = None
    mix_mode: str | None = None
    has_clipping: bool | None = None
    note: str = ""


class ClearLayerReq(BaseModel):
    layer: str
    note: str = ""


class GuidesReq(BaseModel):
    guides: list[dict[str, Any]]
    note: str = ""


class WashReq(BaseModel):
    layer: str = "background"
    stage: str = "blockin"
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 1.0
    color0: list[int] = [244, 240, 232]
    color1: list[int] = [215, 210, 200]
    alpha0: float = 1.0
    alpha1: float = 1.0
    radial: bool = False
    note: str = ""


class StrokeReq(BaseModel):
    layer: str = "midground"
    stage: str = "detail"
    brush_type: str = "textured_ink"
    strokes: list[dict[str, Any]]
    color: list[int] | None = None
    size_px: float | None = None
    opacity: float | None = None
    note: str = ""
    capture_every: int = 6
    role: str | None = None
    sketch: bool = False


class HatchReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    brush_type: str = "pencil"
    x: float
    y: float
    w: float
    h: float
    angle_deg: float = -35.0
    spacing_px: float = 9.0
    cross: bool = False
    curve: float = 0.10
    shape: str = "ellipse"
    color: list[int] | None = None
    size_px: float | None = None
    opacity: float | None = None
    jitter: float = 0.25
    seed: int = 42
    note: str = ""
    role: str | None = None


class StrandsReq(BaseModel):
    layer: str = "foreground"
    stage: str = "detail"
    brush_type: str = "pencil"
    x0: float
    y0: float
    x1: float
    y1: float
    count: int = 18
    spread: float = 0.06
    curl: float = 0.08
    wave: float = 0.03
    color: list[int] | None = None
    color_end: list[int] | None = None
    size_px: float | None = None
    opacity: float | None = None
    seed: int = 7
    note: str = ""
    role: str | None = None


class DabsReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    brush_type: str = "impressionism"
    x: float
    y: float
    w: float
    h: float
    count: int = 24
    shape: str = "ellipse"
    color: list[int] | None = None
    color_jitter: int = 16
    size_px: float | None = None
    size_jitter: float = 0.35
    opacity: float | None = None
    angle_deg: float | None = None
    angle_jitter_deg: float = 22.0
    opacity_jitter: float = 0.25
    seed: int = 19
    note: str = ""
    role: str | None = None


class SmudgeReq(BaseModel):
    layer: str = "midground"
    stage: str = "detail"
    paths: list[list[list[float]]]
    size_px: float = 18.0
    opacity: float = 0.55
    brush_type: str = "smudge_paint"
    note: str = ""


class SelectionReq(BaseModel):
    action: str = "set"  # set | invert | clear
    points: list[list[float]] | None = None
    shape: str = "polygon"
    x: float = 0.5
    y: float = 0.5
    w: float = 0.3
    h: float = 0.3
    smooth: bool = True
    feather_px: float = 3.0


class PaletteReq(BaseModel):
    key_color: list[int]
    scheme: str = "warm_cool"
    harmony_lock: bool = False


class FillShapeReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    points: list[list[float]] | None = None
    shape: str = "polygon"
    x: float = 0.5
    y: float = 0.5
    w: float = 0.3
    h: float = 0.3
    smooth: bool = True
    feather_px: float = 2.0
    color: list[int] | None = None
    color0: list[int] | None = None
    color1: list[int] | None = None
    alpha0: float = 1.0
    alpha1: float = 1.0
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 1.0
    radial: bool = False
    note: str = ""


class LightVolumeReq(BaseModel):
    layer: str
    stage: str = "blockin"
    light_x: float = 0.2
    light_y: float = 0.2
    light_color: list[int] | None = None
    shadow_color: list[int] | None = None
    light_strength: float = 0.45
    shadow_strength: float = 0.40
    rim_strength: float = 0.25
    note: str = ""


class ImpastoReq(BaseModel):
    layer: str
    stage: str = "detail"
    light_angle_deg: float = -45.0
    strength: float = 0.22
    note: str = ""


class WatercolorBleedReq(BaseModel):
    layer: str
    stage: str = "detail"
    edge_darken: float = 0.38
    bleed_px: float = 5.0
    note: str = ""


class ReferenceReq(BaseModel):
    image_path: str
    mode: str = "sketch"
    opacity: float | None = None
    note: str = ""
    line_color: list[int] | None = None


class AnalyzeRefReq(BaseModel):
    n_colors: int = 8
    n_contours: int = 24


class SegmentRefReq(BaseModel):
    conf_thresh: float = 0.35
    iou_thresh: float = 0.55
    max_masks: int = 14


class PaintUnderlayReq(BaseModel):
    fg_ids: list[int] | None = None
    mid_ids: list[int] | None = None
    max_layers: int = 4
    max_size: int = 512
    bg_brush: str = "blend_paint"
    mid_brush: str = "impressionism"
    fg_brush: str = "dry_brush"


class PtPaintReq(BaseModel):
    layer: str = "midground"
    stage: str = "blockin"
    brush_type: str = "dry_brush"
    max_layers: int = 4
    max_size: int = 512
    bbox: list[float] | None = None
    mask_id: int | None = None
    max_strokes: int = 800
    size_scale: float = 0.85
    opacity: float = 0.85


class SketchUnderdrawingReq(BaseModel):
    layer: str = "pencil_sketch"
    brush_type: str = "pencil"
    opacity: float = 0.72
    max_strokes: int = 800
    detail_level: int = 5
    extractor: str = "auto"
    paper_style: str = "watercolor"


class WatercolorWashReq(BaseModel):
    fg_ids: list[int] | None = None
    mid_ids: list[int] | None = None
    max_layers: int = 5
    max_size: int = 512
    wash_brush: str = "blend_paint"
    highlight_thresh: float = 0.88


class MixReq(BaseModel):
    recipe: dict[str, float]


class BatchScriptReq(BaseModel):
    code: str


class CheckpointReq(BaseModel):
    stage: str = "stage"
    note: str = ""


class UndoReq(BaseModel):
    count: int = 1
    note: str = ""


class InspectReq(BaseModel):
    include_guides: bool | None = None
    grayscale: bool = False
    grid: bool = False
    compare_ref: bool = False
    overlay_alpha: float = 0.0
    out_path: str | None = None


class RegionReq(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float
    include_guides: bool = False
    out_dim: int = 768
    grid: bool = False
    out_path: str | None = None


class FinishReq(BaseModel):
    title: str = "artwork"
    fps: int = 10
    hold_final_sec: float = 2.5
    close_session: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "presets": list(BRUSH_PRESETS.keys()),
        "sessions": [
            {"session_id": s.session_id, "out_dir": str(s.out_dir), "frames": len(s.canvas.timeline)}
            for s in _SESSIONS.values()
        ],
    }


@app.post("/sessions/init")
def init_session(req: InitReq) -> dict[str, Any]:
    sid = req.session_id or f"paint_{time.strftime('%Y%m%d_%H%M%S')}"
    if sid in _SESSIONS:
        _SESSIONS[sid].canvas.close()
    out_dir = Path(req.out_dir).resolve() if req.out_dir else (DEFAULT_SESSIONS_ROOT / sid)
    out_dir.mkdir(parents=True, exist_ok=True)
    if req.style and req.style not in STYLE_PRESETS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown style '{req.style}'. Available: {list(STYLE_PRESETS.keys())}",
        )
    bg = (int(req.bg_color[0]), int(req.bg_color[1]), int(req.bg_color[2]))
    if req.from_ora:
        try:
            canvas = MyPaintCanvas.from_ora(req.from_ora, style=req.style)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        canvas = MyPaintCanvas(width=req.width, height=req.height, bg_color=bg, grain=req.grain, style=req.style)
    st = SessionState(session_id=sid, out_dir=out_dir, canvas=canvas)
    _record(st, "init", req.model_dump())
    _SESSIONS[sid] = st
    resp: dict[str, Any] = {
        "session_id": sid,
        "out_dir": str(out_dir),
        "width": canvas.width,
        "height": canvas.height,
        "style": req.style,
        "from_ora": req.from_ora,
        "layers": canvas.list_layers(),
        "presets": list(BRUSH_PRESETS.keys()),
        "styles": list(STYLE_PRESETS.keys()),
    }
    if req.style:
        resp["style_guide"] = STYLE_PRESETS[req.style]
    return resp


@app.get("/sessions/{sid}/layers")
def list_layers(sid: str) -> dict[str, Any]:
    st = _get_session(sid)
    return {"session_id": sid, "layers": st.canvas.list_layers()}


@app.post("/sessions/{sid}/layers")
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


@app.post("/sessions/{sid}/layer_props")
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


@app.post("/sessions/{sid}/clear_layer")
def clear_layer(sid: str, req: ClearLayerReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        st.canvas.clear_layer(req.layer, note=req.note)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "clear_layer", req.model_dump())
    return {"session_id": sid, "cleared": req.layer}


@app.post("/sessions/{sid}/guides")
def draw_guides(sid: str, req: GuidesReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_guides(req.guides, note=req.note)
    _record(st, "guides", req.model_dump())
    return {"session_id": sid, "guides_drawn": n}


@app.post("/sessions/{sid}/wash")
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


@app.post("/sessions/{sid}/stroke")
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
    return {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}


@app.post("/sessions/{sid}/hatch")
def draw_hatch(sid: str, req: HatchReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_hatch(**req.model_dump())
    _record(st, "hatch", req.model_dump())
    return {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}


@app.post("/sessions/{sid}/strands")
def draw_strands(sid: str, req: StrandsReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_strands(**req.model_dump())
    _record(st, "strands", req.model_dump())
    return {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}


@app.post("/sessions/{sid}/dabs")
def draw_dabs(sid: str, req: DabsReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_dab_cluster(**req.model_dump())
    _record(st, "dabs", req.model_dump())
    return {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}


@app.post("/sessions/{sid}/smudge")
def draw_smudge(sid: str, req: SmudgeReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.draw_smudge(**req.model_dump())
    _record(st, "smudge", req.model_dump())
    return {"session_id": sid, "strokes_drawn": n, "frames": len(st.canvas.timeline)}


@app.post("/sessions/{sid}/selection")
def manage_selection(sid: str, req: SelectionReq) -> dict[str, Any]:
    st = _get_session(sid)
    if req.action == "clear":
        res = st.canvas.clear_selection()
    elif req.action == "invert":
        res = st.canvas.invert_selection()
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


@app.post("/sessions/{sid}/palette")
def set_palette(sid: str, req: PaletteReq) -> dict[str, Any]:
    st = _get_session(sid)
    res = st.canvas.set_palette(**req.model_dump())
    _record(st, "palette", req.model_dump())
    return {"session_id": sid, **res}


@app.post("/sessions/{sid}/fill_shape")
def fill_shape(sid: str, req: FillShapeReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="fill_shape is disabled to prevent flat vector cutouts. Use directional brush strokes (`dabs` or `stroke`) instead.",
    )


@app.post("/sessions/{sid}/light_volume")
def light_volume(sid: str, req: LightVolumeReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="light_volume is disabled to prevent 3D plastic shading. Paint light & shadow masses with directional brushstrokes.",
    )


@app.post("/sessions/{sid}/impasto")
def impasto(sid: str, req: ImpastoReq) -> dict[str, Any]:
    raise HTTPException(
        status_code=400,
        detail="impasto filter is disabled to prevent Sobel plastic emboss artifacts. Build texture with real `dry_brush` / `imp_details` strokes.",
    )


@app.post("/sessions/{sid}/watercolor_bleed")
def watercolor_bleed(sid: str, req: WatercolorBleedReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        st.canvas.apply_watercolor_bleed(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "watercolor_bleed", req.model_dump())
    return {"session_id": sid, "layer": req.layer, "frames": len(st.canvas.timeline)}


@app.post("/sessions/{sid}/reference")
def load_reference(sid: str, req: ReferenceReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.load_reference(**req.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    _record(st, "reference", req.model_dump())
    return {"session_id": sid, **res}


@app.post("/sessions/{sid}/analyze_ref")
def analyze_ref(sid: str, req: AnalyzeRefReq) -> dict[str, Any]:
    st = _get_session(sid)
    preview_path = st.out_dir / "ref_structure.png"
    try:
        res = st.canvas.analyze_reference(
            n_colors=req.n_colors, n_contours=req.n_contours, preview_path=str(preview_path)
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    analysis_json = st.out_dir / "ref_analysis.json"
    analysis_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"session_id": sid, "analysis_json": str(analysis_json), **res}


@app.post("/sessions/{sid}/segment_ref")
def segment_ref(sid: str, req: SegmentRefReq) -> dict[str, Any]:
    from engine.hybrid_painter import segment_reference_fastsam

    st = _get_session(sid)
    if st.canvas._ref_rgb is None:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    preview_path = st.out_dir / "ref_segments.png"
    res = segment_reference_fastsam(
        st.canvas._ref_rgb,
        conf_thresh=req.conf_thresh,
        iou_thresh=req.iou_thresh,
        max_masks=req.max_masks,
        preview_path=str(preview_path),
    )
    res.pop("_masks", None)
    return {"session_id": sid, **res}


@app.post("/sessions/{sid}/paint_underlay")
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


@app.post("/sessions/{sid}/pt_paint")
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


@app.post("/sessions/{sid}/sketch_underdrawing")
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


@app.post("/sessions/{sid}/paint_watercolor_wash")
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


@app.post("/sessions/{sid}/mix")
def mix_pigments(sid: str, req: MixReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        rgb = st.canvas.mix_pigments(req.recipe)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"session_id": sid, "rgb": rgb, "recipe": req.recipe}


@app.post("/sessions/{sid}/batch_script")
def batch_script(sid: str, req: BatchScriptReq) -> dict[str, Any]:
    st = _get_session(sid)
    try:
        res = st.canvas.run_paint_script(req.code)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    _record(st, "batch_script", {"lines": len(req.code.splitlines())})
    return {"session_id": sid, **res}


@app.post("/sessions/{sid}/checkpoint")
def checkpoint(sid: str, req: CheckpointReq) -> dict[str, Any]:
    st = _get_session(sid)
    snap_path = st.out_dir / "checkpoint.png"
    st.canvas.render(include_guides=False).save(snap_path)
    prog_path = st.out_dir / "progress.md"
    layer_summary = ", ".join(
        f"{l['name']}({'off' if not l['visible'] else l['mix_mode']})" for l in st.canvas.list_layers()
    )
    entry = f"- **[{req.stage}]** (frames={len(st.canvas.timeline)}): {req.note or 'stage complete'}\n  - Layers: {layer_summary}\n  - Snapshot: `{snap_path}`\n"
    prev = prog_path.read_text(encoding="utf-8") if prog_path.exists() else f"# Painting Checkpoint: {sid}\n\n"
    prog_path.write_text(prev + entry, encoding="utf-8")
    return {
        "session_id": sid,
        "stage": req.stage,
        "progress_md": str(prog_path),
        "snapshot_png": str(snap_path),
        "hint": "Stage saved. Safe to /compact or continue in a fresh context with --session " + sid,
    }


@app.post("/sessions/{sid}/undo")
def undo(sid: str, req: UndoReq) -> dict[str, Any]:
    st = _get_session(sid)
    n = st.canvas.undo(count=req.count, note=req.note)
    _record(st, "undo", req.model_dump())
    return {"session_id": sid, "undone": n}


_CRITIQUE_CHECKLIST = [
    "1. 形准与破几何：比例、透视、重心是否自然？是否还残留未用 eraser/stroke 打破的死板几何体？",
    "2. 黑白明度：主体与背景、受光面与背光面拉开层次了吗？（不确定请跑 inspect --grayscale）",
    "3. 虚实边缘：是否全是硬边？哪些交界该用 smudge 揉虚，哪些轮廓该留实边？",
    "4. 纠偏优先：先修正画面中最明显的一处缺陷（对照 --grid 坐标刻度），再进入下一阶段。",
]


@app.post("/sessions/{sid}/inspect")
def inspect_canvas(sid: str, req: InspectReq) -> dict[str, Any]:
    st = _get_session(sid)
    st.inspect_seq += 1
    out_path = Path(req.out_path).resolve() if req.out_path else (st.out_dir / "inspect.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    return {
        "session_id": sid,
        "image_path": str(out_path),
        "inspect_seq": st.inspect_seq,
        "layers": st.canvas.list_layers(),
        "frames": len(st.canvas.timeline),
        "critique_checklist": _CRITIQUE_CHECKLIST,
    }


@app.post("/sessions/{sid}/region")
def inspect_region(sid: str, req: RegionReq) -> dict[str, Any]:
    st = _get_session(sid)
    out_path = Path(req.out_path).resolve() if req.out_path else (st.out_dir / "region.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = st.canvas.render_region(
        x0=req.x0,
        y0=req.y0,
        x1=req.x1,
        y1=req.y1,
        include_guides=req.include_guides,
        out_dim=req.out_dim,
        grid=req.grid,
    )
    img.save(out_path)
    return {
        "session_id": sid,
        "image_path": str(out_path),
        "bbox": [req.x0, req.y0, req.x1, req.y1],
        "critique_checklist": _CRITIQUE_CHECKLIST,
    }


@app.post("/sessions/{sid}/finish")
def finish_painting(sid: str, req: FinishReq) -> dict[str, Any]:
    st = _get_session(sid)
    final_img = st.canvas.render(include_guides=False)
    guides_img = st.canvas.render(include_guides=True)

    final_path = st.out_dir / "final.png"
    guides_path = st.out_dir / "with_guides.png"
    mp4_path = st.out_dir / "timelapse.mp4"
    trace_path = st.out_dir / "trace.json"

    final_img.save(final_path)
    guides_img.save(guides_path)
    if not st.canvas.timeline:
        st.canvas.capture_frame("final", "all", req.title)
    export_timelapse_mp4(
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

    ora_info = st.canvas.export_ora(st.out_dir / "project.ora", layers_dir=st.out_dir / "layers")

    if req.close_session:
        st.canvas.close()
        _SESSIONS.pop(sid, None)

    return {
        "session_id": sid,
        "final_png": str(final_path),
        "with_guides_png": str(guides_path),
        "project_ora": ora_info["ora_path"],
        "layers_dir": ora_info["layers_dir"],
        "timelapse_mp4": str(mp4_path),
        "trace_json": str(trace_path),
        "frames": len(st.canvas.timeline) if sid in _SESSIONS else "closed",
    }


def main() -> None:
    import uvicorn

    host = os.environ.get("BRUSH_DAEMON_HOST", "127.0.0.1")
    port = int(os.environ.get("BRUSH_DAEMON_PORT", "18923"))
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
