from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from engine.line_vector import LineVectorPainterEngine
from engine.paint_transformer import PaintTransformerEngine

_ROOT_DIR = Path(__file__).resolve().parent.parent
_FASTSAM_ONNX = _ROOT_DIR / "weights" / "FastSAM-s.onnx"
_PT_WEIGHTS = _ROOT_DIR / "weights" / "paint_transformer.pth"
_PT_BRUSH_DIR = _ROOT_DIR / "third_party" / "PaintTransformer" / "inference" / "brush"
_TEED_ONNX = _ROOT_DIR / "weights" / "teed.onnx"

_FASTSAM_SESS: ort.InferenceSession | None = None
_PT_ENGINE: PaintTransformerEngine | None = None
_LINE_ENGINE: LineVectorPainterEngine | None = None


def _get_fastsam() -> ort.InferenceSession:
    global _FASTSAM_SESS
    if _FASTSAM_SESS is None:
        if not _FASTSAM_ONNX.exists():
            raise FileNotFoundError(f"FastSAM ONNX not found: {_FASTSAM_ONNX}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _FASTSAM_SESS = ort.InferenceSession(str(_FASTSAM_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
    return _FASTSAM_SESS


def _get_pt_engine() -> PaintTransformerEngine:
    global _PT_ENGINE
    if _PT_ENGINE is None:
        if not _PT_WEIGHTS.exists():
            raise FileNotFoundError(f"PaintTransformer weights not found: {_PT_WEIGHTS}")
        _PT_ENGINE = PaintTransformerEngine(
            weights_path=str(_PT_WEIGHTS),
            brush_dir=str(_PT_BRUSH_DIR),
            device="cpu",
        )
    return _PT_ENGINE


def _get_line_engine() -> LineVectorPainterEngine:
    global _LINE_ENGINE
    if _LINE_ENGINE is None:
        teed = str(_TEED_ONNX) if _TEED_ONNX.exists() else None
        _LINE_ENGINE = LineVectorPainterEngine(teed_onnx_path=teed)
    return _LINE_ENGINE


def segment_reference_fastsam(
    rgb: np.ndarray,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.55,
    max_masks: int = 14,
    preview_path: str | None = None,
) -> dict[str, Any]:
    """Run FastSAM-s.onnx on an RGB image to extract semantic object masks for layered painting."""
    sess = _get_fastsam()
    orig_h, orig_w = rgb.shape[:2]
    target = 640
    scale = min(target / orig_w, target / orig_h)
    nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (target - nw) // 2
    pad_h = (target - nh) // 2
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized

    inp = canvas.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
    out0, out1 = sess.run(None, {"images": inp})
    # out0: (1, 37, 8400), out1: (1, 32, 160, 160)
    preds = out0[0].T  # (8400, 37)
    scores = preds[:, 4]
    keep = scores >= conf_thresh
    preds = preds[keep]
    scores = scores[keep]

    segments: list[dict[str, Any]] = []
    if len(preds) > 0:
        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        boxes_xywh = np.stack([x1, y1, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_thresh, iou_thresh)
        if len(indices) > 0:
            idxs = [int(i[0] if isinstance(i, (list, tuple, np.ndarray)) else i) for i in indices]
            idxs.sort(key=lambda i: -float(scores[i]))
            idxs = idxs[:max_masks]

            protos = out1[0]  # (32, 160, 160)
            mh, mw = protos.shape[1], protos.shape[2]
            protos_flat = protos.reshape(32, -1)

            for seg_id, idx in enumerate(idxs):
                coeff = preds[idx, 5:]  # (32,)
                mask_logits = (coeff @ protos_flat).reshape(mh, mw)
                mask_prob = 1.0 / (1.0 + np.exp(-np.clip(mask_logits, -30.0, 30.0)))
                mask_640 = cv2.resize(mask_prob.astype(np.float32), (target, target), interpolation=cv2.INTER_LINEAR)
                # Crop box in 640 space
                bx1 = max(0, int(math.floor(x1[idx])))
                by1 = max(0, int(math.floor(y1[idx])))
                bx2 = min(target, int(math.ceil(x1[idx] + bw[idx])))
                by2 = min(target, int(math.ceil(y1[idx] + bh[idx])))
                box_mask = np.zeros_like(mask_640)
                box_mask[by1:by2, bx1:bx2] = mask_640[by1:by2, bx1:bx2]
                # Unpad & resize back to original
                unpadded = box_mask[pad_h : pad_h + nh, pad_w : pad_w + nw]
                full_mask = cv2.resize(unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 0.5
                area = int(np.sum(full_mask))
                area_ratio = area / max(1, orig_w * orig_h)
                if area_ratio < 0.004 or area_ratio > 0.92:
                    continue
                ys, xs = np.where(full_mask)
                segments.append({
                    "id": len(segments),
                    "score": round(float(scores[idx]), 3),
                    "area_ratio": round(area_ratio, 4),
                    "center": [round(float(np.mean(xs)) / orig_w, 3), round(float(np.mean(ys)) / orig_h, 3)],
                    "bbox": [
                        round(float(np.min(xs)) / orig_w, 3),
                        round(float(np.min(ys)) / orig_h, 3),
                        round(float(np.max(xs)) / orig_w, 3),
                        round(float(np.max(ys)) / orig_h, 3),
                    ],
                    "mask": full_mask,
                })

    if preview_path:
        vis = (rgb.astype(np.float32) * 0.50).astype(np.uint8)
        rng = random.Random(42)
        for seg in segments:
            col = np.array([rng.randint(80, 255), rng.randint(80, 255), rng.randint(80, 255)], dtype=np.float32)
            m = seg["mask"]
            vis[m] = np.clip(vis[m].astype(np.float32) * 0.55 + col * 0.45, 0, 255).astype(np.uint8)
        pil_vis = Image.fromarray(vis, mode="RGB")
        draw = ImageDraw.Draw(pil_vis)
        for seg in segments:
            cx_px = int(seg["center"][0] * orig_w)
            cy_px = int(seg["center"][1] * orig_h)
            label = f"#{seg['id']} ({seg['area_ratio']:.2f})"
            draw.rectangle([(cx_px - 2, cy_px - 2), (cx_px + 72, cy_px + 13)], fill=(15, 15, 20))
            draw.text((cx_px + 1, cy_px), label, fill=(255, 235, 120))
        Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
        pil_vis.save(preview_path)

    return {
        "width": orig_w,
        "height": orig_h,
        "segments": [
            {k: v for k, v in s.items() if k != "mask"} for s in segments
        ],
        "_masks": [s["mask"] for s in segments],
        "preview_path": preview_path,
    }


def _pt_event_to_libmypaint_stroke(
    ev: Any,
    canvas_w: int,
    canvas_h: int,
    rng: random.Random,
    size_scale: float,
    opacity: float,
) -> dict[str, Any]:
    """Convert a PaintTransformer StrokeEvent into a curved libmypaint brushstroke."""
    w_norm = max(0.008, float(ev.w))
    h_norm = max(0.008, float(ev.h))
    if w_norm >= h_norm:
        major, minor = w_norm, h_norm
        ang = float(ev.theta)
    else:
        major, minor = h_norm, w_norm
        ang = float(ev.theta) + math.pi * 0.5

    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    half_len = max(0.008, min(0.18, major * 0.52))
    bow = half_len * rng.uniform(-0.22, 0.22)

    p0 = [ev.x - ux * half_len, ev.y - uy * half_len, rng.uniform(0.48, 0.78)]
    pm = [ev.x + nx * bow, ev.y + ny * bow, rng.uniform(0.75, 1.0)]
    p1 = [ev.x + ux * half_len, ev.y + uy * half_len, rng.uniform(0.35, 0.65)]

    size_px = max(2.2, min(90.0, minor * min(canvas_w, canvas_h) * size_scale))
    return {
        "points": [p0, pm, p1],
        "color": [int(ev.color[0]), int(ev.color[1]), int(ev.color[2])],
        "size_px": round(size_px, 2),
        "opacity": round(max(0.20, min(1.0, opacity * rng.uniform(0.82, 1.08))), 3),
        "organic": 0.35,
    }


def paint_layered_oil_underpainting(
    canvas: Any,
    ref_path: str,
    fg_ids: list[int] | None = None,
    mid_ids: list[int] | None = None,
    max_layers: int = 4,
    max_size: int = 512,
    bg_brush: str = "blend_paint",
    mid_brush: str = "impressionism",
    fg_brush: str = "dry_brush",
    seed: int = 2026,
) -> dict[str, Any]:
    """Run FastSAM semantic layering + Paint Transformer -> render onto libmypaint with aerial perspective."""
    if canvas._ref_rgb is None:
        raise ValueError("No reference image loaded. Call `reference` first.")

    seg_res = segment_reference_fastsam(canvas._ref_rgb)
    masks: list[np.ndarray] = seg_res["_masks"]
    segs = seg_res["segments"]
    hh, ww = canvas.height, canvas.width

    # Auto-assign fg / mid if not explicitly given
    if fg_ids is None and mid_ids is None and len(segs) > 0:
        fg_ids = []
        mid_ids = []
        for s in segs:
            cx, cy = s["center"]
            dist_center = math.hypot(cx - 0.5, cy - 0.5)
            if s["area_ratio"] <= 0.22 and dist_center < 0.38:
                fg_ids.append(s["id"])
            else:
                mid_ids.append(s["id"])

    fg_mask = np.zeros((hh, ww), dtype=bool)
    for idx in (fg_ids or []):
        if 0 <= idx < len(masks):
            fg_mask |= masks[idx]

    mid_mask = np.zeros((hh, ww), dtype=bool)
    for idx in (mid_ids or []):
        if 0 <= idx < len(masks):
            mid_mask |= masks[idx]

    pt = _get_pt_engine()
    events = pt.generate_strokes(ref_path, max_size=max_size, max_layers=max_layers)

    rng = random.Random(seed)
    bg_strokes: list[dict[str, Any]] = []
    mid_strokes: list[dict[str, Any]] = []
    fg_strokes: list[dict[str, Any]] = []

    for ev in events:
        px = max(0, min(ww - 1, int(round(ev.x * ww))))
        py = max(0, min(hh - 1, int(round(ev.y * hh))))
        if fg_mask[py, px]:
            fg_strokes.append(_pt_event_to_libmypaint_stroke(ev, ww, hh, rng, size_scale=0.82, opacity=0.90))
        elif mid_mask[py, px]:
            mid_strokes.append(_pt_event_to_libmypaint_stroke(ev, ww, hh, rng, size_scale=0.92, opacity=0.82))
        else:
            bg_strokes.append(_pt_event_to_libmypaint_stroke(ev, ww, hh, rng, size_scale=1.15, opacity=0.68))

    # Ensure layers exist in back-to-front order (below construction if present)
    for lname in ("far_bg", "midground", "foreground"):
        if canvas._find_idx(lname) < 0:
            below = "construction" if canvas._find_idx("construction") >= 0 else None
            canvas.create_layer(lname, below_layer=below)

    counts = {"far_bg": 0, "midground": 0, "foreground": 0}
    if bg_strokes:
        counts["far_bg"] = canvas.draw_brush_strokes(
            layer="far_bg",
            stage="blockin",
            brush_type=bg_brush,
            strokes=bg_strokes,
            note=f"远景柔边铺底 ({len(bg_strokes)} 笔)",
            capture_every=max(40, len(bg_strokes) // 4),
        )
    if mid_strokes:
        counts["midground"] = canvas.draw_brush_strokes(
            layer="midground",
            stage="blockin",
            brush_type=mid_brush,
            strokes=mid_strokes,
            note=f"中景块面塑形 ({len(mid_strokes)} 笔)",
            capture_every=max(40, len(mid_strokes) // 4),
        )
    if fg_strokes:
        counts["foreground"] = canvas.draw_brush_strokes(
            layer="foreground",
            stage="detail",
            brush_type=fg_brush,
            strokes=fg_strokes,
            note=f"前景主体笔触 ({len(fg_strokes)} 笔)",
            capture_every=max(40, len(fg_strokes) // 4),
        )

    return {
        "total_strokes": sum(counts.values()),
        "layer_counts": counts,
        "fg_ids": fg_ids or [],
        "mid_ids": mid_ids or [],
        "segments_count": len(segs),
    }


def paint_pt_region(
    canvas: Any,
    ref_path: str,
    layer: str = "midground",
    stage: str = "blockin",
    brush_type: str = "dry_brush",
    max_layers: int = 4,
    max_size: int = 512,
    bbox: list[float] | None = None,
    mask_id: int | None = None,
    max_strokes: int = 800,
    size_scale: float = 0.85,
    opacity: float = 0.85,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Paint Transformer on the reference and paint filtered strokes onto a single layer/bbox/mask."""
    if canvas._ref_rgb is None:
        raise ValueError("No reference image loaded. Call `reference` first.")

    hh, ww = canvas.height, canvas.width
    seg_mask: np.ndarray | None = None
    if mask_id is not None:
        seg_res = segment_reference_fastsam(canvas._ref_rgb)
        masks: list[np.ndarray] = seg_res["_masks"]
        if 0 <= mask_id < len(masks):
            seg_mask = masks[mask_id]
        else:
            raise ValueError(f"mask_id {mask_id} out of range (0..{len(masks)-1})")

    bx0, by0, bx1, by1 = (0.0, 0.0, 1.0, 1.0)
    if bbox is not None and len(bbox) == 4:
        bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    pt = _get_pt_engine()
    events = pt.generate_strokes(ref_path, max_size=max_size, max_layers=max_layers)

    rng = random.Random(seed)
    strokes: list[dict[str, Any]] = []
    for ev in events:
        if not (bx0 <= ev.x <= bx1 and by0 <= ev.y <= by1):
            continue
        if seg_mask is not None:
            px = max(0, min(ww - 1, int(round(ev.x * ww))))
            py = max(0, min(hh - 1, int(round(ev.y * hh))))
            if not seg_mask[py, px]:
                continue
        strokes.append(_pt_event_to_libmypaint_stroke(ev, ww, hh, rng, size_scale=size_scale, opacity=opacity))
        if len(strokes) >= max_strokes:
            break

    if canvas._find_idx(layer) < 0:
        below = "construction" if canvas._find_idx("construction") >= 0 else None
        canvas.create_layer(layer, below_layer=below)

    drawn = 0
    if strokes:
        drawn = canvas.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            note=f"PaintTransformer 局部绘制 {layer} ({len(strokes)} 笔)",
            capture_every=max(40, len(strokes) // 4),
        )
    return {
        "layer": layer,
        "brush_type": brush_type,
        "strokes_drawn": drawn,
        "total_candidates": len(events),
    }


def _bezier_to_polyline(
    x0: float, y0: float, cx: float, cy: float, x1: float, y1: float, ww: int, hh: int
) -> list[list[float]]:
    """Sample a quadratic Bezier in normalized coords into a 4-point pixel polyline."""
    pts: list[list[float]] = []
    for t in (0.0, 0.333, 0.667, 1.0):
        mt = 1.0 - t
        px = (mt * mt * x0 + 2.0 * mt * t * cx + t * t * x1) * ww
        py = (mt * mt * y0 + 2.0 * mt * t * cy + t * t * y1) * hh
        pts.append([round(float(px), 2), round(float(py), 2)])
    return pts


def sketch_underdrawing(
    canvas: Any,
    ref_path: str,
    layer: str = "pencil_sketch",
    brush_type: str = "pencil",
    opacity: float = 0.72,
    max_strokes: int = 800,
    detail_level: int = 5,
    extractor: str = "auto",
    paper_style: str = "watercolor",
    seed: int = 2026,
) -> dict[str, Any]:
    """Extract clean structural contours with LineVector and draw a faint 2B pencil underdrawing."""
    if canvas._ref_rgb is None:
        raise ValueError("No reference image loaded. Call `reference` first.")

    if paper_style == "watercolor":
        canvas.set_paper_style("watercolor", grain=0.45, bg_color=(250, 247, 240))

    hh, ww = canvas.height, canvas.width
    le = _get_line_engine()
    events = le.generate_strokes(ref_path, max_size=640, max_layers=detail_level, extractor=extractor)

    rng = random.Random(seed)
    pencil_strokes: list[dict[str, Any]] = []
    for ev in events:
        if ev.primitive != "bezier" or ev.bezier is None:
            continue
        x0, y0, cx, cy, x1, y1 = ev.bezier
        is_focal = ev.stage == "sketch"
        base_op = opacity if is_focal else opacity * 0.72
        # Graphite color on multiply layer so delicate lines remain visible through watercolor washes
        col = [64, 60, 56] if is_focal else [92, 88, 84]
        size_px = max(1.4, min(2.6, float(ev.w) * ww * (0.95 if is_focal else 0.72)))
        pencil_strokes.append({
            "bezier": {
                "x0": round(float(x0), 5),
                "y0": round(float(y0), 5),
                "cx": round(float(cx), 5),
                "cy": round(float(cy), 5),
                "x1": round(float(x1), 5),
                "y1": round(float(y1), 5),
            },
            "color": col,
            "size_px": round(size_px, 2),
            "opacity": round(max(0.25, min(0.95, base_op * rng.uniform(0.88, 1.12))), 3),
        })
        if len(pencil_strokes) >= max_strokes:
            break

    if canvas._find_idx(layer) < 0:
        below = "construction" if canvas._find_idx("construction") >= 0 else None
        canvas.create_layer(layer, mix_mode="multiply", opacity=0.45, below_layer=below)

    drawn = 0
    if pencil_strokes:
        drawn = canvas.draw_brush_strokes(
            layer=layer,
            stage="sketch",
            brush_type=brush_type,
            strokes=pencil_strokes,
            note=f"2B 铅笔轻描起型 ({len(pencil_strokes)} 笔)",
            capture_every=max(60, len(pencil_strokes) // 3),
        )

    return {
        "layer": layer,
        "brush_type": brush_type,
        "strokes_drawn": drawn,
        "paper_style": canvas.paper_style,
    }


def _boost_watercolor_rgb(color: tuple[int, int, int], sat_boost: float = 1.14) -> list[int]:
    """Subtle saturation lift so transparent watercolor layering stays luminous rather than muddy."""
    r, g, b = float(color[0]), float(color[1]), float(color[2])
    mean = (r + g + b) / 3.0
    nr = int(max(0, min(255, round(mean + (r - mean) * sat_boost))))
    ng = int(max(0, min(255, round(mean + (g - mean) * sat_boost))))
    nb = int(max(0, min(255, round(mean + (b - mean) * sat_boost))))
    return [nr, ng, nb]


def paint_watercolor_wash(
    canvas: Any,
    ref_path: str,
    fg_ids: list[int] | None = None,
    mid_ids: list[int] | None = None,
    max_layers: int = 5,
    max_size: int = 512,
    wash_brush: str = "blend_paint",
    highlight_thresh: float = 0.88,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paint translucent watercolor washes light-to-dark, preserving paper whites for highlights."""
    if canvas._ref_rgb is None:
        raise ValueError("No reference image loaded. Call `reference` first.")

    if canvas.paper_style != "watercolor":
        canvas.set_paper_style("watercolor", grain=0.45, bg_color=(250, 247, 240))

    hh, ww = canvas.height, canvas.width
    seg_res = segment_reference_fastsam(canvas._ref_rgb)
    masks: list[np.ndarray] = seg_res["_masks"]
    segs = seg_res["segments"]

    fg_mask = np.zeros((hh, ww), dtype=bool)
    for idx in (fg_ids or []):
        if 0 <= idx < len(masks):
            fg_mask |= masks[idx]

    mid_mask = np.zeros((hh, ww), dtype=bool)
    for idx in (mid_ids or []):
        if 0 <= idx < len(masks):
            mid_mask |= masks[idx]

    pt = _get_pt_engine()
    events = pt.generate_strokes(ref_path, max_size=max_size, max_layers=max_layers)

    rng = random.Random(seed)
    buckets: dict[str, list[tuple[float, dict[str, Any]]]] = {
        "far_bg": [],
        "midground": [],
        "foreground": [],
    }
    skipped_highlights = 0

    for ev in events:
        r, g, b = ev.color
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        # Preserve paper white for highlights
        if lum >= highlight_thresh:
            skipped_highlights += 1
            continue

        px = max(0, min(ww - 1, int(round(ev.x * ww))))
        py = max(0, min(hh - 1, int(round(ev.y * hh))))

        # Translucent watercolor glaze: lighter washes more dilute, darker accents richer
        dilute_op = 0.45 + (1.0 - lum) * 0.45
        if fg_mask[py, px]:
            tier = "foreground"
            stroke = _pt_event_to_libmypaint_stroke(
                ev, ww, hh, rng, size_scale=0.85, opacity=min(0.88, dilute_op * 1.15)
            )
        elif mid_mask[py, px]:
            tier = "midground"
            stroke = _pt_event_to_libmypaint_stroke(
                ev, ww, hh, rng, size_scale=1.02, opacity=min(0.76, dilute_op)
            )
        else:
            tier = "far_bg"
            stroke = _pt_event_to_libmypaint_stroke(
                ev, ww, hh, rng, size_scale=1.18, opacity=min(0.62, dilute_op * 0.88)
            )

        stroke["color"] = _boost_watercolor_rgb(ev.color, sat_boost=1.25)
        buckets[tier].append((lum, stroke))

    # Real watercolor order: light-to-dark within each spatial tier
    for tier in buckets:
        buckets[tier].sort(key=lambda item: -item[0])

    # Place wash layers below pencil_sketch (if present) or construction so multiply pencil stays crisp
    below_target = (
        "pencil_sketch"
        if canvas._find_idx("pencil_sketch") >= 0
        else ("construction" if canvas._find_idx("construction") >= 0 else None)
    )
    for lname in ("far_bg", "midground", "foreground"):
        if canvas._find_idx(lname) < 0:
            canvas.create_layer(lname, below_layer=below_target)

    counts = {"far_bg": 0, "midground": 0, "foreground": 0}
    notes = {
        "far_bg": "远景淡彩水洗",
        "midground": "中景透明叠色",
        "foreground": "前景主体水彩晕染",
    }
    stages = {"far_bg": "blockin", "midground": "blockin", "foreground": "detail"}
    tier_brushes = {
        "far_bg": wash_brush,
        "midground": wash_brush,
        "foreground": wash_brush,
    }
    for lname in ("far_bg", "midground", "foreground"):
        items = [st for _, st in buckets[lname]]
        if items:
            counts[lname] = canvas.draw_brush_strokes(
                layer=lname,
                stage=stages[lname],
                brush_type=tier_brushes[lname],
                strokes=items,
                note=f"{notes[lname]} ({len(items)} 笔)",
                capture_every=max(40, len(items) // 4),
            )

    return {
        "total_strokes": sum(counts.values()),
        "skipped_highlights": skipped_highlights,
        "layer_counts": counts,
        "fg_ids": fg_ids or [],
        "mid_ids": mid_ids or [],
        "segments_count": len(segs),
    }
