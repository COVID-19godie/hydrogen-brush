"""Local, zero-API-cost CV quality metrics and QA trajectory logging for Hydrogen Brush."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


from engine.detail_scorer import compute_detail_score
from engine.style_loader import get_qa_profile, get_style_config


QA_GROUPS = ("tone", "color", "structure", "detail", "containment")
# warning code (text before ':') -> group. Unknown codes fall into "tone".
_WARNING_GROUP = {
    "low_contrast_flat": "tone",
    "mostly_blank_or_washed": "tone",
    "oversaturated_clipping": "color",
    "high_saturation_for_ink": "color",
    "hue_drift_from_ref": "color",
    "low_ref_alignment": "structure",
    "low_detail_density": "detail",
    "selection_bleed": "containment",
}


def _hue_hist(rgb: np.ndarray, bins: int = 36) -> np.ndarray | None:
    """Saturation*value weighted hue histogram of the colourful pixels (None if the image is ~achromatic)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0].astype(np.float32) * 2.0  # 0..360
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    m = (sat > 40) & (val > 40)
    if int(m.sum()) < 0.002 * m.size:
        return None
    w = (sat[m] / 255.0) * (val[m] / 255.0)
    hist, _ = np.histogram(h[m], bins=bins, range=(0.0, 360.0), weights=w)
    padded = np.pad(hist.astype(np.float32), 2, mode="wrap")
    kernel = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float32)
    hist = np.convolve(padded, kernel, mode="valid")
    tot = float(hist.sum())
    return hist / tot if tot > 0 else None


def hue_similarity(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float | None:
    """Histogram intersection (0..1) of hue distributions; None when either image has no colour."""
    ha, hb = _hue_hist(a_rgb), _hue_hist(b_rgb)
    if ha is None or hb is None:
        return None
    return float(np.minimum(ha, hb).sum())


def palette_hue_adherence(rgb: np.ndarray, palette: dict[str, Any], tol_deg: float = 18.0) -> float | None:
    """Share of the canvas's colourful pixels whose hue is within tol_deg of a style-palette hue."""
    pal_h: list[float] = []
    for c in palette.values():
        if not (isinstance(c, (list, tuple)) and len(c) >= 3):
            continue
        hh, ss, vv = cv2.cvtColor(np.array([[c[:3]]], dtype=np.uint8), cv2.COLOR_RGB2HSV)[0, 0]
        if ss > 40 and vv > 40:
            pal_h.append(float(hh) * 2.0)
    if not pal_h:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40)
    if int(m.sum()) < 0.002 * m.size:
        return None
    h = hsv[:, :, 0][m].astype(np.float32) * 2.0
    d = np.abs(h[:, None] - np.array(pal_h, dtype=np.float32)[None, :])
    d = np.minimum(d, 360.0 - d).min(axis=1)
    return float(np.mean(d <= tol_deg))


def group_qa(metrics: dict[str, Any], warnings: list[str]) -> dict[str, dict[str, Any]]:
    """Split flat QA output into tone / color / structure / containment buckets (flat keys stay for compat)."""
    keys = {
        "tone": ["luma_p05", "luma_p50", "luma_p95", "dynamic_range", "luma_std", "value_ratios"],
        "color": ["sat_mean", "sat_p90", "oversaturated_ratio", "ref_hue_similarity", "palette_hue_adherence"],
        "structure": ["edge_energy", "ref_edge_alignment"],
        "detail": ["detail_score", "min_detail_score", "detail_scorer", "detail_metrics", "under_detailed_regions"],
        "containment": ["outside_selection_ratio"],
    }
    groups: dict[str, dict[str, Any]] = {
        g: {"metrics": {k: metrics[k] for k in ks if k in metrics}, "warnings": []} for g, ks in keys.items()
    }
    for w in warnings:
        groups[_WARNING_GROUP.get(w.split(":", 1)[0].strip(), "tone")]["warnings"].append(w)
    for g in groups.values():
        g["status"] = "warn" if g["warnings"] else "ok"
    return groups


def compute_canvas_qa(
    canvas_rgb: np.ndarray,
    ref_rgb: np.ndarray | None = None,
    selection_mask: np.ndarray | None = None,
    paint_alpha: np.ndarray | None = None,
    style: str | None = None,
) -> dict[str, Any]:
    """Compute deterministic, style-aware CV quality metrics on an RGB uint8 canvas image."""
    if canvas_rgb.ndim != 3 or canvas_rgb.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {canvas_rgb.shape}")

    profile = get_qa_profile(style)
    has_style_profile = get_style_config(style) is not None
    rgb = canvas_rgb[:, :, :3].astype(np.uint8, copy=False)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    p05, p50, p95 = np.percentile(gray, [5, 50, 95]).tolist()
    dynamic_range = float(p95 - p05)
    luma_std = float(np.std(gray))

    total_px = float(gray.size) or 1.0
    dark_ratio = float(np.sum(gray < 65.0) / total_px)
    mid_ratio = float(np.sum((gray >= 65.0) & (gray <= 195.0)) / total_px)
    light_ratio = float(np.sum(gray > 195.0) / total_px)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    sat_mean = float(np.mean(sat))
    sat_p90 = float(np.percentile(sat, 90))
    oversat_ratio = float(np.sum((sat > 235.0) & (val > 220.0)) / total_px)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    edge_energy = float(np.var(lap))

    warnings: list[str] = []
    if dynamic_range < profile["min_dynamic_range"] or luma_std < profile["min_luma_std"]:
        warnings.append("low_contrast_flat: 明暗动态范围偏窄，建议拉开受光与背光层次")
    if dark_ratio < profile["min_dark_ratio"] and light_ratio > profile["max_light_ratio"]:
        warnings.append("mostly_blank_or_washed: 画面大面积偏亮/留白，重色锚点不足")
    if oversat_ratio > profile["max_oversat_ratio"]:
        warnings.append("oversaturated_clipping: 高饱和高亮度像素占比过高，注意色彩克制")
    if "max_sat_mean" in profile and sat_mean > profile["max_sat_mean"]:
        warnings.append("high_saturation_for_ink: 国风墨韵整体饱和度偏高，建议以墨色为主、仅局部点彩")

    metrics: dict[str, Any] = {
        "style_profile": style if has_style_profile else "default",
        "luma_p05": round(p05, 1),
        "luma_p50": round(p50, 1),
        "luma_p95": round(p95, 1),
        "dynamic_range": round(dynamic_range, 1),
        "luma_std": round(luma_std, 1),
        "value_ratios": {
            "dark": round(dark_ratio, 3),
            "mid": round(mid_ratio, 3),
            "light": round(light_ratio, 3),
        },
        "sat_mean": round(sat_mean, 1),
        "sat_p90": round(sat_p90, 1),
        "oversaturated_ratio": round(oversat_ratio, 4),
        "edge_energy": round(edge_energy, 1),
    }

    score = 70.0
    score += min(15.0, max(0.0, (dynamic_range - (profile["min_dynamic_range"] - 15.0)) * 0.15))
    score += min(10.0, max(0.0, (luma_std - (profile["min_luma_std"] - 4.0)) * 0.25))
    if oversat_ratio > profile["max_oversat_ratio"]:
        score -= min(15.0, (oversat_ratio - profile["max_oversat_ratio"]) * 80.0)

    if ref_rgb is not None:
        ref_resized = cv2.resize(
            ref_rgb[:, :, :3],
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        ref_gray = cv2.cvtColor(ref_resized, cv2.COLOR_RGB2GRAY)
        c_edges = cv2.Canny(gray.astype(np.uint8), 60, 160) > 0
        r_edges = cv2.Canny(ref_gray, 60, 160) > 0
        # Dilate by 2px so slight artistic brush offset counts as aligned
        kernel = np.ones((5, 5), np.uint8)
        c_dil = cv2.dilate(c_edges.astype(np.uint8), kernel, iterations=1) > 0
        r_denom = float(np.sum(r_edges))
        if r_denom > 0:
            ref_align = float(np.sum(r_edges & c_dil) / r_denom)
            metrics["ref_edge_alignment"] = round(ref_align, 3)
            score += min(5.0, ref_align * 5.0)
            if ref_align < 0.20:
                warnings.append("low_ref_alignment: 画面边缘与参考图结构对齐度偏低")

    if ref_rgb is not None:
        ref_small = cv2.resize(ref_rgb[:, :, :3], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
        hs = hue_similarity(rgb, ref_small)
        if hs is not None:
            metrics["ref_hue_similarity"] = round(hs, 3)
            if hs < 0.30:
                warnings.append("hue_drift_from_ref: 画面主色相与参考图差异较大，检查是否偏色")
                score -= min(8.0, (0.30 - hs) * 30.0)
    pal = (get_style_config(style) or {}).get("palette") if has_style_profile else None
    if isinstance(pal, dict):
        pa = palette_hue_adherence(rgb, pal)
        if pa is not None:
            metrics["palette_hue_adherence"] = round(pa, 3)  # informational only, no penalty

    if selection_mask is not None and paint_alpha is not None:
        mask_2d = selection_mask[:, :, 0] if selection_mask.ndim == 3 else selection_mask
        alpha_2d = paint_alpha[:, :, 0] if paint_alpha.ndim == 3 else paint_alpha
        painted = alpha_2d > 0.05
        painted_total = float(np.sum(painted))
        if painted_total > 0:
            outside = float(np.sum(painted & (mask_2d <= 0.05))) / painted_total
            metrics["outside_selection_ratio"] = round(outside, 4)
            if outside > 0.05:
                warnings.append("selection_bleed: 存在选区外溢笔触")
                score -= min(15.0, outside * 60.0)

    detail_res = compute_detail_score(rgb, ref_rgb=ref_rgb, paint_alpha=paint_alpha)
    detail_score = float(detail_res["detail_score"])
    min_detail_key = "min_detail_score_copy" if ref_rgb is not None else "min_detail_score_original"
    min_detail_score = float(profile.get(min_detail_key, 58.0 if ref_rgb is not None else 50.0))
    metrics["detail_score"] = detail_score
    metrics["min_detail_score"] = round(min_detail_score, 1)
    metrics["detail_scorer"] = detail_res["detail_scorer"]
    metrics["detail_metrics"] = detail_res["detail_metrics"]
    metrics["under_detailed_regions"] = detail_res["under_detailed_regions"]
    if detail_score < min_detail_score:
        warnings.append(
            f"low_detail_density: 画面局部细节与边缘丰富度不足 (detail_score={detail_score:.1f} < {min_detail_score:.1f})，建议对欠细化区域继续刻画"
        )

    # Blend tone/structure/color score with detail_score so coarse block-ins cannot score 90+
    base_qa = max(0.0, min(100.0, score))
    blended_qa = 0.65 * base_qa + 0.35 * detail_score
    metrics["qa_score"] = round(max(0.0, min(100.0, blended_qa)), 1)
    metrics["warnings"] = warnings
    metrics["qa_groups"] = group_qa(metrics, warnings)
    return metrics


def mask_to_norm_bbox(mask: np.ndarray, pad: float = 0.08) -> tuple[float, float, float, float] | None:
    """Compute a padded normalized [0..1] bounding box (x0, y0, x1, y1) from a 2D/3D mask."""
    m = mask[:, :, 0] if mask.ndim == 3 else mask
    ys, xs = np.where(m > 0.1)
    if xs.size == 0 or ys.size == 0:
        return None
    h, w = m.shape[:2]
    x0 = max(0.0, float(xs.min()) / w - pad)
    y0 = max(0.0, float(ys.min()) / h - pad)
    x1 = min(1.0, float(xs.max() + 1) / w + pad)
    y1 = min(1.0, float(ys.max() + 1) / h + pad)
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def append_qa_history(out_dir: Path, entry: dict[str, Any]) -> Path:
    """Append a structured QA event to sessions/<id>/qa_history.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "qa_history.jsonl"
    record = {"wall_ts": round(time.time(), 3), **entry}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path
