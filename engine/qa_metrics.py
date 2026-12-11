"""Local, zero-API-cost CV quality metrics and QA trajectory logging for Hydrogen Brush."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


from engine.style_loader import get_qa_profile, get_style_config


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

    metrics["qa_score"] = round(max(0.0, min(100.0, score)), 1)
    metrics["warnings"] = warnings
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
