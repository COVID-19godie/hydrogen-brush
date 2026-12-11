"""Hybrid AI segmentation helper for `analyze_reference()` (SAM 2.1 Tiny primary + FastSAM-s fallback)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

_LOG = logging.getLogger(__name__)
_SAM2_GEN: Any = None
_SAM2_PRED: Any = None
_SAM2_FAILED: bool = False
_EMBED_KEY: tuple[Any, ...] | None = None


def _pick_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _get_sam2_generator() -> Any:
    global _SAM2_GEN, _SAM2_FAILED
    if _SAM2_FAILED:
        return None
    if _SAM2_GEN is not None:
        return _SAM2_GEN
    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        device = _pick_device()
        _SAM2_GEN = SAM2AutomaticMaskGenerator.from_pretrained(
            "facebook/sam2.1-hiera-tiny",
            device=device,
            points_per_side=16,
            points_per_batch=128,
            pred_iou_thresh=0.68,
            stability_score_thresh=0.78,
            min_mask_region_area=0,
        )
        return _SAM2_GEN
    except Exception as exc:
        _LOG.warning("SAM 2.1 Tiny unavailable (%s); falling back to FastSAM-s.onnx", exc)
        _SAM2_FAILED = True
        return None


def extract_semantic_masks(rgb: np.ndarray, max_area_ratio: float = 0.35) -> list[np.ndarray]:
    """Return boolean (H, W) semantic instance masks sorted by area descending."""
    hh, ww = rgb.shape[:2]
    total_px = float(max(1, hh * ww))

    gen = _get_sam2_generator()
    if gen is not None:
        try:
            raw = gen.generate(rgb)
            masks: list[tuple[int, np.ndarray]] = []
            for item in raw:
                seg = item.get("segmentation")
                if seg is None:
                    continue
                area = int(item.get("area") or int(np.sum(seg)))
                if area / total_px > max_area_ratio:
                    continue
                masks.append((area, seg.astype(bool)))
            masks.sort(key=lambda x: -x[0])
            return [m for _, m in masks]
        except Exception as exc:
            _LOG.warning("SAM 2.1 inference failed (%s); falling back to FastSAM-s.onnx", exc)

    # Zero-dependency local ONNX fallback
    try:
        from engine.hybrid_painter import segment_reference_fastsam

        res = segment_reference_fastsam(rgb, conf_thresh=0.30, iou_thresh=0.55, max_masks=24)
        out: list[np.ndarray] = []
        for m in res.get("_masks", []):
            bm = m > 0.5
            if float(np.sum(bm)) / total_px <= max_area_ratio:
                out.append(bm)
        out.sort(key=lambda x: -int(np.sum(x)))
        return out
    except Exception as exc:
        _LOG.warning("FastSAM-s fallback failed (%s); skipping AI segmentation pass", exc)
        return []


def _get_sam2_predictor() -> Any:
    global _SAM2_PRED, _SAM2_FAILED
    if _SAM2_FAILED:
        return None
    if _SAM2_PRED is not None:
        return _SAM2_PRED
    if _SAM2_GEN is not None and hasattr(_SAM2_GEN, "predictor"):
        _SAM2_PRED = _SAM2_GEN.predictor
        return _SAM2_PRED
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        _SAM2_PRED = SAM2ImagePredictor.from_pretrained(
            "facebook/sam2.1-hiera-tiny",
            device=_pick_device(),
        )
        return _SAM2_PRED
    except Exception as exc:
        _LOG.warning("SAM 2.1 predictor unavailable (%s); using FastSAM/flood fallback", exc)
        return None


def predict_point_mask(
    rgb: np.ndarray,
    fg_points: list[tuple[int, int]],
    bg_points: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, float]:
    """Predict a boolean (H, W) mask from pixel foreground/background click prompts."""
    global _EMBED_KEY
    hh, ww = rgb.shape[:2]
    pred = _get_sam2_predictor()
    if pred is not None and fg_points:
        try:
            key = (rgb.shape, int(rgb[0, 0].sum()), int(rgb[hh // 2, ww // 2].sum()), int(rgb[-1, -1].sum()))
            if _EMBED_KEY != key:
                pred.set_image(rgb)
                _EMBED_KEY = key
            coords = list(fg_points) + (list(bg_points) if bg_points else [])
            labels = [1] * len(fg_points) + ([0] * len(bg_points) if bg_points else [])
            masks, scores, _ = pred.predict(
                point_coords=np.array(coords, dtype=np.float32),
                point_labels=np.array(labels, dtype=np.int32),
                multimask_output=True,
            )
            # Pick highest-scoring mask that doesn't swallow the entire canvas (>45%)
            order = np.argsort(-scores)
            for idx in order:
                m = masks[int(idx)] > 0
                if float(np.sum(m)) / max(1, hh * ww) <= 0.45:
                    return m, float(scores[int(idx)])
            best = int(order[0])
            return masks[best] > 0, float(scores[best])
        except Exception as exc:
            _LOG.warning("SAM 2.1 point predict failed (%s); falling back to FastSAM/flood", exc)

    # Fallback: FastSAM mask containing first fg_point, else local color floodFill
    px, py = fg_points[0]
    px = max(0, min(ww - 1, int(px)))
    py = max(0, min(hh - 1, int(py)))
    for m in extract_semantic_masks(rgb):
        if m[py, px]:
            return m, 0.5
    flood = np.zeros((hh + 2, ww + 2), np.uint8)
    import cv2

    work = rgb.copy()
    cv2.floodFill(work, flood, (px, py), (0, 0, 0), (18, 18, 18), (18, 18, 18), cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    return flood[1:-1, 1:-1] > 0, 0.3
