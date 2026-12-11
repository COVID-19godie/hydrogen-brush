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


# ---------------------------------------------------------------------------
# 1. Multi-scale Trapped-Ball flatting for lineart (hair strands & folds)
# ---------------------------------------------------------------------------
def trapped_ball_regions(
    rgb: np.ndarray,
    ink_thresh: int = 205,
    min_area: int = 24,
    max_area_ratio: float = 0.38,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract enclosed + leak-resistant regions from lineart without crushing 1-2px hair gaps."""
    import cv2

    hh, ww = rgb.shape[:2]
    total_px = float(max(1, hh * ww))
    gray = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    sealed = (gray < ink_thresh).astype(np.uint8)
    # Seal canvas borders (2px) so edge-cropped silhouettes stay enclosed
    sealed[0:2, :] = 1
    sealed[max(0, hh - 2) :, :] = 1
    sealed[:, 0:2] = 1
    sealed[:, max(0, ww - 2) :] = 1

    interior = sealed == 0
    dist = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 3)

    # Ball radius: large enough to stop leaks through small line gaps, small enough for main shapes
    r_ball = max(3.0, min(8.0, min(hh, ww) / 160.0))
    seeds = (dist >= r_ball).astype(np.uint8)
    n_lbl, lbl_map = cv2.connectedComponents(seeds, connectivity=4)

    # Identify exterior background seed(s) touching near-border or huge (>35%)
    bg_ids: set[int] = set()
    for cid in range(1, n_lbl):
        cm = lbl_map == cid
        area_r = float(np.sum(cm)) / total_px
        if area_r > 0.30:
            bg_ids.add(cid)
            continue
        ys, xs = np.where(cm)
        if len(ys) and ys.min() <= int(r_ball + 4) and (xs.min() <= int(r_ball + 4) or xs.max() >= ww - int(r_ball + 5)) and area_r > 0.10:
            bg_ids.add(cid)

    # Grow each trapped ball outward within interior using marker-controlled watershed
    markers = lbl_map.astype(np.int32)
    markers[~interior] = -1  # ink walls
    if np.any(markers > 0):
        grad_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.watershed(grad_img, markers)

    regions: list[np.ndarray] = []
    claimed = sealed > 0
    for cid in range(1, n_lbl):
        if cid in bg_ids:
            continue
        cm = (markers == cid) & interior
        area = int(np.sum(cm))
        if area < min_area or (area / total_px) > max_area_ratio:
            continue
        regions.append(cm)
        claimed |= cm

    # Fine residual pass: capture narrow 1-2px hair strands & clothing folds untouched by r_ball
    residual = (interior & (~claimed)).astype(np.uint8)
    n_res, res_lbl, res_stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=4)
    for cid in range(1, n_res):
        area = int(res_stats[cid, cv2.CC_STAT_AREA])
        area_r = area / total_px
        if area < min_area or area_r > max_area_ratio:
            continue
        cm = res_lbl == cid
        regions.append(cm)

    regions.sort(key=lambda m: -int(np.sum(m)))
    return sealed > 0, regions


# ---------------------------------------------------------------------------
# 2. Color-region segmentation (SLIC + Lab deltaE merge) for colored refs/photos
# ---------------------------------------------------------------------------
def color_regions(
    rgb: np.ndarray,
    n_segments: int = 90,
    compactness: float = 14.0,
    merge_delta_e: float = 14.0,
    min_area: int = 64,
    max_area_ratio: float = 0.38,
) -> list[np.ndarray]:
    """Segment colored illustrations or photos into coherent color-merged regions."""
    import cv2
    from skimage.segmentation import slic

    hh, ww = rgb.shape[:2]
    total_px = float(max(1, hh * ww))
    img = rgb[:, :, :3].astype(np.uint8, copy=False)
    labels = slic(img, n_segments=n_segments, compactness=compactness, start_label=1, channel_axis=-1)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)

    max_id = int(labels.max())
    if max_id <= 0:
        return []

    means = np.zeros((max_id + 1, 3), dtype=np.float32)
    counts = np.bincount(labels.ravel(), minlength=max_id + 1)
    for ch in range(3):
        sums = np.bincount(labels.ravel(), weights=lab[:, :, ch].ravel(), minlength=max_id + 1)
        means[:, ch] = np.where(counts > 0, sums / np.maximum(1, counts), 0.0)

    parent = list(range(max_id + 1))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Collect adjacent label pairs from horizontal & vertical borders
    pairs_h = np.stack([labels[:, :-1].ravel(), labels[:, 1:].ravel()], axis=1)
    pairs_v = np.stack([labels[:-1, :].ravel(), labels[1:, :].ravel()], axis=1)
    pairs = np.vstack([pairs_h[pairs_h[:, 0] != pairs_h[:, 1]], pairs_v[pairs_v[:, 0] != pairs_v[:, 1]]])
    if len(pairs):
        uniq_pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        for a, b in uniq_pairs:
            a_i, b_i = int(a), int(b)
            de = float(np.linalg.norm(means[a_i] - means[b_i]))
            if de <= merge_delta_e:
                _union(a_i, b_i)

    # Remap merged labels
    lut = np.array([_find(i) for i in range(max_id + 1)], dtype=np.int32)
    merged = lut[labels]

    regions: list[np.ndarray] = []
    for cid in np.unique(merged):
        if cid <= 0:
            continue
        cm = merged == cid
        area = int(np.sum(cm))
        if area < min_area or (area / total_px) > max_area_ratio:
            continue
        regions.append(cm)
    regions.sort(key=lambda m: -int(np.sum(m)))
    return regions


# ---------------------------------------------------------------------------
# 3. ROI zoomed SAM 2.1 point segmentation (for fine hair strands / folds)
# ---------------------------------------------------------------------------
def predict_roi_sam_mask(
    rgb: np.ndarray,
    bbox_norm: tuple[float, float, float, float],
    fg_points_norm: list[tuple[float, float]],
    bg_points_norm: list[tuple[float, float]] | None = None,
    min_roi_dim: int = 512,
) -> tuple[np.ndarray, float]:
    """Crop bbox_norm, upscale to >=min_roi_dim, run SAM2 point prediction, and map back."""
    import cv2

    hh, ww = rgb.shape[:2]
    x0_n, y0_n, x1_n, y1_n = [float(v) for v in bbox_norm]
    x0 = max(0, min(ww - 2, int(round(min(x0_n, x1_n) * ww))))
    x1 = max(x0 + 2, min(ww, int(round(max(x0_n, x1_n) * ww))))
    y0 = max(0, min(hh - 2, int(round(min(y0_n, y1_n) * hh))))
    y1 = max(y0 + 2, min(hh, int(round(max(y0_n, y1_n) * hh))))

    crop = rgb[y0:y1, x0:x1, :3]
    ch, cw = crop.shape[:2]
    scale = max(1.0, float(min_roi_dim) / float(max(1, min(ch, cw))))
    rw, rh = max(2, int(round(cw * scale))), max(2, int(round(ch * scale)))
    crop_up = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_CUBIC) if scale > 1.05 else crop

    def _to_crop(pts: list[tuple[float, float]] | None) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for px_n, py_n in pts or []:
            gx = float(px_n) * ww - x0
            gy = float(py_n) * hh - y0
            cx = max(0, min(rw - 1, int(round(gx * (rw / max(1, cw))))))
            cy = max(0, min(rh - 1, int(round(gy * (rh / max(1, ch))))))
            out.append((cx, cy))
        return out

    fg_c = _to_crop(fg_points_norm)
    bg_c = _to_crop(bg_points_norm)
    crop_mask, score = predict_point_mask(crop_up, fg_c, bg_c or None)
    if scale > 1.05:
        crop_mask = cv2.resize(crop_mask.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR) > 0.5

    full_mask = np.zeros((hh, ww), dtype=bool)
    full_mask[y0:y1, x0:x1] = crop_mask
    return full_mask, float(score)


# ---------------------------------------------------------------------------
# 4. High-precision foreground / hair alpha matting (BiRefNet_lite + fallback)
# ---------------------------------------------------------------------------
_BIREFNET_MODEL: Any = None
_BIREFNET_FAILED: bool = False


def _get_birefnet() -> tuple[Any, str] | None:
    global _BIREFNET_MODEL, _BIREFNET_FAILED
    if _BIREFNET_FAILED:
        return None
    device = _pick_device()
    if _BIREFNET_MODEL is not None:
        return _BIREFNET_MODEL, device
    try:
        from transformers import AutoModelForImageSegmentation

        model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_lite", trust_remote_code=True)
        model.to(device).eval()
        _BIREFNET_MODEL = model
        return _BIREFNET_MODEL, device
    except Exception as exc:
        _LOG.warning("BiRefNet_lite unavailable (%s); falling back to SAM2+GuidedFilter", exc)
        _BIREFNET_FAILED = True
        return None


def _guided_filter(guide_gray: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Fast box-filter guided filter for soft hair-edge alpha refinement."""
    import cv2

    k = (2 * radius + 1, 2 * radius + 1)
    g = guide_gray.astype(np.float32) / 255.0
    p = src.astype(np.float32)
    mean_g = cv2.boxFilter(g, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k)
    corr_gg = cv2.boxFilter(g * g, cv2.CV_32F, k)
    corr_gp = cv2.boxFilter(g * p, cv2.CV_32F, k)
    var_g = corr_gg - mean_g * mean_g
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    return np.clip(mean_a * g + mean_b, 0.0, 1.0)


def predict_fg_matte(rgb: np.ndarray, refine_hair: bool = True) -> tuple[np.ndarray, str]:
    """Return soft float32 (H, W) foreground alpha matte in [0..1] and backend name."""
    import cv2

    hh, ww = rgb.shape[:2]
    img = rgb[:, :, :3].astype(np.uint8, copy=False)
    loaded = _get_birefnet()
    if loaded is not None:
        try:
            import torch
            from PIL import Image
            from torchvision import transforms

            model, device = loaded
            tf = transforms.Compose([
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            inp = tf(Image.fromarray(img)).unsqueeze(0).to(device)
            with torch.no_grad():
                preds = model(inp)[-1].sigmoid().cpu()[0, 0].numpy()
            alpha = cv2.resize(preds.astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR)
            if refine_hair:
                alpha = _guided_filter(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), alpha, radius=4, eps=1e-4)
            return np.clip(alpha, 0.0, 1.0), "birefnet_lite"
        except Exception as exc:
            _LOG.warning("BiRefNet_lite inference failed (%s); falling back to SAM2+GuidedFilter", exc)

    # Fallback: SAM 2.1 center-foreground prompt + corner background prompts + GuidedFilter
    fg = [(ww // 2, hh // 2), (ww // 2, hh // 3)]
    bg = [(4, 4), (ww - 5, 4), (4, hh - 5), (ww - 5, hh - 5)]
    mask_b, _ = predict_point_mask(img, fg, bg)
    alpha = mask_b.astype(np.float32)
    if refine_hair:
        alpha = _guided_filter(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), alpha, radius=6, eps=1e-3)
    return np.clip(alpha, 0.0, 1.0), "sam2_guided"
