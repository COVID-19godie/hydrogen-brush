"""Local small-model (TEED ONNX) + multi-scale CV rule-based detail & completion scorer.

Designed to prevent premature exit by evaluating high-frequency detail richness,
perceptual edge recall, local structural similarity, and patch-level detail deficits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

_ROOT_DIR = Path(__file__).resolve().parent.parent
_TEED_ONNX = _ROOT_DIR / "weights" / "teed.onnx"

_TEED_SESSION: Any = None
_TEED_LOAD_ATTEMPTED = False


def _get_teed_session() -> Any:
    """Lazy-load weights/teed.onnx singleton on CPU; returns None if unavailable."""
    global _TEED_SESSION, _TEED_LOAD_ATTEMPTED
    if _TEED_LOAD_ATTEMPTED:
        return _TEED_SESSION
    _TEED_LOAD_ATTEMPTED = True
    if not _TEED_ONNX.is_file():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        _TEED_SESSION = ort.InferenceSession(
            str(_TEED_ONNX),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception:
        _TEED_SESSION = None
    return _TEED_SESSION


def _resize_max_side(rgb: np.ndarray, max_side: int = 512, align16: bool = False) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    if align16:
        nw = max(64, ((nw + 15) // 16) * 16)
        nh = max(64, ((nh + 15) // 16) * 16)
    if (nw, nh) == (w, h):
        return rgb
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def _teed_edges(rgb: np.ndarray, target_hw: tuple[int, int] | None = None) -> np.ndarray | None:
    """Run TEED ONNX edge detector on RGB uint8 image -> float32 map in [0, 1]."""
    sess = _get_teed_session()
    if sess is None:
        return None
    if target_hw is not None:
        th, tw = target_hw
        th = max(64, ((th + 15) // 16) * 16)
        tw = max(64, ((tw + 15) // 16) * 16)
        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        resized = _resize_max_side(rgb, max_side=512, align16=True)

    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR).astype(np.float32)
    bgr[:, :, 0] -= 103.939
    bgr[:, :, 1] -= 116.779
    bgr[:, :, 2] -= 123.68
    inp = bgr.transpose(2, 0, 1)[None, ...]
    input_name = sess.get_inputs()[0].name
    out = sess.run(None, {input_name: inp})[0]
    pred = np.squeeze(out)
    if pred.ndim == 3:
        pred = pred[0]
    pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
    if target_hw is not None and pred.shape != target_hw:
        pred = cv2.resize(pred, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    return pred


def _sobel_mag(gray_f32: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _local_ssim_map(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """Standard single-scale SSIM map on float32 [0..255] grayscale images."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(gray_a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gray_b, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(gray_a * gray_a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gray_b * gray_b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(gray_a * gray_b, (11, 11), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return num / np.maximum(den, 1e-6)


def _score_with_reference(
    canvas_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    grid_n: int = 4,
) -> dict[str, Any]:
    can_s = _resize_max_side(canvas_rgb[:, :, :3], max_side=512, align16=True)
    h, w = can_s.shape[:2]
    ref_s = cv2.resize(ref_rgb[:, :, :3], (w, h), interpolation=cv2.INTER_AREA)

    can_gray = cv2.cvtColor(can_s, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ref_gray = cv2.cvtColor(ref_s, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Multi-scale high-frequency detail ratio (Sobel + Laplacian std ratio)
    g_can = _sobel_mag(can_gray)
    g_ref = _sobel_mag(ref_gray)
    lap_can = cv2.Laplacian(can_gray, cv2.CV_32F, ksize=3)
    lap_ref = cv2.Laplacian(ref_gray, cv2.CV_32F, ksize=3)

    detail_thresh = max(12.0, float(np.percentile(g_ref, 40)))
    detail_mask = g_ref >= detail_thresh
    if int(detail_mask.sum()) > 32:
        hf_energy_ratio = float(g_can[detail_mask].sum() / (g_ref[detail_mask].sum() + 1e-6))
        lap_std_ratio = float(
            np.sqrt(float(np.var(lap_can[detail_mask])) / (float(np.var(lap_ref[detail_mask])) + 1e-6))
        )
    else:
        hf_energy_ratio = float(g_can.sum() / (g_ref.sum() + 1e-6))
        lap_std_ratio = float(np.sqrt(float(np.var(lap_can)) / (float(np.var(lap_ref)) + 1e-6)))
    hf_energy_ratio = float(np.clip(hf_energy_ratio, 0.0, 1.5))
    lap_std_ratio = float(np.clip(lap_std_ratio, 0.0, 1.5))

    # 2. Perceptual edge recall (TEED ONNX small model if available, else Canny)
    teed_can = _teed_edges(can_s, target_hw=(h, w))
    teed_ref = _teed_edges(ref_s, target_hw=(h, w))
    used_teed = teed_can is not None and teed_ref is not None
    if used_teed:
        ref_edge_bin = teed_ref > 0.45
        can_edge_bin = teed_can > 0.42
        scorer_name = "teed_onnx+cv"
    else:
        ref_edge_bin = cv2.Canny(ref_gray.astype(np.uint8), 55, 150) > 0
        can_edge_bin = cv2.Canny(can_gray.astype(np.uint8), 55, 150) > 0
        scorer_name = "cv_rules"

    dil_k = np.ones((3, 3), np.uint8)
    can_edge_dil = cv2.dilate(can_edge_bin.astype(np.uint8), dil_k, iterations=1) > 0
    ref_edge_cnt = float(ref_edge_bin.sum())
    if ref_edge_cnt > 10.0:
        fine_edge_recall = float((ref_edge_bin & can_edge_dil).sum() / ref_edge_cnt)
    else:
        fine_edge_recall = 1.0

    # 3. Local SSIM
    ssim_map = _local_ssim_map(can_gray, ref_gray)
    local_ssim = float(np.clip(np.mean(ssim_map), -1.0, 1.0))

    # 4. Patch-level deficit map (4x4 grid)
    under_detailed: list[dict[str, Any]] = []
    l1_map = np.mean(np.abs(can_s.astype(np.float32) - ref_s.astype(np.float32)), axis=2) / 255.0
    max_ref_grad = float(np.percentile(g_ref, 95)) + 1e-6

    for r in range(grid_n):
        y0_px = int(r * h / grid_n)
        y1_px = int((r + 1) * h / grid_n)
        for c in range(grid_n):
            x0_px = int(c * w / grid_n)
            x1_px = int((c + 1) * w / grid_n)
            p_g_ref = g_ref[y0_px:y1_px, x0_px:x1_px]
            p_g_can = g_can[y0_px:y1_px, x0_px:x1_px]
            p_lap_ref = lap_ref[y0_px:y1_px, x0_px:x1_px]
            p_lap_can = lap_can[y0_px:y1_px, x0_px:x1_px]
            p_ref_e = ref_edge_bin[y0_px:y1_px, x0_px:x1_px]
            p_can_e_dil = can_edge_dil[y0_px:y1_px, x0_px:x1_px]
            p_ssim = float(np.mean(ssim_map[y0_px:y1_px, x0_px:x1_px]))
            p_l1_sim = float(1.0 - np.mean(l1_map[y0_px:y1_px, x0_px:x1_px]))

            ref_importance = float(np.mean(p_g_ref)) / max_ref_grad
            p_ref_e_cnt = float(p_ref_e.sum())
            # Skip truly flat background patches with almost no reference detail
            if ref_importance < 0.12 and p_ref_e_cnt < 15.0:
                continue

            p_hf_ratio = float(p_g_can.sum() / (p_g_ref.sum() + 1e-6))
            p_lap_ratio = float(np.sqrt(float(np.var(p_lap_can)) / (float(np.var(p_lap_ref)) + 1e-6)))
            p_edge_rec = float((p_ref_e & p_can_e_dil).sum() / p_ref_e_cnt) if p_ref_e_cnt > 5.0 else 1.0
            p_score = 100.0 * (
                0.30 * min(1.0, p_edge_rec / 0.70)
                + 0.30 * min(1.0, p_hf_ratio / 0.75)
                + 0.20 * min(1.0, p_lap_ratio / 0.65)
                + 0.20 * max(0.0, min(1.0, 0.5 * p_l1_sim + 0.5 * max(0.0, p_ssim) / 0.75))
            )

            if p_score < 62.0:
                reasons: list[str] = []
                if p_edge_rec < 0.50:
                    reasons.append(f"边缘结构召回不足({p_edge_rec:.2f})")
                if p_hf_ratio < 0.55 or p_lap_ratio < 0.45:
                    reasons.append(f"高频笔触密度不足({p_hf_ratio:.2f})")
                if p_l1_sim < 0.75:
                    reasons.append("局部色块偏差较大")
                under_detailed.append({
                    "x0": round(x0_px / w, 3),
                    "y0": round(y0_px / h, 3),
                    "x1": round(x1_px / w, 3),
                    "y1": round(y1_px / h, 3),
                    "patch_score": round(p_score, 1),
                    "edge_recall": round(p_edge_rec, 3),
                    "hf_ratio": round(p_hf_ratio, 3),
                    "lap_ratio": round(p_lap_ratio, 3),
                    "importance": round(ref_importance, 3),
                    "reason": "、".join(reasons) or "局部刻画仍偏粗略",
                })

    under_detailed.sort(key=lambda item: (item["patch_score"] - 15.0 * item["importance"]))
    top_regions = under_detailed[:5]

    base = 100.0 * (
        0.25 * min(1.0, fine_edge_recall / 0.72)
        + 0.32 * min(1.0, hf_energy_ratio / 0.72)
        + 0.28 * min(1.0, lap_std_ratio / 0.60)
        + 0.15 * min(1.0, max(0.0, local_ssim) / 0.75)
    )
    # Prevent blurry macro block-ins from passing on macro SSIM/TEED alone
    if lap_std_ratio < 0.32:
        base *= 0.80 + 0.20 * (lap_std_ratio / 0.32)
    severe_count = sum(1 for r in under_detailed if r["patch_score"] < 48.0)
    penalty = min(18.0, severe_count * 3.0)
    detail_score = round(max(0.0, min(100.0, base - penalty)), 1)

    return {
        "detail_score": detail_score,
        "detail_scorer": scorer_name,
        "detail_metrics": {
            "hf_energy_ratio": round(hf_energy_ratio, 3),
            "lap_std_ratio": round(lap_std_ratio, 3),
            "fine_edge_recall": round(fine_edge_recall, 3),
            "local_ssim": round(local_ssim, 3),
            "under_detailed_patch_count": len(under_detailed),
        },
        "under_detailed_regions": top_regions,
    }


def _score_original(
    canvas_rgb: np.ndarray,
    paint_alpha: np.ndarray | None = None,
    grid_n: int = 4,
) -> dict[str, Any]:
    can_s = _resize_max_side(canvas_rgb[:, :, :3], max_side=512, align16=True)
    h, w = can_s.shape[:2]
    can_gray = cv2.cvtColor(can_s, cv2.COLOR_RGB2GRAY).astype(np.float32)

    if paint_alpha is not None:
        alpha_2d = paint_alpha[:, :, 0] if paint_alpha.ndim == 3 else paint_alpha
        alpha_s = cv2.resize(alpha_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        paint_coverage = float(np.mean(alpha_s > 0.05))
    else:
        bg_rgb = np.median(can_s.reshape(-1, 3), axis=0)
        diff = np.linalg.norm(can_s.astype(np.float32) - bg_rgb[None, None, :], axis=2)
        paint_coverage = float(np.mean(diff > 12.0))

    # Perceptual edge density (TEED ONNX > 0.50 or Canny)
    teed_can = _teed_edges(can_s, target_hw=(h, w))
    if teed_can is not None:
        edge_bin = teed_can > 0.50
        scorer_name = "teed_onnx+cv"
    else:
        edge_bin = cv2.Canny(can_gray.astype(np.uint8), 55, 150) > 0
        scorer_name = "cv_rules"
    edge_density = float(np.mean(edge_bin))

    # Fine Laplacian std (captures brushwork crispness vs flat wash)
    lap = cv2.Laplacian(can_gray, cv2.CV_32F, ksize=3)
    lap_std = float(np.sqrt(float(np.var(lap))))

    # Grid patch activity (how many patches actually contain detail)
    worked_patches = 0
    under_detailed: list[dict[str, Any]] = []
    for r in range(grid_n):
        y0_px = int(r * h / grid_n)
        y1_px = int((r + 1) * h / grid_n)
        for c in range(grid_n):
            x0_px = int(c * w / grid_n)
            x1_px = int((c + 1) * w / grid_n)
            p_lap_std = float(np.sqrt(float(np.var(lap[y0_px:y1_px, x0_px:x1_px]))))
            p_edge = float(np.mean(edge_bin[y0_px:y1_px, x0_px:x1_px]))
            if p_edge >= 0.03 or p_lap_std >= 18.0:
                worked_patches += 1
            else:
                p_score = round(
                    100.0 * (0.5 * min(1.0, p_edge / 0.04) + 0.5 * min(1.0, p_lap_std / 20.0)),
                    1,
                )
                under_detailed.append({
                    "x0": round(x0_px / w, 3),
                    "y0": round(y0_px / h, 3),
                    "x1": round(x1_px / w, 3),
                    "y1": round(y1_px / h, 3),
                    "patch_score": p_score,
                    "edge_density": round(p_edge, 4),
                    "lap_std": round(p_lap_std, 1),
                    "reason": "局部笔触/边缘细节稀疏",
                })

    worked_ratio = worked_patches / float(grid_n * grid_n)
    under_detailed.sort(key=lambda item: item["patch_score"])

    score = 100.0 * (
        0.25 * min(1.0, paint_coverage / 0.55)
        + 0.30 * min(1.0, edge_density / 0.11)
        + 0.25 * min(1.0, lap_std / 42.0)
        + 0.20 * min(1.0, worked_ratio / 0.65)
    )
    if paint_coverage < 0.30:
        score *= 0.45 + 0.55 * (paint_coverage / 0.30)
    detail_score = round(max(0.0, min(100.0, score)), 1)

    return {
        "detail_score": detail_score,
        "detail_scorer": scorer_name,
        "detail_metrics": {
            "paint_coverage": round(paint_coverage, 3),
            "edge_density": round(edge_density, 4),
            "lap_std": round(lap_std, 1),
            "worked_patch_ratio": round(worked_ratio, 3),
        },
        "under_detailed_regions": under_detailed[:5],
    }


def compute_detail_score(
    canvas_rgb: np.ndarray,
    ref_rgb: np.ndarray | None = None,
    paint_alpha: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate canvas detail completeness using local TEED ONNX + multi-scale CV rules."""
    if ref_rgb is not None:
        return _score_with_reference(canvas_rgb, ref_rgb)
    return _score_original(canvas_rgb, paint_alpha=paint_alpha)
