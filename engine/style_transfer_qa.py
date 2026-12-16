"""Three-dimension QA evaluation for JSON style transfer: structure, style adherence, engineering."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from engine.style_color import compute_lab_stats


def _lowfreq_luma_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute SSIM on downsampled luminance to measure layout/structure preservation."""
    ya = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    yb = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ya = cv2.GaussianBlur(ya, (0, 0), 2.5)
    yb = cv2.GaussianBlur(yb, (0, 0), 2.5)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(ya, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(yb, (11, 11), 1.5)
    sig_a2 = np.maximum(0.0, cv2.GaussianBlur(ya * ya, (11, 11), 1.5) - mu_a * mu_a)
    sig_b2 = np.maximum(0.0, cv2.GaussianBlur(yb * yb, (11, 11), 1.5) - mu_b * mu_b)
    sig_ab = cv2.GaussianBlur(ya * yb, (11, 11), 1.5) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-6)))


def _multiscale_edge_match(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute multi-scale gradient magnitude correlation / edge F1 between content and stylized."""
    ga = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    scores: list[float] = []
    for k in (1.0, 0.5):
        if k < 1.0:
            w = max(16, int(round(ga.shape[1] * k)))
            h = max(16, int(round(ga.shape[0] * k)))
            sa = cv2.resize(ga, (w, h), interpolation=cv2.INTER_AREA)
            sb = cv2.resize(gb, (w, h), interpolation=cv2.INTER_AREA)
        else:
            sa, sb = ga, gb
        ma = np.hypot(cv2.Sobel(sa, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sa, cv2.CV_32F, 0, 1, ksize=3))
        mb = np.hypot(cv2.Sobel(sb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sb, cv2.CV_32F, 0, 1, ksize=3))
        ea = ma > max(12.0, float(np.percentile(ma, 75)))
        eb = mb > max(12.0, float(np.percentile(mb, 75)))
        # Dilate by 1px to allow stylized brush width tolerance
        ea_d = cv2.dilate(ea.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        eb_d = cv2.dilate(eb.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        tp_a = float(np.sum(ea & eb_d))
        tp_b = float(np.sum(eb & ea_d))
        prec = tp_b / max(1.0, float(np.sum(eb)))
        rec = tp_a / max(1.0, float(np.sum(ea)))
        f1 = (2.0 * prec * rec / max(1e-6, prec + rec)) if (prec + rec) > 0 else 0.0
        scores.append(f1)
    return float(np.mean(scores))


def _band_energy_ratios(rgb_img: np.ndarray) -> dict[str, float]:
    """Compute low/mid/high 2D FFT energy ratios on luminance."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray -= float(gray.mean())
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag2 = (np.abs(f) ** 2).astype(np.float64)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt(((yy - cy) / max(1.0, cy)) ** 2 + ((xx - cx) / max(1.0, cx)) ** 2)
    tot = max(1e-9, float(mag2.sum()))
    low = float(mag2[rr <= 0.15].sum() / tot)
    mid = float(mag2[(rr > 0.15) & (rr <= 0.45)].sum() / tot)
    high = float(mag2[rr > 0.45].sum() / tot)
    return {"low": round(low, 4), "mid": round(mid, 4), "high": round(high, 4)}


def _orientation_entropy(rgb_img: np.ndarray) -> float:
    """Compute normalized orientation histogram entropy (0=single angle, 1=uniform)."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mask = mag > np.percentile(mag, 60)
    if not np.any(mask):
        return 0.0
    ang = (np.rad2deg(np.arctan2(gy[mask], gx[mask])) % 180.0)
    hist, _ = np.histogram(ang, bins=18, range=(0.0, 180.0), weights=mag[mask])
    p = hist.astype(np.float64) / max(1e-9, float(hist.sum()))
    p = p[p > 0]
    ent = -float(np.sum(p * np.log(p)))
    return round(ent / float(np.log(18.0)), 4)


def _compute_orientation_diagnostics(
    label_map: np.ndarray | None,
    strokes_ops: list[dict[str, Any]] | None,
) -> dict[str, float | None]:
    """Compute intra-region orientation coherence R_r and mean neighbor-region angle turn (deg)."""
    if label_map is None or not strokes_ops:
        return {"region_dir_coherence": None, "neighbor_dir_diff_deg": None}
    h, w = label_map.shape
    reg_vecs: dict[int, list[tuple[float, float, float]]] = {}
    for op in strokes_ops:
        if op.get("stage") not in ("mid", "detail"):
            continue
        pts = op.get("points") or []
        if len(pts) < 2:
            continue
        dx = (pts[-1][0] - pts[0][0]) * w
        dy = (pts[-1][1] - pts[0][1]) * h
        length = float(np.hypot(dx, dy))
        if length < 1e-3:
            continue
        theta = float(np.arctan2(dy, dx))
        mx = max(0, min(w - 1, int(round(pts[len(pts) // 2][0] * (w - 1)))))
        my = max(0, min(h - 1, int(round(pts[len(pts) // 2][1] * (h - 1)))))
        rid = int(label_map[my, mx])
        reg_vecs.setdefault(rid, []).append((length, float(np.cos(2.0 * theta)), float(np.sin(2.0 * theta))))

    coherences: list[float] = []
    mean_angles: dict[int, float] = {}
    for rid, items in reg_vecs.items():
        if len(items) < 2:
            continue
        ws = sum(it[0] for it in items)
        vx = sum(it[0] * it[1] for it in items) / max(1e-6, ws)
        vy = sum(it[0] * it[2] for it in items) / max(1e-6, ws)
        coherences.append(float(np.hypot(vx, vy)))
        mean_angles[rid] = 0.5 * float(np.arctan2(vy, vx))

    # Neighbor region angle differences
    pairs_h = np.stack([label_map[:, :-1].ravel(), label_map[:, 1:].ravel()], axis=1)
    pairs_v = np.stack([label_map[:-1, :].ravel(), label_map[1:, :].ravel()], axis=1)
    pairs = np.vstack([pairs_h[pairs_h[:, 0] != pairs_h[:, 1]], pairs_v[pairs_v[:, 0] != pairs_v[:, 1]]])
    diffs: list[float] = []
    if len(pairs):
        for a, b in np.unique(np.sort(pairs, axis=1), axis=0):
            ai, bi = int(a), int(b)
            if ai in mean_angles and bi in mean_angles:
                da = abs(np.rad2deg(mean_angles[ai] - mean_angles[bi])) % 180.0
                diffs.append(min(da, 180.0 - da))

    return {
        "region_dir_coherence": round(float(np.mean(coherences)), 4) if coherences else None,
        "neighbor_dir_diff_deg": round(float(np.mean(diffs)), 2) if diffs else None,
    }


def evaluate_style_transfer(
    content_rgb: np.ndarray,
    stylized_rgb: np.ndarray,
    style_spec: dict[str, Any],
    style_ref_rgb: np.ndarray | None = None,
    engineering_meta: dict[str, Any] | None = None,
    protected_face_mask: np.ndarray | None = None,
    label_map: np.ndarray | None = None,
    strokes_ops: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate content structure preservation, style adherence, and engineering stats."""
    if stylized_rgb.shape[:2] != content_rgb.shape[:2]:
        stylized_rgb = cv2.resize(
            stylized_rgb,
            (content_rgb.shape[1], content_rgb.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    facial_roi_edge_f1 = None
    if protected_face_mask is not None and np.any(protected_face_mask):
        ys, xs = np.where(protected_face_mask)
        y0, y1 = max(0, int(ys.min()) - 12), min(content_rgb.shape[0], int(ys.max()) + 13)
        x0, x1 = max(0, int(xs.min()) - 12), min(content_rgb.shape[1], int(xs.max()) + 13)
        if y1 - y0 >= 16 and x1 - x0 >= 16:
            facial_roi_edge_f1 = round(
                _multiscale_edge_match(content_rgb[y0:y1, x0:x1], stylized_rgb[y0:y1, x0:x1]), 4
            )

    structure = {
        "multiscale_edge_f1": round(_multiscale_edge_match(content_rgb, stylized_rgb), 4),
        "lowfreq_luma_ssim": round(_lowfreq_luma_ssim(content_rgb, stylized_rgb), 4),
        "facial_roi_edge_f1": facial_roi_edge_f1,
    }

    out_mean, out_std = compute_lab_stats(stylized_rgb)
    src_mean, src_std = compute_lab_stats(content_rgb)
    lab_dist_from_content = float(np.linalg.norm(out_mean - src_mean) + 0.5 * np.linalg.norm(out_std - src_std))

    lab_dist_to_target = None
    if style_ref_rgb is not None:
        ref_mean, ref_std = compute_lab_stats(style_ref_rgb)
        lab_dist_to_target = round(float(np.linalg.norm(out_mean - ref_mean) + 0.5 * np.linalg.norm(out_std - ref_std)), 3)
    elif style_spec.get("color", {}).get("lab_target"):
        lt = style_spec["color"]["lab_target"]
        ref_mean = np.asarray(lt["mean"], dtype=np.float32)
        ref_std = np.asarray(lt["std"], dtype=np.float32)
        lab_dist_to_target = round(float(np.linalg.norm(out_mean - ref_mean) + 0.5 * np.linalg.norm(out_std - ref_std)), 3)

    orient_diag = _compute_orientation_diagnostics(label_map, strokes_ops)
    style_metrics = {
        "lab_shift_from_content": round(lab_dist_from_content, 3),
        "lab_dist_to_target": lab_dist_to_target,
        "band_energy": _band_energy_ratios(stylized_rgb),
        "orientation_entropy": _orientation_entropy(stylized_rgb),
        **orient_diag,
    }

    return {
        "structure": structure,
        "style": style_metrics,
        "engineering": engineering_meta or {},
    }
