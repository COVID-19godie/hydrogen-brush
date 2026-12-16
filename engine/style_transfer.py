"""Deterministic hierarchical physical-brush JSON style transfer (zero-LLM, zero-neural-net v2)."""
from __future__ import annotations

import copy
import time
from typing import Any

import cv2
import numpy as np

from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import plan as oil_plan_strokes
from engine.region_segmenter import color_regions
from engine.style_color import ColorMapper
from engine.style_semantic import SemanticGuidance, build_semantic_guidance, classify_point_semantic_tag
from engine.style_spec import apply_style_ref_to_spec, validate_style_spec
from engine.style_transfer_qa import _lowfreq_luma_ssim, evaluate_style_transfer


def _compute_shared_structure_tensor(
    structure_ref: np.ndarray,
    sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed structure tensor tangent (rad), anisotropy A in [0,1], and gradient mag."""
    gray = cv2.cvtColor(structure_ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)

    trace = jxx + jyy
    diff = jxx - jyy
    rad = np.sqrt(np.maximum(0.0, diff * diff + 4.0 * jxy * jxy))
    l1 = 0.5 * (trace + rad)
    l2 = 0.5 * (trace - rad)
    anisotropy = np.clip((l1 - l2) / (l1 + l2 + 1e-4), 0.0, 1.0).astype(np.float32)
    # Tangent is perpendicular to gradient eigenvector
    grad_ang = 0.5 * np.arctan2(2.0 * jxy, diff)
    tangent = (grad_ang + np.pi / 2.0).astype(np.float32)
    mag = np.hypot(gx, gy).astype(np.float32)
    return tangent, anisotropy, mag


def _anisotropic_kuwahara(
    img_rgb: np.ndarray,
    tangent_rad: np.ndarray,
    anisotropy: np.ndarray,
    kuw_cfg: dict[str, Any],
) -> np.ndarray:
    """Vectorized 8-sector Anisotropic Kuwahara filter aligned to local structure tangent."""
    sectors = max(4, int(kuw_cfg.get("sectors", 8)))
    radius = max(2, int(kuw_cfg.get("radius_px", 5)))
    max_ar = max(1.0, float(kuw_cfg.get("max_aspect_ratio", 2.25)))

    h, w = img_rgb.shape[:2]
    img_f = img_rgb[:, :, :3].astype(np.float32)
    luma_f = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cos_t = np.cos(tangent_rad)
    sin_t = np.sin(tangent_rad)
    aspect = 1.0 + (max_ar - 1.0) * anisotropy
    sx = np.sqrt(aspect)
    sy = 1.0 / sx

    # Sample polar offsets per sector (vectorized over pixels)
    r_steps = np.linspace(1.0, float(radius), max(2, min(4, radius // 2 + 1)))
    a_steps = 3
    num_acc = np.zeros((h, w, 3), dtype=np.float32)
    den_acc = np.zeros((h, w), dtype=np.float32)

    for s in range(sectors):
        a0 = (2.0 * np.pi * s) / sectors
        a1 = (2.0 * np.pi * (s + 1)) / sectors
        angs = np.linspace(a0, a1, a_steps, endpoint=False) + (0.5 * (a1 - a0) / a_steps)

        sec_sum = np.zeros((h, w, 3), dtype=np.float32)
        sec_l1 = np.zeros((h, w), dtype=np.float32)
        sec_l2 = np.zeros((h, w), dtype=np.float32)
        cnt = 0
        for rr in r_steps:
            for aa in angs:
                ux = float(rr * np.cos(aa))
                uy = float(rr * np.sin(aa))
                # Stretch along tangent (ux) and compress across gradient (uy), then rotate by tangent
                lx = ux * sx
                ly = uy * sy
                px = np.clip(np.rint(xx + lx * cos_t - ly * sin_t).astype(np.int32), 0, w - 1)
                py = np.clip(np.rint(yy + lx * sin_t + ly * cos_t).astype(np.int32), 0, h - 1)
                sec_sum += img_f[py, px]
                lv = luma_f[py, px]
                sec_l1 += lv
                sec_l2 += lv * lv
                cnt += 1

        mu_rgb = sec_sum / float(cnt)
        mu_l = sec_l1 / float(cnt)
        var_l = np.maximum(0.0, (sec_l2 / float(cnt)) - mu_l * mu_l)
        weight = 1.0 / np.power(1.0 + var_l * 0.02, 4.0)
        num_acc += mu_rgb * weight[:, :, None]
        den_acc += weight

    out = num_acc / np.maximum(den_acc[:, :, None], 1e-6)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _build_constructive_subblocks(label_map: np.ndarray, block_px: int = 38) -> np.ndarray:
    """Subdivide oversized SLIC regions into ~38px local painting blocks without altering label_map."""
    h, w = label_map.shape
    yy, xx = np.mgrid[0:h, 0:w]
    tile_id = (yy // max(12, block_px)) * 64 + (xx // max(12, block_px))
    return (label_map.astype(np.int64) * 4096 + tile_id.astype(np.int64)).astype(np.int64)


def _build_constructive_field(
    structure_ref: np.ndarray,
    label_map: np.ndarray,
    tangent: np.ndarray,
    anisotropy: np.ndarray,
    guidance: SemanticGuidance,
    cons_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 3-scale double-angle blended orientation field (global + block + local) & block IDs."""
    h, w = label_map.shape
    sub_blocks = _build_constructive_subblocks(label_map, block_px=38)
    global_ang = float(np.deg2rad(float(cons_cfg.get("global_angle_deg", 35.0))))
    max_turn = float(np.deg2rad(float(cons_cfg.get("max_region_turn_deg", 35.0))))

    lab = cv2.cvtColor(structure_ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_mean_global = float(lab[:, :, 0].mean())
    b_mean_global = float(lab[:, :, 2].mean())

    cos2_t = np.cos(2.0 * tangent)
    sin2_t = np.sin(2.0 * tangent)

    reg_theta = np.full((h, w), global_ang, dtype=np.float32)
    uniq_blocks = np.unique(sub_blocks)
    for bid in uniq_blocks:
        m = sub_blocks == bid
        if not np.any(m):
            continue
        w_a = anisotropy[m] + 0.05
        vx = float(np.sum(w_a * cos2_t[m]))
        vy = float(np.sum(w_a * sin2_t[m]))
        block_t = 0.5 * float(np.arctan2(vy, vx)) if (vx * vx + vy * vy) > 1e-6 else global_ang
        # Controlled turn driven by block luminance & warm-cool contrast
        dl = (float(lab[:, :, 0][m].mean()) - l_mean_global) / 60.0
        db = (float(lab[:, :, 2][m].mean()) - b_mean_global) / 35.0
        turn = float(np.clip(0.6 * dl - 0.4 * db, -1.0, 1.0)) * max_turn
        reg_theta[m] = global_ang + 0.55 * (block_t - global_ang) + turn

    wg = float(cons_cfg.get("region_weight", 0.65)) * 0.0 + float(cons_cfg.get("global_weight", 0.10))
    wr = float(cons_cfg.get("region_weight", 0.65))
    wl = float(cons_cfg.get("local_weight", 0.25))

    # Boost local weight on strong structural edges & protected facial parts
    eff_wl = np.clip(wl + 0.60 * np.maximum(0.0, anisotropy - 0.45) * 1.8, wl, 0.90)
    if guidance.backend != "none" and np.any(guidance.protected_face_mask):
        eff_wl = np.where(guidance.protected_face_mask, np.maximum(eff_wl, 0.95), eff_wl)
    rem = np.maximum(0.0, 1.0 - eff_wl)
    rw_sum = max(1e-5, wg + wr)
    eff_wg = rem * (wg / rw_sum)
    eff_wr = rem * (wr / rw_sum)

    vx = eff_wg * np.cos(2.0 * global_ang) + eff_wr * np.cos(2.0 * reg_theta) + eff_wl * cos2_t
    vy = eff_wg * np.sin(2.0 * global_ang) + eff_wr * np.sin(2.0 * reg_theta) + eff_wl * sin2_t
    blended = (0.5 * np.arctan2(vy, vx)).astype(np.float32)
    return blended, sub_blocks


class _RegionStructure:
    """Lightweight structure proxy compatible with `engine.oil_planner.plan()`."""

    def __init__(
        self,
        target_rgb: np.ndarray,
        label_map: np.ndarray,
        guidance: SemanticGuidance | None = None,
        brushwork_cfg: dict[str, Any] | None = None,
        shared_tensor: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        cons_cfg: dict[str, Any] | None = None,
    ) -> None:
        h, w = target_rgb.shape[:2]
        self.labels = label_map
        bw = brushwork_cfg or {}
        flow_mode = str(bw.get("flow_mode", "tangent"))
        len_scale = float(bw.get("length_scale", 1.0))

        if shared_tensor is not None:
            tangent, anisotropy, mag = shared_tensor
        else:
            tangent, anisotropy, mag = _compute_shared_structure_tensor(target_rgb, sigma=2.0)

        p80 = max(1.0, float(np.percentile(mag, 80)))
        self.fine = mag > p80
        if guidance is not None and guidance.backend != "none" and np.any(guidance.protected_face_mask):
            self.fine = self.fine | guidance.protected_face_mask
        base_pri = np.clip(0.55 + 0.45 * (mag / max(1.0, float(np.percentile(mag, 95)))), 0.5, 1.0).astype(np.float32)
        if guidance is not None and guidance.backend != "none":
            base_pri = base_pri * guidance.priority_map
        self.priority = base_pri.astype(np.float32)
        base_len = np.where(self.fine, 1.05, 1.35).astype(np.float32)
        if flow_mode == "dappled":
            base_len = base_len * 0.72
        self.length = np.clip(base_len * len_scale, 0.4, 2.8).astype(np.float32)
        self._has_grad = mag > max(8.0, float(np.percentile(mag, 55)))
        self.sub_blocks: np.ndarray | None = None

        if flow_mode == "swirl":
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = xx / max(1.0, float(w))
            ny = yy / max(1.0, float(h))
            swirl = np.arctan2(
                np.cos(2.0 * np.pi * nx * 2.2) - np.sin(2.0 * np.pi * ny * 1.8),
                np.sin(2.0 * np.pi * nx * 1.8) + np.cos(2.0 * np.pi * ny * 2.2),
            ).astype(np.float32)
            edge_w = np.clip(mag / max(1.0, float(np.percentile(mag, 90))), 0.0, 1.0) * 0.55
            self._tangent = ((1.0 - edge_w) * swirl + edge_w * tangent).astype(np.float32)
            self._has_grad = np.ones((h, w), dtype=bool)
        elif flow_mode == "dappled":
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = xx / max(1.0, float(w))
            ny = yy / max(1.0, float(h))
            dapple_rad = 0.55 * np.sin(2.0 * np.pi * nx * 5.5) * np.cos(2.0 * np.pi * ny * 5.5)
            edge_w = np.clip(mag / max(1.0, float(np.percentile(mag, 88))), 0.0, 1.0)
            self._tangent = (tangent + (1.0 - 0.65 * edge_w) * dapple_rad).astype(np.float32)
            self._has_grad = np.ones((h, w), dtype=bool)
        elif flow_mode == "constructive":
            g_ref = guidance if guidance is not None else SemanticGuidance(
                priority_map=np.ones((h, w), dtype=np.float32),
                fg_mask=np.ones((h, w), dtype=bool),
                face_mask=np.zeros((h, w), dtype=bool),
                protected_face_mask=np.zeros((h, w), dtype=bool),
                backend="none",
            )
            self._tangent, self.sub_blocks = _build_constructive_field(
                target_rgb, label_map, tangent, anisotropy, g_ref, cons_cfg or {}
            )
            self._has_grad = np.ones((h, w), dtype=bool)
        else:
            self._tangent = tangent

    def angles(self, theta: np.ndarray) -> np.ndarray:
        return np.where(self._has_grad, self._tangent, theta)


def _build_label_map(content_rgb: np.ndarray, seg_cfg: dict[str, Any]) -> np.ndarray:
    """Build deterministic SLIC + Lab-merged region label map."""
    h, w = content_rgb.shape[:2]
    masks = color_regions(
        content_rgb,
        n_segments=int(seg_cfg.get("n_segments", 90)),
        compactness=14.0,
        merge_delta_e=float(seg_cfg.get("merge_delta_e", 14.0)),
        min_area=32,
        max_area_ratio=0.45,
    )
    label_map = np.zeros((h, w), dtype=np.int32)
    for idx, m in enumerate(masks, start=1):
        label_map[m] = idx
    return label_map


def _build_stylized_target(
    content_rgb: np.ndarray,
    label_map: np.ndarray,
    color_mapper: ColorMapper,
    flatten_strength: float,
) -> np.ndarray:
    """Map content colors to target style palette/Lab and optionally flatten SLIC regions."""
    h, w = content_rgb.shape[:2]
    flat_rgb = content_rgb[:, :, :3].reshape(-1, 3)
    mapped_rgb = color_mapper.map_rgb_batch(flat_rgb).reshape(h, w, 3)
    if flatten_strength <= 1e-4:
        return mapped_rgb

    out = mapped_rgb.astype(np.float32)
    max_id = int(label_map.max())
    for rid in range(1, max_id + 1):
        m = label_map == rid
        if not np.any(m):
            continue
        mean_col = out[m].mean(axis=0)
        out[m] = (1.0 - flatten_strength) * out[m] + flatten_strength * mean_col
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _build_paint_target(
    base_target_rgb: np.ndarray,
    pt_cfg: dict[str, Any] | None,
    guidance: SemanticGuidance | None = None,
) -> np.ndarray:
    """Build artistic paint_target with spatial attenuation on protected facial features and skin."""
    if not pt_cfg:
        return base_target_rgb
    shadow_lift = float(pt_cfg.get("shadow_lift", 0.0))
    wc_split = float(pt_cfg.get("warm_cool_split", 0.0))
    sh_comp = float(pt_cfg.get("shadow_compress", 0.0))
    if abs(shadow_lift) < 1e-4 and wc_split < 1e-4 and sh_comp < 1e-4:
        return base_target_rgb

    h, w = base_target_rgb.shape[:2]
    style_weight = np.ones((h, w), dtype=np.float32)
    wc_weight = np.ones((h, w), dtype=np.float32)
    if guidance is not None and guidance.backend != "none":
        if np.any(guidance.protected_face_mask):
            prot = cv2.GaussianBlur(guidance.protected_face_mask.astype(np.float32), (0, 0), 1.5)
            style_weight = np.clip(1.0 - 0.70 * prot, 0.2, 1.0)
            wc_weight = style_weight.copy()
        if np.any(guidance.face_mask):
            skin = cv2.GaussianBlur(guidance.face_mask.astype(np.float32), (0, 0), 2.5)
            wc_weight = np.minimum(wc_weight, np.clip(1.0 - 0.35 * skin, 0.2, 1.0))

    lab = cv2.cvtColor(base_target_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]

    if abs(shadow_lift) > 1e-4:
        sh_w = np.clip((130.0 - l_ch) / 130.0, 0.0, 1.0) * style_weight
        lab[:, :, 0] = np.clip(l_ch + shadow_lift * 65.0 * sh_w, 0.0, 255.0)

    if sh_comp > 1e-4:
        sh_mask = l_ch < 110.0
        if np.any(sh_mask):
            sh_mean = float(np.mean(l_ch[sh_mask]))
            comp_w = np.clip((110.0 - l_ch) / 110.0, 0.0, 1.0) * sh_comp * style_weight
            lab[:, :, 0] = np.clip((1.0 - comp_w) * lab[:, :, 0] + comp_w * sh_mean, 0.0, 255.0)

    if wc_split > 1e-4:
        light_w = np.clip((l_ch - 128.0) / 127.0, 0.0, 1.0)
        dark_w = np.clip((128.0 - l_ch) / 128.0, 0.0, 1.0)
        lab[:, :, 1] = np.clip(lab[:, :, 1] + wc_split * wc_weight * (6.0 * light_w + 5.0 * dark_w), 0.0, 255.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + wc_split * wc_weight * (16.0 * light_w - 18.0 * dark_w), 0.0, 255.0)

    return cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _masked_gaussian_rgb(img_rgb: np.ndarray, sigma: float, guidance: SemanticGuidance) -> np.ndarray:
    """Apply mask-normalized Gaussian blur per semantic zone (bg / fg / face) to prevent cross-boundary bleed."""
    if sigma < 0.35:
        return img_rgb
    img_f = img_rgb.astype(np.float32)
    if guidance.backend == "none":
        blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.clip(np.rint(blurred), 0, 255).astype(np.uint8)

    zones = [
        ~guidance.fg_mask,
        guidance.fg_mask & ~guidance.face_mask,
        guidance.face_mask,
    ]
    out = img_f.copy()
    for zm in zones:
        if not np.any(zm):
            continue
        mf = zm.astype(np.float32)
        num = cv2.GaussianBlur(img_f * mf[:, :, None], (0, 0), sigmaX=sigma, sigmaY=sigma)
        den = cv2.GaussianBlur(mf, (0, 0), sigmaX=sigma, sigmaY=sigma)
        valid = zm & (den > 1e-4)
        if np.any(valid):
            out[valid] = num[valid] / np.maximum(den[valid, None], 1e-4)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _build_stage_targets(
    paint_target: np.ndarray,
    detail_target: np.ndarray,
    guidance: SemanticGuidance,
    p_cfg: dict[str, Any],
    plan_cfg: dict[str, Any],
    kuw_target: np.ndarray | None = None,
    kuw_cfg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Build Hertzmann-style multi-scale reference targets, optionally blended with Kuwahara."""
    t_under = paint_target
    t_mid = paint_target
    t_detail = detail_target
    if kuw_target is not None and kuw_cfg and kuw_cfg.get("enabled"):
        u_mix = float(kuw_cfg.get("underpaint_mix", 0.90))
        m_mix = float(kuw_cfg.get("mid_mix", 0.70))
        d_mix = float(kuw_cfg.get("detail_mix", 0.30))
        prot = np.zeros(paint_target.shape[:2], dtype=np.float32)
        if guidance.backend != "none" and np.any(guidance.protected_face_mask):
            prot = cv2.GaussianBlur(guidance.protected_face_mask.astype(np.float32), (0, 0), 1.5)
        pf = (1.0 - prot)[:, :, None]
        kf = kuw_target.astype(np.float32)
        t_under = np.clip(np.rint((1.0 - u_mix * pf) * paint_target.astype(np.float32) + (u_mix * pf) * kf), 0, 255).astype(np.uint8)
        t_mid = np.clip(np.rint((1.0 - m_mix * pf) * paint_target.astype(np.float32) + (m_mix * pf) * kf), 0, 255).astype(np.uint8)
        t_detail = np.clip(np.rint((1.0 - d_mix * pf) * detail_target.astype(np.float32) + (d_mix * pf) * kf), 0, 255).astype(np.uint8)

    if not plan_cfg.get("multiscale", True):
        return {"underpaint": t_under, "mid": t_mid, "detail": t_detail}

    c_sig = float(p_cfg["coarse_size_px"]) * float(plan_cfg.get("coarse_sigma_ratio", 0.22))
    m_sig = float(p_cfg["mid_size_px"]) * float(plan_cfg.get("mid_sigma_ratio", 0.14))
    return {
        "underpaint": _masked_gaussian_rgb(t_under, c_sig, guidance),
        "mid": _masked_gaussian_rgb(t_mid, m_sig, guidance),
        "detail": t_detail,
    }


def _semantic_sort_strokes(
    planned: list[dict[str, Any]],
    guidance: SemanticGuidance,
) -> list[dict[str, Any]]:
    """Stably sort strokes back-to-front (bg -> fg -> face) while preserving intra-group planner order."""
    if guidance.backend == "none" or not planned:
        return planned
    rank_map = {"semantic_bg": 0, "semantic_all": 1, "semantic_fg": 1, "semantic_face": 2}

    def _key(st: dict[str, Any]) -> int:
        pts = st.get("points") or []
        if not pts:
            return 1
        mid = pts[len(pts) // 2]
        tag = classify_point_semantic_tag(float(mid[0]), float(mid[1]), guidance)
        return rank_map.get(tag, 1)

    return sorted(planned, key=_key)


def _build_detail_target(
    paint_target: np.ndarray,
    structure_ref: np.ndarray,
    guidance: SemanticGuidance,
) -> np.ndarray:
    """Restore luminance anchors on protected facial features while preserving style chroma."""
    if guidance.backend == "none" or not np.any(guidance.protected_face_mask):
        return paint_target
    prot = cv2.GaussianBlur(guidance.protected_face_mask.astype(np.float32), (0, 0), 1.5)
    weight = np.clip(0.75 * prot, 0.0, 0.85)
    lab_p = cv2.cvtColor(paint_target, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(structure_ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_p[:, :, 0] = np.clip(lab_p[:, :, 0] * (1.0 - weight) + lab_r[:, :, 0] * weight, 0.0, 255.0)
    return cv2.cvtColor(np.clip(np.rint(lab_p), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _extract_contour_ops(
    content_rgb: np.ndarray,
    color_mapper: ColorMapper,
    contour_cfg: dict[str, Any],
    guidance: SemanticGuidance | None = None,
    bg_suppress: bool = False,
) -> list[dict[str, Any]]:
    """Extract clean structural contours from original content_rgb as physical brush ops."""
    if not contour_cfg.get("enabled") or int(contour_cfg.get("max_curves", 0)) <= 0:
        return []
    strength = float(contour_cfg.get("strength", 0.0))
    if strength <= 0.0:
        return []

    h, w = content_rgb.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(content_rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
    thresh = float(contour_cfg.get("edge_threshold", 0.24))
    lo = int(max(15, min(200, thresh * 180.0)))
    hi = int(min(255, lo * 2.2))
    edges = cv2.Canny(gray, lo, hi)
    if bg_suppress and guidance is not None and guidance.backend != "none":
        edges = np.where(guidance.fg_mask, edges, 0).astype(np.uint8)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_len = max(14.0, 0.045 * max(w, h))
    scored = [(cv2.arcLength(c, False), c) for c in contours if cv2.arcLength(c, False) >= min_len]
    scored.sort(key=lambda t: -t[0])
    chosen = scored[: int(contour_cfg["max_curves"])]

    simp = float(contour_cfg.get("simplify", 0.2))
    width_px = float(contour_cfg.get("width_px", 1.6))
    opacity = round(max(0.05, min(1.0, float(contour_cfg.get("opacity", 0.88)) * min(1.0, strength))), 4)

    ops: list[dict[str, Any]] = []
    for _, c in chosen:
        eps = 1.0 + 4.0 * simp
        approx = cv2.approxPolyDP(c, eps, closed=False).reshape(-1, 2)
        if len(approx) < 2:
            continue
        points = [[round(float(x) / max(1, w - 1), 5), round(float(y) / max(1, h - 1), 5), 0.72] for x, y in approx]
        mx, my = approx[len(approx) // 2]
        px = max(0, min(w - 1, int(mx)))
        py = max(0, min(h - 1, int(my)))
        mapped = color_mapper.map_rgb_batch(np.asarray([content_rgb[py, px]], dtype=np.uint8))[0]
        dark_col = [max(10, int(round(float(v) * 0.22))) for v in mapped]
        sem_tag = (
            classify_point_semantic_tag(points[len(points) // 2][0], points[len(points) // 2][1], guidance)
            if guidance is not None
            else "semantic_all"
        )
        ops.append({
            "layer": "contour",
            "stage": "contour",
            "brush_type": "round",
            "size_px": round(width_px, 2),
            "opacity": opacity,
            "color": dark_col,
            "points": points,
            "tags": ["style_contour", sem_tag],
        })
    return ops


def _canvas_rgb(canvas: MyPaintCanvas) -> np.ndarray:
    return np.asarray(canvas.render(include_guides=False).convert("RGB"), dtype=np.uint8)


def _apply_brushwork_to_stroke(
    points: list[list[float]],
    color: list[int],
    bw_cfg: dict[str, Any],
    rng: np.random.Generator,
    idx: int,
) -> tuple[list[list[float]], list[int]]:
    """Apply length_scale, curvature, angle_jitter, and warm/cool broken_color to a planned stroke."""
    if len(points) < 2:
        return points, color

    len_scale = float(bw_cfg.get("length_scale", 1.0))
    curv = float(bw_cfg.get("curvature", 1.0))
    jitter_deg = float(bw_cfg.get("angle_jitter", 6.0))
    broken = float(bw_cfg.get("broken_color", 0.0))

    arr = np.asarray(points, dtype=np.float32)
    mid = arr[len(arr) // 2, :2].copy()
    rel = arr[:, :2] - mid[None, :]

    if abs(len_scale - 1.0) > 1e-3:
        rel *= len_scale

    if jitter_deg > 0.0:
        ang = float(np.deg2rad(rng.normal(0.0, jitter_deg)))
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        rot = np.asarray([[ca, -sa], [sa, ca]], dtype=np.float32)
        rel = rel @ rot.T

    if abs(curv - 1.0) > 1e-3 and len(arr) >= 3:
        chord = rel[-1] - rel[0]
        chord_len = float(np.hypot(chord[0], chord[1]))
        if chord_len > 1e-5:
            perp = np.asarray([-chord[1], chord[0]], dtype=np.float32) / chord_len
            sign = 1.0 if (idx % 2 == 0) else -1.0
            rel[len(arr) // 2] += perp * (0.012 * (curv - 1.0) * sign)
    elif str(bw_cfg.get("flow_mode", "tangent")) == "constructive" and len(arr) >= 3:
        # Straighten midpoint toward chord for taut Cézanne constructive facets
        chord_mid = 0.5 * (rel[0] + rel[-1])
        rel[len(arr) // 2] = 0.70 * chord_mid + 0.30 * rel[len(arr) // 2]

    out_pts = []
    for i in range(len(arr)):
        nx = float(np.clip(mid[0] + rel[i, 0], 0.0, 1.0))
        ny = float(np.clip(mid[1] + rel[i, 1], 0.0, 1.0))
        out_pts.append([round(nx, 5), round(ny, 5), round(float(arr[i, 2]), 3)])

    out_col = list(color)
    if broken > 0.0:
        # Luminance-guided warm/cool broken-color juxtaposition (lit=warm, shadow=cool) with subtle alternation
        luma01 = (0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]) / 255.0
        bias = 1.0 if luma01 >= 0.52 else -1.0
        if idx % 3 == 0:
            bias = -bias
        amp = float(rng.uniform(0.45, 1.0)) * broken * 48.0 * bias
        r = max(0, min(255, int(round(color[0] + amp))))
        g = max(0, min(255, int(round(color[1] + 0.35 * amp))))
        b = max(0, min(255, int(round(color[2] - amp))))
        out_col = [r, g, b]

    return out_pts, out_col


def _plan_transition_ops(
    paint_target: np.ndarray,
    structure_ref: np.ndarray,
    cur_rgb: np.ndarray,
    dist_map: np.ndarray,
    guidance: SemanticGuidance,
    structure: _RegionStructure,
    trans_cfg: dict[str, Any],
    trans_opacity: float,
    brush_type: str,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Generate semi-transparent bridging strokes where canvas has harsh color banding on smooth surfaces."""
    budget = int(trans_cfg.get("budget", 0))
    if budget <= 0:
        return []
    size_px = float(trans_cfg.get("size_px", 10.0))
    h, w = paint_target.shape[:2]

    g_cur = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_tgt = cv2.cvtColor(paint_target, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_str = cv2.cvtColor(structure_ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag_cur = np.hypot(cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_cur, cv2.CV_32F, 0, 1, ksize=3))
    mag_tgt = np.hypot(cv2.Sobel(g_tgt, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_tgt, cv2.CV_32F, 0, 1, ksize=3))
    mag_str = np.hypot(cv2.Sobel(g_str, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_str, cv2.CV_32F, 0, 1, ksize=3))

    protected_edge = np.maximum(mag_str, mag_tgt)
    excess_edge = np.maximum(mag_cur - protected_edge * 1.15, 0.0)

    # Full-stroke radius clearance + dilated facial protection
    safe = dist_map >= (size_px * 0.5 + 2.0)
    prot_dil = np.zeros((h, w), dtype=bool)
    if guidance.backend != "none" and np.any(guidance.protected_face_mask):
        rad_k = max(5, int(round(size_px)) | 1)
        prot_dil = cv2.dilate(guidance.protected_face_mask.astype(np.uint8), np.ones((rad_k, rad_k), np.uint8)) > 0
        safe &= ~prot_dil
    safe &= protected_edge < float(np.percentile(protected_edge, 80))

    score = np.where(safe, excess_edge, 0.0)
    step = max(6, int(round(size_px * 0.9)))
    cands: list[tuple[float, int, int]] = []
    for py in range(step // 2, h, step):
        for px in range(step // 2, w, step):
            sc = float(score[py, px])
            if sc > 8.0:
                cands.append((sc, px, py))
    cands.sort(key=lambda t: -t[0])

    ops: list[dict[str, Any]] = []
    tang = structure._tangent
    for _, px, py in cands:
        if len(ops) >= budget:
            break
        ang = float(tang[py, px]) + float(rng.normal(0.0, 0.12))
        dx = float(np.cos(ang) * size_px * 1.15 / max(1, w))
        dy = float(np.sin(ang) * size_px * 1.15 / max(1, h))
        cx, cy = px / max(1, w - 1), py / max(1, h - 1)
        pts = [
            [round(float(np.clip(cx - dx, 0.0, 1.0)), 5), round(float(np.clip(cy - dy, 0.0, 1.0)), 5), 0.72],
            [round(float(cx), 5), round(float(cy), 5), 0.92],
            [round(float(np.clip(cx + dx, 0.0, 1.0)), 5), round(float(np.clip(cy + dy, 0.0, 1.0)), 5), 0.70],
        ]
        # Verify entire path stays clear of boundaries & protected facial parts
        path_safe = True
        for pt in pts:
            spx = max(0, min(w - 1, int(round(pt[0] * (w - 1)))))
            spy = max(0, min(h - 1, int(round(pt[1] * (h - 1)))))
            if float(dist_map[spy, spx]) < (size_px * 0.4 + 1.5) or prot_dil[spy, spx]:
                path_safe = False
                break
        if not path_safe:
            continue

        t_col = paint_target[py, px].astype(np.float32)
        c_col = cur_rgb[py, px].astype(np.float32)
        col = [max(0, min(255, int(round(0.72 * t_col[i] + 0.28 * c_col[i])))) for i in range(3)]
        sem_tag = classify_point_semantic_tag(cx, cy, guidance)
        ops.append({
            "layer": "transition",
            "stage": "transition",
            "brush_type": brush_type,
            "size_px": round(size_px, 2),
            "opacity": round(trans_opacity, 4),
            "color": col,
            "points": pts,
            "tags": ["stage_transition", sem_tag],
        })
    return ops


def _extract_highlight_ops(
    target_rgb: np.ndarray,
    cur_rgb: np.ndarray,
    bw_cfg: dict[str, Any],
    guidance: SemanticGuidance,
    brush_type: str,
    fine_size_px: float,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Generate crisp impasto finishing highlight strokes on bright high-error accents."""
    budget = int(bw_cfg.get("highlight_strokes", 0))
    if budget <= 0:
        return []
    h, w = target_rgb.shape[:2]
    luma = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    err = np.mean(np.abs(target_rgb.astype(np.float32) - cur_rgb.astype(np.float32)), axis=2)
    p75 = float(np.percentile(luma, 75))
    score = np.where(luma >= p75, err * (luma / 255.0), 0.0)
    if guidance.backend != "none":
        score = score * np.where(guidance.fg_mask, 1.4, 0.5)

    step = max(6, int(round(np.sqrt((w * h) / max(1, budget * 3)))))
    cands: list[tuple[float, int, int]] = []
    for py in range(step // 2, h, step):
        for px in range(step // 2, w, step):
            sc = float(score[py, px])
            if sc > 4.0:
                cands.append((sc, px, py))
    cands.sort(key=lambda t: -t[0])

    ops: list[dict[str, Any]] = []
    size = max(2.5, fine_size_px * 0.9)
    for _, px, py in cands[:budget]:
        ang = float(rng.uniform(-0.8, 0.8))
        dx = float(np.cos(ang) * size * 1.1 / max(1, w))
        dy = float(np.sin(ang) * size * 1.1 / max(1, h))
        cx, cy = px / max(1, w - 1), py / max(1, h - 1)
        pts = [
            [round(float(np.clip(cx - dx, 0.0, 1.0)), 5), round(float(np.clip(cy - dy, 0.0, 1.0)), 5), 0.82],
            [round(float(cx), 5), round(float(cy), 5), 0.98],
            [round(float(np.clip(cx + dx, 0.0, 1.0)), 5), round(float(np.clip(cy + dy, 0.0, 1.0)), 5), 0.72],
        ]
        col = [min(255, int(c) + 12) for c in target_rgb[py, px]]
        sem_tag = classify_point_semantic_tag(cx, cy, guidance)
        ops.append({
            "layer": "detail",
            "stage": "highlight",
            "brush_type": brush_type,
            "size_px": round(size, 2),
            "opacity": 0.96,
            "color": col,
            "points": pts,
            "tags": ["stage_highlight", sem_tag],
        })
    return ops


def _stroke_bbox(points: list[list[float]], size_px: float, w: int, h: int) -> tuple[int, int, int, int]:
    xs = [p[0] * (w - 1) for p in points]
    ys = [p[1] * (h - 1) for p in points]
    pad = max(4, int(np.ceil(size_px * 1.15)))
    x0 = max(0, int(np.floor(min(xs))) - pad)
    y0 = max(0, int(np.floor(min(ys))) - pad)
    x1 = min(w, int(np.ceil(max(xs))) + pad + 1)
    y1 = min(h, int(np.ceil(max(ys))) + pad + 1)
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def _build_boundary_distance_map(label_map: np.ndarray, guidance: SemanticGuidance) -> np.ndarray:
    """Compute Euclidean pixel distance to any SLIC, foreground, or face boundary."""
    h, w = label_map.shape
    edge = np.zeros((h, w), dtype=np.uint8)
    edge[:, :-1] |= (label_map[:, :-1] != label_map[:, 1:]).astype(np.uint8)
    edge[:-1, :] |= (label_map[:-1, :] != label_map[1:, :]).astype(np.uint8)
    edge[:, :-1] |= (guidance.fg_mask[:, :-1] != guidance.fg_mask[:, 1:]).astype(np.uint8)
    edge[:-1, :] |= (guidance.fg_mask[:-1, :] != guidance.fg_mask[1:, :]).astype(np.uint8)
    edge[:, :-1] |= (guidance.face_mask[:, :-1] != guidance.face_mask[:, 1:]).astype(np.uint8)
    edge[:-1, :] |= (guidance.face_mask[:-1, :] != guidance.face_mask[1:, :]).astype(np.uint8)
    if not np.any(edge):
        return np.full((h, w), 9999.0, dtype=np.float32)
    return cv2.distanceTransform(1 - edge, cv2.DIST_L2, 3).astype(np.float32)


def _crosses_boundary(
    points: list[list[float]],
    size_px: float,
    label_map: np.ndarray,
    guidance: SemanticGuidance,
    dist_map: np.ndarray,
) -> tuple[bool, int, bool, bool]:
    """Check if a stroke centerline OR brush radius reaches a semantic/SLIC boundary."""
    h, w = label_map.shape
    samples: list[tuple[int, int]] = []
    for i in range(len(points) - 1):
        x0, y0 = points[i][0], points[i][1]
        x1, y1 = points[i + 1][0], points[i + 1][1]
        for t in (0.0, 0.33, 0.67, 1.0):
            px = max(0, min(w - 1, int(round((x0 + t * (x1 - x0)) * (w - 1)))))
            py = max(0, min(h - 1, int(round((y0 + t * (y1 - y0)) * (h - 1)))))
            samples.append((px, py))
    if not samples:
        return False, 0, True, False
    mx, my = samples[len(samples) // 2]
    anchor_lbl = int(label_map[my, mx])
    anchor_fg = bool(guidance.fg_mask[my, mx])
    anchor_face = bool(guidance.face_mask[my, mx])
    risk_rad = size_px * 0.5 + 2.0
    for px, py in samples:
        if float(dist_map[py, px]) < risk_rad:
            return True, anchor_lbl, anchor_fg, anchor_face
        if bool(guidance.face_mask[py, px]) != anchor_face:
            return True, anchor_lbl, anchor_fg, anchor_face
        if bool(guidance.fg_mask[py, px]) != anchor_fg:
            return True, anchor_lbl, anchor_fg, anchor_face
        if int(label_map[py, px]) != anchor_lbl:
            return True, anchor_lbl, anchor_fg, anchor_face
    return False, anchor_lbl, anchor_fg, anchor_face


def _touches_protected_face(points: list[list[float]], guidance: SemanticGuidance) -> bool:
    if guidance.backend == "none" or not np.any(guidance.protected_face_mask):
        return False
    h, w = guidance.protected_face_mask.shape
    for p in points:
        px = max(0, min(w - 1, int(round(p[0] * (w - 1)))))
        py = max(0, min(h - 1, int(round(p[1] * (h - 1)))))
        if guidance.protected_face_mask[py, px]:
            return True
    return False


def _shorten_stroke_to_anchor(points: list[list[float]], scale: float = 0.52) -> list[list[float]]:
    if len(points) < 2:
        return points
    arr = np.asarray(points, dtype=np.float32)
    mid = arr[len(arr) // 2, :2]
    out = []
    for i in range(len(arr)):
        nx = float(np.clip(mid[0] + (arr[i, 0] - mid[0]) * scale, 0.0, 1.0))
        ny = float(np.clip(mid[1] + (arr[i, 1] - mid[1]) * scale, 0.0, 1.0))
        out.append([round(nx, 5), round(ny, 5), round(float(arr[i, 2]), 3)])
    return out


def _execute_with_self_correction(
    canvas: MyPaintCanvas,
    op: dict[str, Any],
    target_rgb: np.ndarray,
    label_map: np.ndarray,
    guidance: SemanticGuidance,
    dist_map: np.ndarray,
    stats: dict[str, int],
    push_undo_fn: Any = None,
    force_check: bool = False,
) -> dict[str, Any] | None:
    """Execute a stroke with boundary-distance + facial-part trial-and-undo guard."""
    size_px = float(op["size_px"])
    is_facial_detail = size_px < 10.0 and _touches_protected_face(op["points"], guidance)
    if size_px < 10.0 and not is_facial_detail and not force_check:
        _execute_op(canvas, op)
        return op

    crosses, anchor_lbl, anchor_fg, anchor_face = _crosses_boundary(
        op["points"], size_px, label_map, guidance, dist_map
    )
    if not crosses and not is_facial_detail:
        _execute_op(canvas, op)
        return op

    h, w = target_rgb.shape[:2]
    x0, y0, x1, y1 = _stroke_bbox(op["points"], size_px, w, h)
    before_rgb = _canvas_rgb(canvas)
    err_before = np.abs(target_rgb[y0:y1, x0:x1].astype(np.float32) - before_rgb[y0:y1, x0:x1].astype(np.float32)).mean(axis=2)

    outside_mask = (
        (label_map[y0:y1, x0:x1] != anchor_lbl)
        | (guidance.fg_mask[y0:y1, x0:x1] != anchor_fg)
        | (guidance.face_mask[y0:y1, x0:x1] != anchor_face)
    )

    def _is_acceptable(after_rgb: np.ndarray) -> bool:
        err_after = np.abs(target_rgb[y0:y1, x0:x1].astype(np.float32) - after_rgb[y0:y1, x0:x1].astype(np.float32)).mean(axis=2)
        total_delta = float(err_after.mean() - err_before.mean())
        if is_facial_detail and total_delta > 0.15:
            return False
        if not is_facial_detail and np.sum(outside_mask) > 12:
            changed_out = outside_mask & (
                np.abs(after_rgb[y0:y1, x0:x1].astype(np.float32) - before_rgb[y0:y1, x0:x1].astype(np.float32)).sum(axis=2) > 6.0
            )
            if np.sum(changed_out) > 10:
                # Reject if the stroke's color mismatches the outside region OR P85 error on changed pixels worsens sharply
                tgt_out_mean = target_rgb[y0:y1, x0:x1][changed_out].astype(np.float32).mean(axis=0)
                col_mismatch = float(np.abs(np.asarray(op["color"], dtype=np.float32) - tgt_out_mean).mean())
                p85_delta = float(np.percentile(err_after[changed_out] - err_before[changed_out], 85))
                if col_mismatch > 28.0 or p85_delta > 16.0:
                    return False
            out_delta = float(err_after[outside_mask].mean() - err_before[outside_mask].mean())
            if out_delta > 4.0:
                return False
        return total_delta <= 0.5

    if push_undo_fn is not None:
        canvas._push_undo = push_undo_fn
    try:
        _execute_op(canvas, op)
        after_rgb = _canvas_rgb(canvas)
        if _is_acceptable(after_rgb):
            stats["kept"] += 1
            return op

        canvas.undo(1)
        short_op = copy.deepcopy(op)
        short_op["points"] = _shorten_stroke_to_anchor(op["points"], scale=0.52)
        short_op["size_px"] = round(max(4.0, size_px * 0.78), 2)
        short_op["tags"] = list(dict.fromkeys(list(op.get("tags", [])) + ["self_corrected_trimmed"]))

        _execute_op(canvas, short_op)
        after_short = _canvas_rgb(canvas)
        if _is_acceptable(after_short):
            stats["trimmed"] += 1
            return short_op

        canvas.undo(1)
        stats["undone"] += 1
        return None
    finally:
        if push_undo_fn is not None:
            canvas._push_undo = lambda *a, **kw: None


def _underpaint_uncovered_mask(canvas: MyPaintCanvas, layer_name: str = "underpaint", alpha_thresh: int = 96) -> np.ndarray:
    """Return bool mask (H, W) of pixels not yet covered on the underpaint layer."""
    idx = canvas._find_idx(layer_name)
    if idx < 0:
        return np.zeros((canvas.height, canvas.width), dtype=bool)
    rgba = canvas._get_layer_rgba(canvas.layers[idx])
    return rgba[:, :, 3] < alpha_thresh


def _estimate_bristle_alpha_eff(size_px: float, opacity: float) -> float:
    """Estimate effective oil_bristle alpha response using calibrated empirical lookup table."""
    sizes = np.asarray([5.0, 12.0, 22.0], dtype=np.float32)
    ops = np.asarray([0.10, 0.18, 0.20, 0.22, 0.24, 0.28, 0.35], dtype=np.float32)
    table = np.asarray([
        [0.00, 0.36, 0.43, 0.50, 0.55, 0.64, 0.76],  # 5px
        [0.00, 0.00, 0.00, 0.11, 0.24, 0.42, 0.60],  # 12px
        [0.00, 0.00, 0.00, 0.09, 0.17, 0.33, 0.53],  # 22px
    ], dtype=np.float32)
    s = float(np.clip(size_px, sizes[0], sizes[-1]))
    o = float(np.clip(opacity, ops[0], ops[-1]))
    row_vals = np.asarray([np.interp(o, ops, table[i]) for i in range(len(sizes))], dtype=np.float32)
    return float(np.interp(s, sizes, row_vals))


def _build_grisaille_target(structure_ref: np.ndarray, warm_bias: float = 0.08) -> np.ndarray:
    """Build warm-neutral monochromatic value target for Grisaille underpainting."""
    lab = cv2.cvtColor(structure_ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 1] = np.clip(128.0 + warm_bias * 25.0, 0.0, 255.0)
    lab[:, :, 2] = np.clip(128.0 + warm_bias * 55.0, 0.0, 255.0)
    return cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _build_local_color_target(
    grisaille_rgb: np.ndarray,
    paint_target: np.ndarray,
    luma_transfer: float,
    chroma_transfer: float,
    guidance: SemanticGuidance,
) -> np.ndarray:
    """Inherit luminance from rendered Grisaille G while introducing chroma from paint_target T."""
    lab_g = cv2.cvtColor(grisaille_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_t = cv2.cvtColor(paint_target, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = grisaille_rgb.shape[:2]

    lam = np.full((h, w), float(luma_transfer), dtype=np.float32)
    k = np.full((h, w), float(chroma_transfer), dtype=np.float32)
    if guidance.backend != "none":
        k = np.where(guidance.fg_mask, k, min(float(chroma_transfer), 0.50))
        if np.any(guidance.protected_face_mask):
            prot = cv2.GaussianBlur(guidance.protected_face_mask.astype(np.float32), (0, 0), 1.5)
            lam = lam * (1.0 - 0.67 * prot)

    out_lab = np.empty_like(lab_g)
    out_lab[:, :, 0] = (1.0 - lam) * lab_g[:, :, 0] + lam * lab_t[:, :, 0]
    out_lab[:, :, 1] = (1.0 - k) * lab_g[:, :, 1] + k * lab_t[:, :, 1]
    out_lab[:, :, 2] = (1.0 - k) * lab_g[:, :, 2] + k * lab_t[:, :, 2]
    return cv2.cvtColor(np.clip(np.rint(out_lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _lab_to_rgb_gamut_compressed(lab_img: np.ndarray) -> np.ndarray:
    """Convert float32 Lab to uint8 RGB, compressing chroma toward neutral if out of gamut."""
    out_lab = np.clip(lab_img, 0.0, 255.0).copy()
    for _ in range(4):
        rgb_f = cv2.cvtColor(np.rint(out_lab).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        # Check if Lab->RGB->Lab roundtrip clipped significantly
        re_lab = cv2.cvtColor(rgb_f.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        oob = (np.abs(out_lab[:, :, 1] - re_lab[:, :, 1]) + np.abs(out_lab[:, :, 2] - re_lab[:, :, 2])) > 12.0
        if not np.any(oob):
            break
        out_lab[:, :, 1] = np.where(oob, 128.0 + 0.78 * (out_lab[:, :, 1] - 128.0), out_lab[:, :, 1])
        out_lab[:, :, 2] = np.where(oob, 128.0 + 0.78 * (out_lab[:, :, 2] - 128.0), out_lab[:, :, 2])
    return cv2.cvtColor(np.clip(np.rint(out_lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _build_residual_glaze_target(
    cur_rgb: np.ndarray,
    paint_target: np.ndarray,
    beta_l: float,
    beta_c: float,
    guidance: SemanticGuidance,
) -> np.ndarray:
    """Compute Lab residual pigment target P_L = C_L + beta_L*(T_L - C_L), P_ab = C_ab + beta_C*(T_ab - C_ab)."""
    lab_c = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_t = cv2.cvtColor(paint_target, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = cur_rgb.shape[:2]

    eff_bl = np.full((h, w), float(beta_l), dtype=np.float32)
    if guidance.backend != "none" and np.any(guidance.protected_face_mask):
        prot = cv2.GaussianBlur(guidance.protected_face_mask.astype(np.float32), (0, 0), 1.5)
        eff_bl = eff_bl * (1.0 - 0.55 * prot)

    p_lab = np.empty_like(lab_c)
    p_lab[:, :, 0] = np.clip(lab_c[:, :, 0] + eff_bl * (lab_t[:, :, 0] - lab_c[:, :, 0]), 0.0, 255.0)
    p_lab[:, :, 1] = np.clip(lab_c[:, :, 1] + float(beta_c) * (lab_t[:, :, 1] - lab_c[:, :, 1]), 0.0, 255.0)
    p_lab[:, :, 2] = np.clip(lab_c[:, :, 2] + float(beta_c) * (lab_t[:, :, 2] - lab_c[:, :, 2]), 0.0, 255.0)
    return _lab_to_rgb_gamut_compressed(p_lab)


def _execute_glaze_with_guard(
    canvas: MyPaintCanvas,
    op: dict[str, Any],
    paint_target: np.ndarray,
    label_map: np.ndarray,
    guidance: SemanticGuidance,
    dist_map: np.ndarray,
    glaze_stats: dict[str, Any],
    push_undo_fn: Any,
) -> dict[str, Any] | None:
    """Execute a glaze stroke and validate post-composite luma/chroma improvement (not pigment color)."""
    glaze_stats["attempted"] += 1
    size_px = float(op["size_px"])
    h, w = paint_target.shape[:2]
    x0, y0, x1, y1 = _stroke_bbox(op["points"], size_px, w, h)

    before_rgb = _canvas_rgb(canvas)
    b_lab = cv2.cvtColor(before_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
    t_lab = cv2.cvtColor(paint_target[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)

    crosses, anchor_lbl, anchor_fg, anchor_face = _crosses_boundary(
        op["points"], size_px, label_map, guidance, dist_map
    )
    outside_mask = (
        (label_map[y0:y1, x0:x1] != anchor_lbl)
        | (guidance.fg_mask[y0:y1, x0:x1] != anchor_fg)
        | (guidance.face_mask[y0:y1, x0:x1] != anchor_face)
    )

    canvas._push_undo = push_undo_fn
    try:
        _execute_op(canvas, op)
        after_rgb = _canvas_rgb(canvas)
        diff_px = np.abs(after_rgb[y0:y1, x0:x1].astype(np.float32) - before_rgb[y0:y1, x0:x1].astype(np.float32)).sum(axis=2)
        if int(np.sum(diff_px > 4.0)) < 6:
            glaze_stats["no_effect"] += 1
            glaze_stats["accepted"] += 1
            return op

        a_lab = cv2.cvtColor(after_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
        l_err_b = np.abs(b_lab[:, :, 0] - t_lab[:, :, 0])
        l_err_a = np.abs(a_lab[:, :, 0] - t_lab[:, :, 0])
        c_err_b = np.hypot(b_lab[:, :, 1] - t_lab[:, :, 1], b_lab[:, :, 2] - t_lab[:, :, 2])
        c_err_a = np.hypot(a_lab[:, :, 1] - t_lab[:, :, 1], a_lab[:, :, 2] - t_lab[:, :, 2])

        l_delta = float(l_err_a.mean() - l_err_b.mean())
        c_delta = float(c_err_a.mean() - c_err_b.mean())

        if l_delta > 4.5 or (crosses and np.sum(outside_mask) > 12 and float(l_err_a[outside_mask].mean() - l_err_b[outside_mask].mean()) > 4.0):
            canvas.undo(1)
            glaze_stats["rejected_luma_damage"] += 1
            return None
        if c_delta > 3.5:
            canvas.undo(1)
            glaze_stats["rejected_chroma_overshoot"] += 1
            return None

        glaze_stats["accepted"] += 1
        return op
    finally:
        canvas._push_undo = lambda *a, **kw: None


def _run_classical_glazing(
    content_rgb: np.ndarray,
    spec: dict[str, Any],
    label_map: np.ndarray,
    guidance: SemanticGuidance,
    dist_map: np.ndarray,
    base_target_rgb: np.ndarray,
    paint_target: np.ndarray,
    detail_target: np.ndarray,
    structure: _RegionStructure,
    rng: np.random.Generator,
    style_ref_rgb: np.ndarray | None,
    t0: float,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Execute 5-stage Classical Glazing (Imprimatura -> Grisaille -> Local Color -> Glaze -> Accents)."""
    h, w = content_rgb.shape[:2]
    g_cfg = spec["glazing"]
    p_cfg = spec["painting"]
    canvas_style = str(p_cfg["canvas_style"])
    brush_type = str(p_cfg["brush_type"])
    grain = float(p_cfg["grain"])

    layers = ["imprimatura", "grisaille", "local_color", "glaze_1", "glaze_2", "accents"]
    all_ops: list[dict[str, Any]] = []
    stage_counts: dict[str, int] = {}
    stage_previews: dict[str, np.ndarray] = {}
    self_corr_stats = {"kept": 0, "trimmed": 0, "undone": 0}
    glaze_stats: dict[str, Any] = {
        "attempted": 0,
        "accepted": 0,
        "no_effect": 0,
        "rejected_luma_damage": 0,
        "rejected_chroma_overshoot": 0,
        "effective_alpha_est": round(_estimate_bristle_alpha_eff(float(g_cfg["glaze_size_px"]), float(g_cfg["glaze_opacity"])), 3),
    }

    grisaille_target = _build_grisaille_target(base_target_rgb, float(g_cfg.get("grisaille_warm_bias", 0.08)))
    grisaille_coarse = _masked_gaussian_rgb(grisaille_target, 22.0 * 0.20, guidance)
    grisaille_mid = _masked_gaussian_rgb(grisaille_target, 11.0 * 0.12, guidance)

    canvas = MyPaintCanvas(w, h, style=canvas_style, grain=grain)
    orig_push_undo = canvas._push_undo
    canvas.capture_frame = lambda *a, **kw: None
    canvas._push_undo = lambda *a, **kw: None

    try:
        _ensure_layers(canvas, layers)

        # Stage 1: Imprimatura warm ground (dynamic spacing based on brush size + alternating direction)
        imp_col = [int(c) for c in g_cfg.get("imprimatura_tint", [160, 126, 95])]
        imp_op_val = float(g_cfg.get("imprimatura_opacity", 0.90))
        imp_size = 34.0
        imp_spacing = imp_size * 0.60
        n_rows = max(2, int(np.ceil(float(h) / imp_spacing)) + 1)
        rows_y = np.linspace(0.0, 1.0, n_rows)
        imp_ops: list[dict[str, Any]] = []
        for r_idx, ry in enumerate(rows_y):
            segs = [(0.0, 0.55), (0.45, 1.0)] if (r_idx % 2 == 0) else [(1.0, 0.45), (0.55, 0.0)]
            for x_start, x_end in segs:
                xm = 0.5 * (x_start + x_end)
                op = {
                    "layer": "imprimatura",
                    "stage": "imprimatura",
                    "brush_type": brush_type,
                    "size_px": imp_size,
                    "opacity": round(imp_op_val, 4),
                    "color": imp_col,
                    "points": [
                        [round(x_start, 4), round(float(ry), 4), 0.86],
                        [round(xm, 4), round(float(ry), 4), 0.94],
                        [round(x_end, 4), round(float(ry), 4), 0.86],
                    ],
                    "tags": ["stage_imprimatura", "semantic_all"],
                }
                _execute_op(canvas, op)
                imp_ops.append(op)
        # Residual imprimatura uncovered check
        imp_uncov = _underpaint_uncovered_mask(canvas, "imprimatura", alpha_thresh=96)
        if float(np.mean(imp_uncov)) > 0.01:
            ys_u, xs_u = np.where(imp_uncov)
            step_u = max(1, len(ys_u) // 16)
            for idx_u in range(0, len(ys_u), step_u):
                uy = float(ys_u[idx_u]) / max(1, h - 1)
                ux = float(xs_u[idx_u]) / max(1, w - 1)
                op = {
                    "layer": "imprimatura",
                    "stage": "imprimatura",
                    "brush_type": brush_type,
                    "size_px": imp_size * 0.75,
                    "opacity": round(imp_op_val, 4),
                    "color": imp_col,
                    "points": [
                        [round(max(0.0, ux - 0.08), 4), round(uy, 4), 0.85],
                        [round(ux, 4), round(uy, 4), 0.94],
                        [round(min(1.0, ux + 0.08), 4), round(uy, 4), 0.85],
                    ],
                    "tags": ["stage_imprimatura", "imprimatura_gapfill", "semantic_all"],
                }
                _execute_op(canvas, op)
                imp_ops.append(op)
        all_ops.extend(imp_ops)
        stage_counts["imprimatura"] = len(imp_ops)
        stage_counts["imprimatura_uncov_pct"] = round(
            float(np.mean(_underpaint_uncovered_mask(canvas, "imprimatura", alpha_thresh=96))) * 100.0, 2
        )
        stage_previews["01_imprimatura"] = _canvas_rgb(canvas)

        # Stage 2: Grisaille monochromatic value underpainting
        g_op_val = float(g_cfg.get("grisaille_opacity", 0.86))
        g_stages = [
            ("grisaille_coarse", 20.0, int(g_cfg.get("grisaille_coarse_budget", 190)), grisaille_coarse, None),
            ("grisaille_mid", 10.5, int(g_cfg.get("grisaille_mid_budget", 250)), grisaille_mid, structure),
            ("grisaille_detail", 5.0, int(g_cfg.get("grisaille_detail_budget", 90)), grisaille_target, structure),
        ]
        g_count = 0
        for gst_name, g_sz, g_bgt, g_tgt, g_str in g_stages:
            if g_bgt <= 0:
                continue
            planned = oil_plan_strokes(target=g_tgt, canvas=_canvas_rgb(canvas), size=g_sz, rng=rng, budget=g_bgt, structure=g_str)
            for st in planned:
                pts = [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 3)] for p in st["points"]]
                mid_pt = pts[len(pts) // 2]
                sem_tag = classify_point_semantic_tag(mid_pt[0], mid_pt[1], guidance)
                op = {
                    "layer": "grisaille",
                    "stage": "grisaille",
                    "brush_type": brush_type,
                    "size_px": round(float(st["size_px"]), 2),
                    "opacity": round(g_op_val, 4),
                    "color": [int(c) for c in st["color"]],
                    "points": pts,
                    "tags": ["stage_grisaille", gst_name, sem_tag],
                }
                kept = _execute_with_self_correction(
                    canvas, op, g_tgt, label_map, guidance, dist_map, self_corr_stats, push_undo_fn=orig_push_undo
                )
                if kept is not None:
                    all_ops.append(kept)
                    g_count += 1
        stage_counts["grisaille"] = g_count
        grisaille_rgb = _canvas_rgb(canvas)
        stage_previews["02_grisaille"] = grisaille_rgb

        # Stage 3: Local color (inherits actual rendered Grisaille luminance!)
        loc_target = _build_local_color_target(
            grisaille_rgb,
            paint_target,
            float(g_cfg.get("local_luma_transfer", 0.15)),
            float(g_cfg.get("local_chroma_transfer", 0.60)),
            guidance,
        )
        loc_sz = float(g_cfg.get("local_size_px", 14.0))
        loc_op = float(g_cfg.get("local_opacity", 0.26))
        loc_bgt = int(g_cfg.get("local_budget", 180))
        loc_cnt = 0
        if loc_bgt > 0:
            planned = oil_plan_strokes(target=loc_target, canvas=grisaille_rgb, size=loc_sz, rng=rng, budget=loc_bgt, structure=structure)
            for st in planned:
                pts = [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 3)] for p in st["points"]]
                mid_pt = pts[len(pts) // 2]
                sem_tag = classify_point_semantic_tag(mid_pt[0], mid_pt[1], guidance)
                op = {
                    "layer": "local_color",
                    "stage": "local_color",
                    "brush_type": brush_type,
                    "size_px": round(float(st["size_px"]), 2),
                    "opacity": round(loc_op, 4),
                    "color": [int(c) for c in st["color"]],
                    "points": pts,
                    "tags": ["stage_local_color", sem_tag],
                }
                kept = _execute_glaze_with_guard(
                    canvas, op, loc_target, label_map, guidance, dist_map, glaze_stats, orig_push_undo
                )
                if kept is not None:
                    all_ops.append(kept)
                    loc_cnt += 1
        stage_counts["local_color"] = loc_cnt
        stage_previews["03_local_color"] = _canvas_rgb(canvas)

        # Stage 4: Multi-pass Lab-residual Glazing
        glaze_passes = int(g_cfg.get("glaze_passes", 2))
        gl_sz = float(g_cfg.get("glaze_size_px", 12.0))
        gl_op = float(g_cfg.get("glaze_opacity", 0.23))
        gl_bgt = int(g_cfg.get("glaze_budget_per_pass", 130))
        beta_l = float(g_cfg.get("beta_luma", 0.55))
        beta_c_cfg = float(g_cfg.get("beta_chroma", 1.55))
        beta_max = float(g_cfg.get("beta_max", 2.0))
        if g_cfg.get("adaptive_beta", True):
            alpha_eff = _estimate_bristle_alpha_eff(gl_sz, gl_op)
            beta_c = float(np.clip(float(g_cfg.get("desired_gain", 0.30)) / max(alpha_eff, 0.05), 0.7, beta_max))
        else:
            beta_c = beta_c_cfg
        glaze_stats["effective_beta_chroma"] = round(beta_c, 3)

        preview_keys = ["04_glaze_1", "05_glaze_2"]
        for p_idx in range(glaze_passes):
            cur_gl_rgb = _canvas_rgb(canvas)
            gl_target = _build_residual_glaze_target(cur_gl_rgb, paint_target, beta_l, beta_c, guidance)
            lname = f"glaze_{min(2, p_idx + 1)}"
            gl_cnt = 0
            if gl_bgt > 0:
                planned = oil_plan_strokes(target=gl_target, canvas=cur_gl_rgb, size=gl_sz, rng=rng, budget=gl_bgt, structure=structure)
                for st in planned:
                    pts = [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 3)] for p in st["points"]]
                    mid_pt = pts[len(pts) // 2]
                    sem_tag = classify_point_semantic_tag(mid_pt[0], mid_pt[1], guidance)
                    op = {
                        "layer": lname,
                        "stage": lname,
                        "brush_type": brush_type,
                        "size_px": round(float(st["size_px"]), 2),
                        "opacity": round(gl_op, 4),
                        "color": [int(c) for c in st["color"]],
                        "points": pts,
                        "tags": [f"stage_{lname}", sem_tag],
                    }
                    kept = _execute_glaze_with_guard(
                        canvas, op, paint_target, label_map, guidance, dist_map, glaze_stats, orig_push_undo
                    )
                    if kept is not None:
                        all_ops.append(kept)
                        gl_cnt += 1
            stage_counts[lname] = stage_counts.get(lname, 0) + gl_cnt
            if p_idx < len(preview_keys):
                stage_previews[preview_keys[p_idx]] = _canvas_rgb(canvas)

        # Stage 5: Accents (opaque dark anchors & specular highlights)
        acc_sz = float(g_cfg.get("accents_size_px", 4.5))
        acc_op = float(g_cfg.get("accents_opacity", 0.94))
        acc_bgt = int(g_cfg.get("accents_budget", 100))
        acc_cnt = 0
        if acc_bgt > 0:
            planned = oil_plan_strokes(target=detail_target, canvas=_canvas_rgb(canvas), size=acc_sz, rng=rng, budget=acc_bgt, structure=structure)
            for st in planned:
                pts = [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 3)] for p in st["points"]]
                mid_pt = pts[len(pts) // 2]
                sem_tag = classify_point_semantic_tag(mid_pt[0], mid_pt[1], guidance)
                op = {
                    "layer": "accents",
                    "stage": "accents",
                    "brush_type": brush_type,
                    "size_px": round(float(st["size_px"]), 2),
                    "opacity": round(acc_op, 4),
                    "color": [int(c) for c in st["color"]],
                    "points": pts,
                    "tags": ["stage_accents", sem_tag],
                }
                kept = _execute_with_self_correction(
                    canvas, op, detail_target, label_map, guidance, dist_map, self_corr_stats, push_undo_fn=orig_push_undo
                )
                if kept is not None:
                    all_ops.append(kept)
                    acc_cnt += 1
        stage_counts["accents"] = acc_cnt
        stage_previews["06_accents"] = _canvas_rgb(canvas)

        # Compute base transmittance from transparent layers (local_color, glaze_1, glaze_2)
        trans = np.ones((h, w), dtype=np.float32)
        for tname in ("local_color", "glaze_1", "glaze_2"):
            tidx = canvas._find_idx(tname)
            if tidx >= 0:
                a = canvas._get_layer_rgba(canvas.layers[tidx])[:, :, 3].astype(np.float32) / 255.0
                trans *= (1.0 - a)
        glaze_base_transmittance = round(float(np.mean(trans)), 4)
        live_rgb = _canvas_rgb(canvas)
    finally:
        canvas.close()

    strokes_doc = {
        "version": "2.0",
        "style_name": spec["name"],
        "width": w,
        "height": h,
        "canvas_style": canvas_style,
        "grain": grain,
        "seed": int(spec["seed"]),
        "layers": layers,
        "ops": all_ops,
    }
    rendered_rgb = replay_strokes_json(strokes_doc)
    stage_previews["07_final"] = rendered_rgb
    live_replay_mae = round(float(np.mean(np.abs(live_rgb.astype(np.float32) - rendered_rgb.astype(np.float32)))), 4)

    lab_out = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_tgt = cv2.cvtColor(paint_target, cv2.COLOR_RGB2LAB).astype(np.float32)
    glaze_chroma_error = round(float(np.mean(np.hypot(lab_out[:, :, 1] - lab_tgt[:, :, 1], lab_out[:, :, 2] - lab_tgt[:, :, 2]))), 3)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    eng_meta = {
        "schema_valid": True,
        "deterministic_seed": int(spec["seed"]),
        "elapsed_ms": elapsed_ms,
        "total_ops": len(all_ops),
        "stage_counts": stage_counts,
        "slic_regions": int(label_map.max()),
        "semantic_backend": guidance.backend,
        "self_correction": self_corr_stats,
        "live_replay_mae": live_replay_mae,
        "glazing_stats": glaze_stats,
        "glazing_diagnostics": {
            "grisaille_luma_ssim": round(_lowfreq_luma_ssim(content_rgb, grisaille_rgb), 4),
            "grisaille_luma_retention": round(_lowfreq_luma_ssim(grisaille_rgb, rendered_rgb), 4),
            "glaze_chroma_error": glaze_chroma_error,
            "glaze_base_transmittance": glaze_base_transmittance,
        },
    }
    report = evaluate_style_transfer(
        content_rgb=content_rgb,
        stylized_rgb=rendered_rgb,
        style_spec=spec,
        style_ref_rgb=style_ref_rgb,
        engineering_meta=eng_meta,
        protected_face_mask=guidance.protected_face_mask if guidance.backend != "none" else None,
        label_map=label_map,
        strokes_ops=all_ops,
    )
    report["style_name"] = spec["name"]
    report["_stage_previews"] = stage_previews
    return strokes_doc, rendered_rgb, report


def _ensure_layers(canvas: MyPaintCanvas, layer_names: list[str]) -> None:
    for lname in layer_names:
        if canvas._find_idx(lname) < 0:
            canvas.create_layer(lname)


def _execute_op(canvas: MyPaintCanvas, op: dict[str, Any]) -> None:
    canvas.draw_brush_strokes(
        layer=str(op["layer"]),
        stage=str(op.get("stage", op["layer"])),
        brush_type=str(op["brush_type"]),
        strokes=[{
            "points": op["points"],
            "color": op["color"],
            "size_px": float(op["size_px"]),
            "opacity": float(op["opacity"]),
            "taper": False,
            "organic": 0.11,
        }],
        color=op["color"],
        size_px=float(op["size_px"]),
        opacity=float(op["opacity"]),
        capture_every=0,
    )


def replay_strokes_json(strokes_doc: dict[str, Any]) -> np.ndarray:
    """Replay a saved strokes.json document on a fresh MyPaintCanvas and return RGB uint8 image."""
    w = int(strokes_doc["width"])
    h = int(strokes_doc["height"])
    canvas_style = str(strokes_doc.get("canvas_style", "oil"))
    grain = float(strokes_doc.get("grain", 0.0))
    layers = list(strokes_doc.get("layers", ["underpaint", "mid", "detail", "contour"]))

    canvas = MyPaintCanvas(w, h, style=canvas_style, grain=grain)
    try:
        canvas.capture_frame = lambda *a, **kw: None
        canvas._push_undo = lambda *a, **kw: None
        _ensure_layers(canvas, layers)
        for op in strokes_doc.get("ops", []):
            _execute_op(canvas, op)
        return _canvas_rgb(canvas)
    finally:
        canvas.close()


def stylize_image_to_strokes(
    content_rgb: np.ndarray,
    style_spec: dict[str, Any],
    style_ref_rgb: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Run deterministic hierarchical physical-brush planning and return (strokes_doc, rendered_rgb, report)."""
    t0 = time.perf_counter()
    spec = validate_style_spec(style_spec)
    if style_ref_rgb is not None:
        spec = apply_style_ref_to_spec(spec, style_ref_rgb)

    h, w = content_rgb.shape[:2]
    rng = np.random.default_rng(int(spec["seed"]))
    label_map = _build_label_map(content_rgb, spec["segmentation"])
    guidance = build_semantic_guidance(content_rgb, spec.get("semantic"))
    dist_map = _build_boundary_distance_map(label_map, guidance)
    color_mapper = ColorMapper(content_rgb, spec["color"])
    base_target_rgb = _build_stylized_target(
        content_rgb,
        label_map,
        color_mapper,
        float(spec["segmentation"].get("flatten_regions", 0.0)),
    )
    target_rgb = _build_paint_target(base_target_rgb, spec.get("paint_target"), guidance=guidance)
    detail_target_rgb = _build_detail_target(target_rgb, base_target_rgb, guidance)
    bw_cfg = spec.get("brushwork", {})
    plan_cfg = spec.get("planning", {})
    cons_cfg = spec.get("constructive", {})
    kuw_cfg = spec.get("kuwahara", {})
    shared_tensor = _compute_shared_structure_tensor(
        base_target_rgb, sigma=float(kuw_cfg.get("tensor_sigma", 2.0))
    )
    kuw_target: np.ndarray | None = None
    kuwahara_ms = 0.0
    if kuw_cfg.get("enabled"):
        tk0 = time.perf_counter()
        kuw_target = _anisotropic_kuwahara(target_rgb, shared_tensor[0], shared_tensor[1], kuw_cfg)
        kuwahara_ms = round((time.perf_counter() - tk0) * 1000.0, 2)

    structure = _RegionStructure(
        base_target_rgb,
        label_map,
        guidance=guidance,
        brushwork_cfg=bw_cfg,
        shared_tensor=shared_tensor,
        cons_cfg=cons_cfg,
    )

    p_cfg = spec["painting"]
    if spec.get("glazing", {}).get("enabled"):
        return _run_classical_glazing(
            content_rgb=content_rgb,
            spec=spec,
            label_map=label_map,
            guidance=guidance,
            dist_map=dist_map,
            base_target_rgb=base_target_rgb,
            paint_target=target_rgb,
            detail_target=detail_target_rgb,
            structure=structure,
            rng=rng,
            style_ref_rgb=style_ref_rgb,
            t0=t0,
        )

    stage_targets = _build_stage_targets(
        target_rgb, detail_target_rgb, guidance, p_cfg, plan_cfg, kuw_target=kuw_target, kuw_cfg=kuw_cfg
    )
    use_sem_order = bool(plan_cfg.get("semantic_order", False))
    canvas_style = str(p_cfg["canvas_style"])
    brush_type = str(p_cfg["brush_type"])
    grain = float(p_cfg["grain"])
    base_opacity = float(p_cfg["opacity"])
    lo_cfg = spec.get("layer_opacity", {})

    layers = ["underpaint", "mid", "transition", "detail", "contour"]
    stages = [
        ("underpaint", float(p_cfg["coarse_size_px"]), int(p_cfg["coarse_budget"]), None, float(lo_cfg.get("underpaint", min(1.0, base_opacity * 0.96)))),
        ("mid", float(p_cfg["mid_size_px"]), int(p_cfg["mid_budget"]), structure, float(lo_cfg.get("mid", base_opacity))),
        ("detail", float(p_cfg["fine_size_px"]), int(p_cfg["fine_budget"]), structure, float(lo_cfg.get("detail", min(1.0, base_opacity * 0.98)))),
    ]

    all_ops: list[dict[str, Any]] = []
    stage_counts: dict[str, int] = {}
    stage_previews: dict[str, np.ndarray] = {}
    self_corr_stats = {"kept": 0, "trimmed": 0, "undone": 0}

    canvas = MyPaintCanvas(w, h, style=canvas_style, grain=grain)
    orig_push_undo = canvas._push_undo
    canvas.capture_frame = lambda *a, **kw: None
    canvas._push_undo = lambda *a, **kw: None
    try:
        _ensure_layers(canvas, layers)
        for stage_name, size_px, budget, struct_arg, op_val in stages:
            if budget <= 0:
                stage_counts[stage_name] = 0
                stage_previews[stage_name] = _canvas_rgb(canvas)
                continue
            stage_target_rgb = stage_targets.get(stage_name, target_rgb)
            cur_rgb = _canvas_rgb(canvas)
            planned = oil_plan_strokes(
                target=stage_target_rgb,
                canvas=cur_rgb,
                size=size_px,
                rng=rng,
                budget=budget,
                structure=struct_arg,
            )
            if use_sem_order:
                planned = _semantic_sort_strokes(planned, guidance)
            stage_ops: list[dict[str, Any]] = []
            for st_idx, st in enumerate(planned):
                raw_pts = [[float(p[0]), float(p[1]), float(p[2])] for p in st["points"]]
                raw_col = [int(c) for c in st["color"]]
                is_prot_detail = stage_name == "detail" and _touches_protected_face(raw_pts, guidance)
                if stage_name in ("mid", "detail"):
                    eff_bw = (
                        {
                            **bw_cfg,
                            "angle_jitter": float(bw_cfg.get("angle_jitter", 6.0)) * 0.25,
                            "broken_color": float(bw_cfg.get("broken_color", 0.0)) * 0.25,
                            "curvature": 1.0 + (float(bw_cfg.get("curvature", 1.0)) - 1.0) * 0.25,
                        }
                        if is_prot_detail
                        else bw_cfg
                    )
                    pts, col = _apply_brushwork_to_stroke(raw_pts, raw_col, eff_bw, rng, st_idx)
                else:
                    pts = [[round(p[0], 5), round(p[1], 5), round(p[2], 3)] for p in raw_pts]
                    col = raw_col
                eff_op_val = max(float(op_val), 0.96) if is_prot_detail else float(op_val)
                mid_pt = pts[len(pts) // 2]
                sem_tag = classify_point_semantic_tag(mid_pt[0], mid_pt[1], guidance)
                op = {
                    "layer": stage_name,
                    "stage": stage_name,
                    "brush_type": brush_type,
                    "size_px": round(float(st["size_px"]), 2),
                    "opacity": round(eff_op_val, 4),
                    "color": col,
                    "points": pts,
                    "tags": [f"stage_{stage_name}", sem_tag],
                }
                kept_op = _execute_with_self_correction(
                    canvas, op, stage_target_rgb, label_map, guidance, dist_map, self_corr_stats, push_undo_fn=orig_push_undo
                )
                if kept_op is not None:
                    stage_ops.append(kept_op)
            all_ops.extend(stage_ops)
            stage_counts[stage_name] = len(stage_ops)

            if stage_name == "underpaint":
                uncovered = _underpaint_uncovered_mask(canvas, "underpaint")
                uncovered_before = float(np.mean(uncovered))
                fill_budget = max(32, int(round(budget * 0.5)))
                for _ in range(2):
                    if float(np.mean(uncovered)) <= 0.015:
                        break
                    cur_fill_rgb = _canvas_rgb(canvas)
                    fill_planned = oil_plan_strokes(
                        target=stage_target_rgb,
                        canvas=cur_fill_rgb,
                        size=max(6.0, size_px * 0.82),
                        rng=rng,
                        budget=fill_budget,
                        focus=uncovered.astype(np.float32),
                        structure=None,
                    )
                    if use_sem_order:
                        fill_planned = _semantic_sort_strokes(fill_planned, guidance)
                    if not fill_planned:
                        break
                    for st in fill_planned:
                        pts = [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 3)] for p in st["points"]]
                        mid_pt = pts[len(pts) // 2]
                        sem_tag = classify_point_semantic_tag(mid_pt[0], mid_pt[1], guidance)
                        op = {
                            "layer": "underpaint",
                            "stage": "underpaint",
                            "brush_type": brush_type,
                            "size_px": round(float(st["size_px"]), 2),
                            "opacity": round(float(op_val), 4),
                            "color": [int(c) for c in st["color"]],
                            "points": pts,
                            "tags": ["stage_underpaint", "underpaint_gapfill", sem_tag],
                        }
                        kept_fill = _execute_with_self_correction(
                            canvas, op, stage_target_rgb, label_map, guidance, dist_map, self_corr_stats, push_undo_fn=orig_push_undo
                        )
                        if kept_fill is not None:
                            all_ops.append(kept_fill)
                            stage_counts["underpaint"] += 1
                    uncovered = _underpaint_uncovered_mask(canvas, "underpaint")
                uncovered_after = float(np.mean(uncovered))
                stage_counts["underpaint_gapfill_pct_before"] = round(uncovered_before * 100.0, 2)
                stage_counts["underpaint_gapfill_pct_after"] = round(uncovered_after * 100.0, 2)

                # C0.1: Targeted small boundary gap-fill for visible white slivers near semantic/SLIC edges
                cur_gap_rgb = _canvas_rgb(canvas)
                cur_luma = cv2.cvtColor(cur_gap_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                tgt_luma = cv2.cvtColor(stage_target_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                near_bnd = dist_map <= 6.0
                visible_gap = uncovered & near_bnd & ((cur_luma - tgt_luma) > 35.0)
                if int(np.sum(visible_gap)) > 16:
                    gap_focus = cv2.dilate(visible_gap.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
                    bnd_planned = oil_plan_strokes(
                        target=stage_target_rgb,
                        canvas=cur_gap_rgb,
                        size=6.0,
                        rng=rng,
                        budget=40,
                        focus=gap_focus,
                        structure=structure,
                    )
                    bnd_filled = 0
                    for st in bnd_planned:
                        pts = [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 3)] for p in st["points"]]
                        mid_pt = pts[len(pts) // 2]
                        sem_tag = classify_point_semantic_tag(mid_pt[0], mid_pt[1], guidance)
                        op = {
                            "layer": "underpaint",
                            "stage": "underpaint",
                            "brush_type": brush_type,
                            "size_px": round(float(st["size_px"]), 2),
                            "opacity": round(min(0.98, max(0.92, float(op_val))), 4),
                            "color": [int(c) for c in st["color"]],
                            "points": pts,
                            "tags": ["stage_underpaint", "underpaint_boundary_gapfill", sem_tag],
                        }
                        kept_bnd = _execute_with_self_correction(
                            canvas, op, stage_target_rgb, label_map, guidance, dist_map,
                            self_corr_stats, push_undo_fn=orig_push_undo, force_check=True,
                        )
                        if kept_bnd is not None:
                            all_ops.append(kept_bnd)
                            stage_counts["underpaint"] += 1
                            bnd_filled += 1
                    stage_counts["underpaint_boundary_gapfill"] = bnd_filled

            stage_previews[stage_name] = _canvas_rgb(canvas)

            if stage_name == "mid":
                trans_ops = _plan_transition_ops(
                    target_rgb,
                    base_target_rgb,
                    _canvas_rgb(canvas),
                    dist_map,
                    guidance,
                    structure,
                    spec.get("transition", {}),
                    float(lo_cfg.get("transition", 0.28)),
                    brush_type,
                    rng,
                )
                for top in trans_ops:
                    _execute_op(canvas, top)
                all_ops.extend(trans_ops)
                stage_counts["transition"] = len(trans_ops)
                stage_previews["transition"] = _canvas_rgb(canvas)

        hl_ops = _extract_highlight_ops(
            target_rgb, _canvas_rgb(canvas), bw_cfg, guidance, brush_type, float(p_cfg["fine_size_px"]), rng
        )
        for op in hl_ops:
            _execute_op(canvas, op)
        all_ops.extend(hl_ops)
        stage_counts["highlight"] = len(hl_ops)

        bg_sup = bool(spec.get("semantic", {}).get("bg_contour_suppress", True))
        contour_ops = _extract_contour_ops(
            content_rgb, color_mapper, spec["contour"], guidance=guidance, bg_suppress=bg_sup
        )
        for op in contour_ops:
            _execute_op(canvas, op)
        all_ops.extend(contour_ops)
        stage_counts["contour"] = len(contour_ops)
        live_rgb = _canvas_rgb(canvas)
    finally:
        canvas.close()

    strokes_doc = {
        "version": "2.0",
        "style_name": spec["name"],
        "width": w,
        "height": h,
        "canvas_style": canvas_style,
        "grain": grain,
        "seed": int(spec["seed"]),
        "layers": layers,
        "ops": all_ops,
    }
    rendered_rgb = replay_strokes_json(strokes_doc)
    live_replay_mae = round(
        float(np.mean(np.abs(live_rgb.astype(np.float32) - rendered_rgb.astype(np.float32)))), 4
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    eng_meta = {
        "schema_valid": True,
        "deterministic_seed": int(spec["seed"]),
        "elapsed_ms": elapsed_ms,
        "total_ops": len(all_ops),
        "stage_counts": stage_counts,
        "slic_regions": int(label_map.max()),
        "semantic_backend": guidance.backend,
        "self_correction": self_corr_stats,
        "live_replay_mae": live_replay_mae,
        "kuwahara_ms": kuwahara_ms,
    }
    report = evaluate_style_transfer(
        content_rgb=content_rgb,
        stylized_rgb=rendered_rgb,
        style_spec=spec,
        style_ref_rgb=style_ref_rgb,
        engineering_meta=eng_meta,
        protected_face_mask=guidance.protected_face_mask if guidance.backend != "none" else None,
        label_map=label_map,
        strokes_ops=all_ops,
    )
    report["style_name"] = spec["name"]
    report["_stage_previews"] = stage_previews
    return strokes_doc, rendered_rgb, report
