from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.base import PainterEngine, PaintRequest, StrokeEvent

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


def _zhang_suen_thinning(binary_mask: np.ndarray) -> np.ndarray:
    """Fast vectorized Zhang-Suen thinning on a 0/1 uint8 mask."""
    img = (binary_mask > 0).astype(np.uint8)
    padded = np.pad(img, 1, mode="constant", constant_values=0)

    changed = True
    iters = 0
    while changed and iters < 64:
        changed = False
        iters += 1
        for step in (0, 1):
            P = padded
            p2 = P[:-2, 1:-1]
            p3 = P[:-2, 2:]
            p4 = P[1:-1, 2:]
            p5 = P[2:, 2:]
            p6 = P[2:, 1:-1]
            p7 = P[2:, :-2]
            p8 = P[1:-1, :-2]
            p9 = P[:-2, :-2]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if step == 0:
                cond_adj = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond_adj = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)

            to_delete = (
                (P[1:-1, 1:-1] == 1)
                & (neighbors >= 2)
                & (neighbors <= 6)
                & (transitions == 1)
                & cond_adj
            )
            if np.any(to_delete):
                P[1:-1, 1:-1][to_delete] = 0
                changed = True

    return padded[1:-1, 1:-1]


def _trace_skeleton_chains(skel: np.ndarray, min_len: int = 4) -> list[np.ndarray]:
    """Trace 8-connected 1-pixel edge/skeleton map into ordered polylines (N, 2) in (x, y)."""
    h, w = skel.shape
    ys, xs = np.where(skel > 0)
    if len(xs) == 0:
        return []

    padded = np.pad(skel.astype(np.uint8), 1, mode="constant", constant_values=0)
    deg_map = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )

    visited = np.zeros_like(skel, dtype=bool)
    neighbors_offsets = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]

    def trace_from(start_y: int, start_x: int) -> list[tuple[int, int]]:
        chain = [(start_x, start_y)]
        visited[start_y, start_x] = True
        cy, cx = start_y, start_x
        prev_dy, prev_dx = 0, 0

        while True:
            best_ny, best_nx = -1, -1
            best_score = -999.0
            for dy, dx in neighbors_offsets:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] > 0 and not visited[ny, nx]:
                    dot = dy * prev_dy + dx * prev_dx
                    ortho_bonus = 0.25 if (dy == 0 or dx == 0) else 0.0
                    score = dot + ortho_bonus
                    if score > best_score:
                        best_score = score
                        best_ny, best_nx = ny, nx

            if best_ny < 0:
                break
            prev_dy, prev_dx = best_ny - cy, best_nx - cx
            cy, cx = best_ny, best_nx
            visited[cy, cx] = True
            chain.append((cx, cy))

            if deg_map[cy, cx] >= 3 and len(chain) >= 10:
                break

        return chain

    chains: list[np.ndarray] = []

    ep_ys, ep_xs = np.where((skel > 0) & (deg_map == 1))
    for y, x in zip(ep_ys.tolist(), ep_xs.tolist()):
        if visited[y, x]:
            continue
        ch = trace_from(y, x)
        if len(ch) >= min_len:
            chains.append(np.array(ch, dtype=np.float32))

    for y, x in zip(ys.tolist(), xs.tolist()):
        if visited[y, x]:
            continue
        ch = trace_from(y, x)
        if len(ch) >= min_len:
            chains.append(np.array(ch, dtype=np.float32))

    return chains


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-5 else np.zeros(2, dtype=np.float32)


def _bridge_chain_gaps(
    chains: list[np.ndarray],
    max_gap_px: float = 7.5,
    min_cos: float = 0.52,
) -> list[np.ndarray]:
    """
    Directional endpoint bridging:
      - Connects broken colinear segments within max_gap_px when tangents align,
        without merging parallel lines into honeycombs.
      - Closes self-loops when a chain's own endpoints are within max_gap_px.
    """
    if len(chains) <= 1:
        return chains

    active = [c for c in chains if len(c) >= 2]
    merged = True
    passes = 0
    while merged and passes < 3:
        merged = False
        passes += 1
        n = len(active)
        if n <= 1:
            break

        starts = np.array([c[0] for c in active], dtype=np.float32)
        ends = np.array([c[-1] for c in active], dtype=np.float32)
        # Outgoing tangents at start (pointing backward) and end (pointing forward)
        t_start = np.array([_unit_vec(c[0] - c[min(3, len(c) - 1)]) for c in active], dtype=np.float32)
        t_end = np.array([_unit_vec(c[-1] - c[max(0, len(c) - 4)]) for c in active], dtype=np.float32)

        consumed = np.zeros(n, dtype=bool)
        next_active: list[np.ndarray] = []
        gap_sq = max_gap_px * max_gap_px

        for i in range(n):
            if consumed[i]:
                continue
            consumed[i] = True
            curr = active[i]

            # Greedily extend curr's tail
            while True:
                tail = curr[-1]
                tail_dir = _unit_vec(curr[-1] - curr[max(0, len(curr) - 4)])

                ds = np.sum((starts - tail) ** 2, axis=1)
                de = np.sum((ends - tail) ** 2, axis=1)
                ds[consumed] = np.inf
                de[consumed] = np.inf

                best_j = -1
                best_d2 = gap_sq
                best_flip = False

                cand_s = int(np.argmin(ds))
                if ds[cand_s] <= best_d2:
                    bridge = _unit_vec(starts[cand_s] - tail)
                    in_dir = -t_start[cand_s]
                    if np.dot(tail_dir, bridge) >= min_cos and np.dot(bridge, in_dir) >= min_cos:
                        best_j = cand_s
                        best_d2 = float(ds[cand_s])
                        best_flip = False

                cand_e = int(np.argmin(de))
                if de[cand_e] <= best_d2:
                    bridge = _unit_vec(ends[cand_e] - tail)
                    in_dir = -t_end[cand_e]
                    if np.dot(tail_dir, bridge) >= min_cos and np.dot(bridge, in_dir) >= min_cos:
                        best_j = cand_e
                        best_d2 = float(de[cand_e])
                        best_flip = True

                if best_j < 0:
                    break
                consumed[best_j] = True
                seg = active[best_j][::-1].copy() if best_flip else active[best_j]
                curr = np.concatenate([curr, seg], axis=0)
                merged = True

            # Self-closure check for nearly closed contours
            if len(curr) >= 6 and float(np.linalg.norm(curr[-1] - curr[0])) <= max_gap_px:
                curr = np.concatenate([curr, curr[:1]], axis=0)

            next_active.append(curr)

        active = next_active

    return active


def _fit_quadratic_bezier(pts: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Closed-form least-squares quadratic Bezier fit with fixed endpoints."""
    p0 = pts[0]
    p1 = pts[-1]
    if len(pts) <= 2:
        mid = 0.5 * (p0 + p1)
        return float(p0[0]), float(p0[1]), float(mid[0]), float(mid[1]), float(p1[0]), float(p1[1])

    diffs = np.diff(pts, axis=0)
    seglens = np.sqrt((diffs ** 2).sum(axis=1))
    total = float(seglens.sum())
    if total < 1e-6:
        mid = 0.5 * (p0 + p1)
        return float(p0[0]), float(p0[1]), float(mid[0]), float(mid[1]), float(p1[0]), float(p1[1])

    t = np.zeros(len(pts), dtype=np.float32)
    t[1:] = np.cumsum(seglens) / total

    w0 = (1.0 - t) ** 2
    wc = 2.0 * (1.0 - t) * t
    w1 = t ** 2

    denom = float((wc ** 2).sum())
    if denom < 1e-6:
        mid = 0.5 * (p0 + p1)
        return float(p0[0]), float(p0[1]), float(mid[0]), float(mid[1]), float(p1[0]), float(p1[1])

    residual = pts - (w0[:, None] * p0[None, :] + w1[:, None] * p1[None, :])
    ctrl = (wc[:, None] * residual).sum(axis=0) / denom

    span = max(float(np.linalg.norm(p1 - p0)), 0.02)
    mid = 0.5 * (p0 + p1)
    offset = ctrl - mid
    off_norm = float(np.linalg.norm(offset))
    if off_norm > span * 0.9:
        ctrl = mid + offset * (span * 0.9 / off_norm)

    return float(p0[0]), float(p0[1]), float(ctrl[0]), float(ctrl[1]), float(p1[0]), float(p1[1])


def _chain_to_beziers(
    chain: np.ndarray,
    w: int,
    h: int,
    max_seg_px: float = 32.0,
    dp_eps: float = 1.5,
) -> list[tuple[float, float, float, float, float, float]]:
    """Simplify a pixel chain and split into smooth quadratic Bezier segments."""
    if len(chain) < 2:
        return []

    approx = cv2.approxPolyDP(chain.reshape(-1, 1, 2), epsilon=dp_eps, closed=False).reshape(-1, 2)
    if len(approx) < 2:
        approx = chain[[0, -1]]

    beziers: list[tuple[float, float, float, float, float, float]] = []
    seg_pts = [approx[0]]
    seg_len = 0.0

    for i in range(1, len(approx)):
        p_prev = approx[i - 1]
        p_curr = approx[i]
        step_len = float(np.linalg.norm(p_curr - p_prev))

        sharp_corner = False
        if len(seg_pts) >= 2 and i < len(approx) - 1:
            v1 = p_curr - p_prev
            v2 = approx[i + 1] - p_curr
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1e-3 and n2 > 1e-3:
                cos_a = float(np.dot(v1, v2) / (n1 * n2))
                if cos_a < 0.35:
                    sharp_corner = True

        seg_pts.append(p_curr)
        seg_len += step_len

        if seg_len >= max_seg_px or sharp_corner or i == len(approx) - 1:
            arr = np.array(seg_pts, dtype=np.float32)
            arr[:, 0] /= float(w)
            arr[:, 1] /= float(h)
            beziers.append(_fit_quadratic_bezier(arr))
            seg_pts = [p_curr]
            seg_len = 0.0

    return beziers


class LineVectorPainterEngine(PainterEngine):
    """
    Algorithm-First Hybrid Line-Art Engine:
      1. Camera Focus Map: multi-scale Laplacian focus peaking + LAB saliency.
      2. Algorithm Backbone: Focus Canny (crisp straight/structural edges) +
         CIELAB Delta-E color-difference boundaries (perceptual color edges).
      3. Neural Assist (TEED 58K ONNX, optional): low-weight focal-only fill-in for
         subtle contours/spires missed by classical algorithms, never dominating textures.
      4. Directional Gap Bridging: connects colinear broken segments & closes loops
         without budget truncation.
    """

    supports_prompt: bool = False
    supported_stages: tuple[str, ...] = ("sketch", "refine")

    def __init__(self, onnx_path: str | None = None, teed_onnx_path: str | None = None) -> None:
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self.teed_onnx_path = Path(teed_onnx_path) if teed_onnx_path else Path("weights/teed.onnx")
        self.ort_session = None
        self.teed_session = None
        if ort is not None:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.onnx_path and self.onnx_path.exists():
                self.ort_session = ort.InferenceSession(
                    str(self.onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
            if self.teed_onnx_path and self.teed_onnx_path.exists():
                self.teed_session = ort.InferenceSession(
                    str(self.teed_onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )

    @staticmethod
    def _is_line_art(rgb: np.ndarray) -> bool:
        arr = rgb.astype(np.float32) / 255.0
        mx = arr.max(axis=2)
        mn = arr.min(axis=2)
        sat = np.where(mx > 1e-5, (mx - mn) / np.maximum(mx, 1e-5), 0.0)
        mean_sat = float(sat.mean())
        spread = mx - mn
        monochrome_ratio = float((spread < 0.08).mean())
        gray = arr.mean(axis=2)
        near_white = float((gray > 0.85).mean())
        near_black = float((gray < 0.15).mean())
        return monochrome_ratio > 0.82 and (near_white > 0.55 or near_black > 0.55) and mean_sat < 0.12

    @staticmethod
    def _compute_focus_map(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0.7), cv2.CV_32F, ksize=3))
        lap = np.clip(lap, 0.0, np.percentile(lap, 98.5) + 1e-6)
        env_coarse = max(12.0, min(w, h) * 0.065)
        env_fine = max(5.0, min(w, h) * 0.022)
        sharp_coarse = cv2.GaussianBlur(lap, (0, 0), sigmaX=env_coarse)
        sharp_fine = cv2.GaussianBlur(lap, (0, 0), sigmaX=env_fine)
        sharp_norm = np.clip(
            np.maximum(
                sharp_coarse / (float(np.percentile(sharp_coarse, 98.0)) + 1e-6),
                0.85 * sharp_fine / (float(np.percentile(sharp_fine, 98.5)) + 1e-6),
            ),
            0.0,
            1.0,
        )
        del gray, lap, sharp_coarse, sharp_fine

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
        bg_med = np.median(border, axis=0)
        sal = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
        sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=env_coarse * 0.7)
        sal_norm = np.clip(sal / (float(np.percentile(sal, 98.0)) + 1e-6), 0.0, 1.0)
        del lab, sal

        focus = 0.65 * sharp_norm + 0.35 * sal_norm
        focus /= float(focus.max()) + 1e-6
        return focus.astype(np.float32)

    def _teed_prob_map(self, rgb: np.ndarray) -> np.ndarray:
        assert self.teed_session is not None
        h, w = rgb.shape[:2]
        nh = max(64, ((h + 15) // 16) * 16)
        nw = max(64, ((w + 15) // 16) * 16)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if (nw, nh) != (w, h):
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        inp = bgr.astype(np.float32)
        inp[:, :, 0] -= 103.939
        inp[:, :, 1] -= 116.779
        inp[:, :, 2] -= 123.68
        inp = inp.transpose(2, 0, 1)[None, ...]

        input_name = self.teed_session.get_inputs()[0].name
        out = self.teed_session.run(None, {input_name: inp})[0]
        pred = np.squeeze(out)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape != (h, w):
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(pred, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _extract_focus_canny(
        rgb: np.ndarray,
        focus_map: np.ndarray,
        detail_level: int = 5,
    ) -> np.ndarray:
        """Crisp 1px Canny on bilateral-smoothed L + chroma (a, b) channels, gated by focus_map."""
        smooth = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        passes = 3 if detail_level <= 3 else 2
        for _ in range(passes):
            smooth = cv2.bilateralFilter(smooth, d=7, sigmaColor=30, sigmaSpace=30)

        if detail_level <= 3:
            lo, hi, f_cut = 32, 84, 0.22
        elif detail_level <= 5:
            lo, hi, f_cut = 20, 56, 0.14
        else:
            lo, hi, f_cut = 14, 42, 0.08

        edges = (cv2.Canny(smooth, lo, hi, L2gradient=True) > 0).astype(np.uint8)
        edges[focus_map < f_cut] = 0
        del smooth
        return edges

    @staticmethod
    def _extract_color_delta_mask(
        rgb: np.ndarray,
        focus_map: np.ndarray,
        detail_level: int = 5,
    ) -> np.ndarray:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ms = cv2.pyrMeanShiftFiltering(bgr, sp=8, sr=26 if detail_level <= 5 else 20, maxLevel=1)
        lab = cv2.cvtColor(ms, cv2.COLOR_BGR2LAB).astype(np.float32)
        del bgr, ms

        gx_l = cv2.Scharr(lab[:, :, 0], cv2.CV_32F, 1, 0) / 16.0
        gy_l = cv2.Scharr(lab[:, :, 0], cv2.CV_32F, 0, 1) / 16.0
        gx_a = cv2.Scharr(lab[:, :, 1], cv2.CV_32F, 1, 0) / 16.0
        gy_a = cv2.Scharr(lab[:, :, 1], cv2.CV_32F, 0, 1) / 16.0
        gx_b = cv2.Scharr(lab[:, :, 2], cv2.CV_32F, 1, 0) / 16.0
        gy_b = cv2.Scharr(lab[:, :, 2], cv2.CV_32F, 0, 1) / 16.0
        del lab

        delta_e = np.sqrt((gx_l ** 2 + gy_l ** 2) + 1.3 * (gx_a ** 2 + gy_a ** 2 + gx_b ** 2 + gy_b ** 2))
        del gx_l, gy_l, gx_a, gy_a, gx_b, gy_b

        norm_de = np.clip(delta_e / (float(np.percentile(delta_e, 99.0)) + 1e-6), 0.0, 1.0)
        del delta_e
        de_smooth = cv2.GaussianBlur(norm_de, (3, 3), 0.7)
        focus_weight = np.clip(0.25 + 0.90 * focus_map, 0.0, 1.0)
        score = de_smooth * focus_weight

        thresh = 0.28 if detail_level <= 3 else (0.20 if detail_level <= 5 else 0.14)
        f_cut = 0.22 if detail_level <= 3 else (0.14 if detail_level <= 5 else 0.08)
        mask = (score >= thresh).astype(np.uint8)
        mask[focus_map < f_cut] = 0
        return mask

    @staticmethod
    def _extract_subject_mask(rgb: np.ndarray, focus_map: np.ndarray) -> np.ndarray:
        """
        PS-style automatic 'Select Subject' using Focus-seeded GrabCut:
          - Top/low-focus regions seeded as background
          - High-focus core seeded as foreground
          - Returns clean binary mask (uint8 0/1) of foreground subject(s).
        """
        h, w = rgb.shape[:2]
        small_scale = min(1.0, 280.0 / float(max(w, h)))
        sw = max(48, int(round(w * small_scale)))
        sh = max(48, int(round(h * small_scale)))
        small_rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        small_focus = cv2.resize(focus_map, (sw, sh), interpolation=cv2.INTER_AREA)

        gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[small_focus >= 0.28] = cv2.GC_PR_FGD
        gc_mask[small_focus >= 0.70] = cv2.GC_FGD
        # Definite background: very low focus & top/side low-focus margins
        gc_mask[small_focus < 0.12] = cv2.GC_BGD
        gc_mask[:4, :] = cv2.GC_BGD
        gc_mask[:, :3][small_focus[:, :3] < 0.35] = cv2.GC_BGD
        gc_mask[:, -3:][small_focus[:, -3:] < 0.35] = cv2.GC_BGD

        # Ensure both FGD and BGD exist before calling GrabCut
        if not np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)):
            return np.ones((h, w), dtype=np.uint8)
        if not np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)):
            return np.ones((h, w), dtype=np.uint8)

        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        cv2.grabCut(
            cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR),
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            3,
            cv2.GC_INIT_WITH_MASK,
        )

        fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        # Keep only significant foreground components (>= 1.2% of image area)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_small, connectivity=8)
        min_area = max(16, int(0.012 * sw * sh))
        clean_small = np.zeros_like(fg_small)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                clean_small[labels == lbl] = 1

        if not np.any(clean_small):
            return np.ones((h, w), dtype=np.uint8)

        fg_full = cv2.resize(clean_small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        fg_full = cv2.GaussianBlur(fg_full, (5, 5), 1.2)
        return (fg_full >= 0.5).astype(np.uint8)

    @staticmethod
    def _extract_ps_color_dodge(
        rgb: np.ndarray,
        fg_mask: np.ndarray,
        detail_level: int = 5,
    ) -> np.ndarray:
        """
        PS 'Invert + Gaussian Blur + Color Dodge' sketch filter on bilateral-smoothed gray,
        strictly masked inside foreground subject (eroded by 3px so it doesn't collide with outer contour).
        """
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        smooth = cv2.bilateralFilter(gray, d=7, sigmaColor=36, sigmaSpace=36)
        if detail_level <= 5:
            smooth = cv2.bilateralFilter(smooth, d=7, sigmaColor=36, sigmaSpace=36)

        inv = 255 - smooth
        blur = cv2.GaussianBlur(inv, (0, 0), sigmaX=7.5 if detail_level <= 5 else 5.5)
        denom = np.maximum(255 - blur, 1)
        dodge = cv2.divide(smooth, denom, scale=256)

        thresh = 222 if detail_level <= 3 else (232 if detail_level <= 5 else 240)
        lines = (dodge < thresh).astype(np.uint8)

        # Restrict strictly inside subject interior (away from outer boundary)
        interior = cv2.erode(fg_mask, np.ones((5, 5), np.uint8), iterations=1)
        lines[interior == 0] = 0

        # Also add crisp structural Canny inside interior for sharp architectural/glasses lines
        lo, hi = (42, 110) if detail_level <= 3 else ((28, 76) if detail_level <= 5 else (20, 56))
        canny = (cv2.Canny(smooth, lo, hi, L2gradient=True) > 0).astype(np.uint8)
        canny[interior == 0] = 0

        combined = np.maximum(lines, canny)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
        min_area = 14 if detail_level <= 5 else 8
        clean = np.zeros_like(combined)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                clean[labels == lbl] = 1
        return _zhang_suen_thinning(clean)

    def _extract_hybrid_edges(
        self,
        rgb: np.ndarray,
        focus_map: np.ndarray,
        detail_level: int = 5,
    ) -> np.ndarray:
        """
        Algorithm-First Hybrid Fusion (Iter-005):
          - Backbone: 1px Focus Canny on smoothed LAB + chroma (no MeanShift blobs)
          - Neural Assist: very high-threshold TEED (only strongest focal contours)
          - No forced gap bridging (avoids curling lines into loops)
        """
        edge_map = self._extract_focus_canny(rgb, focus_map, detail_level=detail_level)

        if self.teed_session is not None:
            teed_prob = self._teed_prob_map(rgb)
            # Very high threshold so TEED only rescues strong focal silhouettes/spires
            focal_assist_thresh = 0.78 if detail_level <= 3 else (0.72 if detail_level <= 5 else 0.62)
            f_cut = 0.28 if detail_level <= 3 else (0.22 if detail_level <= 5 else 0.14)
            teed_mask = ((teed_prob * np.clip(0.35 + 0.80 * focus_map, 0.0, 1.0)) >= focal_assist_thresh).astype(np.uint8)
            teed_mask[focus_map < f_cut] = 0
            if np.any(teed_mask):
                teed_thin = _zhang_suen_thinning(teed_mask)
                # Only add TEED where Focus Canny has no nearby line (prevents double-line junctions)
                near_canny = cv2.dilate(edge_map, np.ones((5, 5), np.uint8), iterations=1)
                teed_thin[near_canny > 0] = 0
                edge_map = np.maximum(edge_map, teed_thin)
                del teed_thin, near_canny
            del teed_prob, teed_mask

        return edge_map

    @staticmethod
    def _extract_lines_direct(rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask = (gray < 210).astype(np.uint8) if float(gray.mean()) > 127.5 else (gray > 45).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        clean = np.zeros_like(mask)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= 6:
                clean[labels == lbl] = 1
        return _zhang_suen_thinning(clean)

    @staticmethod
    def _order_chains(
        chains: list[np.ndarray],
        focus_map: np.ndarray,
        detail_level: int,
        is_sketch: bool,
    ) -> list[tuple[np.ndarray, float]]:
        """
        Keep ALL chains above minimum noise arc (no hard budget truncation that breaks loops),
        then order primary focal contours first and secondary details second with vectorized TSP.
        """
        if not chains:
            return []

        min_arc = 4.0 if is_sketch else (10.0 if detail_level <= 3 else (6.5 if detail_level <= 5 else 4.5))
        h, w = focus_map.shape
        kept: list[tuple[np.ndarray, float]] = []
        for c in chains:
            arc = float(np.sqrt((np.diff(c, axis=0) ** 2).sum(axis=1)).sum())
            if arc < min_arc:
                continue
            xs = np.clip(c[:, 0].astype(np.int32), 0, w - 1)
            ys = np.clip(c[:, 1].astype(np.int32), 0, h - 1)
            f_mean = float(focus_map[ys, xs].mean()) if not is_sketch else 1.0
            kept.append((c, f_mean))

        if not kept:
            return []

        primary = [(c, f) for c, f in kept if f >= 0.42]
        secondary = [(c, f) for c, f in kept if f < 0.42]

        def greedy_tsp(group: list[tuple[np.ndarray, float]]) -> list[tuple[np.ndarray, float]]:
            n = len(group)
            if n <= 1:
                return group
            g_lens = np.array([float(np.sqrt((np.diff(c, axis=0) ** 2).sum(axis=1)).sum()) for c, _ in group], dtype=np.float32)
            start_idx = int(np.argmax(g_lens))
            starts = np.array([c[0] for c, _ in group], dtype=np.float32)
            ends = np.array([c[-1] for c, _ in group], dtype=np.float32)
            used = np.zeros(n, dtype=bool)
            ordered: list[tuple[np.ndarray, float]] = []

            curr, curr_f = group[start_idx]
            used[start_idx] = True
            ordered.append((curr, curr_f))
            pen_pos = curr[-1]

            for _ in range(n - 1):
                d_start = np.sum((starts - pen_pos) ** 2, axis=1)
                d_end = np.sum((ends - pen_pos) ** 2, axis=1)
                d_start[used] = np.inf
                d_end[used] = np.inf
                i_s = int(np.argmin(d_start))
                i_e = int(np.argmin(d_end))
                if d_start[i_s] <= d_end[i_e]:
                    best_i, best_flip = i_s, False
                else:
                    best_i, best_flip = i_e, True
                if used[best_i]:
                    break
                used[best_i] = True
                c_raw, f_val = group[best_i]
                chosen = c_raw[::-1].copy() if best_flip else c_raw
                ordered.append((chosen, f_val))
                pen_pos = chosen[-1]
            return ordered

        return greedy_tsp(primary) + greedy_tsp(secondary)

    def generate_strokes(
        self,
        image_path: str,
        max_size: int = 1024,
        max_layers: int | None = None,
        extractor: str = "auto",
    ) -> list[StrokeEvent]:
        detail_level = max_layers or 5
        with Image.open(image_path) as im:
            rgb = np.array(im.convert("RGB"))

        orig_h, orig_w = rgb.shape[:2]
        work_cap = min(max_size, 640 if detail_level <= 5 else 820)
        scale = min(1.0, float(work_cap) / float(max(orig_w, orig_h)))
        w = max(64, int(round(orig_w * scale)))
        h = max(64, int(round(orig_h * scale)))
        rgb_work = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
        del rgb

        is_sketch = self._is_line_art(rgb_work)
        outer_chains: list[np.ndarray] = []
        if is_sketch:
            focus_map = np.ones((h, w), dtype=np.float32)
            edge_map = self._extract_lines_direct(rgb_work)
        elif extractor == "focus_canny":
            focus_map = self._compute_focus_map(rgb_work)
            edge_map = self._extract_focus_canny(rgb_work, focus_map, detail_level=detail_level)
        elif extractor == "color_fdog":
            focus_map = self._compute_focus_map(rgb_work)
            edge_map = _zhang_suen_thinning(self._extract_color_delta_mask(rgb_work, focus_map, detail_level=detail_level))
        else:
            # Default (Iter-006 PS-Style):
            # 1) Focus-seeded GrabCut subject mask -> 100% closed outer contours
            # 2) PS Color Dodge + structural Canny strictly inside subject interior
            focus_map = self._compute_focus_map(rgb_work)
            fg_mask = self._extract_subject_mask(rgb_work, focus_map)
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                pts = cnt.reshape(-1, 2).astype(np.float32)
                if len(pts) < 12:
                    continue
                # Split contour to drop artificial segments hugging the 3px image border
                on_border = (pts[:, 0] <= 3) | (pts[:, 0] >= w - 4) | (pts[:, 1] <= 3) | (pts[:, 1] >= h - 4)
                seg: list[np.ndarray] = []
                for idx_p, is_b in enumerate(on_border):
                    if not is_b:
                        seg.append(pts[idx_p])
                    elif len(seg) >= 10:
                        outer_chains.append(np.array(seg, dtype=np.float32))
                        seg = []
                    else:
                        seg = []
                if len(seg) >= 10:
                    outer_chains.append(np.array(seg, dtype=np.float32))
            edge_map = self._extract_ps_color_dodge(rgb_work, fg_mask, detail_level=detail_level)
            del fg_mask
        del rgb_work

        chains = _trace_skeleton_chains(edge_map, min_len=4)
        del edge_map
        inner_ordered = self._order_chains(chains, focus_map, detail_level=detail_level, is_sketch=is_sketch)
        ordered = [(oc, 1.0) for oc in outer_chains] + inner_ordered
        del focus_map, chains, outer_chains

        rng = np.random.default_rng(42)
        raw_strokes: list[StrokeEvent] = [
            StrokeEvent(
                step=1,
                total_steps=1,
                layer=1,
                color=(250, 248, 244),
                alpha=1.0,
                brush_type="bezier",
                primitive="fill",
                stage="sketch",
            )
        ]

        max_seg_px = 34.0 if detail_level <= 5 else 24.0
        for chain, f_score in ordered:
            beziers = _chain_to_beziers(chain, w=w, h=h, max_seg_px=max_seg_px)
            is_focal = f_score >= 0.42
            stage = "sketch" if is_focal else "refine"
            layer_idx = 1 if is_focal else 2
            base_width = 0.0028 if is_focal else 0.0016
            base_color = (20, 20, 24) if is_focal else (82, 82, 92)
            base_alpha = 0.92 if is_focal else 0.62

            for x0, y0, cx, cy, x1, y1 in beziers:
                cx_j = float(np.clip(cx + rng.normal(0.0, 0.0005), 0.0, 1.0))
                cy_j = float(np.clip(cy + rng.normal(0.0, 0.0005), 0.0, 1.0))
                width_j = float(base_width * rng.uniform(0.9, 1.12))

                raw_strokes.append(
                    StrokeEvent(
                        step=0,
                        total_steps=0,
                        layer=layer_idx,
                        x=x0,
                        y=y0,
                        w=width_j,
                        h=width_j,
                        color=base_color,
                        alpha=base_alpha,
                        brush_type="bezier",
                        primitive="bezier",
                        bezier=(x0, y0, cx_j, cy_j, x1, y1),
                        stage=stage,
                    )
                )

        total = len(raw_strokes)
        for idx, st in enumerate(raw_strokes, start=1):
            st.step = idx
            st.total_steps = total
        return raw_strokes
