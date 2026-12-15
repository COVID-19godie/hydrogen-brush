"""Selection mask rasterization and SAM/flood-fill selection tools for MyPaintCanvas."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from engine.canvas_geometry import _catmull_rom_spline


class SelectionMixin:
    def _rasterize_mask(
        self,
        points: list[list[float]] | None = None,
        shape: str = "polygon",
        x: float = 0.5,
        y: float = 0.5,
        w: float = 0.3,
        h: float = 0.3,
        smooth: bool = True,
        feather_px: float = 2.0,
    ) -> np.ndarray:
        """Build a float32 (H, W, 1) mask in 0..1 from closed spline/polygon or ellipse."""
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        if shape == "ellipse" or not points:
            cx, cy = int(round(x * self.width)), int(round(y * self.height))
            rx, ry = max(1, int(round(w * 0.5 * self.width))), max(1, int(round(h * 0.5 * self.height)))
            cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        else:
            pts_f = [(float(p[0]), float(p[1]), 1.0) for p in points if len(p) >= 2]
            if smooth and len(pts_f) >= 3:
                closed = pts_f + pts_f[:3]
                spl = _catmull_rom_spline(closed, samples_per_seg=10)
                # Drop wrap-around tail so loop closes cleanly
                pts_f = spl[10 : len(spl) - 20] if len(spl) > 30 else spl
            poly = np.array(
                [[int(round(px * self.width)), int(round(py * self.height))] for px, py, _ in pts_f],
                dtype=np.int32,
            )
            if len(poly) >= 3:
                cv2.fillPoly(mask, [poly], 255, lineType=cv2.LINE_AA)

        m_f = mask.astype(np.float32) / 255.0
        if feather_px > 0.2:
            k = max(3, int(round(feather_px * 2.0)) | 1)
            m_f = cv2.GaussianBlur(m_f, (k, k), sigmaX=feather_px)
        return np.clip(m_f, 0.0, 1.0)[..., None]

    def set_selection(
        self,
        points: list[list[float]] | None = None,
        shape: str = "polygon",
        x: float = 0.5,
        y: float = 0.5,
        w: float = 0.3,
        h: float = 0.3,
        smooth: bool = True,
        feather_px: float = 1.2,
    ) -> dict[str, Any]:
        self.selection_mask = self._rasterize_mask(
            points=points, shape=shape, x=x, y=y, w=w, h=h, smooth=smooth, feather_px=feather_px
        )
        cov = float(np.mean(self.selection_mask > 0.05))
        return {"selection_active": True, "coverage": round(cov, 4)}

    def set_selection_region(
        self,
        ids: int | list[int] | None = None,
        id: int | None = None,
        feather_px: float = 0.5,
    ) -> dict[str, Any]:
        """Select one or more pixel-accurate closed regions extracted by analyze_reference()."""
        req_ids: list[int] = []
        if id is not None:
            req_ids.append(int(id))
        if ids is not None:
            if isinstance(ids, int):
                req_ids.append(int(ids))
            else:
                req_ids.extend(int(x) for x in ids)
        if not req_ids:
            raise ValueError("Specify `id=<int>` or `ids=[...]` for region selection.")
        acc: np.ndarray | None = None
        for rid in req_ids:
            m = self._region_masks.get(rid)
            if m is None:
                continue
            acc = m.copy() if acc is None else np.maximum(acc, m)
        if acc is None:
            raise ValueError(f"Region id(s) {req_ids} not found. Run analyze_reference() first.")
        if feather_px > 0.2:
            k = max(3, int(round(feather_px * 2.0)) | 1)
            acc = cv2.GaussianBlur(acc, (k, k), sigmaX=feather_px)
            if acc.ndim == 2:
                acc = acc[..., None]
        self.selection_mask = np.clip(acc, 0.0, 1.0)
        cov = float(np.mean(self.selection_mask > 0.05))
        return {"selection_active": True, "region_ids": req_ids, "coverage": round(cov, 4)}

    def set_selection_zone(self, name: str, feather_px: float = 0.0) -> dict[str, Any]:
        """Select a photo Notan lighting zone ('highlight_zone' / 'light_zone' / 'mid_zone' / 'shadow_zone')."""
        m = self._zone_masks.get(name)
        if m is None:
            raise ValueError(f"Zone '{name}' not found. Run analyze_photo_lighting() first. Available: {list(self._zone_masks.keys())}")
        acc = m.astype(np.float32)
        if feather_px > 0.2:
            k = max(3, int(round(feather_px * 2.0)) | 1)
            acc = cv2.GaussianBlur(acc, (k, k), sigmaX=feather_px)
        self.selection_mask = np.clip(acc[..., None] if acc.ndim == 2 else acc, 0.0, 1.0)
        cov = float(np.mean(self.selection_mask > 0.05))
        return {"selection_active": True, "zone": name, "coverage": round(cov, 4)}

    def set_selection_sam_point(
        self,
        x: float | None = None,
        y: float | None = None,
        points: list[list[float]] | None = None,
        neg_points: list[list[float]] | None = None,
        feather_px: float = 0.5,
        clip_to_ink: bool = True,
    ) -> dict[str, Any]:
        """Interactive SAM 2.1 point-prompt selection on the loaded reference image."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")
        from engine.region_segmenter import predict_point_mask

        hh, ww = self._ref_rgb.shape[:2]
        fg_pts: list[tuple[int, int]] = []
        if x is not None and y is not None:
            fg_pts.append((max(0, min(ww - 1, int(round(float(x) * ww)))), max(0, min(hh - 1, int(round(float(y) * hh))))))
        if points:
            for pt in points:
                fg_pts.append((max(0, min(ww - 1, int(round(float(pt[0]) * ww)))), max(0, min(hh - 1, int(round(float(pt[1]) * hh))))))
        if not fg_pts:
            raise ValueError("Specify `x, y` or `points=[[x, y], ...]` (normalized 0..1) for sam_point selection.")
        bg_pts: list[tuple[int, int]] = []
        if neg_points:
            for pt in neg_points:
                bg_pts.append((max(0, min(ww - 1, int(round(float(pt[0]) * ww)))), max(0, min(hh - 1, int(round(float(pt[1]) * hh))))))

        mask_b, score = predict_point_mask(self._ref_rgb, fg_pts, bg_pts or None)
        if clip_to_ink and self._ref_sealed_mask is not None:
            # Clamp mask to ink walls and keep only the connected component(s) containing the clicked point(s)
            clamped = (mask_b & (~self._ref_sealed_mask)).astype(np.uint8)
            num_cc, labels_cc = cv2.connectedComponents(clamped, connectivity=4)
            keep_ids = {int(labels_cc[py, px]) for px, py in fg_pts} - {0}
            if keep_ids:
                mask_b = np.isin(labels_cc, list(keep_ids))
            else:
                mask_b = clamped > 0

        acc = cv2.dilate(mask_b.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
        if feather_px > 0.2:
            k = max(3, int(round(feather_px * 2.0)) | 1)
            acc = cv2.GaussianBlur(acc, (k, k), sigmaX=feather_px)
        if acc.ndim == 2:
            acc = acc[..., None]
        self.selection_mask = np.clip(acc, 0.0, 1.0)
        cov = float(np.mean(self.selection_mask > 0.05))
        return {"selection_active": True, "mode": "sam_point", "coverage": round(cov, 4), "score": round(score, 3)}

    def set_selection_roi_sam(
        self,
        bbox: list[float],
        x: float | None = None,
        y: float | None = None,
        points: list[list[float]] | None = None,
        neg_points: list[list[float]] | None = None,
        feather_px: float = 0.5,
        min_roi_dim: int = 512,
    ) -> dict[str, Any]:
        """Zoomed ROI SAM 2.1 point selection for fine hair strands, eyelashes, and clothing folds."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")
        if len(bbox) < 4:
            raise ValueError("Specify `bbox=[x0, y0, x1, y1]` (normalized 0..1) for roi_sam.")
        from engine.region_segmenter import predict_roi_sam_mask

        fg_pts: list[tuple[float, float]] = []
        if x is not None and y is not None:
            fg_pts.append((float(x), float(y)))
        for pt in points or []:
            fg_pts.append((float(pt[0]), float(pt[1])))
        if not fg_pts:
            # Default to ROI center if caller omitted explicit point
            fg_pts.append(((float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5))
        bg_pts = [(float(pt[0]), float(pt[1])) for pt in (neg_points or [])]

        mask_b, score = predict_roi_sam_mask(
            self._ref_rgb,
            (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            fg_pts,
            bg_pts or None,
            min_roi_dim=min_roi_dim,
        )
        acc = mask_b.astype(np.float32)
        if feather_px > 0.2:
            k = max(3, int(round(feather_px * 2.0)) | 1)
            acc = cv2.GaussianBlur(acc, (k, k), sigmaX=feather_px)
        self.selection_mask = np.clip(acc[..., None] if acc.ndim == 2 else acc, 0.0, 1.0)
        cov = float(np.mean(self.selection_mask > 0.05))
        return {"selection_active": True, "mode": "roi_sam", "coverage": round(cov, 4), "score": round(score, 3)}

    def set_selection_fg_matte(
        self,
        refine_hair: bool = True,
        invert: bool = False,
        feather_px: float = 0.0,
    ) -> dict[str, Any]:
        """High-precision soft foreground / hair alpha matte selection (BiRefNet_lite + SAM2 fallback)."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")
        from engine.region_segmenter import predict_fg_matte

        alpha, backend = predict_fg_matte(self._ref_rgb, refine_hair=refine_hair)
        if invert:
            alpha = 1.0 - alpha
        if feather_px > 0.2:
            k = max(3, int(round(feather_px * 2.0)) | 1)
            alpha = cv2.GaussianBlur(alpha, (k, k), sigmaX=feather_px)
        self.selection_mask = np.clip(alpha[..., None], 0.0, 1.0)
        cov = float(np.mean(self.selection_mask > 0.05))
        return {"selection_active": True, "mode": "fg_matte", "backend": backend, "invert": invert, "coverage": round(cov, 4)}

    def set_selection_color_seed(
        self,
        x: float,
        y: float,
        tol: float = 18.0,
        feather_px: float = 0.8,
    ) -> dict[str, Any]:
        """Flood-fill selection by Lab/RGB color tolerance from a normalized (x, y) seed on reference."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")
        hh, ww = self._ref_rgb.shape[:2]
        px = max(0, min(ww - 1, int(round(float(x) * ww))))
        py = max(0, min(hh - 1, int(round(float(y) * hh))))
        flood = np.zeros((hh + 2, ww + 2), np.uint8)
        t = int(max(2, min(80, round(tol))))
        work = self._ref_rgb[:, :, :3].copy()
        cv2.floodFill(work, flood, (px, py), (0, 0, 0), (t, t, t), (t, t, t), cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        acc = (flood[1:-1, 1:-1] > 0).astype(np.float32)
        if feather_px > 0.2:
            k = max(3, int(round(feather_px * 2.0)) | 1)
            acc = cv2.GaussianBlur(acc, (k, k), sigmaX=feather_px)
        self.selection_mask = np.clip(acc[..., None], 0.0, 1.0)
        cov = float(np.mean(self.selection_mask > 0.05))
        return {"selection_active": True, "mode": "color_seed", "coverage": round(cov, 4)}

    def invert_selection(self) -> dict[str, Any]:
        if self.selection_mask is None:
            return {"selection_active": False}
        self.selection_mask = 1.0 - self.selection_mask
        return {"selection_active": True, "coverage": round(float(np.mean(self.selection_mask > 0.05)), 4)}

    def clear_selection(self) -> dict[str, Any]:
        self.selection_mask = None
        return {"selection_active": False}

