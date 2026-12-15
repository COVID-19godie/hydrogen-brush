"""Brush, wash, guide, hatch, strand, dab, and smudge operations for MyPaintCanvas."""
from __future__ import annotations

import colorsys
import ctypes
import math
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from engine.canvas_board import TimelineFrame
from engine.canvas_geometry import (
    BRUSH_PRESETS,
    _catmull_rom_spline,
    _clamp01,
    _densify_polyline,
    _sample_quad_bezier,
)
from engine.mypaint_bridge import (
    SETTING_COLOR_H,
    SETTING_COLOR_S,
    SETTING_COLOR_V,
    SETTING_DABS_PER_ACTUAL_RADIUS,
    SETTING_DABS_PER_BASIC_RADIUS,
    SETTING_HARDNESS,
    SETTING_OPAQUE,
    SETTING_RADIUS_LOGARITHMIC,
    _BRIDGE,
    _LIBMP,
)
from engine.oil_bristles import tuft_paths
from engine.oil_engine import PRESETS as OIL_PRESETS
from engine.style_loader import get_engine_tuning


class BrushesMixin:
    def draw_guides(self, guides: list[dict[str, Any]], note: str = "") -> int:
        idx = self._find_idx("construction")
        if idx < 0:
            self.create_layer("construction")
            idx = self._find_idx("construction")
        self.guides_visible = True
        self.layers[idx].visible = True

        arr = self._layer_to_np(self.layers[idx].ptr)
        img = Image.fromarray(arr, mode="RGBA")
        draw = ImageDraw.Draw(img)
        w, h = self.width, self.height
        min_dim = min(w, h)

        for g in guides:
            gtype = g.get("type", "line")
            col = g.get("color") or ([255, 190, 60] if gtype == "horizon" else [70, 190, 245])
            rgba = (int(col[0]), int(col[1]), int(col[2]), 195)
            lw = max(2, int(round(0.0022 * min_dim)))
            if gtype == "horizon":
                y = _clamp01(g.get("y", 0.5)) * h
                self._dashed(draw, (0, y), (w, y), rgba, lw)
            elif gtype == "line":
                p0 = (_clamp01(g.get("x0", 0)) * w, _clamp01(g.get("y0", 0)) * h)
                p1 = (_clamp01(g.get("x1", 1)) * w, _clamp01(g.get("y1", 1)) * h)
                self._dashed(draw, p0, p1, rgba, lw)
            elif gtype == "rect":
                cx, cy = _clamp01(g.get("x", 0.5)) * w, _clamp01(g.get("y", 0.5)) * h
                rw, rh = _clamp01(g.get("w", 0.2)) * w, _clamp01(g.get("h", 0.2)) * h
                x0, y0, x1, y1 = cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2
                for a, b in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
                    self._dashed(draw, a, b, rgba, lw)
            elif gtype == "ellipse":
                cx, cy = _clamp01(g.get("x", 0.5)) * w, _clamp01(g.get("y", 0.5)) * h
                rw, rh = _clamp01(g.get("w", 0.2)) * w, _clamp01(g.get("h", 0.2)) * h
                draw.ellipse((cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2), outline=rgba, width=lw)
            elif gtype == "curve" and g.get("points"):
                c_pts = [(float(p[0]), float(p[1]), 1.0) for p in g["points"] if len(p) >= 2]
                if len(c_pts) >= 3:
                    c_pts = _catmull_rom_spline(c_pts, samples_per_seg=10)
                px_pts = [(px * w, py * h) for px, py, _ in c_pts]
                for k in range(len(px_pts) - 1):
                    self._dashed(draw, px_pts[k], px_pts[k + 1], rgba, lw, dash=8.0, gap=6.0)

        self._np_to_layer(self.layers[idx].ptr, np.array(img, dtype=np.uint8))
        self._mark_dirty(idx)
        self.capture_frame("construction", "construction", note or "绘制构图辅助线")
        return len(guides)

    def _dashed(self, draw: ImageDraw.ImageDraw, p0, p1, rgba, lw: int, dash=12.0, gap=8.0) -> None:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        if dist < 1:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            draw.line([(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)], fill=rgba, width=lw)
            pos += dash + gap

    def draw_wash_gradient(
        self,
        layer: str,
        stage: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color0: list[int],
        color1: list[int],
        alpha0: float = 1.0,
        alpha1: float = 1.0,
        radial: bool = False,
        note: str = "",
    ) -> None:
        idx = self._find_idx(layer)
        if idx < 0:
            self.create_layer(layer)
            idx = self._find_idx(layer)
        self._push_undo()

        h, w = self.height, self.width
        px0, py0 = _clamp01(x0) * w, _clamp01(y0) * h
        px1, py1 = _clamp01(x1) * w, _clamp01(y1) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        if radial:
            rad = max(1.0, math.hypot(px1 - px0, py1 - py0))
            t = np.clip(np.hypot(xx - px0, yy - py0) / rad, 0.0, 1.0)
        else:
            vx, vy = px1 - px0, py1 - py0
            denom = max(1.0, vx * vx + vy * vy)
            t = np.clip(((xx - px0) * vx + (yy - py0) * vy) / denom, 0.0, 1.0)

        c0 = np.array(color0[:3], dtype=np.float32)[None, None, :]
        c1 = np.array(color1[:3], dtype=np.float32)[None, None, :]
        rgb = np.clip((1.0 - t[..., None]) * c0 + t[..., None] * c1, 0, 255).astype(np.uint8)
        a = np.clip(((1.0 - t) * alpha0 + t * alpha1) * 255.0, 0, 255).astype(np.uint8)
        grad_rgba = np.dstack([rgb, a])

        cur = self._get_layer_rgba(self.layers[idx]).copy()
        # Alpha composite grad_rgba over cur
        ca = cur[:, :, 3:4].astype(np.float32) / 255.0
        ga = grad_rgba[:, :, 3:4].astype(np.float32) / 255.0
        if self.selection_mask is not None:
            ga = ga * self.selection_mask
        out_a = ga + ca * (1.0 - ga)
        safe_a = np.maximum(out_a, 1e-5)
        out_rgb = (grad_rgba[:, :, :3].astype(np.float32) * ga + cur[:, :, :3].astype(np.float32) * ca * (1.0 - ga)) / safe_a
        merged = np.dstack([np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)]).astype(np.uint8)
        self._np_to_layer(self.layers[idx].ptr, merged)
        self._mark_dirty(idx)
        self.capture_frame(stage, layer, note or "铺设水彩/墨色渐变底韵")

    def draw_brush_strokes(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        strokes: list[dict[str, Any]],
        color: list[int] | None = None,
        size_px: float | None = None,
        opacity: float | None = None,
        note: str = "",
        capture_every: int = 6,
        role: str | None = None,
        sketch: bool = False,
    ) -> int:
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        if brush_type in OIL_PRESETS:
            return self._draw_oil(layer, stage, brush_type, strokes, color, size_px, opacity, note, capture_every)
        is_oil = brush_type == "oil_bristle"
        if is_oil:
            def has_paint(st):
                strength = st.get("opacity") if st.get("opacity") is not None else opacity
                return float(st.get("paint_load", 1.0)) > 0 and (strength is None or float(strength) > 0)

            if not any(map(has_paint, strokes)):
                return 0
        idx = self._find_idx(layer)
        if idx < 0:
            self.create_layer(layer)
            idx = self._find_idx(layer)
        self._push_undo()

        layer_ptr = self.layers[idx].ptr
        is_eraser = brush_type == "eraser"
        erase_tmp_ptr = _BRIDGE.mp_layer_create(self.width, self.height) if is_eraser else None
        target_ptr = erase_tmp_ptr if is_eraser else layer_ptr
        before_rgba = self._get_layer_rgba(self.layers[idx]).copy() if (self.selection_mask is not None or is_eraser) else None
        brush_ptr = self._get_brush("blend_paint" if is_eraser else brush_type)
        base_rad = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC)
        base_op = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_OPAQUE)
        base_hard = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_HARDNESS)
        base_dabs = _LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS)

        drawn = 0
        for s_idx, st in enumerate(strokes):
            if is_oil and not has_paint(st):
                continue
            col = self._harmonize_color(st.get("color") or color or [25, 25, 30])
            h_v, s_v, v_v = colorsys.rgb_to_hsv(col[0] / 255.0, col[1] / 255.0, col[2] / 255.0)
            _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_H, float(h_v))
            _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_S, float(s_v))
            _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_V, float(v_v))

            sz = st.get("size_px") if st.get("size_px") is not None else size_px
            if sz is not None:
                rad_log = math.log(max(0.5, float(sz) * 0.5))
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(rad_log))
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(base_rad))

            op = st.get("opacity") if st.get("opacity") is not None else opacity
            if op is not None:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(_clamp01(op)))
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(base_op))

            # Anti-dot / style-specific tuning from style config.json or explicit overrides
            dabs_override = st.get("dabs_per_radius")
            hard_override = st.get("hardness")
            tuning = get_engine_tuning(self.style, brush_type)
            if dabs_override is not None:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(dabs_override))
            elif "min_dabs_per_basic_radius" in tuning:
                _LIBMP.mypaint_brush_set_base_value(
                    brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(max(base_dabs, tuning["min_dabs_per_basic_radius"]))
                )
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(base_dabs))

            if hard_override is not None:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_HARDNESS, float(_clamp01(hard_override)))
            elif "max_hardness" in tuning:
                _LIBMP.mypaint_brush_set_base_value(
                    brush_ptr, SETTING_HARDNESS, float(min(base_hard, tuning["max_hardness"]))
                )
            else:
                _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_HARDNESS, float(base_hard))

            raw_pts: list[tuple[float, float, float]] = []
            if "bezier" in st and st["bezier"]:
                b = st["bezier"]
                raw_pts = _sample_quad_bezier(b["x0"], b["y0"], b["cx"], b["cy"], b["x1"], b["y1"])
            elif "points" in st and st["points"]:
                raw_pts = [
                    (float(p[0]), float(p[1]), _clamp01(p[2]) if len(p) > 2 else 0.85) for p in st["points"] if len(p) >= 2
                ]

            if not raw_pts:
                continue

            is_sketch = bool(st.get("sketch", sketch))
            passes = 3 if is_sketch else 1
            for p_idx in range(passes):
                if is_sketch:
                    scale_off = 0.0052 if stage == "sketch" else 0.0032
                    off_x = (p_idx - 1) * scale_off
                    off_y = ((p_idx % 2) - 0.5) * (scale_off * 0.9)
                    pass_pts = [(pt[0] + off_x, pt[1] + off_y, pt[2] * (0.68 if p_idx != 1 else 0.88)) for pt in raw_pts]
                    if len(pass_pts) >= 2 and p_idx != 1:
                        # Subtle artist-style exploratory overshoot at start/end
                        dx0, dy0 = pass_pts[1][0] - pass_pts[0][0], pass_pts[1][1] - pass_pts[0][1]
                        dx1, dy1 = pass_pts[-1][0] - pass_pts[-2][0], pass_pts[-1][1] - pass_pts[-2][1]
                        pass_pts[0] = (pass_pts[0][0] - dx0 * 0.08, pass_pts[0][1] - dy0 * 0.08, max(0.15, pass_pts[0][2] * 0.5))
                        pass_pts[-1] = (pass_pts[-1][0] + dx1 * 0.10, pass_pts[-1][1] + dy1 * 0.10, max(0.15, pass_pts[-1][2] * 0.5))
                    pass_op = (op if op is not None else base_op) * (0.58 if p_idx != 1 else 0.82)
                    _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(_clamp01(pass_op)))
                else:
                    pass_pts = raw_pts

                default_org = 0.85 if (is_sketch or stage == "sketch") else 0.35
                arr = _densify_polyline(
                    pass_pts,
                    max_step_px=3.0,
                    w=self.width,
                    h=self.height,
                    sharp=bool(st.get("sharp", False)),
                    taper=bool(st.get("taper", True)),
                    organic=float(st.get("organic", default_org)),
                    tilt_strength=float(st.get("tilt", 0.35)),
                    seed=s_idx + drawn + p_idx * 17,
                    paint_load=1.0 if is_oil else float(st.get("paint_load", 1.0)),
                )
                if is_oil:
                    diameter = max(1., float(sz)) if sz is not None else 2 * math.exp(base_rad)
                    for width, value, path in tuft_paths(
                        arr, diameter, float(st.get("paint_load", 1.0)),
                        int(st.get("seed", s_idx)) + p_idx * 17, st.get("bristle_count")
                    ):
                        _LIBMP.mypaint_brush_set_base_value(
                            brush_ptr, SETTING_RADIUS_LOGARITHMIC, math.log(width * .5)
                        )
                        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_COLOR_V, min(1., v_v * value))
                        _BRIDGE.mp_stroke_points(target_ptr, brush_ptr, path.ctypes.data_as(ctypes.c_void_p), len(path))
                else:
                    _BRIDGE.mp_stroke_points(target_ptr, brush_ptr, arr.ctypes.data_as(ctypes.c_void_p), len(arr))
            drawn += 1

            if capture_every > 0 and (s_idx + 1) % capture_every == 0 and (s_idx + 1) < len(strokes):
                if is_eraser and before_rgba is not None and erase_tmp_ptr is not None:
                    mask_a = self._layer_to_np(erase_tmp_ptr)[:, :, 3].astype(np.float32) / 255.0
                    if self.selection_mask is not None:
                        mask_a = mask_a * self.selection_mask[:, :, 0]
                    out_rgba = before_rgba.copy()
                    out_rgba[:, :, 3] = np.clip(out_rgba[:, :, 3].astype(np.float32) * (1.0 - mask_a), 0, 255).astype(np.uint8)
                    self._np_to_layer(layer_ptr, out_rgba)
                self._mark_dirty(idx)
                if not is_eraser and before_rgba is not None:
                    self._apply_selection(idx, before_rgba)
                self.capture_frame(stage, layer, note)

        if is_eraser and before_rgba is not None and erase_tmp_ptr is not None:
            mask_a = self._layer_to_np(erase_tmp_ptr)[:, :, 3].astype(np.float32) / 255.0
            if self.selection_mask is not None:
                mask_a = mask_a * self.selection_mask[:, :, 0]
            out_rgba = before_rgba.copy()
            out_rgba[:, :, 3] = np.clip(out_rgba[:, :, 3].astype(np.float32) * (1.0 - mask_a), 0, 255).astype(np.uint8)
            self._np_to_layer(layer_ptr, out_rgba)
            if self.layers[idx].oil is not None:
                self.layers[idx].oil[:, :, 0] *= 1.0 - mask_a
                self.layers[idx].oil[out_rgba[:, :, 3] == 0] = 0
            _BRIDGE.mp_layer_destroy(erase_tmp_ptr)
        self._mark_dirty(idx)
        if not is_eraser and before_rgba is not None:
            self._apply_selection(idx, before_rgba)

        # Restore preset defaults so next call starts clean
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC, float(base_rad))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_OPAQUE, float(base_op))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_HARDNESS, float(base_hard))
        _LIBMP.mypaint_brush_set_base_value(brush_ptr, SETTING_DABS_PER_BASIC_RADIUS, float(base_dabs))
        self.capture_frame(stage, layer, note or f"{brush_type} on {layer} ({drawn} strokes)")
        return drawn

    def draw_hatch(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        x: float,
        y: float,
        w: float,
        h: float,
        angle_deg: float = -35.0,
        spacing_px: float = 9.0,
        cross: bool = False,
        curve: float = 0.10,
        shape: str = "ellipse",
        color: list[int] | None = None,
        size_px: float | None = None,
        opacity: float | None = None,
        jitter: float = 0.25,
        seed: int = 42,
        note: str = "",
        role: str | None = None,
    ) -> int:
        """Draw directional or cross-hatched curved shading strokes inside a region (x, y center; w, h size in 0..1)."""
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        rng = random.Random(seed)
        angles = [angle_deg] + ([angle_deg + 72.0] if cross else [])
        strokes: list[dict[str, Any]] = []
        min_dim = min(self.width, self.height)
        step_norm = max(3.0, spacing_px) / max(1, min_dim)
        rx, ry = max(0.01, w * 0.5), max(0.01, h * 0.5)

        for a_deg in angles:
            rad = math.radians(a_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            nx, ny = -uy, ux
            # Project ellipse/rect onto normal axis to find sweep range
            span = math.hypot(rx * nx, ry * ny) * 2.0
            n_lines = max(3, int(span / step_norm))
            for i in range(n_lines):
                u = (i + 0.5) / n_lines - 0.5
                offset = u * span + rng.uniform(-0.18, 0.18) * step_norm * jitter
                if shape == "ellipse":
                    # Chord half-length in normalized coords
                    norm_u = (offset / (span * 0.5)) if span > 1e-5 else 0.0
                    if abs(norm_u) >= 0.98:
                        continue
                    half_len = math.hypot(rx * ux, ry * uy) * math.sqrt(max(0.0, 1.0 - norm_u * norm_u))
                else:
                    half_len = math.hypot(rx * ux, ry * uy) * 0.92
                half_len *= rng.uniform(1.0 - 0.15 * jitter, 1.0 + 0.08 * jitter)
                cx_i = x + nx * offset
                cy_i = y + ny * offset
                p0 = [cx_i - ux * half_len, cy_i - uy * half_len, rng.uniform(0.45, 0.75)]
                bow = curve * half_len * (1.0 + rng.uniform(-0.3, 0.3) * jitter)
                pm = [cx_i + nx * bow, cy_i + ny * bow, rng.uniform(0.75, 0.95)]
                p1 = [cx_i + ux * half_len, cy_i + uy * half_len, rng.uniform(0.35, 0.65)]
                strokes.append({"points": [p0, pm, p1], "organic": 0.35 + 0.25 * jitter})

        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=color,
            size_px=size_px,
            opacity=opacity,
            note=note or f"排线阴影 ({len(strokes)} strokes)",
            capture_every=max(8, len(strokes) // 3),
        )

    def draw_strands(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        count: int = 18,
        spread: float = 0.06,
        curl: float = 0.08,
        wave: float = 0.03,
        color: list[int] | None = None,
        color_end: list[int] | None = None,
        size_px: float | None = None,
        opacity: float | None = None,
        seed: int = 7,
        note: str = "",
        role: str | None = None,
    ) -> int:
        """Draw flowing organic strands (hair, grass, fabric folds, fur, ripples) from (x0,y0) to (x1,y1)."""
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        rng = random.Random(seed)
        dx, dy = x1 - x0, y1 - y0
        dist = max(1e-4, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux
        base_col = color or [35, 30, 28]
        end_col = color_end or base_col

        strokes: list[dict[str, Any]] = []
        for i in range(max(1, count)):
            frac = (i / max(1, count - 1)) - 0.5 if count > 1 else 0.0
            lat0 = frac * spread + rng.uniform(-0.25, 0.25) * spread
            lat1 = frac * spread * rng.uniform(0.7, 1.4) + rng.uniform(-0.35, 0.35) * spread
            s_len = rng.uniform(0.82, 1.12)
            sx0, sy0 = x0 + nx * lat0, y0 + ny * lat0
            sx1 = sx0 + dx * s_len + nx * (lat1 - lat0)
            sy1 = sy0 + dy * s_len + ny * (lat1 - lat0)

            c_bias = curl * (0.6 + 0.8 * abs(frac)) * (1.0 if frac >= 0 else -1.0) + rng.uniform(-wave, wave)
            w_bias = rng.uniform(-wave, wave)
            p1 = [sx0 + (sx1 - sx0) * 0.33 + nx * (c_bias * 0.7 + w_bias), sy0 + (sy1 - sy0) * 0.33 + ny * (c_bias * 0.7 + w_bias), rng.uniform(0.6, 0.9)]
            p2 = [sx0 + (sx1 - sx0) * 0.67 + nx * (c_bias - w_bias), sy0 + (sy1 - sy0) * 0.67 + ny * (c_bias - w_bias), rng.uniform(0.55, 0.85)]

            mix = rng.random()
            col = [
                int(max(0, min(255, base_col[c] * (1.0 - mix) + end_col[c] * mix + rng.randint(-8, 8))))
                for c in range(3)
            ]
            sz = (size_px * rng.uniform(0.75, 1.25)) if size_px is not None else None
            strokes.append({
                "points": [[sx0, sy0, 0.4], p1, p2, [sx1, sy1, 0.25]],
                "color": col,
                "size_px": sz,
                "organic": 0.45,
            })

        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=color,
            size_px=size_px,
            opacity=opacity,
            note=note or f"流线笔触群 ({len(strokes)} strands)",
            capture_every=max(6, len(strokes) // 3),
        )

    def draw_dab_cluster(
        self,
        layer: str,
        stage: str,
        brush_type: str,
        x: float,
        y: float,
        w: float,
        h: float,
        count: int = 24,
        shape: str = "ellipse",
        color: list[int] | None = None,
        color_jitter: int = 16,
        size_px: float | None = None,
        size_jitter: float = 0.40,
        opacity: float | None = None,
        opacity_jitter: float = 0.25,
        angle_deg: float | None = None,
        angle_jitter_deg: float = 22.0,
        seed: int = 19,
        note: str = "",
        role: str | None = None,
    ) -> int:
        """Draw organic painterly oil brushstrokes (varied length, curvature, angle jitter) inside a region."""
        brush_type, size_px = self._resolve_brush(brush_type, size_px, role)
        rng = random.Random(seed)
        base_col = color or [180, 140, 110]
        base_op = 0.78 if opacity is None else float(opacity)
        rx, ry = max(0.01, w * 0.5), max(0.01, h * 0.5)
        short_side_px = float(min(self.width, self.height))
        region_radius_px = min(rx * self.width, ry * self.height)
        max_dab_len_px = min(short_side_px * 0.14, region_radius_px * 2.0)
        brush_ptr = self._get_brush(brush_type)
        default_diameter_px = 2.0 * math.exp(
            float(_LIBMP.mypaint_brush_get_base_value(brush_ptr, SETTING_RADIUS_LOGARITHMIC))
        )
        strokes: list[dict[str, Any]] = []

        for _ in range(max(1, count)):
            if shape == "ellipse":
                ang = rng.uniform(0, 2 * math.pi)
                rad = math.sqrt(rng.random())
                cx_i = x + math.cos(ang) * rad * rx
                cy_i = y + math.sin(ang) * rad * ry
            else:
                cx_i = x + rng.uniform(-rx, rx)
                cy_i = y + rng.uniform(-ry, ry)

            base_ang = angle_deg if angle_deg is not None else rng.uniform(-180, 180)
            a = math.radians(base_ang + rng.uniform(-angle_jitter_deg, angle_jitter_deg))
            ux, uy = math.cos(a), math.sin(a)
            nx, ny = -uy, ux
            sz = (size_px * rng.uniform(1.0 - size_jitter, 1.0 + size_jitter)) if size_px is not None else None
            diameter_px = float(sz) if sz is not None else default_diameter_px
            min_dab_len_px = min(max_dab_len_px, max(short_side_px * 0.014, diameter_px * 1.4))
            dab_len_px = min(
                max_dab_len_px,
                max(min_dab_len_px, region_radius_px * rng.uniform(0.55, 1.15)),
            )
            half_dx, half_dy = ux * dab_len_px * 0.5 / self.width, uy * dab_len_px * 0.5 / self.height
            norm_dx, norm_dy = ux * dab_len_px / self.width, uy * dab_len_px / self.height
            norm_nx, norm_ny = nx * dab_len_px / self.width, ny * dab_len_px / self.height

            if rng.random() < 0.45:
                # 4-point subtle S/C oil brushstroke
                b1 = rng.uniform(-0.22, 0.22)
                b2 = rng.uniform(-0.22, 0.22)
                pts = [
                    [cx_i - half_dx, cy_i - half_dy, rng.uniform(0.45, 0.80)],
                    [cx_i - norm_dx * 0.16 + norm_nx * b1, cy_i - norm_dy * 0.16 + norm_ny * b1, rng.uniform(0.75, 1.0)],
                    [cx_i + norm_dx * 0.16 + norm_nx * b2, cy_i + norm_dy * 0.16 + norm_ny * b2, rng.uniform(0.65, 0.95)],
                    [cx_i + half_dx, cy_i + half_dy, rng.uniform(0.35, 0.65)],
                ]
            else:
                bow = rng.uniform(-0.28, 0.28)
                pts = [
                    [cx_i - half_dx, cy_i - half_dy, rng.uniform(0.50, 0.85)],
                    [cx_i + norm_nx * bow, cy_i + norm_ny * bow, rng.uniform(0.75, 1.0)],
                    [cx_i + half_dx, cy_i + half_dy, rng.uniform(0.38, 0.68)],
                ]

            col = [
                int(max(0, min(255, base_col[c] + rng.randint(-color_jitter, color_jitter))))
                for c in range(3)
            ]
            op_i = max(0.18, min(1.0, base_op * rng.uniform(1.0 - opacity_jitter, 1.0 + opacity_jitter)))
            strokes.append({
                "points": pts,
                "color": col,
                "size_px": sz,
                "opacity": op_i,
                "organic": 0.42,
            })

        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=color,
            size_px=size_px,
            opacity=opacity,
            note=note or f"肌理笔触团 ({len(strokes)} dabs)",
            capture_every=max(8, len(strokes) // 3),
        )

    def draw_smudge(
        self,
        layer: str,
        stage: str,
        paths: list[list[list[float]]],
        size_px: float = 18.0,
        opacity: float = 0.55,
        brush_type: str = "smudge_paint",
        note: str = "",
    ) -> int:
        """Soften harsh transitions/lost edges along paths on an existing layer using smudge_paint."""
        strokes = [{"points": p, "organic": 0.4, "taper": True} for p in paths if len(p) >= 2]
        if not strokes:
            return 0
        return self.draw_brush_strokes(
            layer=layer,
            stage=stage,
            brush_type=brush_type,
            strokes=strokes,
            color=[128, 128, 128],
            size_px=size_px,
            opacity=opacity,
            note=note or f"揉边过渡 ({len(strokes)} paths)",
            capture_every=max(4, len(strokes) // 2),
        )

