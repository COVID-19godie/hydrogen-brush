"""Lighting, shading, impasto, watercolor bleed, ink wash, and shape fill mixin."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from engine.canvas_geometry import _clamp01
from engine.mps_accel import impasto_mps, should_use_mps, watercolor_bleed_mps

class EffectsMixin:
    def fill_shape(
        self,
        layer: str,
        stage: str = "blockin",
        points: list[list[float]] | None = None,
        shape: str = "polygon",
        x: float = 0.5,
        y: float = 0.5,
        w: float = 0.3,
        h: float = 0.3,
        smooth: bool = True,
        feather_px: float = 2.0,
        color: list[int] | None = None,
        color0: list[int] | None = None,
        color1: list[int] | None = None,
        alpha0: float = 1.0,
        alpha1: float = 1.0,
        x0: float = 0.0,
        y0: float = 0.0,
        x1: float = 0.0,
        y1: float = 1.0,
        radial: bool = False,
        note: str = "",
    ) -> None:
        """Fill any closed spline/polygon or ellipse with solid or gradient color + soft feathering."""
        idx = self._find_idx(layer)
        if idx < 0:
            self.create_layer(layer)
            idx = self._find_idx(layer)
        self._push_undo()

        mask = self._rasterize_mask(
            points=points, shape=shape, x=x, y=y, w=w, h=h, smooth=smooth, feather_px=feather_px
        )
        if self.selection_mask is not None:
            mask = mask * self.selection_mask

        c0_raw = self._harmonize_color(color0 or color or [180, 140, 120])
        c1_raw = self._harmonize_color(color1 or c0_raw)

        hh, ww = self.height, self.width
        if color1 is None and abs(alpha0 - alpha1) < 1e-4:
            rgb = np.empty((hh, ww, 3), dtype=np.float32)
            rgb[:, :, 0] = c0_raw[0]
            rgb[:, :, 1] = c0_raw[1]
            rgb[:, :, 2] = c0_raw[2]
            ga = mask * _clamp01(alpha0)
        else:
            px0, py0 = _clamp01(x0) * ww, _clamp01(y0) * hh
            px1, py1 = _clamp01(x1) * ww, _clamp01(y1) * hh
            yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
            if radial:
                rad = max(1.0, math.hypot(px1 - px0, py1 - py0))
                t = np.clip(np.hypot(xx - px0, yy - py0) / rad, 0.0, 1.0)
            else:
                vx, vy = px1 - px0, py1 - py0
                denom = max(1.0, vx * vx + vy * vy)
                t = np.clip(((xx - px0) * vx + (yy - py0) * vy) / denom, 0.0, 1.0)
            c0 = np.array(c0_raw[:3], dtype=np.float32)[None, None, :]
            c1 = np.array(c1_raw[:3], dtype=np.float32)[None, None, :]
            rgb = (1.0 - t[..., None]) * c0 + t[..., None] * c1
            ga = mask * (((1.0 - t) * alpha0 + t * alpha1)[..., None])

        cur = self._get_layer_rgba(self.layers[idx]).astype(np.float32)
        ca = cur[:, :, 3:4] / 255.0
        out_a = ga + ca * (1.0 - ga)
        safe_a = np.maximum(out_a, 1e-5)
        out_rgb = (rgb * ga + cur[:, :, :3] * ca * (1.0 - ga)) / safe_a
        merged = np.dstack([np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)]).astype(np.uint8)
        self._np_to_layer(self.layers[idx].ptr, merged)
        self._mark_dirty(idx)
        self.capture_frame(stage, layer, note or f"柔边形状填充 {layer}")

    def apply_light_volume(
        self,
        layer: str,
        stage: str = "blockin",
        light_x: float = 0.2,
        light_y: float = 0.2,
        light_color: list[int] | None = None,
        shadow_color: list[int] | None = None,
        light_strength: float = 0.45,
        shadow_strength: float = 0.40,
        rim_strength: float = 0.25,
        note: str = "",
    ) -> None:
        """Compute 3D spherical-like normal lighting + rim light over a layer's alpha silhouette."""
        idx = self._find_idx(layer)
        if idx < 0:
            raise ValueError(f"Layer not found: {layer}")
        self._push_undo()

        rgba = self._get_layer_rgba(self.layers[idx]).copy()
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        bin_mask = (alpha[:, :, 0] > 0.05).astype(np.uint8)
        if np.max(bin_mask) == 0:
            return

        dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5).astype(np.float32)
        max_d = max(1.0, float(np.max(dist)))
        # Large proportional Gaussian blur eliminates the sharp medial-axis ridge -> smooth organic 3D curvature
        smooth_sig = max(8.0, max_d * 0.48)
        k_sz = max(7, int(round(smooth_sig * 4.0)) | 1)
        height_field = cv2.GaussianBlur(np.sqrt(dist / max_d), (k_sz, k_sz), sigmaX=smooth_sig)
        gx = cv2.Sobel(height_field, cv2.CV_32F, 1, 0, ksize=5)
        gy = cv2.Sobel(height_field, cv2.CV_32F, 0, 1, ksize=5)

        # Surface normals (nx, ny, nz) - softer nz keeps curvature gentle instead of plastic
        nz = np.ones_like(gx) * 0.12
        norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
        nx, ny, nz = -gx / norm, -gy / norm, nz / norm

        # Direction toward light source
        hh, ww = self.height, self.width
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        lx, ly = light_x * ww - xx, light_y * hh - yy
        lz = np.ones_like(lx) * (0.45 * min(ww, hh))
        llen = np.sqrt(lx * lx + ly * ly + lz * lz) + 1e-6
        ndotl = np.clip(nx * (lx / llen) + ny * (ly / llen) + nz * (lz / llen), -1.0, 1.0)

        lit_w = np.clip((ndotl - 0.1) / 0.9, 0.0, 1.0)[..., None] * light_strength
        sh_w = np.clip((-ndotl + 0.15) / 1.15, 0.0, 1.0)[..., None] * shadow_strength
        rim_band = np.clip(1.0 - (dist / (0.14 * max_d)), 0.0, 1.0)[..., None] * np.clip(ndotl, 0.0, 1.0)[..., None] * rim_strength

        l_col = np.array(self._harmonize_color(light_color or [255, 225, 185]), dtype=np.float32)[None, None, :] / 255.0
        s_col = np.array(self._harmonize_color(shadow_color or [42, 48, 72]), dtype=np.float32)[None, None, :] / 255.0

        rgb = rgba[:, :, :3].astype(np.float32) / 255.0
        rgb = rgb * (1.0 - sh_w) + (rgb * s_col) * sh_w
        rgb = rgb + l_col * (lit_w * 0.55 + rim_band)
        if self.selection_mask is not None:
            orig = rgba[:, :, :3].astype(np.float32) / 255.0
            rgb = rgb * self.selection_mask + orig * (1.0 - self.selection_mask)

        rgba[:, :, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        self._np_to_layer(self.layers[idx].ptr, rgba)
        self._mark_dirty(idx)
        self.capture_frame(stage, layer, note or f"3D体积光影 ({layer})")

    def _ensure_lighting_layer(self, name: str, mix_mode: str = "normal", opacity: float = 1.0, clip: bool = False) -> int:
        idx = self._find_idx(name)
        if idx >= 0:
            return idx
        # Insert below lineart/construction if present, else at top
        lineart_idx = self._find_idx("lineart")
        above_target = None
        if lineart_idx > 0:
            above_target = self.layers[lineart_idx - 1].name
        self.create_layer(name, above_layer=above_target, mix_mode=mix_mode, opacity=opacity, has_clipping=clip)
        return self._find_idx(name)

    def _alpha_composite_over(self, dst_rgba: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
        """Straight-alpha composite src_rgba over dst_rgba (uint8 -> uint8)."""
        sa = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
        da = dst_rgba[:, :, 3:4].astype(np.float32) / 255.0
        out_a = sa + da * (1.0 - sa)
        s_rgb = src_rgba[:, :, :3].astype(np.float32)
        d_rgb = dst_rgba[:, :, :3].astype(np.float32)
        out_rgb = (s_rgb * sa + d_rgb * da * (1.0 - sa)) / np.maximum(1e-5, out_a)
        res = np.zeros_like(dst_rgba)
        res[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        res[:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
        return res

    def set_light(
        self,
        direction: str | list[float] | None = None,
        light_pos: list[float] | None = None,
        mood: str = "neutral",
        light_color: list[int] | None = None,
        shadow_color: list[int] | None = None,
        rim_color: list[int] | None = None,
        ambient: float | None = None,
        intensity: float = 1.0,
    ) -> dict[str, Any]:
        """Set global scene lighting direction, mood, and colors for consistent multi-region shading."""
        from .lighting import resolve_light_config

        self.light_config = resolve_light_config(
            direction=direction,
            light_pos=light_pos,
            mood=mood,
            light_color=light_color,
            shadow_color=shadow_color,
            rim_color=rim_color,
            ambient=ambient,
            intensity=intensity,
            style=self.style,
        )
        return self.light_config.to_dict()

    def _resolve_region_mask(self, region_id: int | None = None, layer: str | None = None) -> np.ndarray:
        if region_id is not None:
            if region_id not in self._region_masks:
                raise ValueError(f"Region {region_id} not found. Run analyze-ref first.")
            mask = self._region_masks[region_id].astype(np.float32)
        elif layer is not None:
            idx = self._find_idx(layer)
            if idx < 0:
                raise ValueError(f"Layer not found: {layer}")
            mask = (self._get_layer_rgba(self.layers[idx])[:, :, 3].astype(np.float32) / 255.0)
        elif self.selection_mask is not None:
            mask = self.selection_mask[:, :, 0].astype(np.float32)
        else:
            raise ValueError("Provide region_id, layer, or an active selection_mask.")
        if self.selection_mask is not None and (region_id is not None or layer is not None):
            mask = mask * self.selection_mask[:, :, 0]
        return np.clip(mask, 0.0, 1.0)

    def set_workflow_mode(self, mode: str = "free", instruction: str | None = None) -> dict[str, Any]:
        """Set or switch active workflow mode (free/lineart/photo/copy/sketch_refine/relight/style_transfer/custom)."""
        from .modes import resolve_workflow_mode

        self.workflow_mode = resolve_workflow_mode(mode, instruction=instruction)
        if self.workflow_mode.get("lock_palette") and self.palette_info is not None:
            self.harmony_lock = True
        return dict(self.workflow_mode)

    def shade_region(
        self,
        region_id: int | None = None,
        layer: str | None = None,
        material: str = "matte",
        material_overrides: dict[str, Any] | None = None,
        highlight_intensity: float | None = None,
        rim_intensity: float | None = None,
        curves: list[dict[str, Any]] | None = None,
        shadow_layer: str | None = None,
        highlight_layer: str | None = None,
        stage: str = "lighting",
        note: str = "",
    ) -> dict[str, Any]:
        """Render structural gradient-line & material lighting into separated shadow/highlight .ora layers."""
        from .lighting import _ESTIMATOR, get_style_lighting_routing, render_region_lighting, resolve_light_config

        if self.light_config is None:
            self.light_config = resolve_light_config(style=self.style)

        routing = get_style_lighting_routing(self.style)
        sh_name = shadow_layer or routing["shadow_layer"]
        hl_name = highlight_layer or routing["highlight_layer"]
        sh_idx = self._ensure_lighting_layer(sh_name, mix_mode=routing["shadow_mix"], opacity=0.82, clip=False)
        hl_idx = self._ensure_lighting_layer(hl_name, mix_mode=routing["highlight_mix"], opacity=0.75, clip=False)

        mask = self._resolve_region_mask(region_id=region_id, layer=layer)
        base_rgb = np.array(self.render(include_guides=False), dtype=np.uint8)
        precomputed = _ESTIMATOR.estimate_from_image(base_rgb, model_name=routing.get("model", "depth_anything_v2_vits"))

        res = render_region_lighting(
            base_rgb=base_rgb,
            region_mask=mask,
            light_cfg=self.light_config,
            material=material,
            material_overrides=material_overrides,
            highlight_intensity=highlight_intensity,
            rim_intensity=rim_intensity,
            curves=curves,
            grain_map=self._grain_map,
            precomputed_normals=precomputed,
        )

        self._push_undo()
        sh_cur = self._get_layer_rgba(self.layers[sh_idx])
        self._np_to_layer(self.layers[sh_idx].ptr, self._alpha_composite_over(sh_cur, res["shadow_rgba"]))
        self._mark_dirty(sh_idx)

        hl_cur = self._get_layer_rgba(self.layers[hl_idx])
        self._np_to_layer(self.layers[hl_idx].ptr, self._alpha_composite_over(hl_cur, res["highlight_rgba"]))
        self._mark_dirty(hl_idx)

        if self._lineart_orig_rgba is not None:
            hl_a = res["highlight_rgba"][:, :, 3].astype(np.float32) / 255.0
            self._highlight_mask = hl_a if self._highlight_mask is None else np.maximum(self._highlight_mask, hl_a)

        self.capture_frame(stage, hl_name, note or f"梯度光影 ({material}, {res['backend']})")
        return {
            "status": "ok",
            "material": res["material"],
            "backend": res["backend"],
            "shadow_layer": sh_name,
            "highlight_layer": hl_name,
        }

    def shade_regions(
        self,
        groups: dict[str, list[int]],
        curves_by_region: dict[str, list[dict[str, Any]]] | None = None,
        overrides_by_material: dict[str, dict[str, Any]] | None = None,
        highlight_intensity: float | None = None,
        rim_intensity: float | None = None,
        shadow_layer: str | None = None,
        highlight_layer: str | None = None,
        stage: str = "lighting",
        note: str = "",
    ) -> dict[str, Any]:
        """Batch-shade semantic material groups (e.g. {'skin': [1,4], 'hair': [2,3,5]}) in one call."""
        from .lighting import _ESTIMATOR, get_style_lighting_routing, render_region_lighting, resolve_light_config

        if self.light_config is None:
            self.light_config = resolve_light_config(style=self.style)

        routing = get_style_lighting_routing(self.style)
        sh_name = shadow_layer or routing["shadow_layer"]
        hl_name = highlight_layer or routing["highlight_layer"]
        sh_idx = self._ensure_lighting_layer(sh_name, mix_mode=routing["shadow_mix"], opacity=0.82, clip=False)
        hl_idx = self._ensure_lighting_layer(hl_name, mix_mode=routing["highlight_mix"], opacity=0.75, clip=False)

        base_rgb = np.array(self.render(include_guides=False), dtype=np.uint8)
        precomputed = _ESTIMATOR.estimate_from_image(base_rgb, model_name=routing.get("model", "depth_anything_v2_vits"))

        self._push_undo()
        sh_acc = self._get_layer_rgba(self.layers[sh_idx]).copy()
        hl_acc = self._get_layer_rgba(self.layers[hl_idx]).copy()
        backends: set[str] = set()
        shaded_count = 0

        for mat_name, rids in groups.items():
            mat_ov = (overrides_by_material or {}).get(mat_name)
            for rid in rids:
                mask = self._resolve_region_mask(region_id=int(rid))
                r_curves = (curves_by_region or {}).get(str(rid))
                res = render_region_lighting(
                    base_rgb=base_rgb,
                    region_mask=mask,
                    light_cfg=self.light_config,
                    material=mat_name,
                    material_overrides=mat_ov,
                    highlight_intensity=highlight_intensity,
                    rim_intensity=rim_intensity,
                    curves=r_curves,
                    grain_map=self._grain_map,
                    precomputed_normals=precomputed,
                )
                sh_acc = self._alpha_composite_over(sh_acc, res["shadow_rgba"])
                hl_acc = self._alpha_composite_over(hl_acc, res["highlight_rgba"])
                backends.add(res["backend"])
                shaded_count += 1

        self._np_to_layer(self.layers[sh_idx].ptr, sh_acc)
        self._mark_dirty(sh_idx)
        self._np_to_layer(self.layers[hl_idx].ptr, hl_acc)
        self._mark_dirty(hl_idx)

        if self._lineart_orig_rgba is not None:
            hl_a = hl_acc[:, :, 3].astype(np.float32) / 255.0
            self._highlight_mask = hl_a if self._highlight_mask is None else np.maximum(self._highlight_mask, hl_a)

        self.capture_frame(stage, hl_name, note or f"分组光影渲染 ({shaded_count} regions)")
        return {
            "status": "ok",
            "shaded_regions": shaded_count,
            "backends": sorted(backends),
            "shadow_layer": sh_name,
            "highlight_layer": hl_name,
        }

    def apply_glow(
        self,
        points: list[dict[str, Any]] | None = None,
        curves: list[list[list[float]]] | None = None,
        region_id: int | None = None,
        color: list[int] | None = None,
        radius_px: float = 48.0,
        intensity: float = 0.85,
        glow_layer: str | None = None,
        mix_mode: str | None = None,
        stage: str = "lighting",
        note: str = "",
    ) -> dict[str, Any]:
        """Render emissive glow & multi-scale Bloom onto the style's glow/fx layer."""
        from .lighting import get_style_lighting_routing, render_glow_layer

        routing = get_style_lighting_routing(self.style)
        g_name = glow_layer or routing["glow_layer"]
        g_mix = mix_mode or routing["glow_mix"]
        g_idx = self._ensure_lighting_layer(g_name, mix_mode=g_mix, opacity=0.90, clip=False)

        mask = None
        if region_id is not None:
            mask = self._resolve_region_mask(region_id=region_id)
        elif self.selection_mask is not None:
            mask = self.selection_mask[:, :, 0]

        glow_rgba = render_glow_layer(
            width=self.width,
            height=self.height,
            points=points,
            curves=curves,
            mask=mask,
            color=color,
            radius_px=radius_px,
            intensity=intensity,
        )

        self._push_undo()
        g_cur = self._get_layer_rgba(self.layers[g_idx])
        self._np_to_layer(self.layers[g_idx].ptr, self._alpha_composite_over(g_cur, glow_rgba))
        self._mark_dirty(g_idx)
        self.capture_frame(stage, g_name, note or f"辉光/Bloom ({g_name})")
        return {"status": "ok", "glow_layer": g_name, "mix_mode": g_mix}

    def apply_impasto(
        self,
        layer: str,
        stage: str = "detail",
        light_angle_deg: float = -45.0,
        strength: float = 0.22,
        note: str = "",
    ) -> None:
        """Render subtle, natural oil-paint impasto highlights & soft micro-shadows (avoids plastic emboss)."""
        idx = self._find_idx(layer)
        if idx < 0:
            raise ValueError(f"Layer not found: {layer}")
        self._push_undo()

        rgba = self._get_layer_rgba(self.layers[idx]).copy()
        if should_use_mps(rgba.shape[0], rgba.shape[1], min_pixels=500_000):
            try:
                rgba = impasto_mps(rgba, light_angle_deg=light_angle_deg, strength=strength)
            except Exception:
                rgba = None
        else:
            rgba = None

        if rgba is None:
            rgba = self._get_layer_rgba(self.layers[idx]).copy()
            rgb = rgba[:, :, :3].astype(np.float32) / 255.0
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            height_map = cv2.GaussianBlur(alpha * (0.35 + 0.65 * lum), (9, 9), sigmaX=2.2)

            gx = cv2.Sobel(height_map, cv2.CV_32F, 1, 0, ksize=5)
            gy = cv2.Sobel(height_map, cv2.CV_32F, 0, 1, ksize=5)
            rad = math.radians(light_angle_deg)
            lx, ly, lz = math.cos(rad), math.sin(rad), 0.75
            nz = np.ones_like(gx) * 0.55
            norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
            ndotl = (-gx / norm) * lx + (-gy / norm) * ly + (nz / norm) * lz
            # Asymmetric warm highlight + very gentle shadow so it looks like oil paint, not black bevel
            hi = np.clip(ndotl - 0.58, 0.0, 0.42)[..., None] * (strength * 1.15) * alpha[..., None]
            sh = np.clip(0.45 - ndotl, 0.0, 0.45)[..., None] * (strength * 0.30) * alpha[..., None]

            out_rgb = np.clip(rgb + hi * np.array([1.0, 0.96, 0.88], dtype=np.float32) - sh, 0.0, 1.0)
            rgba[:, :, :3] = (out_rgb * 255.0).astype(np.uint8)
        self._np_to_layer(self.layers[idx].ptr, rgba)
        self._mark_dirty(idx)
        self.capture_frame(stage, layer, note or f"厚涂凹凸立体高光 ({layer})")

    def apply_watercolor_bleed(
        self,
        layer: str,
        stage: str = "detail",
        edge_darken: float = 0.35,
        bleed_px: float = 1.5,
        note: str = "",
    ) -> None:
        """Simulate Curtis 1997 watercolor edge-darkening & organic wet pigment blooms on a layer."""
        idx = self._find_idx(layer)
        if idx < 0:
            raise ValueError(f"Layer not found: {layer}")
        self._push_undo()

        rgba = self._get_layer_rgba(self.layers[idx]).copy()
        # Low-frequency organic bloom field so wet edges aren't geometrically uniform
        rng = np.random.default_rng(77)
        low_noise = cv2.resize(rng.uniform(0.65, 1.35, (max(8, self.height // 24), max(8, self.width // 24))).astype(np.float32), (self.width, self.height), interpolation=cv2.INTER_CUBIC)

        mps_out = None
        if should_use_mps(rgba.shape[0], rgba.shape[1], min_pixels=500_000):
            try:
                mps_out = watercolor_bleed_mps(
                    rgba,
                    low_noise,
                    edge_darken=edge_darken,
                    bleed_px=bleed_px,
                    grain_map=self._grain_map,
                )
            except Exception:
                mps_out = None

        if mps_out is not None:
            rgba = mps_out
        else:
            rgb = rgba[:, :, :3].astype(np.float32) / 255.0
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0

            k = max(3, int(round(bleed_px * 2.0)) | 1)
            soft_a = cv2.GaussianBlur(alpha, (k, k), sigmaX=bleed_px)
            soft_rgb = cv2.GaussianBlur(rgb * alpha[..., None], (k, k), sigmaX=bleed_px) / np.maximum(soft_a[..., None], 1e-5)

            edge = np.clip((alpha - soft_a) * 2.4 * low_noise, 0.0, 1.0)[..., None]
            # Granulation inside wet wash
            gran = (low_noise - 1.0)[..., None] * 0.08 * soft_a[..., None]
            dark_rgb = np.clip(soft_rgb * (1.0 - edge * edge_darken) + gran, 0.0, 1.0)
            if self._grain_map is not None:
                dark_rgb = np.clip(dark_rgb + self._grain_map * (0.045 * soft_a[..., None]), 0.0, 1.0)

            rgba[:, :, :3] = np.clip(dark_rgb * 255.0, 0, 255).astype(np.uint8)
            rgba[:, :, 3] = np.clip(soft_a * np.clip(0.88 + 0.14 * low_noise, 0.0, 1.05) * 255.0, 0, 255).astype(np.uint8)
        self._np_to_layer(self.layers[idx].ptr, rgba)
        self._mark_dirty(idx)
        self.capture_frame(stage, layer, note or f"水彩湿边积色 ({layer})")

    def ink_wash(
        self,
        layer: str,
        color: list[int] | None = None,
        points: list[list[float]] | None = None,
        opacity: float = 0.42,
        end_opacity: float | None = None,
        grad_from: list[float] | None = None,
        grad_to: list[float] | None = None,
        feather_px: float = 3.5,
        grain_strength: float = 0.20,
        bleed_px: float = 1.6,
        edge_dark: float = 0.22,
        stage: str = "ink_wash",
        note: str = "",
    ) -> None:
        """Continuous Chinese ink wash primitive with directional 濃->淡 gradient, Xuan fiber modulation, and wet edge bloom."""
        idx = self._find_idx(layer)
        if idx < 0:
            raise ValueError(f"Layer not found: {layer}")
        self._push_undo()

        col = np.array(self._harmonize_color(color or [82, 84, 86]), dtype=np.float32) / 255.0
        if points is not None and len(points) >= 3:
            mask = self._rasterize_mask(points=points, shape="polygon", feather_px=feather_px)[:, :, 0]
        elif self.selection_mask is not None:
            mask = self.selection_mask[:, :, 0].copy()
        else:
            mask = np.ones((self.height, self.width), dtype=np.float32)

        if self.selection_mask is not None and points is not None:
            mask = mask * self.selection_mask[:, :, 0]

        op0 = float(_clamp01(opacity))
        op1 = float(_clamp01(end_opacity)) if end_opacity is not None else op0
        if grad_from is not None and grad_to is not None and abs(op1 - op0) > 1e-4:
            x0, y0 = float(grad_from[0]) * self.width, float(grad_from[1]) * self.height
            x1, y1 = float(grad_to[0]) * self.width, float(grad_to[1]) * self.height
            dx, dy = x1 - x0, y1 - y0
            denom = max(1e-5, dx * dx + dy * dy)
            yy, xx = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
            t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)
            wash_a = mask * (op0 * (1.0 - t) + op1 * t)
        else:
            wash_a = mask * op0

        rng = np.random.default_rng(109)
        pool = cv2.resize(
            rng.uniform(0.78, 1.18, (max(8, self.height // 28), max(8, self.width // 28))).astype(np.float32),
            (self.width, self.height),
            interpolation=cv2.INTER_CUBIC,
        )
        wash_a = np.clip(wash_a * pool, 0.0, 1.0)
        if self._grain_map is not None and grain_strength > 0:
            g = self._grain_map[:, :, 0] if self._grain_map.ndim == 3 else self._grain_map
            wash_a = np.clip(wash_a * (1.0 + g * float(grain_strength)), 0.0, 1.0)

        if bleed_px > 0 and edge_dark > 0:
            k = max(3, int(round(bleed_px * 2.0)) | 1)
            soft_a = cv2.GaussianBlur(wash_a, (k, k), sigmaX=bleed_px)
            edge = np.clip((wash_a - soft_a) * 2.5, 0.0, 1.0)
            wash_rgb = np.clip(col[None, None, :] * (1.0 - edge[..., None] * float(edge_dark)), 0.0, 1.0)
            wash_a = np.clip(soft_a, 0.0, 1.0)
        else:
            wash_rgb = np.broadcast_to(col[None, None, :], (self.height, self.width, 3)).copy()

        dst = self._get_layer_rgba(self.layers[idx]).astype(np.float32) / 255.0
        dst_rgb, dst_a = dst[:, :, :3], dst[:, :, 3]
        out_a = wash_a + dst_a * (1.0 - wash_a)
        safe_a = np.maximum(out_a, 1e-5)
        out_rgb = (wash_rgb * wash_a[..., None] + dst_rgb * dst_a[..., None] * (1.0 - wash_a[..., None])) / safe_a[..., None]

        out_rgba = np.zeros_like(dst, dtype=np.uint8)
        out_rgba[:, :, :3] = np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)
        out_rgba[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
        self._np_to_layer(self.layers[idx].ptr, out_rgba)
        self._mark_dirty(idx)
        self.capture_frame(stage, layer, note or f"ink_wash on {layer}")

