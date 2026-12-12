from __future__ import annotations

import colorsys
import ctypes
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from PIL import Image, ImageDraw

from engine.oil_engine import OilMixin, PRESETS as OIL_PRESETS
from engine.oil_bristles import tuft_paths
from engine.canvas_board import TimelineFrame
from engine.canvas_effects import EffectsMixin
from engine.canvas_geometry import (
    BRUSH_PRESETS,
    BRUSH_ROLES,
    OIL_PIGMENTS,
    STYLE_PRESETS,
    LayerMeta,
    _blend_layer,
    _build_canvas_grain,
    _build_watercolor_grain,
    _catmull_rom_spline,
    _clamp01,
    _densify_polyline,
    _km_pigment_mix,
    _resolve_brush_role,
    _sample_quad_bezier,
)
from engine.canvas_io import CanvasIOMixin
from engine.canvas_ref import ReferenceMixin
from engine.style_loader import get_base_layers, get_engine_tuning, resolve_style_brush

ROOT_DIR = Path(__file__).resolve().parent.parent
SO_PATH = ROOT_DIR / "engine" / "_mypaint_bridge.so"
LIBMYPAINT_PATH = Path("/opt/homebrew/opt/libmypaint/lib/libmypaint.dylib")
BRUSH_ROOT = Path("/opt/homebrew/opt/mypaint-brushes/share/mypaint-data/2.0/brushes")

# libmypaint setting enum IDs (from mypaint-brush-settings-gen.h)
SETTING_OPAQUE = 0
SETTING_RADIUS_LOGARITHMIC = 3
SETTING_HARDNESS = 4
SETTING_DABS_PER_BASIC_RADIUS = 6
SETTING_DABS_PER_ACTUAL_RADIUS = 7
SETTING_COLOR_H = 20
SETTING_COLOR_S = 21
SETTING_COLOR_V = 22


def _load_libs():
    libmp = ctypes.CDLL(str(LIBMYPAINT_PATH), mode=ctypes.RTLD_GLOBAL)
    bridge = ctypes.CDLL(str(SO_PATH))

    libmp.mypaint_brush_new.restype = ctypes.c_void_p
    libmp.mypaint_brush_unref.argtypes = [ctypes.c_void_p]
    libmp.mypaint_brush_from_defaults.argtypes = [ctypes.c_void_p]
    libmp.mypaint_brush_from_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    libmp.mypaint_brush_from_string.restype = ctypes.c_int
    libmp.mypaint_brush_set_base_value.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    libmp.mypaint_brush_get_base_value.argtypes = [ctypes.c_void_p, ctypes.c_int]
    libmp.mypaint_brush_get_base_value.restype = ctypes.c_float

    bridge.mp_layer_create.argtypes = [ctypes.c_int, ctypes.c_int]
    bridge.mp_layer_create.restype = ctypes.c_void_p
    bridge.mp_layer_destroy.argtypes = [ctypes.c_void_p]
    bridge.mp_layer_clear.argtypes = [ctypes.c_void_p]
    bridge.mp_layer_fill_rgba.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    bridge.mp_layer_to_rgba8.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    bridge.mp_layer_from_rgba8.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    bridge.mp_stroke_points.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    return libmp, bridge


_LIBMP, _BRIDGE = _load_libs()




class MyPaintCanvas(OilMixin, EffectsMixin, ReferenceMixin, CanvasIOMixin):
    """Multi-layer physical painting canvas powered by libmypaint + mypaint-brushes."""

    def __init__(
        self,
        width: int = 1024,
        height: int = 1024,
        bg_color: tuple[int, int, int] = (244, 240, 232),
        grain: float = 0.25,
        paper_style: str = "canvas",
        style: str | None = None,
    ) -> None:
        if style and style in STYLE_PRESETS:
            sp = STYLE_PRESETS[style]
            if bg_color == (244, 240, 232):
                bg_color = tuple(sp["bg_color"])
            paper_style = sp["paper_style"]
            grain = sp["grain"]
        self.oil_angle = -45.0
        self.oil_strength = .32
        self.style = style
        self.width = width
        self.height = height
        self.bg_color = bg_color
        self.paper_style = paper_style
        self.grain = max(0.0, min(1.0, float(grain)))
        self._grain_map: np.ndarray | None = (
            (_build_watercolor_grain(height, width) if paper_style == "watercolor" else _build_canvas_grain(height, width))
            if self.grain > 0
            else None
        )
        self.layers: list[LayerMeta] = []
        self.active_layer: str = "background"
        self.guides_visible: bool = True
        self.timeline: list[TimelineFrame] = []
        self._undo_stack: list[list[tuple[str, str, float, bool, bool, np.ndarray, np.ndarray | None]]] = []
        self._brushes: dict[str, int] = {}
        self.selection_mask: np.ndarray | None = None  # float32 (H, W, 1) in 0..1
        self.palette_info: dict[str, Any] | None = None
        self.harmony_lock: bool = False
        self._ref_rgb: np.ndarray | None = None
        self._ref_sealed_mask: np.ndarray | None = None
        self._ref_path: str | None = None
        self._ref_analysis: dict[str, Any] | None = None
        self._region_masks: dict[int, np.ndarray] = {}
        self._zone_masks: dict[str, np.ndarray] = {}
        self._photo_lighting: dict[str, Any] | None = None
        self._lineart_orig_rgba: np.ndarray | None = None
        self._highlight_mask: np.ndarray | None = None
        self._brush_warnings: list[str] = []
        self.light_config: Any | None = None
        from .modes import resolve_workflow_mode
        self.workflow_mode: dict[str, Any] = resolve_workflow_mode("free")

        self.create_layer("background", mix_mode="normal", opacity=1.0)
        _BRIDGE.mp_layer_fill_rgba(self.layers[0].ptr, bg_color[0], bg_color[1], bg_color[2], 255)
        self.create_layer("construction", mix_mode="normal", opacity=1.0)
        for bl in get_base_layers(style):
            self.create_layer(
                bl["name"],
                mix_mode=bl["mix_mode"],
                opacity=bl["opacity"],
                has_clipping=bl["clip"],
            )

    def set_paper_style(
        self,
        paper_style: str = "watercolor",
        grain: float | None = None,
        bg_color: tuple[int, int, int] | None = None,
    ) -> None:
        """Switch canvas texture between 'canvas' (linen weave) and 'watercolor' (cold-pressed paper)."""
        self.paper_style = paper_style
        if grain is not None:
            self.grain = max(0.0, min(1.0, float(grain)))
        elif paper_style == "watercolor" and self.grain < 0.4:
            self.grain = 0.45
        if self.grain > 0:
            self._grain_map = (
                _build_watercolor_grain(self.height, self.width)
                if paper_style == "watercolor"
                else _build_canvas_grain(self.height, self.width)
            )
        else:
            self._grain_map = None
        if bg_color is not None:
            self.bg_color = bg_color
            bg_layer = next((l for l in self.layers if l.name == "background"), None)
            if bg_layer is not None:
                bg_layer.oil = None
                self._mark_dirty(self._find_idx("background"))
                _BRIDGE.mp_layer_fill_rgba(bg_layer.ptr, bg_color[0], bg_color[1], bg_color[2], 255)

    def close(self) -> None:
        for l in self.layers:
            _BRIDGE.mp_layer_destroy(l.ptr)
        self.layers.clear()
        for ptr in self._brushes.values():
            _LIBMP.mypaint_brush_unref(ptr)
        self._brushes.clear()

    def _resolve_brush(self, brush_type: str, size_px: float | None, role: str | None) -> tuple[str, float | None]:
        if brush_type in OIL_PRESETS:
            _, sz = _resolve_brush_role("oil_bristle", size_px, role)
            return brush_type, sz
        b_type, sz = _resolve_brush_role(brush_type, size_px, role)
        b_type, sz, warn = resolve_style_brush(self.style, b_type, sz)
        if warn:
            self._brush_warnings.append(warn)
        return b_type, sz

    def pop_brush_warnings(self) -> list[str]:
        if not self._brush_warnings:
            return []
        out = list(dict.fromkeys(self._brush_warnings))
        self._brush_warnings.clear()
        return out

    def _get_brush(self, name: str) -> int:
        if name not in self._brushes:
            rel = BRUSH_PRESETS.get(name, BRUSH_PRESETS["textured_ink"])
            path = BRUSH_ROOT / rel
            b_ptr = _LIBMP.mypaint_brush_new()
            if path.exists():
                raw = path.read_text(encoding="utf-8").encode("utf-8")
                ok = _LIBMP.mypaint_brush_from_string(b_ptr, raw)
                if not ok:
                    _LIBMP.mypaint_brush_from_defaults(b_ptr)
            else:
                _LIBMP.mypaint_brush_from_defaults(b_ptr)
            self._brushes[name] = b_ptr
        return self._brushes[name]

    def _find_idx(self, name: str) -> int:
        for i, l in enumerate(self.layers):
            if l.name == name:
                return i
        return -1

    def _layer_to_np(self, ptr: int) -> np.ndarray:
        buf = np.empty((self.height, self.width, 4), dtype=np.uint8)
        _BRIDGE.mp_layer_to_rgba8(ptr, buf.ctypes.data_as(ctypes.c_void_p))
        return buf

    def _np_to_layer(self, ptr: int, arr: np.ndarray) -> None:
        arr_c = np.ascontiguousarray(arr, dtype=np.uint8)
        _BRIDGE.mp_layer_from_rgba8(ptr, arr_c.ctypes.data_as(ctypes.c_void_p))

    def _get_layer_rgba(self, layer: LayerMeta) -> np.ndarray:
        if not layer.dirty and layer.cached_rgba is not None:
            return layer.cached_rgba
        arr = self._layer_to_np(layer.ptr)
        layer.cached_rgba = arr
        layer.dirty = False
        return arr

    def _mark_dirty(self, idx: int) -> None:
        self.layers[idx].dirty = True
        self.layers[idx].cached_rgba = None

    def _apply_selection(self, idx: int, before_rgba: np.ndarray) -> None:
        """If selection_mask is active, keep pixels outside selection_mask unchanged."""
        if self.selection_mask is None:
            return
        after_rgba = self._layer_to_np(self.layers[idx].ptr).astype(np.float32)
        m = self.selection_mask
        blended = after_rgba * m + before_rgba.astype(np.float32) * (1.0 - m)
        self._np_to_layer(self.layers[idx].ptr, np.clip(blended, 0, 255).astype(np.uint8))
        self._mark_dirty(idx)

    def _harmonize_color(self, col: list[int]) -> list[int]:
        """If harmony_lock is enabled, gently pull pure black/white & oversaturated outliers into palette envelope."""
        if not self.harmony_lock or not self.palette_info:
            return col
        r, g, b = col[0] / 255.0, col[1] / 255.0, col[2] / 255.0
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        # Prevent sterile pure-black (v<0.06) or pure-white (v>0.97)
        v = max(0.06, min(0.96, v))
        s = min(0.85, s)
        # Subtle temperature pull: warm light, cool shadow
        key_h = self.palette_info.get("key_hue", h)
        if v < 0.35:
            # Pull shadows slightly toward cool shadow hue
            sh_h = self.palette_info.get("shadow_hue", 0.62)
            h = (h * 0.78 + sh_h * 0.22) % 1.0
        elif v > 0.72:
            lt_h = self.palette_info.get("light_hue", key_h)
            h = (h * 0.80 + lt_h * 0.20) % 1.0
        nr, ng, nb = colorsys.hsv_to_rgb(h, s, v)
        return [int(round(nr * 255)), int(round(ng * 255)), int(round(nb * 255))]

    def _push_undo(self) -> None:
        snap = [
            (l.name, l.mix_mode, l.opacity, l.visible, l.has_clipping, self._get_layer_rgba(l).copy(),
             None if l.oil is None else l.oil.copy())
            for l in self.layers
        ]
        self._undo_stack.append(snap)
        if len(self._undo_stack) > 20:
            self._undo_stack.pop(0)

    def undo(self, count: int = 1, note: str = "") -> int:
        undone = 0
        for _ in range(max(1, count)):
            if not self._undo_stack:
                break
            snap = self._undo_stack.pop()
            for l in self.layers:
                _BRIDGE.mp_layer_destroy(l.ptr)
            self.layers = []
            for name, mix_mode, opacity, visible, has_clipping, arr, oil in snap:
                ptr = _BRIDGE.mp_layer_create(self.width, self.height)
                self._np_to_layer(ptr, arr)
                self.layers.append(LayerMeta(name, ptr, mix_mode, opacity, visible, has_clipping, oil=oil))
            undone += 1
        self.capture_frame("refine", "all", note or f"撤销 {undone} 步")
        return undone

    def list_layers(self) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "name": l.name,
                "mix_mode": l.mix_mode,
                "opacity": l.opacity,
                "visible": l.visible,
                "has_clipping": l.has_clipping,
            }
            for i, l in enumerate(self.layers)
        ]

    def create_layer(
        self,
        name: str,
        below_layer: str | None = None,
        above_layer: str | None = None,
        mix_mode: str = "normal",
        opacity: float = 1.0,
        has_clipping: bool = False,
    ) -> list[dict[str, Any]]:
        idx = self._find_idx(name)
        if idx >= 0:
            l = self.layers[idx]
            l.mix_mode = mix_mode
            l.opacity = _clamp01(opacity)
            l.has_clipping = has_clipping
            self.active_layer = name
            return self.list_layers()

        insert_idx = len(self.layers)
        for top_name in ("lineart", "construction"):
            top_idx = self._find_idx(top_name)
            if top_idx >= 0:
                insert_idx = min(insert_idx, top_idx)  # keep lineart & construction on top

        if below_layer:
            t = self._find_idx(below_layer)
            if t >= 0:
                insert_idx = t
        elif above_layer:
            t = self._find_idx(above_layer)
            if t >= 0:
                insert_idx = t + 1

        ptr = _BRIDGE.mp_layer_create(self.width, self.height)
        self.layers.insert(insert_idx, LayerMeta(name, ptr, mix_mode, _clamp01(opacity), True, has_clipping))
        self.active_layer = name
        return self.list_layers()

    def set_layer_props(
        self,
        layer: str,
        visible: bool | None = None,
        opacity: float | None = None,
        mix_mode: str | None = None,
        has_clipping: bool | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        idx = self._find_idx(layer)
        if idx < 0:
            raise ValueError(f"Layer not found: {layer}")
        l = self.layers[idx]
        if visible is not None:
            l.visible = bool(visible)
        if opacity is not None:
            l.opacity = _clamp01(opacity)
        if mix_mode is not None:
            l.mix_mode = mix_mode
        if has_clipping is not None:
            l.has_clipping = bool(has_clipping)
        if note:
            self.capture_frame("refine", layer, note)
        return self.list_layers()[idx]

    def clear_layer(self, layer: str, note: str = "") -> None:
        idx = self._find_idx(layer)
        if idx < 0:
            raise ValueError(f"Layer not found: {layer}")
        self._push_undo()
        _BRIDGE.mp_layer_clear(self.layers[idx].ptr)
        self.layers[idx].oil = None
        self._mark_dirty(idx)
        self.capture_frame("refine", layer, note or f"清空图层 {layer}")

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
            dab_len = max(0.014, min(0.14, min(rx, ry) * rng.uniform(0.24, 0.72)))
            ux, uy = math.cos(a), math.sin(a)
            nx, ny = -uy, ux

            if rng.random() < 0.45:
                # 4-point subtle S/C oil brushstroke
                b1 = dab_len * rng.uniform(-0.22, 0.22)
                b2 = dab_len * rng.uniform(-0.22, 0.22)
                pts = [
                    [cx_i - ux * dab_len * 0.5, cy_i - uy * dab_len * 0.5, rng.uniform(0.45, 0.80)],
                    [cx_i - ux * dab_len * 0.16 + nx * b1, cy_i - uy * dab_len * 0.16 + ny * b1, rng.uniform(0.75, 1.0)],
                    [cx_i + ux * dab_len * 0.16 + nx * b2, cy_i + uy * dab_len * 0.16 + ny * b2, rng.uniform(0.65, 0.95)],
                    [cx_i + ux * dab_len * 0.5, cy_i + uy * dab_len * 0.5, rng.uniform(0.35, 0.65)],
                ]
            else:
                bow = dab_len * rng.uniform(-0.28, 0.28)
                pts = [
                    [cx_i - ux * dab_len * 0.5, cy_i - uy * dab_len * 0.5, rng.uniform(0.50, 0.85)],
                    [cx_i + nx * bow, cy_i + ny * bow, rng.uniform(0.75, 1.0)],
                    [cx_i + ux * dab_len * 0.5, cy_i + uy * dab_len * 0.5, rng.uniform(0.38, 0.68)],
                ]

            col = [
                int(max(0, min(255, base_col[c] + rng.randint(-color_jitter, color_jitter))))
                for c in range(3)
            ]
            sz = (size_px * rng.uniform(1.0 - size_jitter, 1.0 + size_jitter)) if size_px is not None else None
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


    def run_paint_script(self, code: str) -> dict[str, Any]:
        """Execute a sandboxed Python painting script with loops/math/random for dense painterly brushwork."""
        canvas = self

        class _CanvasProxy:
            pigments = list(OIL_PIGMENTS.keys())

            def mix(self, recipe: dict[str, float]) -> list[int]:
                return canvas.mix_pigments(recipe)

            def layer(self, name: str, mix_mode: str = "normal", opacity: float = 1.0, has_clipping: bool = False):
                return canvas.create_layer(name, mix_mode=mix_mode, opacity=opacity, has_clipping=has_clipping)

            def stroke(self, layer: str, brush_type: str, strokes: list[dict[str, Any]], **kw: Any) -> int:
                kw.setdefault("stage", "detail")
                kw.setdefault("capture_every", max(12, len(strokes) // 3))
                if kw.get("stage") == "highlight" and canvas._lineart_orig_rgba is not None:
                    l_idx = canvas._find_idx(layer)
                    pre_a = canvas._get_layer_rgba(canvas.layers[l_idx])[:, :, 3].astype(np.float32) / 255.0 if l_idx >= 0 else None
                    res = canvas.draw_brush_strokes(layer=layer, brush_type=brush_type, strokes=strokes, **kw)
                    if pre_a is not None and l_idx >= 0:
                        post_rgba = canvas._get_layer_rgba(canvas.layers[l_idx])
                        post_a = post_rgba[:, :, 3].astype(np.float32) / 255.0
                        lum = (0.299 * post_rgba[:, :, 0] + 0.587 * post_rgba[:, :, 1] + 0.114 * post_rgba[:, :, 2]) / 255.0
                        delta = np.clip(post_a - pre_a, 0.0, 1.0) * (lum > 0.72).astype(np.float32)
                        canvas._highlight_mask = delta if canvas._highlight_mask is None else np.maximum(canvas._highlight_mask, delta)
                    return res
                return canvas.draw_brush_strokes(layer=layer, brush_type=brush_type, strokes=strokes, **kw)

            def technique(self, layer: str, name: str, strokes: list[dict[str, Any]], **kw: Any) -> int:
                from engine.techniques import prepare
                brush, paths = prepare(name, strokes)
                if not paths:
                    return 0
                kw.setdefault("capture_every", 0)
                return self.stroke(layer, brush, paths, **kw)

            def dabs(self, layer: str, brush_type: str, x: float, y: float, w: float, h: float, **kw: Any) -> int:
                kw.setdefault("stage", "blockin")
                return canvas.draw_dab_cluster(layer=layer, brush_type=brush_type, x=x, y=y, w=w, h=h, **kw)

            def hatch(self, layer: str, brush_type: str, x: float, y: float, w: float, h: float, **kw: Any) -> int:
                kw.setdefault("stage", "blockin")
                return canvas.draw_hatch(layer=layer, brush_type=brush_type, x=x, y=y, w=w, h=h, **kw)

            def strands(self, layer: str, brush_type: str, x0: float, y0: float, x1: float, y1: float, **kw: Any) -> int:
                kw.setdefault("stage", "detail")
                return canvas.draw_strands(layer=layer, brush_type=brush_type, x0=x0, y0=y0, x1=x1, y1=y1, **kw)

            def smudge(self, layer: str, paths: list[list[list[float]]], **kw: Any) -> int:
                kw.setdefault("stage", "detail")
                return canvas.draw_smudge(layer=layer, paths=paths, **kw)

            def fill_shape(self, layer: str, **kw: Any) -> None:
                raise ValueError(
                    "fill_shape is disabled to prevent flat vector cutouts. Use directional brush strokes (`dabs` or `stroke`) instead."
                )

            def wash(self, **kw: Any) -> None:
                canvas.draw_wash_gradient(**kw)

            def ink_wash(self, layer: str, **kw: Any) -> None:
                canvas.ink_wash(layer=layer, **kw)

            def clear_layer(self, layer: str) -> None:
                canvas.clear_layer(layer)

            def oil_light(self, angle: float = -45.0, strength: float = .32) -> None:
                canvas.oil_angle = float(angle) % 360
                canvas.oil_strength = _clamp01(strength)

            def dry_oil(self, layer: str, fraction: float = 1.0) -> None:
                canvas.dry_oil(layer, fraction)

            def impasto(self, layer: str, strength: float = 0.5, **kw: Any) -> None:
                raise ValueError(
                    "impasto filter is disabled to prevent Sobel plastic emboss artifacts. Build texture with real `dry_brush` / `imp_details` strokes."
                )

            def light_volume(self, layer: str, **kw: Any) -> None:
                raise ValueError(
                    "light_volume is disabled to prevent 3D plastic shading. Use `c.set_light(...)` + `c.shade_region(...)` / `c.shade_regions(...)`."
                )

            def set_light(self, **kw: Any) -> dict[str, Any]:
                return canvas.set_light(**kw)

            def shade_region(self, **kw: Any) -> dict[str, Any]:
                return canvas.shade_region(**kw)

            def shade_regions(self, **kw: Any) -> dict[str, Any]:
                return canvas.shade_regions(**kw)

            def glow(self, **kw: Any) -> dict[str, Any]:
                return canvas.apply_glow(**kw)

            def ref_palette(self) -> list[dict[str, Any]]:
                if canvas._ref_analysis is None:
                    canvas.analyze_reference()
                return (canvas._ref_analysis or {}).get("palette", [])

            def ref_contours(self) -> list[dict[str, Any]]:
                if canvas._ref_analysis is None:
                    canvas.analyze_reference()
                return (canvas._ref_analysis or {}).get("contours", [])

            def ref_regions(self) -> list[dict[str, Any]]:
                if canvas._ref_analysis is None:
                    canvas.analyze_reference()
                return (canvas._ref_analysis or {}).get("regions", [])

            def style_info(self) -> dict[str, Any]:
                return STYLE_PRESETS.get(canvas.style or "", {})

            def selection(self, action: str = "set", **kw: Any) -> dict[str, Any]:
                if action == "clear":
                    return canvas.clear_selection()
                if action == "invert":
                    return canvas.invert_selection()
                if action == "region":
                    return canvas.set_selection_region(**kw)
                if action == "zone":
                    return canvas.set_selection_zone(**kw)
                if action == "sam_point":
                    return canvas.set_selection_sam_point(**kw)
                if action == "roi_sam":
                    return canvas.set_selection_roi_sam(**kw)
                if action == "fg_matte":
                    return canvas.set_selection_fg_matte(**kw)
                if action == "color_seed":
                    return canvas.set_selection_color_seed(**kw)
                return canvas.set_selection(**kw)

        safe_builtins = {
            "range": range,
            "len": len,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "int": int,
            "float": float,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "enumerate": enumerate,
            "zip": zip,
            "sum": sum,
            "True": True,
            "False": False,
            "None": None,
        }
        # Block dunder attribute escapes
        if "__" in code:
            raise ValueError("Dunder attributes/names ('__') are not allowed in batch_script.")
        env: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "math": math,
            "random": random.Random(2026),
            "c": _CanvasProxy(),
        }
        exec(compile(code, "<paint_script>", "exec"), env, env)
        return {"ok": True, "frames": len(self.timeline), "layers": len(self.layers)}

