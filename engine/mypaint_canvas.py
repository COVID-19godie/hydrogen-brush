"""Multi-layer physical painting canvas facade."""
from __future__ import annotations

import colorsys
import ctypes
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from engine.canvas_board import TimelineFrame
from engine.canvas_brushes import BrushesMixin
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
    _clamp01,
    _km_pigment_mix,
    _resolve_brush_role,
)
from engine.canvas_io import CanvasIOMixin
from engine.canvas_ref import ReferenceMixin
from engine.canvas_scripts import ScriptMixin
from engine.canvas_selection import SelectionMixin
from engine.mypaint_bridge import BRUSH_ROOT, LIBMYPAINT_PATH, SO_PATH, _BRIDGE, _LIBMP
from engine.oil_engine import OilMixin, PRESETS as OIL_PRESETS
from engine.style_loader import get_base_layers, get_engine_tuning, resolve_style_brush


class MyPaintCanvas(OilMixin, EffectsMixin, ReferenceMixin, CanvasIOMixin, BrushesMixin, SelectionMixin, ScriptMixin):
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

