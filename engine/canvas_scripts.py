"""Sandboxed Python batch_script runner for MyPaintCanvas."""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from engine.canvas_geometry import OIL_PIGMENTS, STYLE_PRESETS, _clamp01


class ScriptMixin:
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

