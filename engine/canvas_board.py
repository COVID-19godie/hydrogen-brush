from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
BRUSH_DIRS = [
    ROOT_DIR / "third_party" / "PaintTransformer" / "inference" / "brush",
    ROOT_DIR / "third_party" / "StylizedNeuralPainting" / "brushes",
]

VALID_LAYERS = ("background", "midground", "foreground", "lineart", "shading", "construction")
PAINT_LAYERS = ("background", "midground", "foreground", "lineart", "shading")

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "watercolor": {
        "paper_color": (246, 243, 236),
        "default_softness": 0.45,
        "default_alpha": 0.65,
        "line_taper": True,
        "paper_grain": 0.012,
    },
    "oil": {
        "paper_color": (36, 34, 32),
        "default_softness": 0.15,
        "default_alpha": 0.92,
        "line_taper": False,
        "paper_grain": 0.025,
    },
    "ink": {
        "paper_color": (244, 239, 228),
        "default_softness": 0.2,
        "default_alpha": 0.85,
        "line_taper": True,
        "paper_grain": 0.04,
    },
    "cel": {
        "paper_color": (250, 250, 252),
        "default_softness": 0.0,
        "default_alpha": 1.0,
        "line_taper": True,
        "paper_grain": 0.0,
    },
    "sketch": {
        "paper_color": (248, 246, 240),
        "default_softness": 0.1,
        "default_alpha": 0.82,
        "line_taper": True,
        "paper_grain": 0.03,
    },
}


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _clamp_rgb(color: Any, default: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    if not isinstance(color, (list, tuple)) or len(color) < 3:
        return default
    return (
        max(0, min(255, int(round(color[0])))),
        max(0, min(255, int(round(color[1])))),
        max(0, min(255, int(round(color[2])))),
    )


def _catmull_rom_spline(points: list[tuple[float, float]], samples_per_seg: int = 12) -> list[tuple[float, float]]:
    """Interpolate a smooth Catmull-Rom spline through control points."""
    if len(points) <= 2:
        return points
    pts = [points[0]] + list(points) + [points[-1]]
    out: list[tuple[float, float]] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(points[-1])
    return out


def _sample_quad_bezier(
    x0: float, y0: float, cx: float, cy: float, x1: float, y1: float, steps: int = 28
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * x0 + 2 * mt * t * cx + t * t * x1
        y = mt * mt * y0 + 2 * mt * t * cy + t * t * y1
        pts.append((x, y))
    return pts


def _sample_cubic_bezier(
    x0: float,
    y0: float,
    cx1: float,
    cy1: float,
    cx2: float,
    cy2: float,
    x1: float,
    y1: float,
    steps: int = 36,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        x = mt2 * mt * x0 + 3 * mt2 * t * cx1 + 3 * mt * t2 * cx2 + t2 * t * x1
        y = mt2 * mt * y0 + 3 * mt2 * t * cy1 + 3 * mt * t2 * cy2 + t2 * t * y1
        pts.append((x, y))
    return pts


@dataclass
class TimelineFrame:
    """Single captured frame for time-lapse export."""

    frame_index: int
    stage: str
    layer: str
    note: str
    image_rgb: np.ndarray  # HxWx3 uint8


class MultiLayerCanvas:
    """True multi-layer drawing board with construction guides, style presets, and undo/timelapse."""

    def __init__(self, width: int = 1024, height: int = 1024, style: str = "watercolor") -> None:
        self.width = width
        self.height = height
        self.style = style if style in STYLE_PRESETS else "watercolor"
        preset = STYLE_PRESETS[self.style]
        self.base_color: tuple[int, int, int] = preset["paper_color"]

        self.layers: dict[str, Image.Image] = {
            name: Image.new("RGBA", (width, height), (0, 0, 0, 0)) for name in VALID_LAYERS
        }
        self.guides_visible: bool = True
        self.history: list[dict[str, Any]] = []
        self.timeline: list[TimelineFrame] = []
        self._brush_masks = self._load_brush_masks()
        self._paper_noise = self._build_paper_grain(width, height)

    def _load_brush_masks(self) -> dict[str, Image.Image]:
        masks: dict[str, Image.Image] = {}
        candidates = {
            "flat": "brush_large_horizontal.png",
            "vertical": "brush_large_vertical.png",
            "fine": "brush_small_horizontal.png",
            "oil": "brush_fromweb2_large_horizontal.png",
            "oil_small": "brush_fromweb2_small_horizontal.png",
        }
        for key, fname in candidates.items():
            for d in BRUSH_DIRS:
                p = d / fname
                if p.exists():
                    img = Image.open(p).convert("L")
                    masks[key] = img
                    break
        return masks

    def _build_paper_grain(self, w: int, h: int) -> np.ndarray:
        rng = np.random.default_rng(42)
        small = rng.normal(0.0, 1.0, (max(64, h // 4), max(64, w // 4))).astype(np.float32)
        grain = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        return grain

    def _push_undo_snapshot(self) -> None:
        snap = {
            "base_color": self.base_color,
            "style": self.style,
            "guides_visible": self.guides_visible,
            "layers": {k: v.copy() for k, v in self.layers.items()},
        }
        self.history.append(snap)
        if len(self.history) > 40:
            self.history.pop(0)

    def undo(self, count: int = 1, note: str = "") -> int:
        undone = 0
        for _ in range(max(1, count)):
            if not self.history:
                break
            snap = self.history.pop()
            self.base_color = snap["base_color"]
            self.style = snap["style"]
            self.guides_visible = snap["guides_visible"]
            self.layers = snap["layers"]
            undone += 1
        self.capture_frame(stage="refine", layer="all", note=note or f"Undo {undone} step(s)")
        return undone

    def setup(
        self,
        style: str | None = None,
        background_color: list[int] | tuple[int, int, int] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        self._push_undo_snapshot()
        if style and style in STYLE_PRESETS:
            self.style = style
            if background_color is None:
                self.base_color = STYLE_PRESETS[self.style]["paper_color"]
        if background_color is not None:
            self.base_color = _clamp_rgb(background_color, self.base_color)
        self.capture_frame(stage="setup", layer="background", note=note or f"Setup style={self.style}")
        return {"style": self.style, "base_color": list(self.base_color)}

    def clear_layer(self, layer: str, note: str = "") -> bool:
        if layer not in VALID_LAYERS:
            return False
        self._push_undo_snapshot()
        self.layers[layer] = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        self.capture_frame(stage="refine", layer=layer, note=note or f"Cleared layer '{layer}'")
        return True

    def set_guides_visible(self, visible: bool) -> None:
        self.guides_visible = bool(visible)

    def _px(self, x: float, y: float) -> tuple[float, float]:
        return (_clamp01(x) * self.width, _clamp01(y) * self.height)

    def _draw_tapered_path(
        self,
        layer_img: Image.Image,
        pts_norm: list[tuple[float, float]],
        color: tuple[int, int, int],
        width_norm: float,
        alpha: float,
        taper: bool,
        softness: float,
    ) -> None:
        if len(pts_norm) < 2:
            return
        min_dim = min(self.width, self.height)
        base_w = max(1.2, float(width_norm) * min_dim)
        a_int = max(1, min(255, int(round(_clamp01(alpha) * 255))))

        stroke_layer = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(stroke_layer)
        pts_px = [self._px(x, y) for x, y in pts_norm]

        if not taper:
            draw.line(pts_px, fill=(*color, a_int), width=max(1, int(round(base_w))), joint="curve")
            r = base_w * 0.5
            for px, py in (pts_px[0], pts_px[-1]):
                draw.ellipse((px - r, py - r, px + r, py + r), fill=(*color, a_int))
        else:
            n = len(pts_px) - 1
            for i in range(n):
                t = (i + 0.5) / max(1, n)
                # Smooth bell taper: thinner at ends, full in middle
                factor = 0.28 + 0.72 * math.sin(math.pi * t) ** 0.6
                w_seg = max(1.0, base_w * factor)
                p0, p1 = pts_px[i], pts_px[i + 1]
                draw.line([p0, p1], fill=(*color, a_int), width=max(1, int(round(w_seg))))
                r = w_seg * 0.48
                draw.ellipse((p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r), fill=(*color, a_int))

        if softness > 0.01:
            blur_r = max(0.5, softness * base_w * 0.45)
            stroke_layer = stroke_layer.filter(ImageFilter.GaussianBlur(radius=blur_r))

        layer_img.alpha_composite(stroke_layer)

    def _draw_polygon_or_wash(
        self,
        layer_img: Image.Image,
        points_norm: list[list[float] | tuple[float, float]],
        fill_color: tuple[int, int, int],
        alpha: float,
        softness: float,
        gradient_to: tuple[int, int, int] | None = None,
        gradient_dir: str = "vertical",
        outline_color: tuple[int, int, int] | None = None,
        outline_width: float = 0.0,
    ) -> None:
        if len(points_norm) < 3:
            return
        pts_px = [self._px(p[0], p[1]) for p in points_norm]
        a_int = max(1, min(255, int(round(_clamp01(alpha) * 255))))

        mask = Image.new("L", (self.width, self.height), 0)
        ImageDraw.Draw(mask).polygon(pts_px, fill=255)

        if softness > 0.01:
            blur_r = max(1.0, softness * min(self.width, self.height) * 0.025)
            mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_r))

        if gradient_to is not None:
            xs = [p[0] for p in pts_px]
            ys = [p[1] for p in pts_px]
            x0, x1 = max(0, int(min(xs))), min(self.width, int(max(xs)) + 1)
            y0, y1 = max(0, int(min(ys))), min(self.height, int(max(ys)) + 1)
            color_arr = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            if gradient_dir == "horizontal" and x1 > x0:
                t = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)[None, :, None]
                c1 = np.array(fill_color, dtype=np.float32)[None, None, :]
                c2 = np.array(gradient_to, dtype=np.float32)[None, None, :]
                rgb = np.clip((1.0 - t) * c1 + t * c2, 0, 255).astype(np.uint8)
                color_arr[y0:y1, x0:x1, :3] = rgb
            elif gradient_dir == "radial" and x1 > x0 and y1 > y0:
                cx_p = (x0 + x1) * 0.5
                cy_p = (y0 + y1) * 0.5
                rad = max(1.0, math.hypot(x1 - x0, y1 - y0) * 0.5)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                t = np.clip(np.hypot(xx - cx_p, yy - cy_p) / rad, 0.0, 1.0)[..., None]
                c1 = np.array(fill_color, dtype=np.float32)[None, None, :]
                c2 = np.array(gradient_to, dtype=np.float32)[None, None, :]
                color_arr[y0:y1, x0:x1, :3] = np.clip((1.0 - t) * c1 + t * c2, 0, 255).astype(np.uint8)
            else:
                if y1 > y0:
                    t = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)[:, None, None]
                    c1 = np.array(fill_color, dtype=np.float32)[None, None, :]
                    c2 = np.array(gradient_to, dtype=np.float32)[None, None, :]
                    rgb = np.clip((1.0 - t) * c1 + t * c2, 0, 255).astype(np.uint8)
                    color_arr[y0:y1, x0:x1, :3] = rgb
            mask_np = (np.array(mask, dtype=np.float32) * (a_int / 255.0)).astype(np.uint8)
            color_arr[:, :, 3] = mask_np
            poly_img = Image.fromarray(color_arr, mode="RGBA")
        else:
            poly_img = Image.new("RGBA", (self.width, self.height), (*fill_color, 0))
            scaled_mask = mask.point(lambda p: int(p * a_int / 255))
            poly_img.putalpha(scaled_mask)

        layer_img.alpha_composite(poly_img)

        if outline_color is not None and outline_width > 0:
            closed_pts = list(points_norm) + [points_norm[0]]
            self._draw_tapered_path(
                layer_img,
                [(float(p[0]), float(p[1])) for p in closed_pts],
                outline_color,
                outline_width,
                alpha=min(1.0, alpha + 0.15),
                taper=False,
                softness=softness * 0.3,
            )

    def _draw_brush_dab(
        self,
        layer_img: Image.Image,
        x: float,
        y: float,
        w: float,
        h: float,
        angle_deg: float,
        color: tuple[int, int, int],
        alpha: float,
        brush_name: str = "flat",
    ) -> None:
        sw = max(4, int(round(_clamp01(w) * self.width)))
        sh = max(4, int(round(_clamp01(h) * self.height)))
        mask_src = self._brush_masks.get(brush_name) or self._brush_masks.get("flat")
        if mask_src is None:
            mask = Image.new("L", (sw, sh), 0)
            ImageDraw.Draw(mask).ellipse((0, 0, sw - 1, sh - 1), fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1.0, min(sw, sh) * 0.15)))
        else:
            mask = mask_src.resize((sw, sh), Image.Resampling.BILINEAR)

        a_scale = _clamp01(alpha)
        mask = mask.point(lambda p: int(p * a_scale))
        dab = Image.new("RGBA", (sw, sh), (*color, 0))
        dab.putalpha(mask)
        if abs(angle_deg) > 0.1:
            dab = dab.rotate(-angle_deg, expand=True, resample=Image.Resampling.BICUBIC)

        cx_px, cy_px = self._px(x, y)
        paste_x = int(round(cx_px - dab.width * 0.5))
        paste_y = int(round(cy_px - dab.height * 0.5))
        layer_img.alpha_composite(dab, dest=(paste_x, paste_y))

    def _draw_wash_gradient(
        self,
        layer_img: Image.Image,
        x: float,
        y: float,
        rx: float,
        ry: float,
        color: tuple[int, int, int],
        alpha: float,
    ) -> None:
        """Soft radial atmospheric glow or wash (great for moonlight, fog, water reflections)."""
        cx_px, cy_px = self._px(x, y)
        rx_px = max(4.0, _clamp01(rx) * self.width)
        ry_px = max(4.0, _clamp01(ry) * self.height)

        x0 = max(0, int(cx_px - rx_px))
        x1 = min(self.width, int(cx_px + rx_px) + 1)
        y0 = max(0, int(cy_px - ry_px))
        y1 = min(self.height, int(cy_px + ry_px) + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.sqrt(((xx - cx_px) / rx_px) ** 2 + ((yy - cy_px) / ry_px) ** 2)
        falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 2.0
        patch = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
        patch[:, :, 0] = color[0]
        patch[:, :, 1] = color[1]
        patch[:, :, 2] = color[2]
        patch[:, :, 3] = np.clip(falloff * _clamp01(alpha) * 255.0, 0, 255).astype(np.uint8)
        patch_img = Image.fromarray(patch, mode="RGBA")
        layer_img.alpha_composite(patch_img, dest=(x0, y0))

    def draw_guides(self, guides: list[dict[str, Any]], note: str = "") -> int:
        """Draw true construction lines onto the 'construction' layer (not baked into final art)."""
        self._push_undo_snapshot()
        self.guides_visible = True
        layer_img = self.layers["construction"]
        draw = ImageDraw.Draw(layer_img)
        min_dim = min(self.width, self.height)
        count = 0

        for g in guides:
            gtype = g.get("type", "line")
            color = _clamp_rgb(g.get("color"), (70, 185, 235))
            alpha = int(round(_clamp01(g.get("alpha", 0.72)) * 255))
            rgba = (*color, alpha)
            w = max(1, int(round(float(g.get("width", 0.0022)) * min_dim)))

            if gtype == "line":
                p0 = self._px(g.get("x0", 0.0), g.get("y0", 0.0))
                p1 = self._px(g.get("x1", 1.0), g.get("y1", 1.0))
                self._draw_dashed_line(draw, p0, p1, rgba, w)
                count += 1
            elif gtype == "rect":
                x, y = g.get("x", 0.5), g.get("y", 0.5)
                rw, rh = g.get("w", 0.2), g.get("h", 0.2)
                x0, y0 = self._px(x - rw * 0.5, y - rh * 0.5)
                x1, y1 = self._px(x + rw * 0.5, y + rh * 0.5)
                for a, b in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
                    self._draw_dashed_line(draw, a, b, rgba, w)
                count += 1
            elif gtype == "ellipse":
                x, y = g.get("x", 0.5), g.get("y", 0.5)
                rw, rh = g.get("w", 0.2), g.get("h", 0.2)
                x0, y0 = self._px(x - rw * 0.5, y - rh * 0.5)
                x1, y1 = self._px(x + rw * 0.5, y + rh * 0.5)
                draw.ellipse((x0, y0, x1, y1), outline=rgba, width=w)
                count += 1
            elif gtype == "horizon":
                hy = g.get("y", 0.5)
                p0, p1 = self._px(0.0, hy), self._px(1.0, hy)
                self._draw_dashed_line(draw, p0, p1, (255, 190, 60, alpha), max(2, w))
                count += 1

        self.capture_frame(stage="construction", layer="construction", note=note or f"Added {count} guide(s)")
        return count

    def _draw_dashed_line(
        self,
        draw: ImageDraw.ImageDraw,
        p0: tuple[float, float],
        p1: tuple[float, float],
        rgba: tuple[int, int, int, int],
        width: int,
        dash: float = 12.0,
        gap: float = 8.0,
    ) -> None:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            draw.line(
                [(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
                fill=rgba,
                width=width,
            )
            pos += dash + gap

    def draw_strokes(
        self,
        layer: str,
        stage: str,
        strokes: list[dict[str, Any]],
        note: str = "",
        capture_every: int = 4,
    ) -> int:
        if layer not in PAINT_LAYERS:
            raise ValueError(f"Invalid paint layer '{layer}'. Must be one of {PAINT_LAYERS}")
        self._push_undo_snapshot()
        preset = STYLE_PRESETS[self.style]
        layer_img = self.layers[layer]
        drawn = 0

        for idx, st in enumerate(strokes):
            stype = st.get("type", "bezier")
            color = _clamp_rgb(st.get("color"), (255, 255, 255))
            alpha = float(st.get("alpha", preset["default_alpha"]))
            softness = float(st.get("softness", preset["default_softness"]))
            taper = bool(st.get("taper", preset["line_taper"]))

            if stype == "bezier":
                if "cx1" in st:
                    pts = _sample_cubic_bezier(
                        float(st["x0"]),
                        float(st["y0"]),
                        float(st["cx1"]),
                        float(st["cy1"]),
                        float(st["cx2"]),
                        float(st["cy2"]),
                        float(st["x1"]),
                        float(st["y1"]),
                    )
                else:
                    pts = _sample_quad_bezier(
                        float(st["x0"]),
                        float(st["y0"]),
                        float(st.get("cx", (float(st["x0"]) + float(st["x1"])) * 0.5)),
                        float(st.get("cy", (float(st["y0"]) + float(st["y1"])) * 0.5)),
                        float(st["x1"]),
                        float(st["y1"]),
                    )
                self._draw_tapered_path(
                    layer_img,
                    pts,
                    color,
                    float(st.get("width", 0.005)),
                    alpha=alpha,
                    taper=taper,
                    softness=softness * 0.4,
                )
                drawn += 1
            elif stype == "polyline":
                raw_pts = [(float(p[0]), float(p[1])) for p in st.get("points", []) if len(p) >= 2]
                if len(raw_pts) >= 2:
                    if st.get("closed"):
                        raw_pts.append(raw_pts[0])
                    pts = _catmull_rom_spline(raw_pts) if st.get("smooth", True) else raw_pts
                    self._draw_tapered_path(
                        layer_img,
                        pts,
                        color,
                        float(st.get("width", 0.005)),
                        alpha=alpha,
                        taper=taper,
                        softness=softness * 0.4,
                    )
                    drawn += 1
            elif stype == "polygon":
                raw_pts = st.get("points", [])
                grad_to = _clamp_rgb(st["gradient_to"]) if st.get("gradient_to") else None
                out_col = _clamp_rgb(st["outline_color"]) if st.get("outline_color") else None
                self._draw_polygon_or_wash(
                    layer_img,
                    raw_pts,
                    color,
                    alpha=alpha,
                    softness=softness,
                    gradient_to=grad_to,
                    gradient_dir=str(st.get("gradient_dir", "vertical")),
                    outline_color=out_col,
                    outline_width=float(st.get("outline_width", 0.0)),
                )
                drawn += 1
            elif stype == "brush_dab":
                self._draw_brush_dab(
                    layer_img,
                    float(st.get("x", 0.5)),
                    float(st.get("y", 0.5)),
                    float(st.get("w", 0.08)),
                    float(st.get("h", 0.04)),
                    float(st.get("angle_deg", 0.0)),
                    color,
                    alpha=alpha,
                    brush_name=str(st.get("brush_name", "flat")),
                )
                drawn += 1
            elif stype == "wash_gradient":
                self._draw_wash_gradient(
                    layer_img,
                    float(st.get("x", 0.5)),
                    float(st.get("y", 0.5)),
                    float(st.get("rx", 0.25)),
                    float(st.get("ry", 0.25)),
                    color,
                    alpha=alpha,
                )
                drawn += 1

            if capture_every > 0 and (idx + 1) % capture_every == 0 and (idx + 1) < len(strokes):
                self.capture_frame(stage=stage, layer=layer, note=note)

        self.capture_frame(stage=stage, layer=layer, note=note or f"{stage} on {layer} ({drawn} strokes)")
        return drawn

    def render(self, include_guides: bool | None = None) -> Image.Image:
        """Composite all layers into a single RGB PIL Image."""
        base = Image.new("RGBA", (self.width, self.height), (*self.base_color, 255))
        for name in PAINT_LAYERS:
            base.alpha_composite(self.layers[name])

        grain_strength = STYLE_PRESETS[self.style]["paper_grain"]
        if grain_strength > 0:
            arr = np.array(base.convert("RGB"), dtype=np.float32)
            delta = self._paper_noise[:, :, None] * (255.0 * grain_strength)
            arr = np.clip(arr + delta, 0, 255).astype(np.uint8)
            base = Image.fromarray(arr, mode="RGB").convert("RGBA")

        show_guides = self.guides_visible if include_guides is None else include_guides
        if show_guides:
            base.alpha_composite(self.layers["construction"])

        return base.convert("RGB")

    def capture_frame(self, stage: str, layer: str, note: str, include_guides: bool | None = None) -> None:
        show_g = self.guides_visible if include_guides is None else include_guides
        img = self.render(include_guides=show_g)
        self.timeline.append(
            TimelineFrame(
                frame_index=len(self.timeline),
                stage=stage,
                layer=layer,
                note=note,
                image_rgb=np.array(img, dtype=np.uint8),
            )
        )
