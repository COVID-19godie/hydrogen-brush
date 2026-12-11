from __future__ import annotations

import colorsys
import ctypes
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from PIL import Image, ImageDraw

from engine.canvas_board import TimelineFrame
from engine.style_loader import get_all_style_presets, get_base_layers, get_engine_tuning, resolve_style_brush

ROOT_DIR = Path(__file__).resolve().parent.parent
SO_PATH = ROOT_DIR / "engine" / "_mypaint_bridge.so"
LIBMYPAINT_PATH = Path("/opt/homebrew/opt/libmypaint/lib/libmypaint.dylib")
BRUSH_ROOT = Path("/opt/homebrew/opt/mypaint-brushes/share/mypaint-data/2.0/brushes")

# Curated physical MyPaint brush presets
BRUSH_PRESETS: dict[str, str] = {
    "pencil": "deevad/2B_pencil.myb",
    "charcoal": "classic/charcoal.myb",
    "calligraphy": "classic/calligraphy.myb",
    "textured_ink": "classic/textured_ink.myb",
    "pointy_ink": "classic/pointy_ink.myb",
    "ink_blot": "classic/ink_blot.myb",
    "dry_brush": "classic/dry_brush.myb",
    "watercolor": "Dieterle/WateryFlatbrush.myb",
    "blend_paint": "classic/blend+paint.myb",
    "smudge_paint": "classic/smudge+paint.myb",
    "blending_knife": "classic/blending_knife.myb",
    "wet_knife": "classic/wet_knife.myb",
    "impressionism": "classic/impressionism.myb",
    "imp_details": "classic/imp_details.myb",
    "fan_brush": "Dieterle/Fan#1.myb",
    "long_grass": "classic/long_grass.myb",
    "short_grass": "classic/short_grass.myb",
    "splash": "Dieterle/Splash.myb",
    "eraser": "Dieterle/Eraser.myb",
}

# Classic physical oil-painting pigment presets (for Kubelka-Munk mixing)
OIL_PIGMENTS: dict[str, list[int]] = {
    "titanium_white": [244, 241, 234],
    "ivory_black": [28, 27, 29],
    "burnt_umber": [74, 46, 34],
    "raw_umber": [98, 76, 52],
    "yellow_ochre": [198, 148, 62],
    "cadmium_yellow": [246, 206, 36],
    "cadmium_red": [204, 48, 38],
    "alizarin_crimson": [146, 28, 44],
    "ultramarine": [32, 54, 158],
    "cerulean_blue": [44, 132, 186],
    "viridian": [32, 118, 92],
    "sap_green": [74, 114, 48],
    "terracotta": [182, 92, 66],
}


# Curated art style presets loaded dynamically from skills/brush-painter/styles/*/config.json
STYLE_PRESETS: dict[str, dict[str, Any]] = get_all_style_presets()


# Calibrated brush role tiers (from brush_swatches.png empirical testing)
BRUSH_ROLES: dict[str, dict[str, Any]] = {
    "broad": {
        "min_px": 26.0,
        "max_px": 95.0,
        "default_px": 48.0,
        "default_brush": "blend_paint",
        "allowed": {"blend_paint", "smudge_paint", "calligraphy", "impressionism", "imp_details", "dry_brush", "watercolor", "fan_brush", "splash"},
    },
    "medium": {
        "min_px": 8.0,
        "max_px": 26.0,
        "default_px": 14.0,
        "default_brush": "impressionism",
        "allowed": {"blend_paint", "smudge_paint", "calligraphy", "pencil", "charcoal", "textured_ink", "impressionism", "imp_details", "dry_brush", "long_grass", "short_grass"},
    },
    "fine": {
        "min_px": 1.2,
        "max_px": 4.5,
        "default_px": 2.4,
        "default_brush": "pencil",
        # Exclude splatter/giant-halo presets (pointy_ink, watercolor, fan_brush, splash) from fine details
        "allowed": {"pencil", "charcoal", "imp_details", "smudge_paint", "blend_paint", "short_grass", "ink_blot", "eraser"},
    },
}


def _resolve_brush_role(brush_type: str, size_px: float | None, role: str | None) -> tuple[str, float | None]:
    """Clamp size_px and validate/fallback brush_type when a role ('broad'|'medium'|'fine') is specified."""
    if not role:
        return brush_type, size_px
    spec = BRUSH_ROLES.get(role)
    if spec is None:
        raise ValueError(f"Unknown brush role '{role}'. Expected one of {list(BRUSH_ROLES.keys())}")
    resolved_brush = brush_type if brush_type in spec["allowed"] else spec["default_brush"]
    if size_px is None:
        resolved_size = float(spec["default_px"])
    else:
        resolved_size = max(float(spec["min_px"]), min(float(spec["max_px"]), float(size_px)))
    return resolved_brush, resolved_size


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


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _sample_quad_bezier(
    x0: float, y0: float, cx: float, cy: float, x1: float, y1: float, steps: int = 28
) -> list[tuple[float, float, float]]:
    pts: list[tuple[float, float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * x0 + 2 * mt * t * cx + t * t * x1
        y = mt * mt * y0 + 2 * mt * t * cy + t * t * y1
        p = 0.35 + 0.65 * (math.sin(math.pi * t) ** 0.55)
        pts.append((x, y, p))
    return pts


def _catmull_rom_spline(
    pts: list[tuple[float, float, float]], samples_per_seg: int = 12
) -> list[tuple[float, float, float]]:
    """Centripetal Catmull-Rom spline through control points (x, y, pressure) in 0..1."""
    n = len(pts)
    if n < 3:
        return pts
    # Extrapolate virtual endpoints for smooth start/end tangents
    p_start = (2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1], pts[0][2])
    p_end = (2 * pts[-1][0] - pts[-2][0], 2 * pts[-1][1] - pts[-2][1], pts[-1][2])
    ext = [p_start] + pts + [p_end]

    def _tj(ti: float, pi: tuple[float, float, float], pj: tuple[float, float, float]) -> float:
        d = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
        return ti + max(1e-4, d ** 0.5)

    out: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        steps = samples_per_seg
        for s in range(steps):
            t = t1 + (t2 - t1) * (s / steps)
            A1x = (t1 - t) / (t1 - t0) * p0[0] + (t - t0) / (t1 - t0) * p1[0]
            A1y = (t1 - t) / (t1 - t0) * p0[1] + (t - t0) / (t1 - t0) * p1[1]
            A2x = (t2 - t) / (t2 - t1) * p1[0] + (t - t1) / (t2 - t1) * p2[0]
            A2y = (t2 - t) / (t2 - t1) * p1[1] + (t - t1) / (t2 - t1) * p2[1]
            A3x = (t3 - t) / (t3 - t2) * p2[0] + (t - t2) / (t3 - t2) * p3[0]
            A3y = (t3 - t) / (t3 - t2) * p2[1] + (t - t2) / (t3 - t2) * p3[1]

            B1x = (t2 - t) / (t2 - t0) * A1x + (t - t0) / (t2 - t0) * A2x
            B1y = (t2 - t) / (t2 - t0) * A1y + (t - t0) / (t2 - t0) * A2y
            B2x = (t3 - t) / (t3 - t1) * A2x + (t - t1) / (t3 - t1) * A3x
            B2y = (t3 - t) / (t3 - t1) * A2y + (t - t1) / (t3 - t1) * A3y

            Cx = (t2 - t) / (t2 - t1) * B1x + (t - t1) / (t2 - t1) * B2x
            Cy = (t2 - t) / (t2 - t1) * B1y + (t - t1) / (t2 - t1) * B2y
            u = s / steps
            Cp = p1[2] * (1.0 - u) + p2[2] * u
            out.append((Cx, Cy, Cp))
    out.append(pts[-1])
    return out


def _densify_polyline(
    pts: list[tuple[float, float, float]],
    max_step_px: float,
    w: int,
    h: int,
    sharp: bool = False,
    taper: bool = True,
    organic: float = 0.35,
    tilt_strength: float = 0.35,
    seed: int = 0,
    paint_load: float = 1.0,
) -> np.ndarray:
    """Convert control points into dense N x 6 human-like kinematics (x_px, y_px, p, dt, xt, yt)."""
    if len(pts) == 1:
        x, y, p = pts[0]
        return np.array([[x * w, y * h, p, 0.02, 0.15, 0.15]], dtype=np.float32)

    if not sharp:
        if len(pts) == 2 and organic > 0.0:
            # Give 2-point strokes a subtle natural wrist arc instead of a ruler-straight line
            (x0, y0, p0), (x1, y1, p1) = pts[0], pts[1]
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist > 1e-4:
                nx, ny = -dy / dist, dx / dist
                sign = 1.0 if (seed % 2 == 0) else -1.0
                bow = sign * min(0.025, dist * 0.06) * organic
                mid = ((x0 + x1) * 0.5 + nx * bow, (y0 + y1) * 0.5 + ny * bow, (p0 + p1) * 0.5)
                pts = [pts[0], mid, pts[1]]
        if len(pts) >= 3:
            pts = _catmull_rom_spline(pts, samples_per_seg=10)

    # Resample to max_step_px
    dense: list[tuple[float, float, float]] = []
    for i in range(len(pts) - 1):
        x0, y0, p0 = pts[i]
        x1, y1, p1 = pts[i + 1]
        px0, py0 = x0 * w, y0 * h
        px1, py1 = x1 * w, y1 * h
        dist = math.hypot(px1 - px0, py1 - py0)
        n = max(1, int(math.ceil(dist / max_step_px)))
        for s in range(n):
            t = s / n
            dense.append((px0 + (px1 - px0) * t, py0 + (py1 - py0) * t, p0 + (p1 - p0) * t))
    lx, ly, lp = pts[-1]
    dense.append((lx * w, ly * h, lp))

    total = len(dense)
    if total == 1:
        x, y, p = dense[0]
        return np.array([[x, y, p, 0.02, 0.15, 0.15]], dtype=np.float32)

    # Apply organic jitter, taper, bell-curve dtime, and tangent-aligned tilt
    phase1 = (seed * 1.6180339) % (2.0 * math.pi)
    phase2 = (seed * 2.7182818) % (2.0 * math.pi)
    jitter_amp = (0.0014 * min(w, h)) * max(0.0, organic) if not sharp else 0.0

    out = np.empty((total, 6), dtype=np.float32)
    for i in range(total):
        t = i / (total - 1)
        x, y, p = dense[i]
        if i < total - 1:
            tx = dense[i + 1][0] - x
            ty = dense[i + 1][1] - y
        else:
            tx = x - dense[i - 1][0]
            ty = y - dense[i - 1][1]
        tlen = math.hypot(tx, ty)
        if tlen > 1e-5:
            ux, uy = tx / tlen, ty / tlen
        else:
            ux, uy = 1.0, 0.0

        # Smooth perpendicular hand tremor vanishing at endpoints
        if jitter_amp > 0.0:
            env = math.sin(math.pi * t)
            tremor = (0.65 * math.sin(2.0 * math.pi * 2.3 * t + phase1) + 0.35 * math.sin(2.0 * math.pi * 5.7 * t + phase2))
            x += -uy * jitter_amp * env * tremor
            y += ux * jitter_amp * env * tremor

        # Pressure taper at start/end (true fade-out to ~0.03) + gentle mid-stroke breathing
        if taper:
            start_ramp = min(1.0, (t / 0.16) ** 0.85) if t < 0.16 else 1.0
            end_ramp = min(1.0, ((1.0 - t) / 0.20) ** 0.90) if t > 0.80 else 1.0
            breathe = 0.84 + 0.16 * math.sin(math.pi * (2.0 * t + 0.25))
            p = max(0.03, p * breathe * (0.04 + 0.96 * min(start_ramp, end_ramp)))

        # Paint-load depletion: dry-brush fadeout along stroke when paint_load < 1.0
        if paint_load < 0.99:
            load_rem = max(0.05, 1.0 - (1.0 - max(0.1, paint_load)) * (t ** 0.85))
            p = max(0.02, p * load_rem)

        # Bell-shaped velocity -> slower at endpoints (larger dt), faster in middle (smaller dt)
        dt = 0.009 + 0.013 * (1.0 - math.sin(math.pi * t))

        # Tilt follows stroke tangent + slight wrist bias
        xt = max(-1.0, min(1.0, ux * tilt_strength + 0.12))
        yt = max(-1.0, min(1.0, uy * tilt_strength + 0.18))

        out[i, 0] = x
        out[i, 1] = y
        out[i, 2] = p
        out[i, 3] = dt
        out[i, 4] = xt
        out[i, 5] = yt

    return out


@dataclass
class LayerMeta:
    name: str
    ptr: int
    mix_mode: str = "normal"
    opacity: float = 1.0
    visible: bool = True
    has_clipping: bool = False
    dirty: bool = True
    cached_rgba: np.ndarray | None = None


def _km_pigment_mix(base_rgb: np.ndarray, src_rgb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Kubelka-Munk subtractive pigment mixing (blue+yellow->green, clean skin shadows)."""
    r1 = np.clip(base_rgb, 0.004, 0.996)
    r2 = np.clip(src_rgb, 0.004, 0.996)
    ks1 = ((1.0 - r1) ** 2) / (2.0 * r1)
    ks2 = ((1.0 - r2) ** 2) / (2.0 * r2)
    ks = ks1 * (1.0 - weight) + ks2 * weight
    return np.clip(1.0 + ks - np.sqrt(ks * ks + 2.0 * ks), 0.0, 1.0)


def _blend_layer(base_rgb: np.ndarray, layer_rgba: np.ndarray, mix_mode: str, opacity: float) -> np.ndarray:
    """Composite straight-alpha uint8 layer_rgba onto float32 base_rgb (0..1)."""
    a = (layer_rgba[:, :, 3:4].astype(np.float32) / 255.0) * opacity
    if np.max(a) <= 1e-5:
        return base_rgb
    src = layer_rgba[:, :, :3].astype(np.float32) / 255.0

    if mix_mode == "pigment":
        return _km_pigment_mix(base_rgb, src, a)
    if mix_mode == "multiply":
        blended = base_rgb * src
    elif mix_mode == "screen":
        blended = 1.0 - (1.0 - base_rgb) * (1.0 - src)
    elif mix_mode == "overlay":
        low = 2.0 * base_rgb * src
        high = 1.0 - 2.0 * (1.0 - base_rgb) * (1.0 - src)
        blended = np.where(base_rgb < 0.5, low, high)
    elif mix_mode == "darken":
        blended = np.minimum(base_rgb, src)
    elif mix_mode == "lighten":
        blended = np.maximum(base_rgb, src)
    elif mix_mode == "add":
        blended = np.clip(base_rgb + src, 0.0, 1.0)
    elif mix_mode == "color_dodge":
        blended = np.clip(base_rgb / np.maximum(0.02, 1.0 - src), 0.0, 1.0)
    elif mix_mode == "soft_light":
        blended = np.where(
            src <= 0.5,
            base_rgb - (1.0 - 2.0 * src) * base_rgb * (1.0 - base_rgb),
            base_rgb + (2.0 * src - 1.0) * (np.sqrt(np.clip(base_rgb, 0.0, 1.0)) - base_rgb),
        )
    else:
        blended = src

    return base_rgb * (1.0 - a) + blended * a


def _build_canvas_grain(h: int, w: int, seed: int = 1337) -> np.ndarray:
    """Generate procedural linen canvas weave + paper fiber tooth in [-1, 1] float32 (H, W, 1)."""
    rng = np.random.default_rng(seed)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    warp = np.sin(xx * (2.0 * math.pi / 5.0))
    weft = np.sin(yy * (2.0 * math.pi / 5.0))
    weave = 0.55 * warp * weft + 0.25 * (warp + weft) * 0.5
    fiber = rng.normal(0.0, 0.55, size=(h, w)).astype(np.float32)
    grain = np.clip(0.5 * weave + 0.5 * fiber, -1.0, 1.0)
    return grain[..., None]


def _build_watercolor_grain(h: int, w: int, seed: int = 2026) -> np.ndarray:
    """Generate procedural cold-pressed watercolor paper tooth (multi-scale dimples + cotton fiber)."""
    rng = np.random.default_rng(seed)
    coarse = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), (0, 0), sigmaX=5.5)
    medium = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), (0, 0), sigmaX=1.8)
    fine = rng.normal(0.0, 0.45, size=(h, w)).astype(np.float32)
    # Normalize each octave so dimple contrast is consistent regardless of resolution
    coarse = coarse / max(1e-5, float(coarse.std()))
    medium = medium / max(1e-5, float(medium.std()))
    grain = np.clip(0.45 * coarse + 0.35 * medium + 0.20 * fine, -1.5, 1.5) / 1.5
    return grain[..., None].astype(np.float32)


class MyPaintCanvas:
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
        self._undo_stack: list[list[tuple[str, str, float, bool, bool, np.ndarray]]] = []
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
                _BRIDGE.mp_layer_fill_rgba(bg_layer.ptr, bg_color[0], bg_color[1], bg_color[2], 255)

    def close(self) -> None:
        for l in self.layers:
            _BRIDGE.mp_layer_destroy(l.ptr)
        self.layers.clear()
        for ptr in self._brushes.values():
            _LIBMP.mypaint_brush_unref(ptr)
        self._brushes.clear()

    def _resolve_brush(self, brush_type: str, size_px: float | None, role: str | None) -> tuple[str, float | None]:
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
            (l.name, l.mix_mode, l.opacity, l.visible, l.has_clipping, self._get_layer_rgba(l).copy())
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
            for name, mix_mode, opacity, visible, has_clipping, arr in snap:
                ptr = _BRIDGE.mp_layer_create(self.width, self.height)
                self._np_to_layer(ptr, arr)
                self.layers.append(LayerMeta(name, ptr, mix_mode, opacity, visible, has_clipping))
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
                    paint_load=float(st.get("paint_load", 1.0)),
                )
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

    def invert_selection(self) -> dict[str, Any]:
        if self.selection_mask is None:
            return {"selection_active": False}
        self.selection_mask = 1.0 - self.selection_mask
        return {"selection_active": True, "coverage": round(float(np.mean(self.selection_mask > 0.05)), 4)}

    def clear_selection(self) -> dict[str, Any]:
        self.selection_mask = None
        return {"selection_active": False}

    def set_palette(
        self,
        key_color: list[int],
        scheme: str = "warm_cool",
        harmony_lock: bool = False,
    ) -> dict[str, Any]:
        """Generate a harmonious painterly palette from a key RGB color and optionally enable harmony_lock."""
        r, g, b = key_color[0] / 255.0, key_color[1] / 255.0, key_color[2] / 255.0
        h, s, v = colorsys.rgb_to_hsv(r, g, b)

        def _hsv(hh: float, ss: float, vv: float) -> list[int]:
            cr, cg, cb = colorsys.hsv_to_rgb(hh % 1.0, _clamp01(ss), _clamp01(vv))
            return [int(round(cr * 255)), int(round(cg * 255)), int(round(cb * 255))]

        if scheme == "complementary":
            acc_h, sh_h = (h + 0.5) % 1.0, (h + 0.52) % 1.0
        elif scheme == "split_comp":
            acc_h, sh_h = (h + 0.42) % 1.0, (h + 0.58) % 1.0
        elif scheme == "analogous":
            acc_h, sh_h = (h + 0.08) % 1.0, (h - 0.08) % 1.0
        else:  # warm_cool (classic oil painting)
            acc_h, sh_h = (h + 0.10) % 1.0, 0.62 if (h < 0.35 or h > 0.85) else 0.08

        light_h = (h - 0.04) if (0.05 < h < 0.25) else h
        palette = {
            "scheme": scheme,
            "harmony_lock": bool(harmony_lock),
            "key_hue": round(h, 4),
            "light_hue": round(light_h % 1.0, 4),
            "shadow_hue": round(sh_h % 1.0, 4),
            "colors": {
                "key": _hsv(h, s, v),
                "highlight_warm": _hsv(light_h, max(0.12, s * 0.55), min(0.95, v + 0.28)),
                "midtone": _hsv(h, s * 0.9, v),
                "shadow_cool": _hsv(sh_h, min(0.75, s * 0.85 + 0.12), max(0.14, v * 0.48)),
                "deep_accent": _hsv(sh_h, min(0.80, s + 0.1), max(0.08, v * 0.26)),
                "accent": _hsv(acc_h, min(0.82, s * 1.05), min(0.88, v * 0.95)),
            },
        }
        self.palette_info = palette
        self.harmony_lock = bool(harmony_lock)
        return palette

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
        rgb = rgba[:, :, :3].astype(np.float32) / 255.0
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0

        # Low-frequency organic bloom field so wet edges aren't geometrically uniform
        rng = np.random.default_rng(77)
        low_noise = cv2.resize(rng.uniform(0.65, 1.35, (max(8, self.height // 24), max(8, self.width // 24))).astype(np.float32), (self.width, self.height), interpolation=cv2.INTER_CUBIC)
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

    def load_reference(
        self,
        image_path: str,
        mode: str = "sketch",
        opacity: float | None = None,
        note: str = "",
        line_color: list[int] | None = None,
        workflow_mode: str | None = None,
        instruction: str | None = None,
        auto_preprocess: bool = True,
    ) -> dict[str, Any]:
        """Load a reference image and optionally apply workflow_mode preprocessing & constraints."""
        if workflow_mode is not None or instruction is not None:
            self.set_workflow_mode(workflow_mode or self.workflow_mode.get("mode", "free"), instruction=instruction)

        wf = self.workflow_mode
        if wf.get("ref_display") == "lineart" and mode == "sketch":
            mode = "lineart"
        elif wf.get("ref_display") == "base_image" and mode == "sketch":
            mode = "base_image"
        p = Path(image_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Reference image not found: {p}")
        lineart_norm: dict[str, Any] | None = None
        if mode == "lineart":
            # Diffusion-model lineart is unpredictable (transparent / gray paper / inverted): normalize first.
            from engine.lineart_diagnostics import normalize_lineart

            _gray, lineart_norm = normalize_lineart(np.array(Image.open(p).convert("RGBA")))
            src_img = Image.fromarray(_gray).convert("RGB")
        else:
            src_img = Image.open(p).convert("RGB")
        sw, sh = src_img.size
        scale = min(self.width / max(1, sw), self.height / max(1, sh))
        nw = max(1, int(round(sw * scale)))
        nh = max(1, int(round(sh * scale)))
        resized = src_img.resize((nw, nh), Image.Resampling.LANCZOS)
        # Preserve aspect ratio (contain) using corner-sampled pad color so proportions never stretch
        pad_color = tuple(int(v) for v in src_img.getpixel((0, 0)))
        img = Image.new("RGB", (self.width, self.height), pad_color)
        img.paste(resized, ((self.width - nw) // 2, (self.height - nh) // 2))
        rgb = np.array(img, dtype=np.uint8)
        self._ref_rgb = rgb.copy()
        self._ref_path = str(p)
        self._ref_analysis = None
        self._region_masks = {}
        self._zone_masks = {}
        self._photo_lighting = None
        self._ref_sealed_mask = None
        self._lineart_orig_rgba = None
        self._highlight_mask = None

        if mode == "lineart":
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            # Preserve smooth anti-aliased ink edges while turning white background 100% transparent
            alpha = np.clip((242.0 - gray) / 145.0, 0.0, 1.0)
            tint = line_color if (line_color and len(line_color) >= 3) else [36, 28, 44]
            rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            rgba[:, :, 0] = int(np.clip(tint[0], 0, 255))
            rgba[:, :, 1] = int(np.clip(tint[1], 0, 255))
            rgba[:, :, 2] = int(np.clip(tint[2], 0, 255))
            rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
            target_layer = "lineart"
            eff_opacity = _clamp01(0.95 if opacity is None else opacity)
        elif mode == "sketch":
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            inv = 255 - gray
            blur = cv2.GaussianBlur(inv, (21, 21), 0)
            dodge = cv2.divide(gray, 255 - blur, scale=256.0)
            # Keep only faint pencil lines as alpha on warm-charcoal ink
            line_strength = np.clip((245.0 - dodge.astype(np.float32)) / 140.0, 0.0, 1.0)
            rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            rgba[:, :, 0] = 65
            rgba[:, :, 1] = 60
            rgba[:, :, 2] = 70
            rgba[:, :, 3] = np.clip(line_strength * 255.0, 0, 255).astype(np.uint8)
            target_layer = "reference"
            eff_opacity = _clamp01(0.28 if opacity is None else opacity)
        else:
            rgba = np.dstack([rgb, np.full((self.height, self.width), 255, dtype=np.uint8)])
            target_layer = "reference"
            eff_opacity = _clamp01(0.28 if opacity is None else opacity)

        idx = self._find_idx(target_layer)
        if idx < 0:
            self.create_layer(target_layer, mix_mode="normal", opacity=eff_opacity)
            idx = self._find_idx(target_layer)
        else:
            self.layers[idx].opacity = eff_opacity
            self.layers[idx].visible = True

        self._np_to_layer(self.layers[idx].ptr, rgba)
        self._mark_dirty(idx)
        if mode == "lineart":
            self._lineart_orig_rgba = rgba.copy()
        elif mode == "base_image":
            # Place directly onto first paintable base layer for relight mode
            paint_target = next(
                (l.name for l in self.layers if l.name not in ("background", "construction", "reference", "lineart")),
                "reference",
            )
            p_idx = self._find_idx(paint_target)
            if p_idx >= 0:
                base_rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
                base_rgba[:, :, :3] = rgb
                base_rgba[:, :, 3] = 255
                self._np_to_layer(self.layers[p_idx].ptr, base_rgba)
                self._mark_dirty(p_idx)
                self.layers[idx].visible = False

        out: dict[str, Any] = {
            **({"lineart_normalize": lineart_norm} if lineart_norm else {}),
            "layer": target_layer,
            "mode": mode,
            "opacity": self.layers[idx].opacity,
            "workflow_mode": wf.get("mode", "free"),
            "guidance": wf.get("guidance", ""),
        }
        if auto_preprocess and wf.get("auto_analyze", False):
            analysis = self.analyze_reference()
            out["regions_count"] = len(analysis.get("regions", []))
            out["palette"] = analysis.get("palette", [])
            if wf.get("lock_palette", False):
                self.harmony_lock = True
                out["harmony_lock"] = True
            if wf.get("mode") == "photo":
                pl = self.analyze_photo_lighting()
                out["photo_lighting"] = {
                    "backend": pl["backend"],
                    "zones": pl["zones"],
                    "thresholds": pl["thresholds"],
                }
        return out

    def diagnose_lineart(self, out_dir: str | Path | None = None, max_gap_px: float | None = None) -> dict[str, Any]:
        """Report broken strokes / leak risk of the loaded lineart reference. Never modifies the canvas."""
        from engine.lineart_diagnostics import diagnose

        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference --mode lineart` first.")
        d = Path(out_dir) if out_dir else None
        return diagnose(
            self._ref_rgb,
            max_gap_px=max_gap_px,
            overlay_path=(d / "lineart_gaps.png") if d else None,
            closed_path=(d / "lineart_closed.png") if d else None,
        )

    def analyze_photo_lighting(self, out_dir: str | Path | None = None) -> dict[str, Any]:
        """Decompose loaded photo reference into Albedo, Shading, and 4 paintable Notan zones."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")
        from .photo_lighting import decompose_photo_lighting

        res = decompose_photo_lighting(self._ref_rgb)
        self._zone_masks = res["zones"]
        self._photo_lighting = res
        saved: dict[str, str] = {}
        if out_dir is not None:
            od = Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            for key, fname in (("albedo_rgb", "ref_albedo.png"), ("shading_rgb", "ref_shading.png"), ("notan_rgb", "ref_notan.png")):
                p = od / fname
                Image.fromarray(res[key]).save(p)
                saved[key] = str(p)
        return {
            "backend": res["backend"],
            "zones": list(res["zones"].keys()),
            "thresholds": res["thresholds"],
            "files": saved,
        }

    def _fit_oil_pigment_recipe(self, target_rgb: list[int]) -> tuple[dict[str, float], list[int]]:
        """Project an RGB color onto a sparse non-negative OIL_PIGMENTS recipe via projected least-squares."""
        names = list(OIL_PIGMENTS.keys())
        P = np.array([OIL_PIGMENTS[n] for n in names], dtype=np.float32).T / 255.0  # (3, K)
        t = np.array(target_rgb[:3], dtype=np.float32) / 255.0
        # Add sum-to-1 row for convex-combination bias
        A = np.vstack([P, np.ones((1, len(names)), dtype=np.float32) * 0.8])
        b = np.concatenate([t, [0.8]])
        w, *_ = np.linalg.lstsq(A, b, rcond=None)
        for _ in range(4):
            w = np.maximum(w, 0.0)
            keep = w > 0.04
            if not np.any(keep):
                dists = np.linalg.norm(P - t[:, None], axis=0)
                w = np.zeros_like(w)
                w[int(np.argmin(dists))] = 1.0
                break
            w_sub, *_ = np.linalg.lstsq(A[:, keep], b, rcond=None)
            w = np.zeros_like(w)
            w[keep] = np.maximum(w_sub, 0.0)
        tot = float(np.sum(w))
        if tot <= 1e-6:
            return {"raw_umber": 1.0}, OIL_PIGMENTS["raw_umber"]
        w = w / tot
        # Keep top 4 pigments for clean painter-like recipes
        top_idx = np.argsort(-w)[:4]
        recipe = {names[int(i)]: round(float(w[int(i)]), 2) for i in top_idx if w[int(i)] >= 0.05}
        if not recipe:
            best = int(np.argmax(w))
            recipe = {names[best]: 1.0}
        mixed = self.mix_pigments(recipe)
        return recipe, mixed

    def analyze_reference(
        self, n_colors: int = 8, n_contours: int = 24, preview_path: str | None = None
    ) -> dict[str, Any]:
        """Extract limited OIL_PIGMENTS palette & structural skeleton contours from the loaded reference."""
        if self._ref_rgb is None:
            raise ValueError("No reference image loaded. Call `reference` first.")

        rgb = self._ref_rgb
        hh, ww = rgb.shape[:2]

        # 1. K-means dominant color extraction -> OIL_PIGMENTS recipes
        small = cv2.resize(rgb, (160, max(64, int(160 * hh / max(1, ww)))), interpolation=cv2.INTER_AREA)
        samples = small.reshape(-1, 3).astype(np.float32)
        k = max(3, min(12, int(n_colors)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
        _, labels, centers = cv2.kmeans(samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.flatten(), minlength=k)
        palette: list[dict[str, Any]] = []
        for idx in range(k):
            c_rgb = [int(round(v)) for v in centers[idx]]
            lum = round((0.299 * c_rgb[0] + 0.587 * c_rgb[1] + 0.114 * c_rgb[2]) / 255.0, 3)
            recipe, oil_rgb = self._fit_oil_pigment_recipe(c_rgb)
            palette.append({
                "index": idx,
                "ref_rgb": c_rgb,
                "oil_rgb": oil_rgb,
                "luminance": lum,
                "share": round(float(counts[idx]) / max(1, len(samples)), 3),
                "recipe": recipe,
            })
        palette.sort(key=lambda x: x["luminance"])
        for i, p in enumerate(palette):
            p["index"] = i

        # 2. Structural contour extraction via Focus + Color-Delta (or direct skeleton for line art)
        from engine.line_vector import LineVectorPainterEngine, _bridge_chain_gaps, _trace_skeleton_chains

        is_sketch = LineVectorPainterEngine._is_line_art(rgb)
        if is_sketch:
            focus_map = np.ones((hh, ww), dtype=np.float32)
            edge_mask = LineVectorPainterEngine._extract_lines_direct(rgb)
        else:
            focus_map = LineVectorPainterEngine._compute_focus_map(rgb)
            focus_edges = LineVectorPainterEngine._extract_focus_canny(rgb, focus_map, detail_level=4)
            color_edges = LineVectorPainterEngine._extract_color_delta_mask(rgb, focus_map, detail_level=4)
            edge_mask = np.maximum(focus_edges, color_edges)

        chains = _trace_skeleton_chains(edge_mask, min_len=max(10, int(0.025 * min(ww, hh))))
        chains = _bridge_chain_gaps(chains, max_gap_px=14.0, min_cos=0.45)
        scored: list[tuple[float, float, list[list[float]], list[float]]] = []
        for chain in chains:
            pts_px = chain.astype(np.float32)  # already (x, y)
            arc = float(cv2.arcLength(pts_px.reshape(-1, 1, 2), False))
            if arc < 0.05 * min(ww, hh):
                continue
            eps = max(2.0, 0.008 * arc)
            approx = cv2.approxPolyDP(pts_px.reshape(-1, 1, 2), eps, False).reshape(-1, 2)
            if len(approx) < 2:
                continue
            if len(approx) > 18:
                step = max(1, len(approx) // 16)
                approx = approx[::step]
            pts = [[round(float(px) / ww, 4), round(float(py) / hh, 4)] for px, py in approx]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bbox = [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)]
            # Score by arc length weighted by focal saliency
            cx_i = max(0, min(ww - 1, int(round(float(np.mean(xs)) * ww))))
            cy_i = max(0, min(hh - 1, int(round(float(np.mean(ys)) * hh))))
            f_weight = 0.65 + 0.7 * float(focus_map[cy_i, cx_i])
            scored.append((arc * f_weight, arc, pts, bbox))
        scored.sort(key=lambda item: -item[0])
        contours = [
            {"id": i, "length_px": round(arc, 1), "bbox": bbox, "points": pts}
            for i, (_, arc, pts, bbox) in enumerate(scored[:max(1, int(n_contours))])
        ]

        # 3. Pixel-exact closed interior regions (for region selection + tight cel/watercolor fills)
        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if is_sketch:
            # Direct contrast thresholding preserves fine eyes/lashes/hair locks; 3x3 close seals 1-2px AA pinholes
            sealed = (gray_u8 < 205).astype(np.uint8)
            sealed = cv2.morphologyEx(sealed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        else:
            sealed_edges = cv2.dilate((edge_mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
            sealed = np.maximum(sealed_edges, (gray_u8 < 115).astype(np.uint8))
            sealed = cv2.morphologyEx(sealed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # Virtually seal all 4 canvas borders (2px top/left/right, 5px bottom) so edge-cropped limbs/waves/ground
        # become closed regions without adding any visible border to the artwork.
        sealed[0:2, :] = 1
        sealed[max(0, hh - 5) :, :] = 1
        sealed[:, 0:2] = 1
        sealed[:, max(0, ww - 2) :] = 1
        self._ref_sealed_mask = sealed > 0
        interior = (sealed == 0).astype(np.uint8)
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
        total_px = float(ww * hh)
        min_area = max(32, int(total_px * 0.00003))
        # Identify true exterior paper/sky background (giant wrapping components touching top+side edges or >35% canvas)
        outer_bg_ids: set[int] = set()
        for cc_id in range(1, num_cc):
            area = int(stats_cc[cc_id, cv2.CC_STAT_AREA])
            area_ratio = area / max(1.0, total_px)
            bx = int(stats_cc[cc_id, cv2.CC_STAT_LEFT])
            by = int(stats_cc[cc_id, cv2.CC_STAT_TOP])
            bw = int(stats_cc[cc_id, cv2.CC_STAT_WIDTH])
            if area_ratio > 0.35:
                outer_bg_ids.add(cc_id)
            elif by <= 3 and (bx <= 3 or bx + bw >= ww - 3) and area_ratio > 0.14:
                outer_bg_ids.add(cc_id)
        raw_regions: list[tuple[float, np.ndarray, dict[str, Any]]] = []

        def _collect_region(comp_mask: np.ndarray, area: int, bx: int, by: int, bw: int, bh: int) -> None:
            area_ratio = area / max(1.0, total_px)
            cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return
            main_cnt = max(cnts, key=cv2.contourArea)
            peri = float(cv2.arcLength(main_cnt, True))
            approx = cv2.approxPolyDP(main_cnt, max(1.2, 0.004 * peri), True).reshape(-1, 2)
            if len(approx) < 3:
                return
            if len(approx) > 48:
                approx = approx[:: max(1, len(approx) // 40)]
            poly = [[round(float(px) / ww, 4), round(float(py) / hh, 4)] for px, py in approx]
            # Interior label anchor via distanceTransform so concave shapes keep label inside
            dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 3)
            _, _, _, max_loc = cv2.minMaxLoc(dist)
            lx_n = round(float(max_loc[0]) / ww, 4)
            ly_n = round(float(max_loc[1]) / hh, 4)
            raw_regions.append((
                area_ratio,
                comp_mask,
                {
                    "id": 0,
                    "area_ratio": round(area_ratio, 5),
                    "center": [lx_n, ly_n],
                    "bbox": [round(bx / ww, 3), round(by / hh, 3), round((bx + bw) / ww, 3), round((by + bh) / hh, 3)],
                    "polygon": poly,
                },
            ))

        for cc_id in range(1, num_cc):
            if cc_id in outer_bg_ids:
                continue
            area = int(stats_cc[cc_id, cv2.CC_STAT_AREA])
            area_ratio = area / max(1.0, total_px)
            if area < min_area or area_ratio > 0.38:
                continue
            bx = int(stats_cc[cc_id, cv2.CC_STAT_LEFT])
            by = int(stats_cc[cc_id, cv2.CC_STAT_TOP])
            bw = int(stats_cc[cc_id, cv2.CC_STAT_WIDTH])
            bh = int(stats_cc[cc_id, cv2.CC_STAT_HEIGHT])
            _collect_region((labels_cc == cc_id).astype(np.uint8), area, bx, by, bw, bh)

        # Pass 2: Recover open-tip / gapped regions (e.g. palm leaves, clouds, waves, open sleeves)
        # that leaked into outer_bg_ids in Pass 1, without altering any Pass 1 fine regions.
        if outer_bg_ids:
            from skimage.morphology import skeletonize

            outer_bg_mask = np.isin(labels_cc, list(outer_bg_ids))
            sealed_coarse = sealed.copy()
            # Bridge open stroke endpoints adjacent to outer_bg_mask
            skel = skeletonize(sealed > 0).astype(np.uint8)
            k8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int16)
            nbrs = cv2.filter2D(skel.astype(np.int16), cv2.CV_16S, k8, borderType=cv2.BORDER_CONSTANT)
            ep_ys, ep_xs = np.where((skel == 1) & (nbrs == 1))
            if len(ep_xs) >= 2:
                outer_dil = cv2.dilate(outer_bg_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
                valid_ep = outer_dil[ep_ys, ep_xs] > 0
                ep_pts = np.stack([ep_xs[valid_ep], ep_ys[valid_ep]], axis=1)
                if 2 <= len(ep_pts) <= 1200:
                    max_gap = max(28.0, 0.062 * float(min(ww, hh)))
                    dists = np.linalg.norm(ep_pts[:, None, :] - ep_pts[None, :, :], axis=2)
                    iu, ju = np.where((dists >= 3.0) & (dists <= max_gap) & (np.triu(np.ones((len(ep_pts), len(ep_pts)), dtype=bool), k=1)))
                    order = np.argsort(dists[iu, ju])
                    used_ep: set[int] = set()
                    for idx_p in order:
                        i_ep, j_ep = int(iu[idx_p]), int(ju[idx_p])
                        if i_ep in used_ep or j_ep in used_ep:
                            continue
                        mx = (int(ep_pts[i_ep, 0]) + int(ep_pts[j_ep, 0])) // 2
                        my = (int(ep_pts[i_ep, 1]) + int(ep_pts[j_ep, 1])) // 2
                        if outer_bg_mask[my, mx]:
                            cv2.line(
                                sealed_coarse,
                                (int(ep_pts[i_ep, 0]), int(ep_pts[i_ep, 1])),
                                (int(ep_pts[j_ep, 0]), int(ep_pts[j_ep, 1])),
                                1,
                                thickness=2,
                            )
                            used_ep.add(i_ep)
                            used_ep.add(j_ep)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            sealed_coarse = cv2.morphologyEx(sealed_coarse, cv2.MORPH_CLOSE, k_close)
            # Seal all 4 canvas borders in Pass 2 so edge-touching waves/ground become closed regions
            sealed_coarse[0:2, :] = 1
            sealed_coarse[max(0, hh - 5) :, :] = 1
            sealed_coarse[:, 0:2] = 1
            sealed_coarse[:, max(0, ww - 2) :] = 1
            interior2 = ((sealed_coarse == 0) & outer_bg_mask).astype(np.uint8)
            num_cc2, labels_cc2, stats_cc2, _ = cv2.connectedComponentsWithStats(interior2, connectivity=4)
            min_area_p2 = max(min_area * 3, 120)
            for cc_id in range(1, num_cc2):
                area = int(stats_cc2[cc_id, cv2.CC_STAT_AREA])
                area_ratio = area / max(1.0, total_px)
                if area < min_area_p2 or area_ratio > 0.25:
                    continue
                bx = int(stats_cc2[cc_id, cv2.CC_STAT_LEFT])
                by = int(stats_cc2[cc_id, cv2.CC_STAT_TOP])
                bw = int(stats_cc2[cc_id, cv2.CC_STAT_WIDTH])
                bh = int(stats_cc2[cc_id, cv2.CC_STAT_HEIGHT])
                _collect_region((labels_cc2 == cc_id).astype(np.uint8), area, bx, by, bw, bh)

        # Pass 3: AI Semantic Segmentation (SAM 2.1 Tiny primary + FastSAM-s fallback)
        # Recovers large/complex open-outline objects (e.g. open palm trees, clouds, unclosed silhouettes)
        # and clamps them to ink walls without touching any Pass 1/Pass 2 regions.
        from engine.region_segmenter import extract_semantic_masks

        claimed = sealed > 0
        for _, cm, _ in raw_regions:
            claimed |= cm > 0
        min_area_p3 = max(min_area * 4, 200)
        rgb_for_ai = rgb
        if is_sketch:
            rgb_for_ai = rgb.copy()
            rgb_for_ai[0:2, :] = 24
            rgb_for_ai[max(0, hh - 2) :, :] = 24
            rgb_for_ai[:, 0:2] = 24
            rgb_for_ai[:, max(0, ww - 2) :] = 24
        for ai_mask in extract_semantic_masks(rgb_for_ai):
            residual = (ai_mask & (~claimed)).astype(np.uint8)
            if int(np.sum(residual)) < min_area_p3:
                continue
            num_cc3, labels_cc3, stats_cc3, _ = cv2.connectedComponentsWithStats(residual, connectivity=4)
            for cc_id in range(1, num_cc3):
                area = int(stats_cc3[cc_id, cv2.CC_STAT_AREA])
                area_ratio = area / max(1.0, total_px)
                if area < min_area_p3 or area_ratio > 0.24:
                    continue
                bx = int(stats_cc3[cc_id, cv2.CC_STAT_LEFT])
                by = int(stats_cc3[cc_id, cv2.CC_STAT_TOP])
                bw = int(stats_cc3[cc_id, cv2.CC_STAT_WIDTH])
                bh = int(stats_cc3[cc_id, cv2.CC_STAT_HEIGHT])
                touches_edges = int(by <= 1) + int(bx <= 1) + int(bx + bw >= ww - 1)
                if touches_edges >= 2 and area_ratio > 0.10:
                    continue
                comp_mask3 = (labels_cc3 == cc_id).astype(np.uint8)
                _collect_region(comp_mask3, area, bx, by, bw, bh)
                claimed |= comp_mask3 > 0

        raw_regions.sort(key=lambda item: -item[0])
        regions = []
        self._region_masks = {}
        self._ref_sealed_mask = None
        dilate_k = np.ones((3, 3), np.uint8)
        for r_idx, (_, comp_mask, reg) in enumerate(raw_regions[:160]):
            reg["id"] = r_idx
            regions.append(reg)
            # Dilate 1px into ink boundary so fills tuck cleanly under lineart with 0px white halo
            self._region_masks[r_idx] = cv2.dilate(comp_mask, dilate_k, iterations=1).astype(np.float32)[..., None]

        result = {
            "width": ww,
            "height": hh,
            "palette": palette,
            "contours": contours,
            "regions": regions,
        }
        self._ref_analysis = result

        if preview_path:
            vis = (rgb.astype(np.float32) * 0.45 + 255.0 * 0.55).astype(np.uint8)
            region_colors = [
                (235, 130, 60), (80, 175, 235), (120, 200, 110), (215, 110, 185),
                (235, 185, 70), (110, 130, 230), (90, 205, 195), (225, 95, 105),
            ]
            # Tint pixel-exact region masks cleanly onto vis
            vis_f = vis.astype(np.float32)
            for reg in regions:
                rm = self._region_masks.get(reg["id"])
                if rm is None:
                    continue
                col = np.array(region_colors[reg["id"] % len(region_colors)], dtype=np.float32)
                m2d = rm[:, :, 0] > 0.5
                vis_f[m2d] = vis_f[m2d] * 0.68 + col * 0.32
            vis = np.clip(vis_f, 0, 255).astype(np.uint8)
            pil_vis = Image.fromarray(vis, mode="RGB")
            draw = ImageDraw.Draw(pil_vis, "RGBA")
            for reg in regions:
                cx_r, cy_r = reg["center"][0] * ww, reg["center"][1] * hh
                lbl = f"R{reg['id']}"
                bw_l = 12 if reg["id"] < 10 else (16 if reg["id"] < 100 else 22)
                draw.rectangle([(cx_r - bw_l // 2 - 2, cy_r - 6), (cx_r + bw_l // 2 + 4, cy_r + 6)], fill=(30, 30, 38, 200))
                draw.text((cx_r - bw_l // 2, cy_r - 6), lbl, fill=(255, 250, 240, 255))
            for c in contours:
                px_pts = [(p[0] * ww, p[1] * hh) for p in c["points"]]
                if len(px_pts) >= 2:
                    draw.line(px_pts, fill=(20, 90, 200, 180), width=1)
            pil_vis_grid = self._overlay_coord_grid(pil_vis)
            # Append palette strip at bottom
            sw_h = 54
            strip = Image.new("RGB", (ww, hh + sw_h), (28, 28, 32))
            strip.paste(pil_vis_grid, (0, 0))
            sdraw = ImageDraw.Draw(strip)
            sw_w = max(1, ww // max(1, len(palette)))
            for idx, p in enumerate(palette):
                x0 = idx * sw_w
                sdraw.rectangle([(x0 + 2, hh + 4), (x0 + sw_w - 2, hh + sw_h - 18)], fill=tuple(p["oil_rgb"]))
                sdraw.text((x0 + 6, hh + sw_h - 15), f"#{idx} L={p['luminance']:.2f}", fill=(230, 230, 230))
            Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
            strip.save(preview_path)
            result["preview_path"] = str(preview_path)

            # Generate zoomed detail map (ref_structure_zoom.png) for small/focal regions
            small_regs = [r for r in regions if 0.0001 <= r["area_ratio"] <= 0.025]
            if small_regs:
                zx0 = max(0.0, min(r["bbox"][0] for r in small_regs) - 0.06)
                zy0 = max(0.0, min(r["bbox"][1] for r in small_regs) - 0.06)
                zx1 = min(1.0, max(r["bbox"][2] for r in small_regs) + 0.06)
                zy1 = min(1.0, max(r["bbox"][3] for r in small_regs) + 0.06)
                px0, py0 = int(zx0 * ww), int(zy0 * hh)
                px1, py1 = max(px0 + 64, int(zx1 * ww)), max(py0 + 64, int(zy1 * hh))
                crop = pil_vis.crop((px0, py0, px1, py1))
                cw, ch = crop.size
                zoom_img = crop.resize((cw * 2, ch * 2), Image.Resampling.LANCZOS)
                zoom_path = str(Path(preview_path).with_name("ref_structure_zoom.png"))
                zoom_img.save(zoom_path)
                result["zoom_preview_path"] = zoom_path

        return result

    def mix_pigments(self, recipe: dict[str, float]) -> list[int]:
        """Mix named oil pigments (OIL_PIGMENTS) using Kubelka-Munk subtractive optics."""
        total = sum(max(0.0, float(w)) for w in recipe.values())
        if total <= 1e-6:
            return [128, 128, 128]
        acc_rgb: np.ndarray | None = None
        acc_w = 0.0
        for name, w in recipe.items():
            wt = max(0.0, float(w))
            if wt <= 0.0:
                continue
            col = OIL_PIGMENTS.get(name)
            if col is None:
                raise ValueError(f"Unknown pigment '{name}'. Available: {list(OIL_PIGMENTS.keys())}")
            rgb = np.array(col, dtype=np.float32)[None, None, :] / 255.0
            if acc_rgb is None:
                acc_rgb = rgb
                acc_w = wt
            else:
                frac = np.array([[[wt / (acc_w + wt)]]], dtype=np.float32)
                acc_rgb = _km_pigment_mix(acc_rgb, rgb, frac)
                acc_w += wt
        assert acc_rgb is not None
        out = np.clip(acc_rgb[0, 0] * 255.0, 0, 255).astype(int).tolist()
        return self._harmonize_color(out)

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

    def _overlay_coord_grid(
        self, img: Image.Image, x0: float = 0.0, y0: float = 0.0, x1: float = 1.0, y1: float = 1.0
    ) -> Image.Image:
        """Overlay faint normalized coordinate ruler lines (0..1) on inspect/region images for precise grounding."""
        out = img.convert("RGBA")
        ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        w, h = out.size
        span_x = max(1e-4, x1 - x0)
        span_y = max(1e-4, y1 - y0)
        step = 0.05 if max(span_x, span_y) <= 0.45 else 0.10

        gx = math.ceil(x0 / step) * step
        while gx < x1 - 1e-4:
            px = int(round(((gx - x0) / span_x) * w))
            draw.line([(px, 0), (px, h)], fill=(40, 140, 220, 95), width=1)
            draw.rectangle([(px + 2, 2), (px + 34, 15)], fill=(20, 20, 24, 150))
            draw.text((px + 4, 3), f"{gx:.2f}", fill=(255, 235, 140, 235))
            gx += step

        gy = math.ceil(y0 / step) * step
        while gy < y1 - 1e-4:
            py = int(round(((gy - y0) / span_y) * h))
            draw.line([(0, py), (w, py)], fill=(40, 140, 220, 95), width=1)
            draw.rectangle([(2, py + 2), (34, py + 15)], fill=(20, 20, 24, 150))
            draw.text((4, py + 3), f"{gy:.2f}", fill=(255, 235, 140, 235))
            gy += step

        return Image.alpha_composite(out, ov).convert("RGB")

    def apply_cel_anti_clipping(self) -> None:
        """Algorithmically attenuate lineart at highlight strokes (高光断线) and hair-over-brow crossings (眉发半透防穿模)."""
        if self._lineart_orig_rgba is None:
            return
        l_idx = self._find_idx("lineart")
        if l_idx < 0:
            return
        rgba = self._lineart_orig_rgba.copy()
        alpha_f = rgba[:, :, 3].astype(np.float32) / 255.0

        # 1. Highlight line break: attenuate lineart alpha to ~18% where bright highlight strokes overlap
        if self._highlight_mask is not None:
            hl = cv2.GaussianBlur(self._highlight_mask, (5, 5), sigmaX=1.2)
            hl_factor = 1.0 - 0.82 * np.clip(hl * 1.4, 0.0, 1.0)
            alpha_f = alpha_f * hl_factor

        # 2. Hair-over-eyebrow/upper-face translucency: detect where hair layer meets upper skin/brow zone
        hair_idx = next((i for i, l in enumerate(self.layers) if "hair" in l.name.lower() and l.visible), -1)
        skin_idx = next((i for i, l in enumerate(self.layers) if "skin" in l.name.lower() and l.visible), -1)
        if hair_idx >= 0 and skin_idx >= 0:
            hair_a = (self._get_layer_rgba(self.layers[hair_idx])[:, :, 3] > 140).astype(np.uint8)
            skin_a = (self._get_layer_rgba(self.layers[skin_idx])[:, :, 3] > 140).astype(np.uint8)
            ys_s, xs_s = np.where(skin_a > 0)
            if len(ys_s) > 0:
                y_min, y_max = int(ys_s.min()), int(ys_s.max())
                brow_cut = y_min + int(0.32 * (y_max - y_min))  # upper forehead / eyebrow / upper-lid zone
                skin_upper = skin_a.copy()
                skin_upper[brow_cut:, :] = 0
                hair_dil = cv2.dilate(hair_a, np.ones((7, 7), np.uint8), iterations=1)
                skin_dil = cv2.dilate(skin_upper, np.ones((9, 9), np.uint8), iterations=1)
                overlap = (hair_dil > 0) & (skin_dil > 0)
                if np.any(overlap):
                    ov_f = cv2.GaussianBlur(overlap.astype(np.float32), (7, 7), sigmaX=1.5)
                    alpha_f = alpha_f * (1.0 - 0.58 * np.clip(ov_f, 0.0, 1.0))

        rgba[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
        self._np_to_layer(self.layers[l_idx].ptr, rgba)
        self._mark_dirty(l_idx)

    def render(self, include_guides: bool | None = None, grayscale: bool = False, grid: bool = False) -> Image.Image:
        self.apply_cel_anti_clipping()
        show_guides = self.guides_visible if include_guides is None else include_guides
        comp = np.zeros((self.height, self.width, 3), dtype=np.float32)

        prev_rgba: np.ndarray | None = None
        for l in self.layers:
            if not l.visible:
                continue
            if l.name in ("construction", "reference") and not show_guides:
                continue
            rgba = self._get_layer_rgba(l)
            if l.has_clipping and prev_rgba is not None:
                # Clip alpha to the non-transparent pixels of the base layer directly below
                clip_a = prev_rgba[:, :, 3].astype(np.float32) / 255.0
                rgba = rgba.copy()
                rgba[:, :, 3] = np.clip(rgba[:, :, 3].astype(np.float32) * clip_a, 0, 255).astype(np.uint8)
            else:
                prev_rgba = rgba
            comp = _blend_layer(comp, rgba, l.mix_mode, l.opacity)

        if self._grain_map is not None and self.grain > 0.0:
            # Subtle linen canvas tooth modulation (~3.5% max at grain=1.0)
            comp = np.clip(comp + self._grain_map * (0.032 * self.grain), 0.0, 1.0)

        if grayscale:
            lum = 0.299 * comp[:, :, 0] + 0.587 * comp[:, :, 1] + 0.114 * comp[:, :, 2]
            comp = np.repeat(lum[:, :, None], 3, axis=2)

        img = Image.fromarray(np.clip(comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        return self._overlay_coord_grid(img) if grid else img

    def render_compare_ref(
        self,
        include_guides: bool | None = None,
        grayscale: bool = False,
        grid: bool = True,
        overlay_alpha: float = 0.0,
    ) -> Image.Image:
        """Render side-by-side [Reference | Canvas] (or semi-transparent overlay) for form & value verification."""
        canvas_img = self.render(include_guides=include_guides, grayscale=grayscale, grid=False)
        if self._ref_rgb is None:
            return self._overlay_coord_grid(canvas_img) if grid else canvas_img

        ref_arr = self._ref_rgb.astype(np.float32) / 255.0
        if grayscale:
            lum = 0.299 * ref_arr[:, :, 0] + 0.587 * ref_arr[:, :, 1] + 0.114 * ref_arr[:, :, 2]
            ref_arr = np.repeat(lum[:, :, None], 3, axis=2)
        ref_img = Image.fromarray(np.clip(ref_arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")

        if overlay_alpha > 0.0:
            a = max(0.0, min(1.0, float(overlay_alpha)))
            blended = Image.blend(canvas_img, ref_img, a)
            return self._overlay_coord_grid(blended) if grid else blended

        if grid:
            ref_panel = self._overlay_coord_grid(ref_img)
            can_panel = self._overlay_coord_grid(canvas_img)
        else:
            ref_panel, can_panel = ref_img, canvas_img

        gap = 8
        out = Image.new("RGB", (self.width * 2 + gap, self.height), (24, 24, 28))
        out.paste(ref_panel, (0, 0))
        out.paste(can_panel, (self.width + gap, 0))
        return out

    def render_region(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        include_guides: bool = False,
        out_dim: int = 768,
        grid: bool = False,
    ) -> Image.Image:
        full = self.render(include_guides=include_guides, grid=False)
        cx0, cy0, cx1, cy1 = _clamp01(x0), _clamp01(y0), _clamp01(x1), _clamp01(y1)
        sx = max(0, int(math.floor(cx0 * self.width)))
        sy = max(0, int(math.floor(cy0 * self.height)))
        ex = min(self.width, int(math.ceil(cx1 * self.width)))
        ey = min(self.height, int(math.ceil(cy1 * self.height)))
        if ex <= sx + 8:
            ex = min(self.width, sx + 16)
        if ey <= sy + 8:
            ey = min(self.height, sy + 16)
        crop = full.crop((sx, sy, ex, ey))
        scale = out_dim / max(crop.size)
        resized = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.Resampling.LANCZOS)
        return self._overlay_coord_grid(resized, cx0, cy0, cx1, cy1) if grid else resized

    def capture_frame(self, stage: str, layer: str, note: str) -> None:
        img = self.render(include_guides=self.guides_visible)
        self.timeline.append(
            TimelineFrame(
                frame_index=len(self.timeline),
                stage=stage,
                layer=layer,
                note=note,
                image_rgb=np.array(img, dtype=np.uint8),
            )
        )

    def export_ora(
        self,
        ora_path: str | Path,
        layers_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Export full multi-layer canvas to OpenRaster (.ora) + optional loose PNG layers/ folder."""
        import io
        import xml.etree.ElementTree as ET
        import zipfile

        _ORA_OP = {
            "normal": "svg:src-over",
            "multiply": "svg:multiply",
            "screen": "svg:screen",
            "overlay": "svg:overlay",
            "darken": "svg:darken",
            "lighten": "svg:lighten",
        }

        ora_p = Path(ora_path)
        ora_p.parent.mkdir(parents=True, exist_ok=True)
        l_dir = Path(layers_dir) if layers_dir else None
        if l_dir is not None:
            l_dir.mkdir(parents=True, exist_ok=True)

        root = ET.Element("image", {"version": "0.0.5", "w": str(self.width), "h": str(self.height)})
        stack = ET.SubElement(root, "stack")

        layer_files: list[str] = []
        with zipfile.ZipFile(ora_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", b"image/openraster", compress_type=zipfile.ZIP_STORED)

            # OpenRaster stack lists top-most layer first
            for idx in range(len(self.layers) - 1, -1, -1):
                l = self.layers[idx]
                rgba = self._get_layer_rgba(l)
                safe_name = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in l.name)
                rel_png = f"data/{idx:02d}_{safe_name}.png"
                buf = io.BytesIO()
                Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
                zf.writestr(rel_png, buf.getvalue())

                if l_dir is not None:
                    out_png = l_dir / f"{idx:02d}_{safe_name}.png"
                    out_png.write_bytes(buf.getvalue())
                    layer_files.append(str(out_png))

                ET.SubElement(
                    stack,
                    "layer",
                    {
                        "name": l.name,
                        "src": rel_png,
                        "x": "0",
                        "y": "0",
                        "opacity": f"{float(l.opacity):.3f}",
                        "visibility": "visible" if l.visible else "hidden",
                        "composite-op": _ORA_OP.get(l.mix_mode, "svg:src-over"),
                    },
                )

            merged = self.render(include_guides=False, grid=False)
            m_buf = io.BytesIO()
            merged.save(m_buf, format="PNG")
            zf.writestr("mergedimage.png", m_buf.getvalue())

            thumb = merged.copy()
            thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
            t_buf = io.BytesIO()
            thumb.save(t_buf, format="PNG")
            zf.writestr("Thumbnails/thumbnail.png", t_buf.getvalue())

            xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zf.writestr("stack.xml", xml_bytes)

        return {"ora_path": str(ora_p), "layers_dir": str(l_dir) if l_dir else None, "layer_files": layer_files}

    @classmethod
    def from_ora(cls, ora_path: str | Path, style: str | None = None) -> "MyPaintCanvas":
        """Load an OpenRaster (.ora) project edited by a human artist back into MyPaintCanvas."""
        import io
        import xml.etree.ElementTree as ET
        import zipfile

        _INV_OP = {
            "svg:src-over": "normal",
            "svg:multiply": "multiply",
            "svg:screen": "screen",
            "svg:overlay": "overlay",
            "svg:darken": "darken",
            "svg:lighten": "lighten",
        }

        ora_p = Path(ora_path)
        if not ora_p.exists():
            raise FileNotFoundError(f"ORA file not found: {ora_p}")

        with zipfile.ZipFile(ora_p, "r") as zf:
            root = ET.fromstring(zf.read("stack.xml"))
            w = int(root.attrib.get("w", "1024"))
            h = int(root.attrib.get("h", "1024"))
            canvas = cls(width=w, height=h, style=style)
            # Remove default layers before restoring stack bottom-to-top
            for l in canvas.layers:
                _BRIDGE.mp_layer_destroy(l.ptr)
            canvas.layers.clear()

            stack = root.find("stack")
            elems = list(stack.findall("layer")) if stack is not None else []
            # Reverse back to bottom-to-top order
            for el in reversed(elems):
                name = el.attrib.get("name", f"layer_{len(canvas.layers)}")
                src = el.attrib.get("src", "")
                opacity = float(el.attrib.get("opacity", "1.0"))
                visible = el.attrib.get("visibility", "visible") != "hidden"
                mix_mode = _INV_OP.get(el.attrib.get("composite-op", "svg:src-over"), "normal")

                canvas.create_layer(name, mix_mode=mix_mode, opacity=opacity)
                meta = canvas.layers[-1]
                meta.visible = visible
                if src and src in zf.namelist():
                    with Image.open(io.BytesIO(zf.read(src))) as im:
                        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
                        if rgba.shape[:2] != (h, w):
                            rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_LINEAR)
                        canvas._np_to_layer(meta.ptr, rgba)
                        meta.dirty = True

            if not canvas.layers:
                canvas.create_layer("background", mix_mode="normal", opacity=1.0)
            canvas.active_layer = canvas.layers[-1].name
        return canvas
