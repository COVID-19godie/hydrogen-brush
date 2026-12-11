"""2D Structural Gradient-Line & Material Lighting Engine.

Combines:
- AI high-level direction (global light mood, direction, semantic material groups, optional terminator curves)
- Lightweight local M1 MPS / CoreML ONNX structural models (per-style routing + graceful geometry fallback)
- Elastic material & style rules (5 material presets with per-call overrides, separated .ora shadow/highlight/glow layers)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import math

import cv2
import numpy as np

from .style_loader import get_style_config

ROOT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT_DIR / "weights"

# ---------------------------------------------------------------------------
# Material Presets (extensible & overridable per-call)
# ---------------------------------------------------------------------------
MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "matte": {
        "label": "布料 / 哑光 (Matte)",
        "terminator_pos": 0.05,
        "terminator_softness": 0.36,
        "sss_strength": 0.05,
        "sss_color": [210, 145, 130],
        "specular_strength": 0.06,
        "specular_power": 6.0,
        "aniso_band": False,
        "rim_strength": 0.16,
        "shadow_depth": 0.44,
        "bounce_strength": 0.08,
        "fresnel_edge": 0.0,
        "grain_mod": 0.14,
    },
    "skin": {
        "label": "皮肤 (Skin + SSS)",
        "terminator_pos": 0.08,
        "terminator_softness": 0.42,
        "sss_strength": 0.34,
        "sss_color": [244, 114, 92],
        "specular_strength": 0.16,
        "specular_power": 16.0,
        "aniso_band": False,
        "rim_strength": 0.24,
        "shadow_depth": 0.35,
        "bounce_strength": 0.12,
        "fresnel_edge": 0.05,
        "grain_mod": 0.04,
    },
    "hair": {
        "label": "头发 (Hair + Angel Ring)",
        "terminator_pos": 0.0,
        "terminator_softness": 0.22,
        "sss_strength": 0.14,
        "sss_color": [255, 188, 150],
        "specular_strength": 0.56,
        "specular_power": 26.0,
        "aniso_band": True,
        "rim_strength": 0.38,
        "shadow_depth": 0.52,
        "bounce_strength": 0.14,
        "fresnel_edge": 0.10,
        "grain_mod": 0.02,
    },
    "metal": {
        "label": "金属 / 铠甲 (Metal)",
        "terminator_pos": -0.06,
        "terminator_softness": 0.08,
        "sss_strength": 0.0,
        "sss_color": [0, 0, 0],
        "specular_strength": 0.92,
        "specular_power": 18.0,
        "aniso_band": False,
        "rim_strength": 0.62,
        "shadow_depth": 0.72,
        "bounce_strength": 0.34,
        "fresnel_edge": 0.25,
        "grain_mod": 0.02,
    },
    "translucent": {
        "label": "水 / 玻璃 / 半透 (Translucent)",
        "terminator_pos": 0.16,
        "terminator_softness": 0.30,
        "sss_strength": 0.24,
        "sss_color": [155, 232, 255],
        "specular_strength": 0.88,
        "specular_power": 28.0,
        "aniso_band": False,
        "rim_strength": 0.68,
        "shadow_depth": 0.22,
        "bounce_strength": 0.20,
        "fresnel_edge": 0.48,
        "grain_mod": 0.0,
    },
}

# ---------------------------------------------------------------------------
# Mood / Atmosphere Presets
# ---------------------------------------------------------------------------
MOOD_PRESETS: dict[str, dict[str, Any]] = {
    "neutral": {
        "light_color": [255, 246, 232],
        "shadow_color": [68, 74, 108],
        "rim_color": [255, 250, 238],
        "ambient": 0.28,
    },
    "sunset": {
        "light_color": [255, 198, 136],
        "shadow_color": [74, 62, 118],
        "rim_color": [255, 168, 108],
        "ambient": 0.24,
    },
    "moonlight": {
        "light_color": [186, 218, 255],
        "shadow_color": [36, 44, 82],
        "rim_color": [168, 212, 255],
        "ambient": 0.20,
    },
    "studio": {
        "light_color": [255, 255, 252],
        "shadow_color": [92, 96, 116],
        "rim_color": [255, 255, 255],
        "ambient": 0.35,
    },
    "dramatic": {
        "light_color": [255, 232, 196],
        "shadow_color": [34, 36, 62],
        "rim_color": [255, 224, 178],
        "ambient": 0.14,
    },
}

DIRECTION_PRESETS: dict[str, tuple[float, float, float]] = {
    "top_left": (-0.62, -0.62, 0.48),
    "top_right": (0.62, -0.62, 0.48),
    "top": (0.0, -0.78, 0.62),
    "left": (-0.82, -0.15, 0.55),
    "right": (0.82, -0.15, 0.55),
    "front": (0.0, -0.25, 0.96),
    "back_rim": (0.0, -0.35, -0.65),
    "bottom": (0.0, 0.72, 0.55),
}


@dataclass
class LightConfig:
    """Global scene lighting state (shared across regions for directional consistency)."""

    light_dir: tuple[float, float, float] = (-0.62, -0.62, 0.48)
    mood: str = "neutral"
    light_color: list[int] = field(default_factory=lambda: [255, 246, 232])
    shadow_color: list[int] = field(default_factory=lambda: [68, 74, 108])
    rim_color: list[int] = field(default_factory=lambda: [255, 250, 238])
    ambient: float = 0.28
    intensity: float = 1.0
    style_pipeline: str | None = None
    model_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "light_dir": list(self.light_dir),
            "mood": self.mood,
            "light_color": list(self.light_color),
            "shadow_color": list(self.shadow_color),
            "rim_color": list(self.rim_color),
            "ambient": self.ambient,
            "intensity": self.intensity,
            "style_pipeline": self.style_pipeline,
            "model_name": self.model_name,
        }


def resolve_light_config(
    direction: str | list[float] | tuple[float, ...] | None = None,
    light_pos: list[float] | None = None,
    mood: str = "neutral",
    light_color: list[int] | None = None,
    shadow_color: list[int] | None = None,
    rim_color: list[int] | None = None,
    ambient: float | None = None,
    intensity: float = 1.0,
    style: str | None = None,
) -> LightConfig:
    """Resolve high-level AI intent into a normalized LightConfig."""
    m = MOOD_PRESETS.get(mood, MOOD_PRESETS["neutral"])
    if isinstance(direction, str) and direction in DIRECTION_PRESETS:
        dx, dy, dz = DIRECTION_PRESETS[direction]
    elif isinstance(direction, (list, tuple)) and len(direction) >= 2:
        dx = float(direction[0])
        dy = float(direction[1])
        dz = float(direction[2]) if len(direction) >= 3 else 0.55
    elif light_pos is not None and len(light_pos) >= 2:
        # Convert normalized canvas light source position (0..1) into direction from center
        dx = float(light_pos[0]) - 0.5
        dy = float(light_pos[1]) - 0.5
        dz = float(light_pos[2]) if len(light_pos) >= 3 else 0.45
    else:
        dx, dy, dz = DIRECTION_PRESETS["top_left"]

    n = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
    ldir = (dx / n, dy / n, dz / n)

    style_pipeline = None
    model_name = None
    cfg = get_style_config(style)
    if cfg and isinstance(cfg.get("lighting"), dict):
        lcfg = cfg["lighting"]
        style_pipeline = lcfg.get("pipeline")
        model_name = lcfg.get("model")

    return LightConfig(
        light_dir=ldir,
        mood=mood if mood in MOOD_PRESETS else "neutral",
        light_color=list(light_color or m["light_color"]),
        shadow_color=list(shadow_color or m["shadow_color"]),
        rim_color=list(rim_color or m["rim_color"]),
        ambient=float(ambient if ambient is not None else m["ambient"]),
        intensity=float(max(0.0, min(2.5, intensity))),
        style_pipeline=style_pipeline,
        model_name=model_name,
    )


def resolve_material(material: str = "matte", overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return merged material parameters (preset + AI overrides)."""
    base = dict(MATERIAL_PRESETS.get(material, MATERIAL_PRESETS["matte"]))
    base["name"] = material if material in MATERIAL_PRESETS else "matte"
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
    return base


def get_style_lighting_routing(style: str | None) -> dict[str, str]:
    """Resolve target .ora layer names and pipeline mode from style config.json."""
    defaults = {
        "pipeline": "cel_hybrid",
        "model": "depth_anything_v2_vits",
        "shadow_layer": "shadow",
        "shadow_mix": "multiply",
        "highlight_layer": "highlight",
        "highlight_mix": "color_dodge",
        "glow_layer": "glow",
        "glow_mix": "add",
    }
    cfg = get_style_config(style)
    if cfg and isinstance(cfg.get("lighting"), dict):
        for k, v in cfg["lighting"].items():
            if v is not None:
                defaults[k] = str(v)
    return defaults


# ---------------------------------------------------------------------------
# Lazy Local Model Loader (M1 CoreML ONNX / PyTorch MPS + Graceful Fallback)
# ---------------------------------------------------------------------------
class StructureNormalEstimator:
    """Estimates 2D surface normals & depth from base image + optional curves.

    Supports per-style ONNX/MPS models when weights exist in `weights/`,
    and gracefully falls back to a multi-scale geometry + gradient-curve solver.
    """

    def __init__(self) -> None:
        self._ort_sessions: dict[str, Any] = {}

    def _try_get_ort_session(self, model_name: str) -> tuple[Any | None, str]:
        if model_name in self._ort_sessions:
            return self._ort_sessions[model_name]
        candidates = [
            WEIGHTS_DIR / f"{model_name}.onnx",
            WEIGHTS_DIR / f"{model_name}_fp16.onnx",
        ]
        weight_path = next((p for p in candidates if p.is_file()), None)
        if weight_path is None:
            self._ort_sessions[model_name] = (None, "missing")
            return None, "missing"
        try:
            import onnxruntime as ort

            providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
            sess = ort.InferenceSession(str(weight_path), providers=providers or ["CPUExecutionProvider"])
            active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
            tag = "onnx_coreml" if "CoreML" in active else "onnx_cpu"
            self._ort_sessions[model_name] = (sess, tag)
            return sess, tag
        except Exception:
            self._ort_sessions[model_name] = (None, "error")
            return None, "error"

    def estimate_from_image(
        self,
        rgb_uint8: np.ndarray,
        model_name: str = "depth_anything_v2_vits",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str] | None:
        """Run local ONNX normal/depth model if available; returns (nx, ny, nz, depth01, backend)."""
        sess, tag = self._try_get_ort_session(model_name)
        if sess is None:
            return None
        try:
            inp_meta = sess.get_inputs()[0]
            h, w = rgb_uint8.shape[:2]

            if "normal" in model_name.lower():
                # Direct 2D tangent-space normal estimator (e.g. sprite2normal)
                nh, nw = max(8, (h // 8) * 8), max(8, (w // 8) * 8)
                resized = cv2.resize(rgb_uint8, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                tensor = resized.transpose(2, 0, 1)[None, ...]
                out = sess.run(None, {inp_meta.name: tensor})[0][0]  # (3, nh, nw) in [-1, 1]
                nx = cv2.resize(out[0].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                # OpenGL normal +Y is up; canvas +Y is down
                ny = cv2.resize(-out[1].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                nz = cv2.resize(out[2].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
                nx, ny, nz = nx / norm, ny / norm, nz / norm
                depth01 = np.clip(0.5 * (nz + 1.0), 0.0, 1.0)
                return nx, ny, nz, depth01, f"{tag}:{model_name}"

            # Depth estimator (e.g. depth_anything_v2_vits)
            shape = inp_meta.shape
            ih = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 518
            iw = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 518
            resized = cv2.resize(rgb_uint8, (iw, ih), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = ((resized - mean) / std).transpose(2, 0, 1)[None, ...]
            out = sess.run(None, {inp_meta.name: tensor})[0]
            depth = np.squeeze(out).astype(np.float32)
            d_min, d_max = float(np.min(depth)), float(np.max(depth))
            depth01 = (depth - d_min) / max(1e-6, d_max - d_min)
            depth01 = cv2.resize(depth01, (w, h), interpolation=cv2.INTER_CUBIC)
            depth_smooth = cv2.GaussianBlur(depth01, (0, 0), sigmaX=max(2.5, min(h, w) * 0.008))
            gy_raw, gx_raw = np.gradient(depth_smooth)
            scale = max(16.0, min(h, w) * 0.08)
            gx = np.clip(gx_raw * scale, -2.0, 2.0)
            gy = np.clip(gy_raw * scale, -2.0, 2.0)
            nz = np.ones_like(gx) * 0.45
            norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
            return -gx / norm, -gy / norm, nz / norm, depth01, f"{tag}:{model_name}"
        except Exception:
            return None


_ESTIMATOR = StructureNormalEstimator()


# ---------------------------------------------------------------------------
# Gradient-Line / Terminator Curve Field Solver
# ---------------------------------------------------------------------------
def _sample_curve_px(points: list[list[float]], width: int, height: int, n_samples: int = 64) -> np.ndarray:
    """Convert normalized polyline/Catmull-Rom points into dense pixel coordinates."""
    pts = np.array([[float(p[0]) * width, float(p[1]) * height] for p in points], dtype=np.float32)
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)[:, None]
        return pts[0:1] * (1.0 - t) + pts[1:2] * t

    # Centripetal Catmull-Rom spline
    out: list[np.ndarray] = []
    padded = np.vstack([pts[0:1], pts, pts[-1:]])
    seg_samples = max(8, n_samples // max(1, len(pts) - 1))
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for s in range(seg_samples):
            u = s / float(seg_samples)
            u2, u3 = u * u, u * u * u
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * u
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
            )
            out.append(pt)
    out.append(pts[-1])
    return np.array(out, dtype=np.float32)


def _solve_curve_field(
    mask_f32: np.ndarray,
    curves: list[dict[str, Any]],
    light_dir: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed lighting scalar (-1..1) and explicit highlight mask (0..1) from gradient lines."""
    h, w = mask_f32.shape[:2]
    lx, ly, _ = light_dir

    # Default directional field across the region bounding box
    ys, xs = np.where(mask_f32 > 0.05)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)

    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    span = max(16.0, float(max(np.ptp(xs), np.ptp(ys))))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Positive toward light source (light_dir points FROM object TO light when negated? Wait: top_left = (-0.62, -0.62))
    # In screen coords, top-left is (-x, -y). Pixels with smaller x,y are CLOSER to top-left light!
    # So dot((x - cx, y - cy), (lx, ly)) is NEGATIVE on the lit side and POSITIVE on the shadow side when lx,ly < 0.
    # Let's make lit_proj POSITIVE on the lit side:
    lit_proj = ((xx - cx) * lx + (yy - cy) * ly) / (span * 0.55)
    # Wait: if light_dir is (-0.62, -0.62) [top_left], a pixel at top-left has (xx - cx) < 0, (yy - cy) < 0,
    # so (xx - cx)*lx + (yy - cy)*ly > 0! Yes! Positive = facing light!

    terminator_curves = [c for c in curves if c.get("type", "terminator") in ("terminator", "shadow", "light")]
    highlight_curves = [c for c in curves if c.get("type") == "highlight"]

    if terminator_curves:
        # Signed distance to the terminator polyline(s), oriented by light direction
        term_field = np.zeros((h, w), dtype=np.float32)
        total_w = np.zeros((h, w), dtype=np.float32)
        for c in terminator_curves:
            pts_px = _sample_curve_px(c.get("points", []), w, h)
            if len(pts_px) < 2:
                continue
            curve_canvas = np.ones((h, w), dtype=np.uint8) * 255
            cv2.polylines(curve_canvas, [pts_px.astype(np.int32)], False, 0, thickness=2)
            dist_to_curve = cv2.distanceTransform(curve_canvas, cv2.DIST_L2, 5).astype(np.float32)

            # Determine which side of the curve faces the light using nearest curve point (1/4 res for speed)
            sw, sh = max(32, w // 4), max(32, h // 4)
            syy, sxx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            sxx = sxx * (w / float(sw))
            syy = syy * (h / float(sh))
            dx_c = sxx[..., None] - pts_px[:, 0][None, None, :]
            dy_c = syy[..., None] - pts_px[:, 1][None, None, :]
            nearest_idx = np.argmin(dx_c * dx_c + dy_c * dy_c, axis=-1)
            npx = pts_px[nearest_idx, 0]
            npy = pts_px[nearest_idx, 1]
            side_small = (sxx - npx) * lx + (syy - npy) * ly
            side_full = cv2.resize(side_small, (w, h), interpolation=cv2.INTER_LINEAR)
            side_sign = np.where(side_full >= 0.0, 1.0, -1.0).astype(np.float32)

            soft_px = max(4.0, float(c.get("softness", 0.14)) * span)
            signed_val = np.tanh((side_sign * dist_to_curve) / soft_px)
            w_c = 1.0 / (dist_to_curve + 12.0)
            term_field += signed_val * w_c
            total_w += w_c
        field = np.where(total_w > 0, term_field / np.maximum(1e-6, total_w), lit_proj)
    else:
        field = lit_proj

    # Explicit highlight gradient lines
    hl_mask = np.zeros((h, w), dtype=np.float32)
    for c in highlight_curves:
        pts_px = _sample_curve_px(c.get("points", []), w, h)
        if len(pts_px) < 2:
            continue
        hl_canvas = np.ones((h, w), dtype=np.uint8) * 255
        cv2.polylines(hl_canvas, [pts_px.astype(np.int32)], False, 0, thickness=2)
        dist_hl = cv2.distanceTransform(hl_canvas, cv2.DIST_L2, 5).astype(np.float32)
        width_px = max(2.0, float(c.get("width", 0.035)) * span)
        strength = float(c.get("strength", 0.85))
        hl_mask = np.maximum(hl_mask, np.exp(-(dist_hl * dist_hl) / (2.0 * width_px * width_px)) * strength)

    return np.clip(field, -1.0, 1.0), np.clip(hl_mask, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Core Per-Region Structural Shading Renderer
# ---------------------------------------------------------------------------
def render_region_lighting(
    base_rgb: np.ndarray,
    region_mask: np.ndarray,
    light_cfg: LightConfig,
    material: str = "matte",
    material_overrides: dict[str, Any] | None = None,
    highlight_intensity: float | None = None,
    rim_intensity: float | None = None,
    curves: list[dict[str, Any]] | None = None,
    grain_map: np.ndarray | None = None,
    precomputed_normals: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str] | None = None,
) -> dict[str, Any]:
    """Render separated shadow_rgba & highlight_rgba for a region using structural normals + curves.

    Returns dict with:
      - shadow_rgba: uint8 (H, W, 4) straight-alpha shadow + terminator SSS layer
      - highlight_rgba: uint8 (H, W, 4) straight-alpha specular + rim + fresnel layer
      - backend: str describing which structural backend was used
    """
    h, w = base_rgb.shape[:2]
    mask = np.clip(region_mask.astype(np.float32), 0.0, 1.0)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if float(np.max(mask)) < 1e-4:
        empty = np.zeros((h, w, 4), dtype=np.uint8)
        return {"shadow_rgba": empty, "highlight_rgba": empty, "backend": "empty"}

    mat = resolve_material(material, material_overrides)
    pipeline = light_cfg.style_pipeline or "cel_hybrid"
    lx, ly, lz = light_cfg.light_dir

    # 1. Structural normals (Model if available, else smooth multi-scale SDF + directional plane)
    backend = "geometry_auto"
    if precomputed_normals is not None and not curves:
        nx, ny, nz, _, backend = precomputed_normals
    else:
        bin_mask = (mask > 0.15).astype(np.uint8)
        dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5).astype(np.float32)
        max_d = max(1.0, float(np.max(dist)))
        # Exact hemisphere profile z = sqrt(2u - u^2) with light anti-aliasing blur
        u = np.clip(dist / max_d, 0.0, 1.0)
        hemi = np.sqrt(np.clip(2.0 * u - u * u, 0.0, 1.0))
        aa_sig = max(1.5, max_d * 0.05)
        height_field = cv2.GaussianBlur(hemi, (0, 0), sigmaX=aa_sig)
        gy_raw, gx_raw = np.gradient(height_field)
        # Scale gradients by max_d so normal magnitude is invariant to region size
        gx = np.clip(gx_raw * max_d, -2.5, 2.5)
        gy = np.clip(gy_raw * max_d, -2.5, 2.5)
        nz_arr = np.maximum(0.25, height_field)
        norm = np.sqrt(gx * gx + gy * gy + nz_arr * nz_arr) + 1e-6
        nx, ny, nz = -gx / norm, -gy / norm, nz_arr / norm

    # 2. Directional N·L + Gradient-Line / Terminator Curve Field
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, -1.0, 1.0)
    curve_field, explicit_hl = _solve_curve_field(mask, curves or [], light_cfg.light_dir)
    if curves:
        backend = "geometry_curves"
        # Blend structural normal with explicit artist/AI terminator curves
        ndotl = np.clip(0.25 * ndotl + 0.75 * curve_field, -1.0, 1.0)

    # 3. Terminator & Style-Specific Shading Curve
    t_pos = float(mat["terminator_pos"])
    t_soft = max(0.02, float(mat["terminator_softness"]))
    if pipeline == "cel_hybrid":
        # Crisp cel terminator with controlled anti-aliasing
        t_soft = min(t_soft, 0.14)
    elif pipeline == "ink_atmosphere":
        t_soft = max(t_soft, 0.48)

    # shadow_w: 1 in deep shadow, 0 in lit area
    shifted = ndotl - t_pos
    lit_factor = 0.5 * (1.0 + np.tanh(shifted / max(0.03, t_soft)))
    shadow_w = np.clip(1.0 - lit_factor, 0.0, 1.0) * float(mat["shadow_depth"]) * light_cfg.intensity

    # Paper / pencil grain modulation in midtones & shadows
    grain_mod = float(mat.get("grain_mod", 0.0))
    if pipeline == "pencil_tonal":
        grain_mod = max(grain_mod, 0.24)
    elif pipeline == "watercolor_depth":
        grain_mod = max(grain_mod, 0.16)
    if grain_map is not None and grain_mod > 0.0:
        g = grain_map[:, :, 0] if grain_map.ndim == 3 else grain_map
        shadow_w = np.clip(shadow_w * (1.0 + (g - 0.5) * grain_mod * 2.0), 0.0, 1.0)

    # Subsurface scattering (warm band right along the terminator, e.g. skin/hair/translucent)
    sss_strength = float(mat.get("sss_strength", 0.0))
    sss_band = np.exp(-(shifted * shifted) / max(0.004, 2.0 * (t_soft * 0.85) ** 2)) * sss_strength

    # Bounce light on deep shadow edge
    bin_m = (mask > 0.15).astype(np.uint8)
    edge_dist = cv2.distanceTransform(bin_m, cv2.DIST_L2, 5).astype(np.float32)
    max_ed = max(1.0, float(np.max(edge_dist)))
    edge_band = np.clip(1.0 - edge_dist / max(4.0, 0.16 * max_ed), 0.0, 1.0)
    bounce_w = edge_band * np.clip(-ndotl, 0.0, 1.0) * float(mat.get("bounce_strength", 0.0))

    # Build Shadow RGBA (for multiply / pigment layer)
    sh_col = np.array(light_cfg.shadow_color, dtype=np.float32)[None, None, :] / 255.0
    sss_col = np.array(mat.get("sss_color", [244, 114, 92]), dtype=np.float32)[None, None, :] / 255.0
    # Mix shadow tint with warm SSS band near terminator
    total_sh_a = np.clip(shadow_w * (1.0 - bounce_w * 0.65) + sss_band * 0.55, 0.0, 0.92) * mask
    sss_ratio = np.clip(sss_band / np.maximum(1e-4, total_sh_a), 0.0, 1.0)[..., None]
    sh_rgb = sh_col * (1.0 - sss_ratio) + sss_col * sss_ratio

    shadow_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    shadow_rgba[:, :, :3] = np.clip(sh_rgb * 255.0, 0, 255).astype(np.uint8)
    shadow_rgba[:, :, 3] = np.clip(total_sh_a * 255.0, 0, 255).astype(np.uint8)

    # 4. Highlight + Specular + Internal Structure Rim + Fresnel
    hx, hy, hz = lx, ly, lz + 1.0
    hn = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-6
    ndoth = np.clip(nx * (hx / hn) + ny * (hy / hn) + nz * (hz / hn), 0.0, 1.0)

    spec_power = float(mat.get("specular_power", 16.0))
    spec_strength = float(mat.get("specular_strength", 0.15))
    if highlight_intensity is not None:
        spec_strength = float(max(0.0, min(2.0, highlight_intensity)))
    if pipeline == "ink_atmosphere":
        spec_strength *= 0.15

    if mat.get("aniso_band", False):
        # Hair angel-ring band perpendicular to light direction
        band = np.exp(-((ndotl - 0.35) ** 2) / 0.025) * np.clip(lit_factor, 0.0, 1.0)
        spec_w = np.clip(band * spec_strength, 0.0, 1.0)
    else:
        raw_spec = ndoth ** spec_power
        active_vals = raw_spec[mask > 0.15]
        if len(active_vals) > 32:
            # Adaptive quantile threshold so flat-ish 2D normals still produce crisp localized highlights
            q_thresh = float(np.percentile(active_vals, 88 if pipeline == "cel_hybrid" else 82))
            q_max = max(q_thresh + 1e-4, float(np.max(active_vals)))
            norm_spec = np.clip((raw_spec - q_thresh) / (q_max - q_thresh), 0.0, 1.0)
        else:
            norm_spec = raw_spec
        if pipeline == "cel_hybrid":
            spec_w = np.clip(norm_spec * 2.2, 0.0, 1.0) * spec_strength
        else:
            spec_w = norm_spec * spec_strength

    # Internal structural normal-jump rim (catches hair locks, collar folds, facial ridges)
    gnx_y, gnx_x = np.gradient(nx)
    gny_y, gny_x = np.gradient(ny)
    struct_edge = np.clip((np.abs(gnx_x) + np.abs(gnx_y) + np.abs(gny_x) + np.abs(gny_y)) * 2.2, 0.0, 1.0)
    struct_rim = struct_edge * np.clip(ndotl + 0.35, 0.0, 1.0)

    # Outer silhouette rim + internal structural rim
    rim_mult = float(rim_intensity) if rim_intensity is not None else float(mat.get("rim_strength", 0.2))
    rim_w = np.maximum(edge_band * np.clip(ndotl + 0.25, 0.0, 1.0), struct_rim * 0.85) * rim_mult
    fresnel_w = edge_band * float(mat.get("fresnel_edge", 0.0))

    total_hl_a = np.clip((spec_w + rim_w + fresnel_w + explicit_hl) * light_cfg.intensity, 0.0, 1.0) * mask
    l_col = np.array(light_cfg.light_color, dtype=np.float32)[None, None, :] / 255.0
    r_col = np.array(light_cfg.rim_color, dtype=np.float32)[None, None, :] / 255.0
    rim_mix = np.clip((rim_w + fresnel_w) / np.maximum(1e-4, spec_w + rim_w + fresnel_w + explicit_hl), 0.0, 1.0)[..., None]
    hl_rgb = l_col * (1.0 - rim_mix) + r_col * rim_mix

    highlight_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    highlight_rgba[:, :, :3] = np.clip(hl_rgb * 255.0, 0, 255).astype(np.uint8)
    highlight_rgba[:, :, 3] = np.clip(total_hl_a * 255.0, 0, 255).astype(np.uint8)

    return {
        "shadow_rgba": shadow_rgba,
        "highlight_rgba": highlight_rgba,
        "backend": backend,
        "material": mat["name"],
    }


# ---------------------------------------------------------------------------
# Emissive Glow & Multi-Scale Bloom Renderer
# ---------------------------------------------------------------------------
def render_glow_layer(
    width: int,
    height: int,
    points: list[dict[str, Any]] | None = None,
    curves: list[list[list[float]]] | None = None,
    mask: np.ndarray | None = None,
    color: list[int] | None = None,
    radius_px: float = 48.0,
    intensity: float = 0.85,
) -> np.ndarray:
    """Render soft multi-scale Bloom / emissive light onto a straight-alpha uint8 RGBA buffer."""
    core_map = np.zeros((height, width), dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    if points:
        for pt in points:
            px = float(pt.get("x", 0.5)) * width
            py = float(pt.get("y", 0.5)) * height
            r = max(4.0, float(pt.get("radius_px", radius_px)))
            p_int = float(pt.get("intensity", 1.0))
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            core_map = np.maximum(core_map, np.exp(-d2 / (2.0 * (r * 0.32) ** 2)) * p_int)

    if curves:
        c_canvas = np.ones((height, width), dtype=np.uint8) * 255
        for c in curves:
            pts_px = _sample_curve_px(c, width, height)
            if len(pts_px) >= 2:
                cv2.polylines(c_canvas, [pts_px.astype(np.int32)], False, 0, thickness=3)
        dist = cv2.distanceTransform(c_canvas, cv2.DIST_L2, 5).astype(np.float32)
        core_map = np.maximum(core_map, np.exp(-(dist * dist) / (2.0 * max(3.0, radius_px * 0.25) ** 2)))

    if mask is not None and not points and not curves:
        m = mask[:, :, 0] if mask.ndim == 3 else mask
        core_map = np.maximum(core_map, m.astype(np.float32))

    # Multi-scale bloom halo
    sig1 = max(2.0, radius_px * 0.35)
    sig2 = max(6.0, radius_px * 0.95)
    bloom1 = cv2.GaussianBlur(core_map, (0, 0), sigmaX=sig1)
    bloom2 = cv2.GaussianBlur(core_map, (0, 0), sigmaX=sig2)
    glow_alpha = np.clip((core_map * 0.55 + bloom1 * 0.45 + bloom2 * 0.35) * intensity, 0.0, 1.0)

    if mask is not None and (points or curves):
        m = mask[:, :, 0] if mask.ndim == 3 else mask
        glow_alpha = glow_alpha * np.clip(m.astype(np.float32), 0.0, 1.0)

    g_col = np.array(color or [255, 220, 140], dtype=np.float32) / 255.0
    # Hot core shifts slightly toward white
    core_white = np.clip(core_map[..., None] * 0.65, 0.0, 1.0)
    rgb = g_col[None, None, :] * (1.0 - core_white) + np.ones((1, 1, 3), dtype=np.float32) * core_white

    out = np.zeros((height, width, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(glow_alpha * 255.0, 0, 255).astype(np.uint8)
    return out
