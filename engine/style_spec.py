"""Versioned Style JSON schema (v2 physical-brush pipeline), defaults, and style_ref extraction."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

STYLE_SPEC_VERSION = "2.0"
ROOT_DIR = Path(__file__).resolve().parent.parent
PRESET_DIR = ROOT_DIR / "styles" / "json_transfer"

DEFAULT_STYLE_SPEC: dict[str, Any] = {
    "version": STYLE_SPEC_VERSION,
    "name": "custom",
    "color": {
        "method": "none",
        "strength": 0.65,
        "saturation": 1.0,
        "contrast": 1.0,
        "levels": 0,
        "warmth": 0.0,
        "palette": [],
        "lab_target": None,
    },
    "segmentation": {
        "n_segments": 90,
        "merge_delta_e": 14.0,
        "boundary_penalty": 18.0,
        "flatten_regions": 0.0,
    },
    "painting": {
        "canvas_style": "oil",
        "brush_type": "oil_bristle",
        "coarse_size_px": 24.0,
        "mid_size_px": 11.0,
        "fine_size_px": 5.0,
        "coarse_budget": 140,
        "mid_budget": 240,
        "fine_budget": 320,
        "opacity": 0.92,
        "grain": 0.15,
    },
    "contour": {
        "enabled": False,
        "strength": 0.0,
        "width_px": 1.6,
        "opacity": 0.85,
        "max_curves": 0,
        "edge_threshold": 0.25,
        "simplify": 0.2,
    },
    "semantic": {
        "enabled": False,
        "foreground_priority": 1.25,
        "background_priority": 0.55,
        "face_priority": 1.65,
        "bg_contour_suppress": True,
    },
    "brushwork": {
        "flow_mode": "tangent",
        "length_scale": 1.0,
        "curvature": 1.0,
        "angle_jitter": 6.0,
        "broken_color": 0.0,
        "highlight_strokes": 0,
    },
    "layer_opacity": {
        "underpaint": 0.94,
        "mid": 0.92,
        "transition": 0.28,
        "detail": 0.92,
        "highlight": 0.96,
    },
    "transition": {
        "budget": 0,
        "size_px": 10.0,
    },
    "paint_target": {
        "shadow_lift": 0.0,
        "warm_cool_split": 0.0,
        "shadow_compress": 0.0,
    },
    "planning": {
        "multiscale": True,
        "coarse_sigma_ratio": 0.22,
        "mid_sigma_ratio": 0.14,
        "semantic_order": False,
    },
    "suitability": {
        "recommended_subjects": [],
        "avoid_subjects": [],
        "portrait_mode": "supported",
    },
    "glazing": {
        "enabled": False,
        "imprimatura_tint": [160, 126, 95],
        "imprimatura_opacity": 0.90,
        "grisaille_warm_bias": 0.08,
        "grisaille_coarse_budget": 190,
        "grisaille_mid_budget": 250,
        "grisaille_detail_budget": 90,
        "grisaille_opacity": 0.86,
        "local_size_px": 14.0,
        "local_opacity": 0.26,
        "local_budget": 180,
        "local_luma_transfer": 0.15,
        "local_chroma_transfer": 0.60,
        "glaze_passes": 2,
        "glaze_size_px": 12.0,
        "glaze_opacity": 0.23,
        "glaze_budget_per_pass": 130,
        "beta_luma": 0.55,
        "beta_chroma": 1.55,
        "beta_max": 2.0,
        "desired_gain": 0.30,
        "adaptive_beta": True,
        "accents_size_px": 4.5,
        "accents_opacity": 0.94,
        "accents_budget": 100,
    },
    "constructive": {
        "region_weight": 0.65,
        "local_weight": 0.25,
        "global_weight": 0.10,
        "global_angle_deg": 35.0,
        "max_region_turn_deg": 35.0,
        "temperature_shift": 0.12,
    },
    "kuwahara": {
        "enabled": False,
        "sectors": 8,
        "radius_px": 5,
        "tensor_sigma": 2.0,
        "max_aspect_ratio": 2.25,
        "underpaint_mix": 0.90,
        "mid_mix": 0.70,
        "detail_mix": 0.30,
    },
    "seed": 42,
}

_ALLOWED_TOP_KEYS = set(DEFAULT_STYLE_SPEC.keys())
_COLOR_METHODS = {"none", "lab_stats", "palette_quant", "monochrome"}
_CANVAS_STYLES = {"oil", "cel", "watercolor", "ink"}
_FLOW_MODES = {"tangent", "swirl", "dappled", "constructive"}
_PORTRAIT_MODES = {"primary", "supported", "expressive", "stress_test"}

_FLOAT_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "color": {
        "strength": (0.0, 1.0),
        "saturation": (0.0, 2.5),
        "contrast": (0.3, 2.5),
        "warmth": (-1.0, 1.0),
    },
    "segmentation": {
        "merge_delta_e": (2.0, 40.0),
        "boundary_penalty": (0.0, 60.0),
        "flatten_regions": (0.0, 1.0),
    },
    "painting": {
        "coarse_size_px": (6.0, 64.0),
        "mid_size_px": (3.0, 32.0),
        "fine_size_px": (1.5, 16.0),
        "opacity": (0.1, 1.0),
        "grain": (0.0, 1.0),
    },
    "contour": {
        "strength": (0.0, 1.5),
        "width_px": (0.5, 8.0),
        "opacity": (0.0, 1.0),
        "edge_threshold": (0.05, 0.95),
        "simplify": (0.0, 1.0),
    },
    "semantic": {
        "foreground_priority": (0.5, 3.0),
        "background_priority": (0.1, 1.5),
        "face_priority": (0.5, 4.0),
    },
    "brushwork": {
        "length_scale": (0.35, 2.5),
        "curvature": (0.0, 3.0),
        "angle_jitter": (0.0, 45.0),
        "broken_color": (0.0, 0.6),
    },
    "layer_opacity": {
        "underpaint": (0.5, 1.0),
        "mid": (0.35, 1.0),
        "transition": (0.1, 0.7),
        "detail": (0.4, 1.0),
        "highlight": (0.5, 1.0),
    },
    "transition": {
        "size_px": (4.0, 28.0),
    },
    "paint_target": {
        "shadow_lift": (-0.3, 0.5),
        "warm_cool_split": (0.0, 1.0),
        "shadow_compress": (0.0, 0.8),
    },
    "planning": {
        "coarse_sigma_ratio": (0.0, 0.5),
        "mid_sigma_ratio": (0.0, 0.4),
    },
    "constructive": {
        "region_weight": (0.0, 1.0),
        "local_weight": (0.0, 1.0),
        "global_weight": (0.0, 1.0),
        "global_angle_deg": (-180.0, 180.0),
        "max_region_turn_deg": (0.0, 90.0),
        "temperature_shift": (0.0, 0.5),
    },
    "kuwahara": {
        "tensor_sigma": (0.5, 6.0),
        "max_aspect_ratio": (1.0, 4.0),
        "underpaint_mix": (0.0, 1.0),
        "mid_mix": (0.0, 1.0),
        "detail_mix": (0.0, 1.0),
    },
    "glazing": {
        "imprimatura_opacity": (0.4, 1.0),
        "grisaille_warm_bias": (-0.3, 0.4),
        "grisaille_opacity": (0.4, 1.0),
        "local_size_px": (6.0, 32.0),
        "local_opacity": (0.12, 0.50),
        "local_luma_transfer": (0.0, 0.6),
        "local_chroma_transfer": (0.1, 1.0),
        "glaze_size_px": (4.0, 28.0),
        "glaze_opacity": (0.12, 0.45),
        "beta_luma": (0.1, 1.5),
        "beta_chroma": (0.5, 2.5),
        "beta_max": (1.0, 3.0),
        "desired_gain": (0.1, 0.6),
        "accents_size_px": (2.0, 12.0),
        "accents_opacity": (0.5, 1.0),
    },
}

_INT_BOUNDS: dict[str, dict[str, tuple[int, int]]] = {
    "color": {"levels": (0, 32)},
    "segmentation": {"n_segments": (12, 400)},
    "painting": {
        "coarse_budget": (0, 1000),
        "mid_budget": (0, 1500),
        "fine_budget": (0, 2000),
    },
    "contour": {"max_curves": (0, 300)},
    "brushwork": {"highlight_strokes": (0, 150)},
    "transition": {"budget": (0, 400)},
    "kuwahara": {"sectors": (4, 16), "radius_px": (2, 12)},
    "glazing": {
        "grisaille_coarse_budget": (0, 600),
        "grisaille_mid_budget": (0, 800),
        "grisaille_detail_budget": (0, 500),
        "local_budget": (0, 600),
        "glaze_passes": (0, 5),
        "glaze_budget_per_pass": (0, 500),
        "accents_budget": (0, 400),
    },
}


def _validate_hex_color(val: Any, ctx: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{ctx} must be a '#RRGGBB' hex string, got {type(val).__name__}")
    s = val.strip()
    if not s.startswith("#") or len(s) not in (4, 7):
        raise ValueError(f"{ctx} must be a valid hex color (#RGB or #RRGGBB), got {val!r}")
    int(s[1:], 16)
    if len(s) == 4:
        s = "#" + "".join(ch * 2 for ch in s[1:])
    return s.upper()


def _validate_lab_target(val: Any) -> dict[str, list[float]] | None:
    if val is None:
        return None
    if not isinstance(val, dict):
        raise ValueError("color.lab_target must be a dict with 'mean' and 'std'")
    unknown = set(val.keys()) - {"mean", "std"}
    if unknown:
        raise ValueError(f"Unknown keys in color.lab_target: {sorted(unknown)}")
    out: dict[str, list[float]] = {}
    for k in ("mean", "std"):
        arr = val.get(k)
        if not isinstance(arr, (list, tuple)) or len(arr) != 3:
            raise ValueError(f"color.lab_target.{k} must be a 3-element list [L, a, b]")
        nums = [float(x) for x in arr]
        if k == "std" and any(x < 0.0 for x in nums):
            raise ValueError("color.lab_target.std values must be non-negative")
        out[k] = [round(x, 4) for x in nums]
    return out


def validate_style_spec(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a Style JSON v2 dict, rejecting unknown fields or out-of-range values."""
    if not isinstance(raw, dict):
        raise ValueError("Style spec must be a JSON object")

    unknown_top = set(raw.keys()) - _ALLOWED_TOP_KEYS
    if unknown_top:
        raise ValueError(f"Unknown top-level style keys: {sorted(unknown_top)}")

    ver = str(raw.get("version", STYLE_SPEC_VERSION))
    if ver != STYLE_SPEC_VERSION:
        raise ValueError(f"Unsupported style spec version {ver!r}; expected {STYLE_SPEC_VERSION!r}")

    spec = copy.deepcopy(DEFAULT_STYLE_SPEC)
    spec["version"] = ver
    if "name" in raw:
        if not isinstance(raw["name"], str) or not raw["name"].strip():
            raise ValueError("style.name must be a non-empty string")
        spec["name"] = raw["name"].strip()

    if "seed" in raw:
        if isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int):
            raise ValueError("style.seed must be an integer")
        spec["seed"] = int(raw["seed"])

    for section in (
        "color",
        "segmentation",
        "painting",
        "contour",
        "semantic",
        "brushwork",
        "layer_opacity",
        "transition",
        "paint_target",
        "planning",
        "suitability",
        "glazing",
        "constructive",
        "kuwahara",
    ):
        if section not in raw:
            continue
        sec_in = raw[section]
        if not isinstance(sec_in, dict):
            raise ValueError(f"style.{section} must be an object")
        allowed_sec = set(DEFAULT_STYLE_SPEC[section].keys())
        unknown_sec = set(sec_in.keys()) - allowed_sec
        if unknown_sec:
            raise ValueError(f"Unknown keys in style.{section}: {sorted(unknown_sec)}")

        for k, v in sec_in.items():
            if section in _FLOAT_BOUNDS and k in _FLOAT_BOUNDS[section]:
                lo, hi = _FLOAT_BOUNDS[section][k]
                fv = float(v)
                if fv < lo or fv > hi:
                    raise ValueError(f"style.{section}.{k}={fv} out of range [{lo}, {hi}]")
                spec[section][k] = fv
            elif section in _INT_BOUNDS and k in _INT_BOUNDS[section]:
                if isinstance(v, bool) or not isinstance(v, int):
                    raise ValueError(f"style.{section}.{k} must be an integer")
                lo, hi = _INT_BOUNDS[section][k]
                if v < lo or v > hi:
                    raise ValueError(f"style.{section}.{k}={v} out of range [{lo}, {hi}]")
                spec[section][k] = int(v)
            elif section == "color" and k == "method":
                if v not in _COLOR_METHODS:
                    raise ValueError(f"style.color.method={v!r} must be one of {sorted(_COLOR_METHODS)}")
                spec["color"]["method"] = v
            elif section == "color" and k == "palette":
                if not isinstance(v, list):
                    raise ValueError("style.color.palette must be a list of hex colors")
                spec["color"]["palette"] = [_validate_hex_color(c, f"style.color.palette[{i}]") for i, c in enumerate(v)]
            elif section == "color" and k == "lab_target":
                spec["color"]["lab_target"] = _validate_lab_target(v)
            elif section == "painting" and k == "canvas_style":
                if v not in _CANVAS_STYLES:
                    raise ValueError(f"style.painting.canvas_style={v!r} must be one of {sorted(_CANVAS_STYLES)}")
                spec["painting"]["canvas_style"] = v
            elif section == "painting" and k == "brush_type":
                if not isinstance(v, str) or not v.strip():
                    raise ValueError("style.painting.brush_type must be a non-empty string")
                spec["painting"]["brush_type"] = v.strip()
            elif section == "contour" and k == "enabled":
                if not isinstance(v, bool):
                    raise ValueError("style.contour.enabled must be a boolean")
                spec["contour"]["enabled"] = v
            elif section == "semantic" and k in ("enabled", "bg_contour_suppress"):
                if not isinstance(v, bool):
                    raise ValueError(f"style.semantic.{k} must be a boolean")
                spec["semantic"][k] = v
            elif section == "brushwork" and k == "flow_mode":
                if v not in _FLOW_MODES:
                    raise ValueError(f"style.brushwork.flow_mode={v!r} must be one of {sorted(_FLOW_MODES)}")
                spec["brushwork"]["flow_mode"] = v
            elif section == "planning" and k in ("multiscale", "semantic_order"):
                if not isinstance(v, bool):
                    raise ValueError(f"style.planning.{k} must be a boolean")
                spec["planning"][k] = v
            elif section == "kuwahara" and k == "enabled":
                if not isinstance(v, bool):
                    raise ValueError("style.kuwahara.enabled must be a boolean")
                spec["kuwahara"]["enabled"] = v
            elif section == "glazing" and k in ("enabled", "adaptive_beta"):
                if not isinstance(v, bool):
                    raise ValueError(f"style.glazing.{k} must be a boolean")
                spec["glazing"][k] = v
            elif section == "glazing" and k == "imprimatura_tint":
                if not isinstance(v, (list, tuple)) or len(v) != 3:
                    raise ValueError("style.glazing.imprimatura_tint must be [R, G, B]")
                spec["glazing"]["imprimatura_tint"] = [max(0, min(255, int(x))) for x in v]
            elif section == "suitability" and k in ("recommended_subjects", "avoid_subjects"):
                if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                    raise ValueError(f"style.suitability.{k} must be a list of strings")
                spec["suitability"][k] = [str(x).strip() for x in v if str(x).strip()]
            elif section == "suitability" and k == "portrait_mode":
                if v not in _PORTRAIT_MODES:
                    raise ValueError(f"style.suitability.portrait_mode={v!r} must be one of {sorted(_PORTRAIT_MODES)}")
                spec["suitability"]["portrait_mode"] = v

    return spec


def load_style_spec(name_or_path: str | Path) -> dict[str, Any]:
    """Load and validate a Style JSON preset by name or file path."""
    p = Path(name_or_path)
    if not p.exists():
        candidate = PRESET_DIR / f"{name_or_path}.json"
        if candidate.exists():
            p = candidate
        else:
            raise FileNotFoundError(f"Style preset or file not found: {name_or_path}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return validate_style_spec(data)


def extract_style_ref_stats(ref_rgb: np.ndarray, palette_k: int = 8) -> dict[str, Any]:
    """Extract deterministic Lab mean/std and dominant hex palette from a style reference image."""
    if ref_rgb.ndim != 3 or ref_rgb.shape[2] < 3:
        raise ValueError("ref_rgb must have shape (H, W, 3)")
    rgb = ref_rgb[:, :, :3].astype(np.uint8)
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    mean = [round(float(lab[:, :, c].mean()), 4) for c in range(3)]
    std = [round(max(1.0, float(lab[:, :, c].std())), 4) for c in range(3)]

    pixels = small.reshape(-1, 3).astype(np.float32)
    k = max(2, min(16, int(palette_k)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    palette = []
    for idx in order:
        r, g, b = [max(0, min(255, int(round(c)))) for c in centers[idx]]
        palette.append(f"#{r:02X}{g:02X}{b:02X}")

    return {
        "lab_target": {"mean": mean, "std": std},
        "palette": palette,
    }


def apply_style_ref_to_spec(spec: dict[str, Any], ref_rgb: np.ndarray, palette_k: int = 8) -> dict[str, Any]:
    """Return a validated copy of `spec` updated with color stats extracted from `ref_rgb`."""
    out = copy.deepcopy(spec)
    stats = extract_style_ref_stats(ref_rgb, palette_k=palette_k)
    out["color"]["lab_target"] = stats["lab_target"]
    if not out["color"]["palette"]:
        out["color"]["palette"] = stats["palette"]
    if out["color"]["method"] == "none":
        out["color"]["method"] = "lab_stats"
    return validate_style_spec(out)
