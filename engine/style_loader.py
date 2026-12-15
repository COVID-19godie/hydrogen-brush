"""Dynamic per-style configuration loader & soft brush guard (Single Source of Truth)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
STYLES_DIR = ROOT_DIR / "skills" / "brush-painter" / "styles"

DEFAULT_QA_PROFILE: dict[str, float] = {
    "min_dynamic_range": 75.0,
    "min_luma_std": 24.0,
    "min_dark_ratio": 0.03,
    "max_light_ratio": 0.75,
    "max_oversat_ratio": 0.12,
    "min_detail_score_copy": 58.0,
    "min_detail_score_original": 50.0,
}

_CACHE: dict[str, dict[str, Any]] | None = None


def load_style_configs(force_reload: bool = False) -> dict[str, dict[str, Any]]:
    """Scan `skills/brush-painter/styles/*/config.json` and return all style configs."""
    global _CACHE
    if _CACHE is not None and not force_reload:
        return _CACHE

    configs: dict[str, dict[str, Any]] = {}
    if STYLES_DIR.is_dir():
        for entry in sorted(STYLES_DIR.iterdir()):
            if not entry.is_dir():
                continue
            cfg_path = entry / "config.json"
            if not cfg_path.is_file():
                continue
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                name = str(data.get("name") or entry.name)
                data["name"] = name
                data["_dir"] = str(entry)
                guide_path = entry / "guide.md"
                if guide_path.is_file():
                    data["_guide_md"] = str(guide_path)
                configs[name] = data
            except Exception:
                continue
    _CACHE = configs
    return configs


def list_styles() -> list[str]:
    return list(load_style_configs().keys())


def get_style_config(style: str | None) -> dict[str, Any] | None:
    if not style:
        return None
    return load_style_configs().get(style)


def get_style_guide_path(style: str | None) -> Path | None:
    cfg = get_style_config(style)
    if not cfg:
        return None
    p = cfg.get("_guide_md")
    return Path(p) if p else None


def get_style_preset_compat(style: str) -> dict[str, Any] | None:
    """Return flattened preset dict compatible with MyPaintCanvas / CanvasProxy."""
    cfg = get_style_config(style)
    if not cfg:
        return None
    paper = cfg.get("paper", {})
    brushes = cfg.get("brushes", {})
    return {
        "name": cfg.get("name", style),
        "label": cfg.get("label", style),
        "bg_color": paper.get("bg_color", [244, 240, 232]),
        "paper_style": paper.get("paper_style", "canvas"),
        "grain": float(paper.get("grain", 0.35)),
        "allowed_brushes": list(brushes.get("allowed", [])),
        "fallback_brush": brushes.get("fallback", "smudge_paint"),
        "brush_limits": dict(brushes.get("limits", {})),
        "palette": dict(cfg.get("palette", {})),
        "guide_md": cfg.get("_guide_md"),
    }


def get_all_style_presets() -> dict[str, dict[str, Any]]:
    return {
        name: preset
        for name in list_styles()
        if (preset := get_style_preset_compat(name)) is not None
    }


def get_qa_profile(style: str | None) -> dict[str, float]:
    cfg = get_style_config(style)
    profile = dict(DEFAULT_QA_PROFILE)
    if cfg and isinstance(cfg.get("qa_profile"), dict):
        for k, v in cfg["qa_profile"].items():
            profile[str(k)] = float(v)
    return profile


def get_base_layers(style: str | None) -> list[dict[str, Any]]:
    """Return the style's base layer definitions (inserted between background and construction)."""
    cfg = get_style_config(style)
    if not cfg:
        return []
    raw = cfg.get("base_layers")
    if not isinstance(raw, list):
        return []
    layers: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict) and item.get("name"):
            layers.append({
                "name": str(item["name"]),
                "mix_mode": str(item.get("mix_mode", "normal")),
                "opacity": float(item.get("opacity", 1.0)),
                "clip": bool(item.get("clip", False)),
            })
    return layers


def resolve_style_brush(
    style: str | None,
    brush_type: str,
    size_px: float | None,
) -> tuple[str, float | None, str | None]:
    """Soft-guard brush_type and size_px against the active style's config.json.

    Returns (resolved_brush, resolved_size_px, warning_or_none).
    """
    cfg = get_style_config(style)
    if not cfg:
        return brush_type, size_px, None

    brushes_cfg = cfg.get("brushes", {})
    allowed = brushes_cfg.get("allowed")
    warnings: list[str] = []
    resolved = brush_type

    if isinstance(allowed, list) and allowed and brush_type not in allowed:
        fallback = str(brushes_cfg.get("fallback") or allowed[0])
        warnings.append(
            f"Style '{style}' disallows '{brush_type}'; auto-fallback to '{fallback}'. Allowed: {allowed}"
        )
        resolved = fallback

    limits = brushes_cfg.get("limits", {})
    if isinstance(limits, dict) and resolved in limits and size_px is not None:
        lim = limits[resolved]
        min_px = lim.get("min_px")
        max_px = lim.get("max_px")
        if min_px is not None and size_px < float(min_px):
            warnings.append(f"Clamped '{resolved}' size_px {size_px} -> {min_px} for '{style}'.")
            size_px = float(min_px)
        if max_px is not None and size_px > float(max_px):
            warnings.append(f"Clamped '{resolved}' size_px {size_px} -> {max_px} for '{style}'.")
            size_px = float(max_px)

    return resolved, size_px, ("; ".join(warnings) if warnings else None)


def get_engine_tuning(style: str | None, brush_type: str) -> dict[str, float]:
    """Return optional engine-level dab/hardness overrides from style config.json."""
    cfg = get_style_config(style)
    if not cfg:
        return {}
    tuning = cfg.get("brushes", {}).get("engine_tuning", {})
    if not isinstance(tuning, dict):
        return {}
    out: dict[str, float] = {}
    dabs_cfg = tuning.get("dabs_per_basic_radius")
    if isinstance(dabs_cfg, dict) and brush_type in dabs_cfg.get("brushes", []):
        if "min" in dabs_cfg:
            out["min_dabs_per_basic_radius"] = float(dabs_cfg["min"])
    hard_cfg = tuning.get("hardness")
    if isinstance(hard_cfg, dict) and brush_type in hard_cfg.get("brushes", []):
        if "max" in hard_cfg:
            out["max_hardness"] = float(hard_cfg["max"])
    return out
