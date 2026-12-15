"""MakeHuman / MPFB2 adapter with procedural CC0 rigged mannequin fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from anatomy.adapters.blender_runner import run_blender_script
from anatomy.schemas import CharacterSpec

PROBE_SCRIPT = Path(__file__).resolve().parent.parent.parent / "assets" / "anatomy" / "blender_scripts" / "probe_mpfb.py"


def probe_mpfb2(backend: str = "local") -> dict[str, Any]:
    """Check whether Blender has MPFB2 installed and compatible with the current Blender version."""
    if not PROBE_SCRIPT.exists():
        return {"available": False, "reason": "probe_mpfb.py not found"}
    res = run_blender_script(PROBE_SCRIPT, backend=backend, timeout=30.0)
    if res.ok and res.payload:
        return res.payload
    return {
        "available": False,
        "blender_ok": res.ok,
        "reason": res.stderr.strip() or "MPFB2 probe failed",
    }


def character_to_proportions(spec: CharacterSpec) -> dict[str, Any]:
    """Map semantic CharacterSpec into concrete anatomical ratios (meters & scale factors)."""
    height_m = max(1.20, min(2.20, float(spec.height_cm) / 100.0))
    scale_h = height_m / 1.75

    sex = spec.sex.lower()
    if sex == "female":
        shoulder_base = 0.88
        hip_base = 1.06
        waist_base = 0.86
        jaw_base = 0.88
    elif sex == "male":
        shoulder_base = 1.06
        hip_base = 0.94
        waist_base = 0.98
        jaw_base = 1.08
    else:
        shoulder_base = 1.0
        hip_base = 1.0
        waist_base = 0.94
        jaw_base = 1.0

    build_map = {"slim": 0.86, "medium": 1.0, "athletic": 1.08, "heavy": 1.24}
    build_scale = build_map.get(spec.build.lower(), 1.0)

    sh_map = {"narrow": 0.88, "medium": 1.0, "broad": 1.14}
    shoulder_scale = shoulder_base * sh_map.get(spec.shoulders.lower(), 1.0)

    jaw_map = {"oval": 0.90, "tapered": 0.85, "medium": 1.0, "square": 1.14}
    nose_map = {"button": 0.82, "straight": 1.0, "aquiline": 1.15, "broad": 1.18}
    brow_map = {"subtle": 0.85, "medium": 1.0, "prominent": 1.22}

    return {
        "height_m": round(height_m, 4),
        "height_scale": round(scale_h, 4),
        "shoulder_scale": round(shoulder_scale, 4),
        "hip_scale": round(hip_base * (0.95 + 0.05 * build_scale), 4),
        "waist_scale": round(waist_base * build_scale, 4),
        "limb_thickness": round(build_scale, 4),
        "head_scale": round(float(spec.head_scale), 4),
        "jaw_width_scale": round(jaw_base * jaw_map.get(spec.face.jaw.lower(), 1.0), 4),
        "nose_prominence": round(nose_map.get(spec.face.nose.lower(), 1.0), 4),
        "brow_prominence": round(brow_map.get(spec.face.brow_ridge.lower(), 1.0), 4),
    }
