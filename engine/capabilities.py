"""Runtime probe of optional capabilities (no heavy imports: uses find_spec / filesystem only)."""

from __future__ import annotations

import importlib.util
import shutil
from typing import Any

from engine.mypaint_canvas import BRUSH_ROOT, LIBMYPAINT_PATH, SO_PATH


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def probe() -> dict[str, Any]:
    core = {
        "libmypaint": LIBMYPAINT_PATH.exists(),
        "mypaint_brushes": BRUSH_ROOT.exists(),
        "bridge_so": SO_PATH.exists(),
        "opencv": _has("cv2"),
        "scikit_image": _has("skimage"),
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }
    optional = {
        "vision": {  # extra: vision
            "sam2": _has("sam2"),
            "torch": _has("torch"),
            "onnxruntime": _has("onnxruntime"),
            "huggingface_hub": _has("huggingface_hub"),
            "transformers": _has("transformers"),
        },
        "gemini": {"google_genai": _has("google.genai")},  # extra: gemini
        "video": {"playwright": _has("playwright")},  # extra: video
    }
    features = {
        "paint_and_ora": all(core[k] for k in ("libmypaint", "mypaint_brushes", "bridge_so")),
        "lineart_diagnostics": core["opencv"] and core["scikit_image"],
        "timelapse_mp4": core["ffmpeg"],
        "ai_region_segmentation": optional["vision"]["sam2"] and optional["vision"]["torch"],
        "fg_matte_birefnet": optional["vision"]["transformers"] and optional["vision"]["torch"],
        "trapped_ball_and_color_regions": core["opencv"] and core["scikit_image"],
        "fastsam_fallback_and_pt_pipeline": optional["vision"]["onnxruntime"],
        "legacy_gemini_painter": optional["gemini"]["google_genai"],
        "legacy_klecks_painter": optional["video"]["playwright"],
    }
    missing = [k for k in ("libmypaint", "mypaint_brushes", "bridge_so", "opencv", "scikit_image") if not core[k]]
    return {"core": core, "optional": optional, "features": features, "core_missing": missing}
