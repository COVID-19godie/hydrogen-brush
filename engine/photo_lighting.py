"""Photo Lighting Segmentation & Intrinsic Decomposition (Albedo + Shading + 4-Zone Notan).

Uses `compphoto/Intrinsic` (ACM TOG 2024) on Apple Silicon MPS when available,
with a fast multi-scale bilateral Retinex fallback.
"""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

_INTRINSIC_MODELS: Any = None
_INTRINSIC_STATUS: str = "unloaded"


def _get_intrinsic_models() -> tuple[Any | None, str]:
    global _INTRINSIC_MODELS, _INTRINSIC_STATUS
    if _INTRINSIC_STATUS == "ready":
        return _INTRINSIC_MODELS, "intrinsic_mps"
    if _INTRINSIC_STATUS == "unavailable":
        return None, "retinex_depth_fallback"
    try:
        from pathlib import Path
        import torch
        from intrinsic.pipeline import load_models

        ckpt_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
        # Only auto-load Intrinsic v2 if weights are already cached locally (avoids multi-GB blocking download)
        if not all((ckpt_dir / f"stage_{i}.pt").is_file() for i in range(5)):
            _INTRINSIC_STATUS = "unavailable"
            return None, "retinex_depth_fallback"

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _INTRINSIC_MODELS = load_models("v2", device=device)
        _INTRINSIC_STATUS = "ready"
        return _INTRINSIC_MODELS, f"intrinsic_{device}"
    except Exception:
        _INTRINSIC_STATUS = "unavailable"
        return None, "retinex_depth_fallback"


def _retinex_fallback(rgb_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast structure-aware bilateral Retinex + Depth Anything V2 decomposition."""
    f = np.clip(rgb_uint8.astype(np.float32) / 255.0, 1e-3, 1.0)
    lum = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    h, w = lum.shape
    # Edge-preserving bilateral illumination estimation prevents haloing across foreground/background
    ill_bilat = cv2.bilateralFilter(lum, d=15, sigmaColor=0.18, sigmaSpace=max(12.0, min(h, w) * 0.04))
    ill_broad = cv2.GaussianBlur(lum, (0, 0), sigmaX=max(16.0, min(h, w) * 0.06))
    shading_l = np.clip(0.65 * ill_bilat + 0.35 * ill_broad, 0.08, 1.0)

    # Gently modulate illumination with Depth Anything V2 if available so foreground/face planes separate cleanly
    try:
        from .lighting import _ESTIMATOR

        est = _ESTIMATOR.estimate_from_image(rgb_uint8, model_name="depth_anything_v2_vits")
        if est is not None:
            _, _, _, depth01, _ = est
            shading_l = np.clip(0.82 * shading_l + 0.18 * (0.35 + 0.65 * depth01), 0.08, 1.0)
    except Exception:
        pass

    albedo = np.clip(f / shading_l[..., None] * 0.72, 0.0, 1.0)
    shading_rgb = np.repeat(shading_l[..., None], 3, axis=-1)
    return (albedo * 255.0).astype(np.uint8), (shading_rgb * 255.0).astype(np.uint8)


def decompose_photo_lighting(rgb_uint8: np.ndarray) -> dict[str, Any]:
    """Decompose a photo into Albedo, Shading, and 4 paintable Notan value-zone masks.

    Returns:
      - albedo_rgb: uint8 (H, W, 3)
      - shading_rgb: uint8 (H, W, 3)
      - notan_rgb: uint8 (H, W, 3) 4-tone value simplification
      - zones: dict[str, np.ndarray] with float32 (H, W) masks for
               'highlight_zone', 'light_zone', 'mid_zone', 'shadow_zone'
      - backend: str
    """
    h, w = rgb_uint8.shape[:2]
    models, backend = _get_intrinsic_models()

    if models is not None:
        try:
            import torch
            from intrinsic.pipeline import run_pipeline

            img_f = rgb_uint8.astype(np.float32) / 255.0
            res = run_pipeline(models, img_f, device="mps" if torch.backends.mps.is_available() else "cpu")
            # compphoto/Intrinsic returns 'hr_alb' (high-res albedo) and 'dif_shd' / 'gry_shd'
            alb = res.get("hr_alb", res.get("albedo"))
            shd = res.get("dif_shd", res.get("gry_shd", res.get("shading")))
            if alb is None or shd is None:
                raise RuntimeError("Unexpected keys from intrinsic.run_pipeline")
            alb = np.clip(alb, 0.0, 1.0)
            if shd.ndim == 2:
                shd = np.repeat(shd[..., None], 3, axis=-1)
            # Normalize shading into displayable 0..1 range
            shd_max = max(1.0, float(np.percentile(shd, 99)))
            shd = np.clip(shd / shd_max, 0.0, 1.0)
            albedo_rgb = cv2.resize((alb * 255.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            shading_rgb = cv2.resize((shd * 255.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            albedo_rgb, shading_rgb = _retinex_fallback(rgb_uint8)
            backend = "retinex_fallback"
    else:
        albedo_rgb, shading_rgb = _retinex_fallback(rgb_uint8)

    # Compute smooth luminance of shading for clean Notan 4-zone masks
    sh_f = shading_rgb.astype(np.float32) / 255.0
    sh_lum = 0.299 * sh_f[:, :, 0] + 0.587 * sh_f[:, :, 1] + 0.114 * sh_f[:, :, 2]
    sh_smooth = cv2.bilateralFilter(sh_lum, d=9, sigmaColor=0.12, sigmaSpace=max(5.0, min(h, w) * 0.015))

    q25, q55, q88 = np.percentile(sh_smooth, [25, 55, 88])
    # Ensure non-degenerate thresholds
    q55 = max(q55, q25 + 0.04)
    q88 = max(q88, q55 + 0.04)

    shadow_raw = (sh_smooth <= q25).astype(np.float32)
    mid_raw = ((sh_smooth > q25) & (sh_smooth <= q55)).astype(np.float32)
    light_raw = ((sh_smooth > q55) & (sh_smooth <= q88)).astype(np.float32)
    hl_raw = (sh_smooth > q88).astype(np.float32)

    # Light feathering so brush strokes blend smoothly across zone boundaries
    k = max(3, int(round(min(h, w) * 0.006)) | 1)
    zones = {
        "shadow_zone": cv2.GaussianBlur(shadow_raw, (k, k), sigmaX=1.5),
        "mid_zone": cv2.GaussianBlur(mid_raw, (k, k), sigmaX=1.5),
        "light_zone": cv2.GaussianBlur(light_raw, (k, k), sigmaX=1.5),
        "highlight_zone": cv2.GaussianBlur(hl_raw, (k, k), sigmaX=1.5),
    }

    # Build 4-tone Notan visualization (dark slate, mid gray, warm cream, bright white)
    notan = np.zeros((h, w, 3), dtype=np.uint8)
    notan[sh_smooth <= q25] = [42, 46, 58]
    notan[(sh_smooth > q25) & (sh_smooth <= q55)] = [118, 122, 134]
    notan[(sh_smooth > q55) & (sh_smooth <= q88)] = [206, 202, 194]
    notan[sh_smooth > q88] = [250, 248, 242]

    return {
        "albedo_rgb": albedo_rgb,
        "shading_rgb": shading_rgb,
        "notan_rgb": notan,
        "zones": zones,
        "backend": backend,
        "thresholds": [round(float(q25), 3), round(float(q55), 3), round(float(q88), 3)],
    }
