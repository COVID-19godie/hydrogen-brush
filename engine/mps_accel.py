"""Optional Apple Silicon (PyTorch MPS) acceleration for full-canvas oil/effects ops.

Small per-dab brush updates stay on CPU (NumPy/OpenCV) because Metal kernel
dispatch overhead outweighs compute on tiny ROIs. Whole-canvas operations at
1K-4K resolutions (`oil_engine.light`, `apply_impasto`, `apply_watercolor_bleed`)
offload to MPS when available and beneficial, with transparent CPU fallback.

Control via ``BRUSH_MPS``:
  - ``auto`` (default): use MPS when available and ``H * W >= min_pixels``
  - ``0`` / ``false`` / ``off``: force CPU path
  - ``1`` / ``force``: force MPS whenever available (useful for testing)
"""

from __future__ import annotations

import math
import os
from typing import Any

import cv2
import numpy as np

_TORCH: Any = None
_MPS_READY: bool | None = None
_MPS_DEVICE: Any = None
_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}


def _init_mps() -> bool:
    global _TORCH, _MPS_READY, _MPS_DEVICE
    if _MPS_READY is not None:
        return _MPS_READY
    try:
        import torch  # noqa: WPS433

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            _TORCH = torch
            _MPS_DEVICE = torch.device("mps")
            _MPS_READY = True
            return True
    except Exception:
        pass
    _MPS_READY = False
    return False


def should_use_mps(h: int, w: int, min_pixels: int = 1_000_000) -> bool:
    """Return True if M1 MPS should be used for a canvas of size (h, w)."""
    mode = os.environ.get("BRUSH_MPS", "auto").strip().lower()
    if mode in ("0", "false", "off", "no"):
        return False
    if not _init_mps():
        return False
    if mode in ("1", "true", "on", "force"):
        return True
    return (h * w) >= min_pixels


def _gaussian_1d(ksize: int, sigma: float):
    key = ("gauss", ksize, float(sigma))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    k = cv2.getGaussianKernel(ksize, sigma).astype(np.float32).ravel()
    t = _TORCH.from_numpy(k).to(_MPS_DEVICE)
    _KERNEL_CACHE[key] = t
    return t


def _sobel_1d(dx: int, dy: int, ksize: int, scale: float = 1.0):
    key = ("sobel", dx, dy, ksize, float(scale))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    kx, ky = cv2.getDerivKernels(dx, dy, ksize, normalize=False)
    kx_arr = kx.astype(np.float32).ravel() * (scale if dx else 1.0)
    ky_arr = ky.astype(np.float32).ravel() * (scale if dy else 1.0)
    pair = (_TORCH.from_numpy(kx_arr).to(_MPS_DEVICE), _TORCH.from_numpy(ky_arr).to(_MPS_DEVICE))
    _KERNEL_CACHE[key] = pair
    return pair


def _conv_sep_reflect(t, kx, ky):
    F = _TORCH.nn.functional
    c = t.shape[1]
    px = kx.shape[0] // 2
    py = ky.shape[0] // 2
    out = F.pad(t, (px, px, py, py), mode="reflect")
    wx = kx.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    wy = ky.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    return F.conv2d(F.conv2d(out, wx, groups=c), wy, groups=c)


def oil_light_mps(
    height: np.ndarray,
    fabric: np.ndarray,
    angle: float = -45.0,
    strength: float = 0.32,
) -> np.ndarray:
    """MPS implementation of ``oil_engine.light``."""
    torch = _TORCH
    dev = _MPS_DEVICE
    h_t = torch.from_numpy(np.ascontiguousarray(height, dtype=np.float32)).to(dev).unsqueeze(0).unsqueeze(0)
    f_t = torch.from_numpy(np.ascontiguousarray(fabric, dtype=np.float32)).to(dev).unsqueeze(0).unsqueeze(0)

    surface = h_t + 0.32 * (f_t - 0.5) * torch.exp(-h_t * 2.0)
    gk5 = _gaussian_1d(5, 0.78)
    smooth = _conv_sep_reflect(surface, gk5, gk5)
    sx_x, sx_y = _sobel_1d(1, 0, 3, scale=0.125)
    sy_x, sy_y = _sobel_1d(0, 1, 3, scale=0.125)
    gx = _conv_sep_reflect(smooth, sx_x, sx_y)
    gy = _conv_sep_reflect(smooth, sy_x, sy_y)

    az = math.radians(angle)
    slope = (math.cos(az) * gx + math.sin(az) * gy) / torch.sqrt(1.0 + gx * gx + gy * gy)
    out = -strength * slope * torch.clamp(h_t * 10.0, max=1.0)
    return out.squeeze(0).permute(1, 2, 0).cpu().numpy()


def impasto_mps(
    rgba: np.ndarray,
    light_angle_deg: float = -45.0,
    strength: float = 0.22,
) -> np.ndarray:
    """MPS implementation of ``EffectsMixin.apply_impasto`` RGB/RGBA update."""
    torch = _TORCH
    dev = _MPS_DEVICE
    t = torch.from_numpy(np.ascontiguousarray(rgba)).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    rgb = t[:, :3]
    alpha = t[:, 3:4]
    lum = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

    gk9 = _gaussian_1d(9, 2.2)
    height_map = _conv_sep_reflect(alpha * (0.35 + 0.65 * lum), gk9, gk9)
    sx5_x, sx5_y = _sobel_1d(1, 0, 5)
    sy5_x, sy5_y = _sobel_1d(0, 1, 5)
    gx = _conv_sep_reflect(height_map, sx5_x, sx5_y)
    gy = _conv_sep_reflect(height_map, sy5_x, sy5_y)

    rad = math.radians(light_angle_deg)
    lx, ly, lz = math.cos(rad), math.sin(rad), 0.75
    nz = 0.55
    norm = torch.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    ndotl = (-gx / norm) * lx + (-gy / norm) * ly + (nz / norm) * lz

    hi = torch.clamp(ndotl - 0.58, 0.0, 0.42) * (strength * 1.15) * alpha
    sh = torch.clamp(0.45 - ndotl, 0.0, 0.45) * (strength * 0.30) * alpha

    tint_key = ("impasto_tint",)
    tint = _KERNEL_CACHE.get(tint_key)
    if tint is None:
        tint = torch.tensor([1.0, 0.96, 0.88], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        _KERNEL_CACHE[tint_key] = tint

    out_rgb = torch.clamp(rgb + hi * tint - sh, 0.0, 1.0)
    out_u8 = torch.cat([(out_rgb * 255.0).to(torch.uint8), t[:, 3:4].mul(255.0).to(torch.uint8)], dim=1)
    return out_u8.squeeze(0).permute(1, 2, 0).cpu().numpy()


def watercolor_bleed_mps(
    rgba: np.ndarray,
    low_noise: np.ndarray,
    edge_darken: float = 0.35,
    bleed_px: float = 1.5,
    grain_map: np.ndarray | None = None,
) -> np.ndarray:
    """MPS implementation of ``EffectsMixin.apply_watercolor_bleed``."""
    torch = _TORCH
    dev = _MPS_DEVICE
    t = torch.from_numpy(np.ascontiguousarray(rgba)).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    rgb = t[:, :3]
    alpha = t[:, 3:4]
    noise_t = torch.from_numpy(np.ascontiguousarray(low_noise, dtype=np.float32)).to(dev).unsqueeze(0).unsqueeze(0)

    k = max(3, int(round(bleed_px * 2.0)) | 1)
    gk = _gaussian_1d(k, float(bleed_px))
    soft_a = _conv_sep_reflect(alpha, gk, gk)
    soft_rgb = _conv_sep_reflect(rgb * alpha, gk, gk) / torch.clamp(soft_a, min=1e-5)

    edge = torch.clamp((alpha - soft_a) * 2.4 * noise_t, 0.0, 1.0)
    gran = (noise_t - 1.0) * 0.08 * soft_a
    dark_rgb = torch.clamp(soft_rgb * (1.0 - edge * edge_darken) + gran, 0.0, 1.0)

    if grain_map is not None:
        g_arr = np.ascontiguousarray(grain_map, dtype=np.float32)
        if g_arr.ndim == 2:
            g_arr = g_arr[:, :, None]
        g_t = torch.from_numpy(g_arr).to(dev).permute(2, 0, 1).unsqueeze(0)
        dark_rgb = torch.clamp(dark_rgb + g_t * (0.045 * soft_a), 0.0, 1.0)

    out_rgb_u8 = torch.clamp(dark_rgb * 255.0, 0.0, 255.0).to(torch.uint8)
    out_a_u8 = torch.clamp(soft_a * torch.clamp(0.88 + 0.14 * noise_t, 0.0, 1.05) * 255.0, 0.0, 255.0).to(torch.uint8)
    out_u8 = torch.cat([out_rgb_u8, out_a_u8], dim=1)
    return out_u8.squeeze(0).permute(1, 2, 0).cpu().numpy()
