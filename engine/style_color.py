"""Deterministic color transfer, palette quantization, and monochrome ink mapping."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def hex_to_rgb(c: str | list[int] | tuple[int, ...]) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or [R, G, B] into clamped integer RGB tuple."""
    if isinstance(c, str):
        s = c.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) >= 6:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        return (0, 0, 0)
    return (
        max(0, min(255, int(c[0]))),
        max(0, min(255, int(c[1]))),
        max(0, min(255, int(c[2]))),
    )


def rgb_to_hex(rgb: tuple[int, int, int] | list[int]) -> str:
    """Format RGB tuple as uppercase '#RRGGBB'."""
    return f"#{max(0, min(255, int(rgb[0]))):02X}{max(0, min(255, int(rgb[1]))):02X}{max(0, min(255, int(rgb[2]))):02X}"


def compute_lab_stats(rgb_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel OpenCV Lab mean and std (shape (3,)) for an RGB uint8 image."""
    lab = cv2.cvtColor(rgb_img[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    mean = lab.reshape(-1, 3).mean(axis=0)
    std = np.maximum(1.0, lab.reshape(-1, 3).std(axis=0))
    return mean, std


def _rgb_array_to_lab(rgb_arr: np.ndarray) -> np.ndarray:
    """Convert (N, 3) uint8 RGB array to (N, 3) float32 OpenCV Lab."""
    if len(rgb_arr) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    img = rgb_arr.reshape(-1, 1, 3).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def _lab_array_to_rgb(lab_arr: np.ndarray) -> np.ndarray:
    """Convert (N, 3) float32 OpenCV Lab array to (N, 3) uint8 RGB."""
    if len(lab_arr) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    clipped = np.clip(np.rint(lab_arr), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(clipped, cv2.COLOR_LAB2RGB).reshape(-1, 3)


class ColorMapper:
    """Stateful deterministic color mapper configured from content stats and `style['color']`."""

    def __init__(self, content_rgb: np.ndarray, color_cfg: dict[str, Any]) -> None:
        self.cfg = color_cfg
        self.method = str(color_cfg.get("method", "none"))
        self.strength = float(color_cfg.get("strength", 0.65))
        self.saturation = float(color_cfg.get("saturation", 1.0))
        self.contrast = float(color_cfg.get("contrast", 1.0))
        self.levels = int(color_cfg.get("levels", 0))
        self.warmth = float(color_cfg.get("warmth", 0.0))

        self.src_mean, self.src_std = compute_lab_stats(content_rgb)
        lab_target = color_cfg.get("lab_target")
        if lab_target:
            self.tgt_mean = np.asarray(lab_target["mean"], dtype=np.float32)
            self.tgt_std = np.maximum(1.0, np.asarray(lab_target["std"], dtype=np.float32))
        else:
            self.tgt_mean = self.src_mean.copy()
            self.tgt_std = self.src_std.copy()

        pal_hex = color_cfg.get("palette") or []
        self.palette_rgb = np.asarray([hex_to_rgb(c) for c in pal_hex], dtype=np.uint8) if pal_hex else np.zeros((0, 3), dtype=np.uint8)
        self.palette_lab = _rgb_array_to_lab(self.palette_rgb)

    def map_rgb_batch(self, rgb_arr: np.ndarray) -> np.ndarray:
        """Map (N, 3) uint8 RGB colors according to the configured style color rules."""
        if len(rgb_arr) == 0:
            return rgb_arr.copy()
        lab = _rgb_array_to_lab(rgb_arr)

        if self.method == "lab_stats":
            transferred = (lab - self.src_mean) * (self.tgt_std / self.src_std) + self.tgt_mean
            lab = (1.0 - self.strength) * lab + self.strength * transferred
        elif self.method == "monochrome":
            # Keep luminance contrast, collapse chroma toward target tint or neutral warm-ink gray
            l_norm = (lab[:, 0] - self.src_mean[0]) * self.contrast + self.tgt_mean[0]
            lab[:, 0] = np.clip(l_norm, 0.0, 255.0)
            target_a = self.tgt_mean[1] if self.cfg.get("lab_target") else 128.0
            target_b = self.tgt_mean[2] if self.cfg.get("lab_target") else 128.0
            lab[:, 1] = (1.0 - self.strength) * lab[:, 1] + self.strength * target_a
            lab[:, 2] = (1.0 - self.strength) * lab[:, 2] + self.strength * target_b

        if self.method != "monochrome":
            if abs(self.contrast - 1.0) > 1e-4:
                lab[:, 0] = np.clip((lab[:, 0] - 128.0) * self.contrast + 128.0, 0.0, 255.0)
            if abs(self.saturation - 1.0) > 1e-4:
                lab[:, 1] = np.clip(128.0 + (lab[:, 1] - 128.0) * self.saturation, 0.0, 255.0)
                lab[:, 2] = np.clip(128.0 + (lab[:, 2] - 128.0) * self.saturation, 0.0, 255.0)

        if abs(self.warmth) > 1e-4:
            lab[:, 1] = np.clip(lab[:, 1] + self.warmth * 12.0, 0.0, 255.0)
            lab[:, 2] = np.clip(lab[:, 2] + self.warmth * 22.0, 0.0, 255.0)

        if self.levels >= 2:
            step = 255.0 / float(self.levels - 1)
            q_l = np.round(lab[:, 0] / step) * step
            lab[:, 0] = (1.0 - 0.85 * self.strength) * lab[:, 0] + (0.85 * self.strength) * q_l

        if self.method == "palette_quant" and len(self.palette_lab) > 0:
            # Nearest palette entry in weighted Lab space (L weighted 0.75 to preserve hue matching)
            weights = np.asarray([0.75, 1.0, 1.0], dtype=np.float32)
            diff = (lab[:, None, :] - self.palette_lab[None, :, :]) * weights[None, None, :]
            dist2 = np.sum(diff * diff, axis=2)
            nearest = self.palette_lab[np.argmin(dist2, axis=1)]
            lab = (1.0 - self.strength) * lab + self.strength * nearest

        return _lab_array_to_rgb(lab)

    def map_hex(self, c: str | list[int] | tuple[int, ...]) -> str:
        """Map a single color value to a transformed '#RRGGBB' hex string."""
        rgb = np.asarray([hex_to_rgb(c)], dtype=np.uint8)
        mapped = self.map_rgb_batch(rgb)[0]
        return rgb_to_hex(tuple(int(x) for x in mapped))
