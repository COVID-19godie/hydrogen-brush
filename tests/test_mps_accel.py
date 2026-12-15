"""Tests for Apple Silicon (MPS) acceleration and CPU parity."""

from __future__ import annotations

import numpy as np
import pytest

from engine.mps_accel import should_use_mps
from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_engine import light


def _has_mps() -> bool:
    try:
        import torch

        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except Exception:
        return False


def test_should_use_mps_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRUSH_MPS", "0")
    assert should_use_mps(4096, 4096, min_pixels=100) is False

    monkeypatch.setenv("BRUSH_MPS", "auto")
    assert should_use_mps(256, 256, min_pixels=1_000_000) is False


@pytest.mark.skipif(not _has_mps(), reason="Apple Silicon MPS not available")
def test_oil_light_mps_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(42)
    height = rng.uniform(0.0, 1.2, (512, 512)).astype(np.float32)
    fabric = rng.uniform(0.2, 0.8, (512, 512)).astype(np.float32)

    monkeypatch.setenv("BRUSH_MPS", "0")
    cpu_out = light(height, fabric, angle=-35.0, strength=0.36)

    monkeypatch.setenv("BRUSH_MPS", "1")
    mps_out = light(height, fabric, angle=-35.0, strength=0.36)

    assert cpu_out.shape == mps_out.shape
    assert float(np.max(np.abs(cpu_out - mps_out))) < 1e-5


@pytest.mark.skipif(not _has_mps(), reason="Apple Silicon MPS not available")
def test_impasto_mps_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def _run(mode: str) -> np.ndarray:
        monkeypatch.setenv("BRUSH_MPS", mode)
        c = MyPaintCanvas(512, 512)
        c.create_layer("paint")
        c.fill_shape("paint", shape="ellipse", x=0.5, y=0.5, w=0.6, h=0.5, color=[180, 95, 40])
        c.apply_impasto("paint", light_angle_deg=-45.0, strength=0.28)
        idx = c._find_idx("paint")
        return c._get_layer_rgba(c.layers[idx]).copy()

    cpu_rgba = _run("0")
    mps_rgba = _run("1")
    assert int(np.max(np.abs(cpu_rgba.astype(np.int16) - mps_rgba.astype(np.int16)))) <= 1


@pytest.mark.skipif(not _has_mps(), reason="Apple Silicon MPS not available")
def test_watercolor_bleed_mps_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def _run(mode: str) -> np.ndarray:
        monkeypatch.setenv("BRUSH_MPS", mode)
        c = MyPaintCanvas(512, 512)
        c.create_layer("wash")
        c.fill_shape("wash", shape="ellipse", x=0.5, y=0.5, w=0.56, h=0.44, color=[45, 110, 175])
        c.apply_watercolor_bleed("wash", edge_darken=0.35, bleed_px=1.5)
        idx = c._find_idx("wash")
        return c._get_layer_rgba(c.layers[idx]).copy()

    cpu_rgba = _run("0")
    mps_rgba = _run("1")
    assert int(np.max(np.abs(cpu_rgba.astype(np.int16) - mps_rgba.astype(np.int16)))) <= 1
