"""BRUSH-001: Controlled measurement of wet-pickup volume deviation, stability, and rollback."""

from __future__ import annotations

import numpy as np
import pytest

from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_dynamics import displace
from engine.oil_pigment import absorption, reflectance, sample_film, wet_contact


def _run_cross_scenario(dry: bool, pickup: float, push: float) -> dict[str, object]:
    c = MyPaintCanvas(200, 120, grain=0)
    try:
        c.create_layer("paint")
        c.draw_brush_strokes(
            "paint",
            "detail",
            "oil_impasto",
            [
                dict(
                    points=[[0.32, 0.15, 0.95], [0.32, 0.85, 0.95]],
                    size_px=24,
                    color=[245, 200, 20],
                    wetness=1.0,
                    organic=0,
                    seed=8,
                )
            ],
            capture_every=0,
        )
        if dry:
            c.dry_oil("paint")

        oil_before = c.layers[c._find_idx("paint")].oil.copy()
        vol_before = float(oil_before[:, :, 0].sum(dtype=np.float64))
        moist_before = float((oil_before[:, :, 0] * oil_before[:, :, 1]).sum(dtype=np.float64))
        ov_before = float(oil_before[45:75, 50:80, 0].sum(dtype=np.float64))

        c.draw_brush_strokes(
            "paint",
            "detail",
            "oil_impasto",
            [
                dict(
                    points=[[0.08, 0.50, 0.95], [0.90, 0.50, 0.95]],
                    size_px=24,
                    color=[25, 60, 200],
                    wetness=0.8,
                    pickup=pickup,
                    push=push,
                    organic=0,
                    seed=9,
                )
            ],
            capture_every=0,
        )

        oil_after = c.layers[c._find_idx("paint")].oil.copy()
        vol_after = float(oil_after[:, :, 0].sum(dtype=np.float64))
        moist_after = float((oil_after[:, :, 0] * oil_after[:, :, 1]).sum(dtype=np.float64))
        ov_after = float(oil_after[45:75, 50:80, 0].sum(dtype=np.float64))
        trailing_rgb = np.asarray(c.render(relief=False))[60, 120].astype(np.int32)

        return {
            "delta_vol": vol_after - vol_before,
            "delta_moist": moist_after - moist_before,
            "ov_delta": ov_after - ov_before,
            "trailing_rgb": trailing_rgb,
            "oil_after": oil_after,
        }
    finally:
        c.close()


def test_wet_pickup_volume_deviation_controlled() -> None:
    """Measure before/after volume under pickup=0 vs pickup=1 and push=0 vs push=0.5."""
    p0 = _run_cross_scenario(dry=False, pickup=0.0, push=0.0)
    p1 = _run_cross_scenario(dry=False, pickup=1.0, push=0.0)
    p1_dry = _run_cross_scenario(dry=True, pickup=1.0, push=0.0)
    p0_push = _run_cross_scenario(dry=False, pickup=0.0, push=0.5)
    p1_push = _run_cross_scenario(dry=False, pickup=1.0, push=0.5)

    # Current oil_pigment pickup transfers color only without deducting substrate volume.
    assert p1["delta_vol"] == pytest.approx(p0["delta_vol"], abs=1e-6)
    assert p1["delta_moist"] == pytest.approx(p0["delta_moist"], abs=1e-6)
    assert p1_push["delta_vol"] == pytest.approx(p0_push["delta_vol"], abs=1e-6)
    assert p1_push["delta_vol"] == pytest.approx(p0["delta_vol"], rel=1e-6)

    # Confirm pickup actually altered downstream pigment color on wet substrate.
    assert not np.array_equal(p1["trailing_rgb"], p0["trailing_rgb"])
    assert not np.array_equal(p1["trailing_rgb"], p1_dry["trailing_rgb"])

    # Confirm push redistributed volume out of the overlap zone while conserving total volume.
    assert p1_push["ov_delta"] < p1["ov_delta"]


def test_displace_multi_pass_volume_and_moisture_stability() -> None:
    """50 consecutive wet-film displacements conserve total volume and moisture without NaN/Inf."""
    rng = np.random.default_rng(123)
    h = rng.uniform(0.0, 2.0, (48, 64)).astype(np.float32)
    m = rng.uniform(0.0, 1.0, (48, 64)).astype(np.float32)
    rgba = rng.integers(0, 256, (48, 64, 4), dtype=np.uint8)
    vol0 = float(h.sum(dtype=np.float64))
    moist0 = float((h * m).sum(dtype=np.float64))

    for _ in range(50):
        force = rng.uniform(0.0, 1.0, (48, 64)).astype(np.float32)
        motion = rng.uniform(-6.0, 6.0, (48, 64, 2)).astype(np.float32)
        displace(rgba, h, m, force, motion, None)

    vol50 = float(h.sum(dtype=np.float64))
    moist50 = float((h * m).sum(dtype=np.float64))

    assert np.isfinite(h).all() and np.isfinite(m).all()
    assert h.min() >= 0.0
    assert m.min() >= 0.0 and m.max() <= 1.0
    assert abs(vol50 - vol0) / vol0 < 1e-6
    assert abs(moist50 - moist0) / moist0 < 1e-6


def test_displace_and_pigment_boundary_stability() -> None:
    """Verify ultra-thin films and extreme RGB/contact values remain finite and bounded."""
    h = np.full((16, 16), 1e-11, dtype=np.float32)
    m = np.ones((16, 16), dtype=np.float32)
    rgba = np.full((16, 16, 4), 128, dtype=np.uint8)
    force = np.ones((16, 16), dtype=np.float32)
    motion = np.ones((16, 16, 2), dtype=np.float32) * 1.5
    v0 = float(h.sum(dtype=np.float64))
    displace(rgba, h, m, force, motion, None)
    v1 = float(h.sum(dtype=np.float64))
    assert np.isfinite(h).all() and np.isfinite(m).all()
    assert abs(v1 - v0) / v0 < 1e-5

    # Pigment extreme values: pure black & pure white, zero contact/height
    ks = absorption(np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8))
    assert np.isfinite(ks).all()
    rgb_back = reflectance(ks)
    assert np.isfinite(rgb_back).all() and rgb_back.min() >= 0.0 and rgb_back.max() <= 255.0

    frac, pig = sample_film(
        np.zeros((4, 4, 4), dtype=np.uint8),
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((4, 4), dtype=np.float32),
        np.ones((4, 4), dtype=np.float32),
    )
    assert frac == 0.0 and pig is None

    src = np.array([[10.0, 20.0, 30.0], [250.0, 250.0, 250.0]], dtype=np.float32)
    dst = np.array([[200, 100, 50, 255], [0, 0, 0, 0]], dtype=np.uint8)
    out = wet_contact(
        src,
        dst,
        np.array([0.5, 0.0], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.2, 0.2], dtype=np.float32),
        pickup=1.0,
    )
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 255.0


def test_pickup_push_undo_and_ora_rollback(tmp_path) -> None:
    """Undo and ORA roundtrip restore exact oil height/moisture and rendered pixels."""
    c = MyPaintCanvas(160, 100, grain=0)
    try:
        c.create_layer("paint")
        c.draw_brush_strokes(
            "paint",
            "detail",
            "oil_impasto",
            [dict(points=[[0.3, 0.2, 0.9], [0.3, 0.8, 0.9]], size_px=22, color=[240, 180, 30], wetness=1.0, seed=1)],
            capture_every=0,
        )
        oil_base = c.layers[c._find_idx("paint")].oil.copy()
        render_base = np.asarray(c.render()).copy()

        c.draw_brush_strokes(
            "paint",
            "detail",
            "oil_impasto",
            [dict(points=[[0.1, 0.5, 0.9], [0.9, 0.5, 0.9]], size_px=22, color=[30, 80, 200], wetness=0.9, pickup=1.0, push=0.5, seed=2)],
            capture_every=0,
        )
        oil_after = c.layers[c._find_idx("paint")].oil.copy()
        assert not np.array_equal(oil_after, oil_base)

        ora_path = tmp_path / "pickup_push.ora"
        c.export_ora(ora_path)
        reloaded = MyPaintCanvas.from_ora(ora_path)
        try:
            np.testing.assert_array_equal(reloaded.layers[reloaded._find_idx("paint")].oil, oil_after)
        finally:
            reloaded.close()

        c.undo()
        np.testing.assert_array_equal(c.layers[c._find_idx("paint")].oil, oil_base)
        np.testing.assert_array_equal(np.asarray(c.render()), render_base)
    finally:
        c.close()
