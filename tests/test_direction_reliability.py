"""VISION-001: Direction field reliability, contour vs texture separation, and failure cases."""

from __future__ import annotations

import numpy as np

from engine.techniques.direction import mismatch, orientation, reliability_map


def test_low_texture_flagged_as_low_coherence() -> None:
    flat = np.full((96, 96, 3), 128, dtype=np.uint8)
    res = reliability_map(flat)
    assert res["low_coherence_mask"].all()
    assert res["low_texture_mask"].all()
    assert not res["conflict_mask"].any()
    assert not res["contour_mask"].any()
    assert not res["texture_mask"].any()


def test_parallel_texture_separated_from_strong_contour() -> None:
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = (128 + 60 * np.sin(2 * np.pi * xx / 8.0)).clip(0, 255).astype(np.uint8)
    tex = np.repeat(stripes[:, :, None], 3, axis=2)

    edge = np.full((h, w, 3), 40, dtype=np.uint8)
    edge[:, 64:] = 220

    res_tex = reliability_map(tex)
    res_edge = reliability_map(edge)

    # Interior of parallel texture should be coherent local texture, not contour.
    interior = np.s_[16:112, 16:112]
    assert res_tex["texture_mask"][interior].mean() > 0.90
    assert res_tex["contour_mask"][interior].mean() < 0.05

    # Strong step edge should trigger contour_mask along the boundary.
    assert res_edge["contour_mask"][16:112, 60:68].mean() > 0.75
    assert res_edge["coherence"][64, 64] > 0.95


def test_cross_hatching_flagged_as_conflict_low_coherence() -> None:
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    cross_v = (128 + 60 * np.sin(2 * np.pi * xx / 8.0) + 60 * np.sin(2 * np.pi * yy / 8.0)).clip(0, 255).astype(np.uint8)
    cross = np.repeat(cross_v[:, :, None], 3, axis=2)

    res = reliability_map(cross)
    interior = np.s_[20:108, 20:108]
    # High gradient energy, yet low directional coherence -> conflict_mask.
    assert res["energy"][interior].mean() > 500.0
    assert res["low_coherence_mask"][interior].mean() > 0.70
    assert res["conflict_mask"][interior].mean() > 0.70


def test_known_failure_cases_soft_contour_and_corner_junction() -> None:
    h, w = 128, 128
    # Failure case 1: soft low-contrast contour (step 120 -> 132) misses contour_mask.
    soft_edge = np.full((h, w, 3), 120, dtype=np.uint8)
    soft_edge[:, 64:] = 132
    res_soft = reliability_map(soft_edge)
    assert not res_soft["contour_mask"].any()
    assert res_soft["coherence"][64, 64] > 0.7

    # Failure case 2: 90-degree corner apex loses coherence inside (11, 11) window.
    corner = np.full((h, w, 3), 40, dtype=np.uint8)
    corner[:64, :64] = 220
    res_corner = reliability_map(corner)
    assert res_corner["conflict_mask"][64, 64]
    assert res_corner["coherence"][64, 64] < 0.35


def test_orientation_and_mismatch_backward_compatible() -> None:
    img = np.full((64, 64, 3), 50, dtype=np.uint8)
    img[:, 32:] = 200
    c2, s2 = orientation(img)
    res = reliability_map(img)
    np.testing.assert_allclose(res["orientation"][0], c2, atol=1e-6)
    np.testing.assert_allclose(res["orientation"][1], s2, atol=1e-6)
    err = mismatch((c2, s2), res["orientation"])
    assert float(err.max()) < 1e-6
