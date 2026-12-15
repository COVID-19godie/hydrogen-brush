import numpy as np
import pytest

from engine.techniques.planners.candidates import compare, generate


def _curved_scene(size: int = 96):
    yy, xx = np.mgrid[0:size, 0:size]
    # Smooth curved ridge so curvature > 0 bends along the contour.
    ridge = np.exp(-((yy - (size * 0.5 + 14.0 * np.sin(xx / 18.0))) ** 2) / 36.0)
    ref = np.zeros((size, size, 3), dtype=np.uint8)
    ref[..., 0] = np.clip(60 + 130 * ridge, 0, 255).astype(np.uint8)
    ref[..., 1] = np.clip(80 + 90 * ridge, 0, 255).astype(np.uint8)
    ref[..., 2] = np.clip(110 + 40 * ridge, 0, 255).astype(np.uint8)
    current = np.clip(ref.astype(np.int16) - 35, 0, 255).astype(np.uint8)
    mask = np.zeros((size, size), dtype=bool)
    mask[8:size - 8, 8:size - 8] = True
    return ref, current, mask


def test_same_seed_is_reproducible():
    ref, current, mask = _curved_scene()
    c1 = generate(ref, current, mask, budget=12, seed=42)
    c2 = generate(ref, current, mask, budget=12, seed=42)
    c3 = generate(ref, current, mask, budget=12, seed=43)
    assert c1 == c2
    assert c1 != c3


def test_varies_curvature_length_direction_and_load():
    ref, current, mask = _curved_scene()
    cands = generate(ref, current, mask, budget=12, seed=7)
    by_name = {c["name"]: c for c in cands}

    straight = by_name["straight_long_medium"]
    curved = by_name["curved_long_heavy"]
    light = by_name["curved_medium_light"]
    cross = by_name["cross_short_medium"]

    assert curved["metrics"]["mean_curvature"] >= straight["metrics"]["mean_curvature"]
    assert curved["metrics"]["mean_length_px"] > cross["metrics"]["mean_length_px"]
    assert curved["metrics"]["mean_load"] > light["metrics"]["mean_load"]
    assert curved["metrics"]["mean_opacity"] > light["metrics"]["mean_opacity"]
    assert cross["params"]["angle_offset"] != straight["params"]["angle_offset"]


def test_all_strokes_executable_and_no_stamp_dots():
    ref, current, mask = _curved_scene()
    cands = generate(ref, current, mask, budget=16, size_px=4.0, seed=5)
    summary = compare(cands)
    assert len(summary) == len(cands)
    assert all(row["executable"] for row in summary)

    for cand in cands:
        assert cand["metrics"]["min_length_px"] >= 5.0
        for st in cand["strokes"]:
            pts = st["points"]
            assert len(pts) >= 3
            assert pts[0][:2] != pts[-1][:2]
            for x, y, p in pts:
                assert 0.0 <= x <= 1.0
                assert 0.0 <= y <= 1.0
                assert 0.0 < p <= 1.0
            assert len(st["color"]) == 3 and all(0 <= ch <= 255 for ch in st["color"])
            assert st["size_px"] > 0
            assert 0.0 < st["opacity"] <= 1.0
            assert 0.0 < st["paint_load"] <= 1.0


def test_tiny_region_does_not_fall_back_to_stamps():
    ref, current, _ = _curved_scene(48)
    tiny_mask = np.zeros((48, 48), dtype=bool)
    tiny_mask[20:22, 20:22] = True
    cands = generate(ref, current, tiny_mask, budget=8, size_px=4.0, seed=0)
    assert all(c["metrics"]["count"] == 0 for c in cands)


def test_rejects_invalid_inputs():
    ref, current, mask = _curved_scene(32)
    with pytest.raises(ValueError):
        generate(ref[:, :, :2], current[:, :, :2], mask)
    with pytest.raises(ValueError):
        generate(ref, current[:16], mask)
    with pytest.raises(ValueError):
        generate(ref, current, mask, budget=0)
    with pytest.raises(ValueError):
        generate(ref, current, mask, size_px=0)
