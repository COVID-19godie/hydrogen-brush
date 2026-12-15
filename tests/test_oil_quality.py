import cv2
import numpy as np

from engine.oil_pigment import absorption, reflectance, sample_film
from engine.techniques.decision import verdict
from engine.techniques.quality import features, measure


def test_wet_film_availability():
    rgba = np.full((1, 2, 4), 255, np.uint8)
    rgba[0, 0, :3] = 64
    unit = np.ones((1, 2), np.float32)
    assert sample_film(rgba, unit, unit*0, unit) == (0., None)
    assert sample_film(rgba, unit*0, unit, unit) == (0., None)
    thin, _ = sample_film(rgba, unit*.01, unit, unit)
    thick, ks = sample_film(rgba, unit, unit, unit)
    assert 0 < thin < thick <= 1
    assert np.all(reflectance(ks) < (64+255)/2)


def test_pigment_round_trip():
    rgb = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(np.rint(reflectance(absorption(rgb))), rgb)


def test_detail_loss_rejected_despite_color_gain():
    ref = np.zeros((64, 64, 3), np.uint8)
    ref[:, 16:48] = 230
    target = features(ref)
    same = measure(target, ref)
    blurred = measure(target, cv2.GaussianBlur(ref, (0, 0), 6))
    assert same['texture_mae'] == 0 < blurred['texture_mae']
    assert same['edge_f1'] > blurred['edge_f1']
    assert not verdict(.5, .1, edge_gain=-.001)[0]
    assert not verdict(.5, .1, texture_gain=-.001)[0]
    assert verdict(.5, .1, edge_gain=.001, texture_gain=.01)[0]


def test_retry_skips_contours_and_sufficient_texture():
    from engine.techniques.quality import detail_paths
    edges = np.zeros((60, 60), np.uint8)
    edges[:, 10] = 255
    texture = np.ones_like(edges, np.float32)
    texture[:, 40:] = 0
    paths = [dict(points=[[x, .5, 1.]]) for x in (.2, .5, .8)]
    image = np.zeros((60, 60, 3), np.uint8)
    assert detail_paths((edges, texture), image, paths) == [paths[1]]


def test_wet_contact_and_black_trace():
    from engine.oil_pigment import wet_contact
    white = np.full((3, 3), 255, np.float32)
    black = np.zeros((3, 4), np.float32)
    black[:, 3] = 255
    result = wet_contact(white, black, np.array([1., .01, 1.]),
                         np.array([0., 1., 1.]), np.ones(3)*.1, .42)
    np.testing.assert_array_equal(result[0], white[0])
    assert np.all(result[0] > result[1]) and np.all(result[1] > result[2])
    assert np.all(reflectance(absorption(black[:, :3])*.001) > 180)


def test_direction_ignores_polarity_and_detects_cross_hatching():
    from engine.techniques.direction import orientation, mismatch
    ref = np.zeros((72, 72, 3), np.uint8)
    ref[:, ::4] = 255
    target = orientation(ref)
    assert mismatch(target, orientation(255-ref)).max() < 1e-6
    assert mismatch(target, orientation(ref.transpose(1, 0, 2))).mean() > .9
    assert not verdict(.2, .01, direction_gain=-.001)[0]


def test_retry_accepts_only_joint_improvement():
    from engine.techniques.quality import promising_centers
    ref = np.zeros((48, 48, 3), np.uint8)
    ref[:, ::4] = 255
    blank = np.zeros_like(ref)
    gain = np.ones(ref.shape[:2])
    assert promising_centers(features(ref), blank, ref, gain).any()
    assert not promising_centers(features(ref), blank, ref, -gain).any()
    assert not promising_centers(features(ref), ref, blank, gain).any()


def test_multiscale_outputs_raw_dimensions_and_catches_degradations():
    import pytest
    from engine.techniques.quality import SCORING_VERSION, multiscale

    ref = np.zeros((64, 64, 3), np.uint8)
    ref[:, ::4] = 220
    mask = np.zeros((64, 64), bool)
    mask[16:48, 16:48] = True

    good_strokes = [
        {"points": [[0.2, 0.2, 0.7], [0.5, 0.2, 0.9], [0.8, 0.2, 0.7]], "size_px": 4.0, "opacity": 0.8},
    ]
    stamp_strokes = [
        {"points": [[0.5, 0.5, 0.8], [0.505, 0.5, 0.8]], "size_px": 4.0, "opacity": 0.8},
    ]

    exact = multiscale(ref, ref, mask=mask, strokes=good_strokes, cost={"elapsed_ms": 12.5, "tokens": 100})
    assert exact["version"] == SCORING_VERSION
    assert set(exact["global"]["scales"]) == {"1.0", "0.5", "0.25"}
    assert exact["global"]["rgb_mae"] == 0.0
    assert exact["local"]["has_mask"] is True
    assert exact["local"]["area_ratio"] == 0.25
    assert exact["stroke"]["stamp_ratio"] == 0.0
    assert exact["stroke"]["mean_length_px"] > 30.0
    assert exact["cost"]["elapsed_ms"] == 12.5 and exact["cost"]["tokens"] == 100

    # Counterexample 1: blur degrades edge_f1, texture_mae, and multiscale rgb_mae
    blurred = multiscale(ref, cv2.GaussianBlur(ref, (0, 0), 3.0), mask=mask)
    assert blurred["global"]["edge_f1"] < exact["global"]["edge_f1"]
    assert blurred["global"]["texture_mae"] > exact["global"]["texture_mae"]
    assert blurred["global"]["scales"]["1.0"] > exact["global"]["scales"]["1.0"]

    # Counterexample 2: localized error stands out in local metrics more than global
    local_bad = ref.copy()
    local_bad[20:44, 20:44] = 40
    loc = multiscale(ref, local_bad, mask=mask)
    assert loc["local"]["rgb_mae"] > loc["global"]["rgb_mae"] * 2.0

    # Counterexample 3: cross-direction degrades direction_error
    crossed = multiscale(ref, ref.transpose(1, 0, 2), mask=mask)
    assert crossed["global"]["direction_error"] > 0.9

    # Counterexample 4: stamp-dot strokes are flagged by stamp_ratio
    stamped = multiscale(ref, ref, mask=mask, strokes=stamp_strokes)
    assert stamped["stroke"]["stamp_ratio"] == 1.0

    with pytest.raises(ValueError):
        multiscale(ref, ref[:32])
    with pytest.raises(ValueError):
        multiscale(ref, ref, mask=mask[:32])
