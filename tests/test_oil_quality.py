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
