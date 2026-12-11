import numpy as np

from engine.mypaint_canvas import MyPaintCanvas


def _setup(c):
    c.create_layer("lineart")
    rgba = np.zeros((c.height, c.width, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    c._lineart_orig_rgba = rgba
    c._np_to_layer(c.layers[c._find_idx("lineart")].ptr, rgba)


def _alpha(c):
    return c._get_layer_rgba(c.layers[c._find_idx("lineart")])[:, :, 3]


def test_noop_without_lineart(canvas):
    canvas.apply_cel_anti_clipping()  # must not raise


def test_highlight_breaks_line():
    c = MyPaintCanvas(width=128, height=128)
    _setup(c)
    m = np.zeros((128, 128), dtype=np.float32)
    m[40:90, 40:90] = 1.0
    c._highlight_mask = m
    c.apply_cel_anti_clipping()
    a = _alpha(c)
    assert a[64, 64] < 0.25 * 255, "highlight area should drop to ~18% alpha"
    assert a[5, 5] == 255, "untouched lineart must stay opaque"


def test_idempotent_from_original():
    c = MyPaintCanvas(width=128, height=128)
    _setup(c)
    m = np.zeros((128, 128), dtype=np.float32)
    m[40:90, 40:90] = 1.0
    c._highlight_mask = m
    c.apply_cel_anti_clipping()
    first = _alpha(c).copy()
    c.apply_cel_anti_clipping()
    assert np.array_equal(first, _alpha(c))
