import numpy as np

from engine.mypaint_canvas import MyPaintCanvas


def test_set_invert_clear(canvas):
    r = canvas.set_selection(shape="ellipse", x=0.5, y=0.5, w=0.4, h=0.4)
    assert r["selection_active"] and 0.05 < r["coverage"] < 0.4
    cov = r["coverage"]
    inv = canvas.invert_selection()
    assert abs(inv["coverage"] - (1 - cov)) < 0.05
    assert canvas.clear_selection()["selection_active"] is False
    assert canvas.selection_mask is None
    assert canvas.invert_selection() == {"selection_active": False}


def test_selection_clips_painting():
    c = MyPaintCanvas(width=128, height=128)
    c.create_layer("paint")
    c.set_selection(shape="ellipse", x=0.25, y=0.5, w=0.3, h=0.3, feather_px=0.0)
    c.draw_brush_strokes(
        layer="paint",
        stage="blockin",
        brush_type="pencil",
        strokes=[{"points": [[0.05, 0.5, 0.9], [0.5, 0.5, 0.9], [0.95, 0.5, 0.9]]}],
        color=[0, 0, 0],
        size_px=12,
    )
    rgba = c._get_layer_rgba(c.layers[c._find_idx("paint")])
    alpha = rgba[:, :, 3]
    assert alpha[:, 96:].max() == 0, "paint leaked outside the selection"
    assert alpha[:, :64].max() > 0, "no paint inside the selection"
