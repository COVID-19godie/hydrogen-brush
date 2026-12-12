import numpy as np
import pytest

from engine.mypaint_canvas import MyPaintCanvas
from engine.qa_metrics import compute_canvas_qa
from tests.conftest import paint_line

STYLES = ["chinese_ink", "colored_pencil", "cel_shading", "boneless_watercolor"]


def test_render_size(canvas):
    img = canvas.render()
    assert img.size == (128, 128)


def test_stroke_changes_pixels(canvas):
    before = np.array(canvas.render(include_guides=False))
    paint_line(canvas)
    after = np.array(canvas.render(include_guides=False))
    assert np.abs(after.astype(int) - before.astype(int)).sum() > 0


def test_undo_restores(canvas):
    before = np.array(canvas.render(include_guides=False))
    paint_line(canvas)
    canvas.undo(1)
    after = np.array(canvas.render(include_guides=False))
    assert np.array_equal(before, after)


@pytest.mark.parametrize("style", STYLES)
def test_style_init_stroke_qa(style):
    c = MyPaintCanvas(width=128, height=128, style=style)
    paint_line(c)
    rgb = np.array(c.render(include_guides=False).convert("RGB"))
    qa = compute_canvas_qa(rgb, style=style)
    assert "qa_score" in qa and "warnings" in qa


def test_qa_flags_blank_canvas():
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    qa = compute_canvas_qa(flat)
    assert qa["warnings"], "flat gray image should trigger at least one warning"


def test_qa_rejects_bad_shape():
    with pytest.raises(ValueError):
        compute_canvas_qa(np.zeros((8, 8), dtype=np.uint8))
