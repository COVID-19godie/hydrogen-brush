import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.mypaint_canvas import MyPaintCanvas  # noqa: E402


@pytest.fixture
def canvas():
    return MyPaintCanvas(width=128, height=128)


def paint_line(c, layer="paint", color=(200, 40, 40), brush="pencil", size=10):
    c.create_layer(layer)
    c.draw_brush_strokes(
        layer=layer,
        stage="blockin",
        brush_type=brush,
        strokes=[{"points": [[0.2, 0.5, 0.8], [0.5, 0.5, 0.9], [0.8, 0.5, 0.8]]}],
        color=list(color),
        size_px=size,
    )
