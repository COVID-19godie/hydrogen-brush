import numpy as np

from engine.mypaint_canvas import MyPaintCanvas
from tests.conftest import paint_line


def test_ora_roundtrip(tmp_path, canvas):
    paint_line(canvas, "shadow")
    canvas.create_layer("highlight", mix_mode="screen", opacity=0.6)
    names = [l.name for l in canvas.layers]
    info = canvas.export_ora(tmp_path / "p.ora", layers_dir=tmp_path / "layers")
    assert (tmp_path / "p.ora").exists()
    assert len(info["layer_files"]) == len(names)

    c2 = MyPaintCanvas.from_ora(tmp_path / "p.ora")
    assert [l.name for l in c2.layers] == names
    assert (c2.width, c2.height) == (canvas.width, canvas.height)
    hl = next(l for l in c2.layers if l.name == "highlight")
    assert hl.mix_mode == "screen"
    assert abs(hl.opacity - 0.6) < 0.01

    a = np.array(canvas.render(include_guides=False).convert("RGB")).astype(int)
    b = np.array(c2.render(include_guides=False).convert("RGB")).astype(int)
    assert np.abs(a - b).mean() < 2.0
