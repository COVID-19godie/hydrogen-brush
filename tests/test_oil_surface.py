import numpy as np
import pytest
from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_engine import light


@pytest.fixture
def c():
    canvas = MyPaintCanvas(200,100,grain=0)
    canvas.create_layer('paint')
    yield canvas
    canvas.close()


def stroke(c,brush='oil_impasto',**opts):
    st = dict(points=[[.08,.5,.95],[.9,.5,.95]],size_px=24,organic=0,
              color=[100,100,100],seed=8)
    st.update(opts)
    return c.draw_brush_strokes('paint','detail',brush,[st],capture_every=0)


def fields(c):
    return c.layers[c._find_idx('paint')].oil


def test_deposit_independent_of_value_and_undo(c):
    stroke(c,color=[0,0,0])
    height = fields(c).copy()
    assert height[:,:,0].max()>0
    stroke(c,color=[0,0,0])
    assert fields(c)[50,40,0]>height[50,40,0]
    c.undo()
    np.testing.assert_array_equal(fields(c),height)
    c.clear_layer('paint')
    assert fields(c) is None
    stroke(c,color=[255,255,255])
    np.testing.assert_array_equal(fields(c),height)


def test_selection_and_eraser(c):
    c.selection_mask = np.zeros((100,200,1),np.float32)
    c.selection_mask[:,:100] = 1
    stroke(c)
    assert fields(c)[:,:100].any() and not fields(c)[:,100:].any()
    before = fields(c).copy()
    stroke(c,'eraser')
    assert fields(c)[:,:,0].sum()<before[:,:,0].sum()
    c.undo()
    np.testing.assert_array_equal(fields(c),before)


def test_empty_and_dry(c):
    assert stroke(c,paint_load=0)==0
    assert stroke(c,opacity=0)==0
    assert fields(c) is None
    stroke(c,'oil_dry',paint_load=.45)
    dry = (fields(c)[:,:,0]>0).sum()
    c.clear_layer('paint')
    stroke(c,'oil_flat',paint_load=.45)
    assert 0<dry<(fields(c)[:,:,0]>0).sum()


def test_relief_and_roundtrip(c,tmp_path):
    h = np.ones((32,32),np.float32)
    assert not light(h,h).any()
    stroke(c)
    original = np.asarray(c.render())
    assert not np.array_equal(original,np.asarray(c.render(relief=False)))
    assert not np.array_equal(original,np.asarray(c.render(light_angle=135)))
    c.export_ora(tmp_path/'test.ora')
    other = MyPaintCanvas.from_ora(tmp_path/'test.ora')
    try:
        np.testing.assert_array_equal(fields(other),fields(c))
        np.testing.assert_array_equal(np.asarray(other.render()),original)
        stroke(other)
        assert fields(other)[:,:,0].sum()>fields(c)[:,:,0].sum()
    finally:
        other.close()


def test_wet_pickup_changes_trailing_paint(c):
    def cross(dry):
        c.clear_layer('paint')
        stroke(c,color=[245,200,20],points=[[.32,.15,.95],[.32,.85,.95]],wetness=1)
        if dry:
            c.dry_oil('paint')
        stroke(c,color=[25,60,200],pickup=1)
        return np.asarray(c.render(relief=False))[50,[35,90,105,165]].astype(int)
    wet = cross(False)
    dry = cross(True)
    np.testing.assert_array_equal(wet[0],dry[0])
    assert wet[1,1] > wet[1,2] and wet[1,1] > wet[1,0]
    assert wet[1,2] < wet[2,2] < wet[3,2] < dry[3,2]
    assert np.linalg.norm(wet[3]-dry[3]) < np.linalg.norm(wet[1]-dry[1])


def test_script_and_legacy_layers(c):
    c.run_paint_script("""
c.stroke('paint','oil_knife',[dict(points=[[.1,.4],[.8,.4]],size_px=25)])
c.oil_light(135,.47)
c.dry_oil('paint',.5)
c.stroke('other','blend_paint',[dict(points=[[.1,.7],[.8,.7]])])
""")
    assert c.oil_angle == 135 and c.oil_strength == .47
    assert fields(c)[:,:,1].max() == pytest.approx(.4)
    assert c.layers[c._find_idx('other')].oil is None


def test_undo_new_oil_layer(c):
    before = np.asarray(c.render())
    c.draw_brush_strokes('new','detail','oil_flat',[dict(points=[[.2,.3],[.8,.6]])])
    c.undo()
    assert c._find_idx('new') == -1
    np.testing.assert_array_equal(np.asarray(c.render()),before)
