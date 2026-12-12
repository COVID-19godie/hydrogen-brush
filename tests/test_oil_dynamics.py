import numpy as np
import pytest

from engine.oil_dynamics import TuftSprings, displace
from engine.mypaint_canvas import MyPaintCanvas


@pytest.fixture
def canvas():
    c = MyPaintCanvas(170,112,grain=0)
    c.create_layer('wet')
    yield c
    c.close()


def draw(c,brush='oil_knife',**kw):
    st = dict(points=[[.05,.5,1],[.95,.5,1]],color=[196,92,43],size_px=36,organic=0,seed=4)
    st.update(kw)
    return c.draw_brush_strokes('wet','detail',brush,[st])


def oil(c):
    return c.layers[c._find_idx('wet')].oil


def test_knife_displaces_only_wet_film(canvas,tmp_path):
    draw(canvas,wetness=1)
    before = oil(canvas).copy()
    assert draw(canvas,scrape=True,push=.82)==1
    after = oil(canvas).copy()
    np.testing.assert_allclose(after.sum((0,1),dtype=float)[0],before.sum((0,1),dtype=float)[0],rtol=2e-7)
    assert after[56,85,0]<before[56,85,0] and after[76,85,0]>0
    assert after[76,85,1]==pytest.approx(1.)
    assert np.isfinite(after).all() and after.min()>=0
    canvas.export_ora(tmp_path/'knife.ora')
    other = MyPaintCanvas.from_ora(tmp_path/'knife.ora')
    try:
        np.testing.assert_array_equal(oil(other),after)
    finally:
        other.close()
    canvas.undo()
    np.testing.assert_array_equal(oil(canvas),before)
    canvas.dry_oil('wet')
    assert draw(canvas,scrape=True)==0
    np.testing.assert_array_equal(oil(canvas)[:,:,0],before[:,:,0])


def test_transfer_boundaries_and_collisions():
    rng=np.random.default_rng(42)
    h=rng.random((24,32),dtype=np.float32)
    wet=rng.random(h.shape,dtype=np.float32)
    rgb=rng.integers(0,256,(*h.shape,4),dtype=np.uint8)
    before=[h.copy(),wet.copy(),rgb.copy()]
    mask=np.ones_like(h)
    mask[:,15]=0
    motion=rng.uniform(-4,4,(*h.shape,2))
    assert displace(rgb,h,wet,mask,motion,mask)
    for section in [np.s_[:,:15],np.s_[:,16:]]:
        for a,b in [(h,before[0]),(h*wet,before[0]*before[1])]:
            assert a[section].sum(dtype=float)==pytest.approx(b[section].sum(dtype=float),rel=1e-7)
    for a,b in zip((h,wet,rgb),before):
        np.testing.assert_array_equal(a[:,15],b[:,15])


def test_bundles_recover_and_do_not_move_together():
    tips=TuftSprings(16,.9,np.random.default_rng(3))
    offset=tips.advance(.4,.9,.92).copy()
    assert np.ptp(offset)>.01
    for _ in range(24):
        tips.advance(.25,0,.55)
    assert np.max(np.abs(tips.offset))<1e-5


def test_flex_changes_turns_but_knife_is_rigid(canvas):
    def curve(brush,elasticity):
        canvas.clear_layer('wet')
        draw(canvas,brush,points=[[.1,.7,1],[.43,.25,.8],[.75,.74,.95]],elasticity=elasticity)
        return oil(canvas).copy()
    np.testing.assert_array_equal(curve('oil_knife',0),curve('oil_knife',1))
    assert np.abs(curve('oil_flat',0)-curve('oil_flat',1)).max()>.05
