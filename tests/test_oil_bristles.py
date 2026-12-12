import numpy as np

from engine.oil_bristles import tuft_paths
from engine.mypaint_canvas import MyPaintCanvas


def line(pressure=.9):
    arr = np.zeros((301,6),np.float32)
    arr[:,0] = np.arange(301)
    arr[:,2] = pressure
    return arr


def test_reservoir_and_seed():
    def tips(load, pressure=.9):
        return np.array([p[-1,0] for _,_,p in tuft_paths(line(pressure),18,load,32,12)])
    assert len(tips(0)) == 0
    np.testing.assert_array_equal(tips(.3),tips(.3))
    assert np.ptp(tips(.3))>5
    assert (tips(.3)<tips(.6)).all()
    assert (tips(.3)<tips(.3,.4)).all()


def test_geometry_safe_at_reversal():
    arr = line()
    arr[150:,0] = np.arange(150,-1,-1)
    arr[150] = arr[149]
    paths = list(tuft_paths(arr,45,1,42,8))
    assert len(paths)==8
    for _,_,p in paths:
        assert p.dtype == np.float32 and p.flags.c_contiguous
        assert np.isfinite(p).all()
        assert np.abs(np.diff(p[:,1])).max() < 1


def test_real_oil_canvas_and_undo():
    c = MyPaintCanvas(420,110,grain=0)
    try:
        c.create_layer('oil')
        def paint(load):
            return c.draw_brush_strokes('oil','detail','oil_bristle',[
                dict(points=[[.03,.5,.95],[.97,.5,.95]],size_px=28,
                     paint_load=load,taper=False,organic=0,seed=13)])
        def mask():
            return c._get_layer_rgba(c.layers[c._find_idx('oil')])[:,:,3].copy()
        assert paint(0)==0 and not mask().any()
        assert paint(.26)==1
        dry = mask()
        assert dry[:,:70].any() and not dry[:,190:].any()
        assert c.undo()==1 and not mask().any()
        assert paint(1)==1 and mask()[:,190:].any()
    finally:
        c.close()


def test_empty_oil_does_not_change_history_or_create_layer():
    c = MyPaintCanvas(64,64,grain=0)
    try:
        snapshots = len(c._undo_stack)
        for empty in (dict(paint_load=0),dict(opacity=0)):
            assert c.draw_brush_strokes('new','detail','oil_bristle',
                [dict(points=[[.2,.5],[.8,.5]], **empty)]) == 0
        assert c._find_idx('new') == -1
        assert len(c._undo_stack)==snapshots
    finally:
        c.close()
