import copy
import subprocess
import sys

import pytest
from engine.techniques import INDEX, prepare
from engine.techniques.decision import choose, verdict
from engine.mypaint_canvas import MyPaintCanvas

PATH = dict(points=[[.1,.55,.8],[.9,.5,.85]],color=[48,92,139],size_px=20)


def test_index_is_lazy():
    subprocess.run([sys.executable,'-c',"""
import sys
from engine.techniques import INDEX,describe
def active():
    return {k for k in INDEX if 'engine.techniques.'+k in sys.modules}
assert len(describe().splitlines()) == len(INDEX)
assert not active()
assert 'glazing' in describe('glazing')
assert active() == {'glazing'}
"""],check=True)


@pytest.mark.parametrize('name',INDEX)
def test_script_technique(name):
    c = MyPaintCanvas(90,64,grain=0)
    try:
        src = copy.deepcopy(PATH)
        _,paths = prepare(name,[src])
        assert paths and src==PATH
        assert not prepare(name,[dict(src,opacity=0)])[1]
        c.draw_brush_strokes('paint','detail','oil_flat',[dict(src,color=[225,173,52],wetness=1)])
        before = c.layers[c._find_idx('paint')].oil.copy()
        c.run_paint_script(f"c.technique('paint','{name}',[{src!r}])")
        assert (before!=c.layers[c._find_idx('paint')].oil).any()
    finally:
        c.close()


def test_decisions():
    assert choose('grass',groove=True,wet=True).name=='sgraffito'
    assert choose('grass',groove=True).name=='broken_color'
    assert choose('detail',bright=True).name=='feathering'
    assert not verdict(.2,-.01)[0]
    assert not verdict(.001,.002)[0]
    assert verdict(.02,.001)[0]
    with pytest.raises(ValueError):
        prepare('unknown',[])


def test_rejected_trials_restore_canvas():
    import numpy as np
    from engine.techniques.trial import compete
    c = MyPaintCanvas(90,64,grain=0)
    try:
        before = np.asarray(c.render())
        after,log = compete(c,'paint',[PATH],['glazing','flat'],np.ones((64,90),bool),before,before)
        assert not log['keep'] and len(log['trials'])==2
        np.testing.assert_array_equal(before,after)
        assert c._find_idx('paint')==-1
    finally:
        c.close()


def test_proposals_respect_total_budget():
    import numpy as np
    from engine.techniques.proposals import groups
    ref = np.full((64,64,3),200,np.uint8)
    labels = np.zeros((64,64),int)
    labels[:,32:]=1
    work = list(groups(ref,np.zeros_like(ref),labels,[dict(kind='sky'),dict(kind='grass')],
                       np.zeros_like(labels),7))
    assert 0<sum(len(paths) for _,_,paths in work)<=7
