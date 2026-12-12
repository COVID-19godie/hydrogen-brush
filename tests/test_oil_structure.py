import numpy as np
import pytest

from engine.oil_planner import plan
from engine.oil_structure import Structure, locate


def test_anchor_is_independent_of_segmentation_order():
    a = np.ones((60,90),bool)
    b = np.zeros_like(a)
    b[10:40,20:80] = True
    rules = dict(regions=[dict(name='folds',kind='cloth',point=[.5,.5])])
    for masks in ([a,b],[b,a]):
        labels,_ = locate(a.shape,masks,rules)
        np.testing.assert_array_equal(labels,b)
    with pytest.raises(ValueError,match='folds'):
        locate(a.shape,[],rules)


def test_radial_and_line_direction():
    ref = np.full((96,96,3),150,np.uint8)
    guide = Structure(ref,[],dict(regions=[
        dict(name='canopy',kind='radial',box=[0,0,1,1],origin=[.5,.5]),
        dict(name='pole',kind='line',line=[[.5,.1],[.5,.9]],width=.05)]))
    assert guide.fine[65,48] and not guide.fine[65,70]
    assert abs(guide.prior[48,70])<.01
    angle = guide.angles(np.zeros((96,96)))
    assert abs(np.cos(angle[65,48]))<.01
    assert not any(guide.errors(ref,ref).values())


def test_guided_paths_are_bounded_and_only_change_fine_stages():
    ref = np.full((120,120,3),200,np.uint8)
    bg = np.zeros_like(ref)
    guide = Structure(ref,[],dict(regions=[
        dict(name='face',kind='detail',box=[.25,.25,.75,.75])]))
    def run(size,structure):
        return plan(ref,bg,size,np.random.default_rng(12),8,structure=structure)
    assert run(34,None)==run(34,guide)
    paths = run(5,guide)
    assert len(paths)==8 and paths==run(5,guide)
    for st in paths:
        x,y,_ = st['points'][1]
        assert .25<=x<.75 and .25<=y<.75
        assert 2<=st['size_px']<4
    assert plan(ref,ref,5,np.random.default_rng(1),20,structure=guide)==[]
