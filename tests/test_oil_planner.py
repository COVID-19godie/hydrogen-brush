import numpy as np
from engine.oil_planner import plan, bristles


def test_no_changes_on_matching_canvas():
    ref = np.random.default_rng(2).integers(0,256,(90,71,3),dtype=np.uint8)
    rng = np.random.default_rng(6)
    assert plan(ref,ref,5,rng,100)==[]
    assert bristles(ref,ref,rng,100)==[]


def test_budget_seed_and_partial_cells():
    target = np.full((91,75,3),155,np.uint8)
    canvas = target.copy()
    canvas[-12:,-10:] = 10
    def run():
        return plan(target,canvas,4,np.random.default_rng(9),3)
    st = run()
    assert 0<len(st)<=3 and st==run()
    for stroke in st:
        x,y,_ = stroke['points'][1]
        assert x>.8 and y>.8
        assert stroke['size_px']>=3


def test_bristles_follow_vertical_boundary():
    target = np.zeros((96,96,3),np.uint8)
    target[:,48:] = 255
    st = bristles(target,np.full_like(target,128),np.random.default_rng(9),10)
    assert 0 < len(st) <= 20
    assert {s['color'][0] for s in st} == {0,255}
    for stroke in st:
        start, _, end = stroke['points']
        assert abs(start[0]-end[0])<.001
        assert abs(start[1]-end[1])>.04
