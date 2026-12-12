import copy
import subprocess
import sys

import numpy as np
import pytest

from engine.techniques import INDEX
from engine.techniques.planners import plan


def scene():
    ref = np.full((41, 41, 3), 140, np.uint8)
    ref[20] = 154
    ref[21:] = 144
    mask = np.zeros((41, 41), bool)
    mask[:, 6:34] = True
    film = np.ones((41, 41, 2), np.float32)
    seeds = [dict(points=[[.4,.5,.7],[.5,.5,.9],[.6,.5,.7]], size_px=3,
                  color=[150]*3, opacity=.5, seed=1)]
    return seeds, ref, mask, film


@pytest.mark.parametrize('name', INDEX)
def test_planner_geometry(name):
    seeds, ref, mask, film = scene()
    original = copy.deepcopy(seeds)
    before = ref+25 if name == 'sgraffito' else ref-25
    paths = plan(name, seeds, ref, before, mask, film)
    assert len(paths) == 1 and seeds == original
    assert paths == plan(name, seeds, ref, before, mask, film)
    assert paths[0]['points'] != seeds[0]['points']
    for x, y, pressure in paths[0]['points']:
        assert mask[round(y*41),round(x*41)] and 0 < pressure <= 1
    assert not plan(name, seeds, ref, before, ~mask, film)


@pytest.mark.parametrize('name', ['wet_on_wet', 'sgraffito'])
def test_material_requires_wet_volume(name):
    seeds, ref, mask, film = scene()
    before = ref+25 if name == 'sgraffito' else ref-25
    assert not plan(name, seeds, ref, before, mask)
    for channel in (0, 1):
        dry = film.copy()
        dry[...,channel] = 0
        assert not plan(name, seeds, ref, before, mask, dry)


def test_lazy_policy():
    subprocess.run([sys.executable, '-c', '''
import sys
import numpy as np
from engine.techniques import INDEX
from engine.techniques.planners import plan
ref = np.zeros((12,12,3), np.uint8)
plan('glazing', [], ref, ref, ref[:,:,0]>0)
assert [k for k in INDEX if 'engine.techniques.planners.'+k in sys.modules] == ['glazing']
'''], check=True)
