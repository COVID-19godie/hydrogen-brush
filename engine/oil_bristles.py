"""Flat oil brush: independent tuft reservoirs feeding libmypaint trajectories."""
import math
import random

import numpy as np


def tuft_paths(points, diameter, load, seed, count=None):
    """Yield (diameter, value multiplier, trajectory) in canvas pixels.

    A full charge covers roughly 12 brush widths at unit pressure. Pressure
    spreads the bundle and increases transfer. Depletion shortens contact;
    it does not shrink the entire brush by reducing pen pressure.
    """
    if load <= 0 or not len(points):
        return
    rng = random.Random(seed)
    n = min(64, max(1, int(count if count is not None else math.ceil(diameter / 1.5))))
    xy = points[:, :2]
    delta = np.diff(xy, axis=0)
    distance = np.hypot(delta[:, 0], delta[:, 1])
    if not len(distance) or not distance.any():
        normal = np.tile([0., 1.], (len(points), 1))
    else:
        # Use a continuous brush orientation through a reversal of the hand.
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        valid = np.flatnonzero(distance > 1e-5)
        if not len(valid):
            return
        angle = np.interp(np.arange(len(points)), valid+.5, np.unwrap(2*angle[valid])*.5)
        normal = np.column_stack((-np.sin(angle), np.cos(angle)))
    pressure = np.clip(points[:, 2], 0, 1)
    spent = np.r_[0., np.cumsum(distance*(.22+.39*(pressure[1:]+pressure[:-1])))]
    spread = diameter*(.56+.44*pressure)
    travel = np.r_[0., np.cumsum(distance)]
    for i in range(n):
        offset = (i+.5+rng.uniform(-.23,.23))/n-.5 if n>1 else 0.
        capacity = max(0., min(1., load))*diameter*12*rng.uniform(.62,1.38)
        scale = rng.uniform(.94,1.06)
        width = max(1.3, diameter/n*rng.uniform(1.65,2.35))
        # Interpolate exhaustion on the last segment, including sparse two-point paths.
        end = int(np.searchsorted(spent, capacity, side='right'))
        path = points[:end+1].copy()
        phase = rng.uniform(0, 2*math.pi)
        drift = min(1., width*.18)*np.sin(travel*rng.uniform(.035,.115)+phase)
        path[:, :2] += normal[:len(path)]*(spread*offset+drift)[:len(path),None]
        if end < len(points):
            f = (capacity-spent[end-1])/(spent[end]-spent[end-1])
            path[-1] = path[-2]+f*(path[-1]-path[-2])
        # As the reservoir empties only raised fibers maintain contact.
        # World-space weave stays fixed when the same patch is revisited.
        x,y = path[:,0], path[:,1]
        tooth = .5+.5*np.sin(x*1.23)*np.cos(y*1.17)
        remaining = np.maximum(0., 1.-spent[:len(path)]/capacity)
        contact = np.clip((remaining-.32*tooth)*5,0,1)
        if end < len(points):
            contact[-1] = 0
        path[:,2] *= contact
        yield width, scale, path
