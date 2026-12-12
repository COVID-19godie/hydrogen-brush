"""Short paired marks cluster around local chromatic differences."""
import numpy as np


def plan(s, seeds):
    chroma = np.ptp(s.delta, axis=2)
    return s.trace(seeds, s.error + chroma, 3, 1.05, (.65,1.,.6), 24, .35)
