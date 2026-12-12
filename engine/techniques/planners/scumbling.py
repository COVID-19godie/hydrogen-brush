"""Skim light texture peaks while skipping the darker ground."""
def plan(s, seeds):
    return s.trace(seeds, s.light.clip(min=0)*s.detail, 4, .9, (.4,.81,.35), 16)
