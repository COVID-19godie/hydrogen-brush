"""Follow bright, underpainted ridges with a loaded short stroke."""
def plan(s, seeds):
    return s.trace(seeds, s.light * (1+s.detail/10), 3, .8, (.55,1.,.65), 20)
