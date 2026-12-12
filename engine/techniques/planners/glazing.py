"""Long broad passes favor smooth color corrections."""
def plan(s, seeds):
    return s.trace(seeds, s.error/(1+s.detail), 10, 1.55, (.55,.85,.55), 12, .55)
