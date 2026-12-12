"""Connect smooth transitions on a continuous wet film."""
def plan(s, seeds):
    if s.film is None:
        return []
    height, wet = s.film.transpose(2,0,1)
    return s.trace(seeds, wet*(height>0)*s.error/(1+s.detail), 6, 1.1, (.5,.82,.4), 16)
