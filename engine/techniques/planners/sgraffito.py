"""Cut only through connected wet ridges with excess light."""
def plan(s, seeds):
    if s.film is None:
        return []
    height, wet = s.film.transpose(2,0,1)
    return s.trace(seeds, -s.light*height*wet, 5, 1., (.55,.96,.45), 22)
