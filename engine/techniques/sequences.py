"""Bounded same-layer workflows. Every step is a real brush pass."""
from . import prepare

RECIPES = {
    'glazing': ('glazing', 'feathering'),
    'feathering': ('glazing', 'feathering'),
    'wet_on_wet': ('ground', 'wet_on_wet'),
    'sgraffito': ('ground', 'wet_on_wet', 'sgraffito'),
    'scumbling': ('glazing', 'scumbling'),
    'broken_color': ('glazing', 'broken_color'),
    'impasto': ('glazing', 'impasto'),
}


def workflow(name, paths):
    # Bound the cost even when a background group contains thousands of seeds.
    lines = paths[:128]
    for step in RECIPES[name]:
        if step == 'ground':
            brush = 'oil_flat'
            strokes = [dict(s, thickness=.5, wetness=1., opacity=s.get('opacity',1.)*.35)
                       for s in lines]
        else:
            brush, strokes = prepare(step, lines)
        yield step, brush, strokes


def draw(canvas, layer, brush, strokes):
    return canvas.draw_brush_strokes(layer, 'detail', brush, strokes, capture_every=0)


def restore(canvas):
    if canvas._undo_stack:
        canvas.undo(len(canvas._undo_stack))
    canvas.timeline.clear()


def evaluate(canvas, layer, steps, judge):
    """Score even failed prefixes for diagnosis, but finish before deciding."""
    history, commands = [], []
    try:
        for step, brush, strokes in steps:
            count = draw(canvas, layer, brush, strokes)
            if not count:
                return None
            commands.append((brush, strokes))
            history.append(dict(step=step, drawn=count, **judge()))
        return history, commands
    finally:
        restore(canvas)
