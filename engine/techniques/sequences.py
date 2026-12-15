"""Bounded same-layer workflows. Every step is a real brush pass."""
import hashlib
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


def _selection_info(canvas):
    mask = getattr(canvas, 'selection_mask', None)
    if mask is None:
        return dict(selection_active=False, selection_sha256=None)
    return dict(selection_active=True, selection_sha256=hashlib.sha256(mask.tobytes()).hexdigest()[:16])


def draw(canvas, layer, brush, strokes, *, technique=None, commit=False):
    journal = getattr(canvas, 'oil_journal', None)
    if journal:
        undo_before = len(canvas._undo_stack)
        seeded = [dict(s, seed=s.get('seed', i)) for i, s in enumerate(strokes)]
        sel = _selection_info(canvas)
        journal.write('stroke_batch', region=journal.region, layer=layer, brush=brush,
                      technique=technique, strokes=seeded,
                      seeds=[s['seed'] for s in seeded], **sel)
        count = canvas.draw_brush_strokes(layer, 'detail', brush, strokes, capture_every=0)
        journal.write('applied' if commit else 'trial', drawn=count,
                      undo_before=undo_before, undo_after=len(canvas._undo_stack), **sel)
        return count
    return canvas.draw_brush_strokes(layer, 'detail', brush, strokes, capture_every=0)


def restore(canvas):
    restored = len(canvas._undo_stack)
    if canvas._undo_stack:
        # Native premultiplied alpha round trips can change translucent RGB.
        # Restore exact source pixels for rendering and the next oil pass.
        original = canvas._undo_stack[0]
        canvas.undo(len(canvas._undo_stack))
        for layer, snapshot in zip(canvas.layers, original):
            layer.cached_rgba = snapshot[5]
            layer.dirty = False
    canvas.timeline.clear()
    if getattr(canvas, 'oil_journal', None):
        canvas.oil_journal.write('undone', restored_steps=restored,
                                 undo_after=len(canvas._undo_stack), **_selection_info(canvas))


def evaluate(canvas, layer, steps, judge):
    """Score even failed prefixes for diagnosis, but finish before deciding."""
    history, commands = [], []
    journal = getattr(canvas, 'oil_journal', None)
    try:
        for step, brush, strokes in steps:
            try:
                count = draw(canvas, layer, brush, strokes, technique=step)
            except Exception as exc:
                if journal:
                    journal.write('trial_failed', step=step, reason=str(exc))
                raise
            if not count:
                if journal:
                    journal.write('trial_failed', step=step, reason='zero_strokes')
                return None
            commands.append((brush, strokes))
            history.append(dict(step=step, drawn=count, **judge()))
        return history, commands
    finally:
        restore(canvas)
