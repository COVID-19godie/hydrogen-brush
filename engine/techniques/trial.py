"""Compare whole batches on a dedicated experiment canvas, not a live user session."""
import hashlib

import cv2
import numpy as np

from .quality import features, measure, detail_paths, promising_centers
from . import prepare
from .planners import plan
from .decision import verdict, rank
from .sequences import workflow, evaluate, restore, draw


def mirror(source):
    """Copy a live canvas into a throwaway experiment canvas.

    Same layer stack, pixels, oil film and paint settings, but no undo history,
    no timeline and no guides, so a trial can never leak back into the session.
    """
    from engine.canvas_geometry import LayerMeta
    from engine.mypaint_canvas import MyPaintCanvas, _BRIDGE

    canvas = MyPaintCanvas(width=source.width, height=source.height, bg_color=source.bg_color,
                           grain=source.grain, paper_style=source.paper_style, style=source.style)
    for layer in canvas.layers:
        _BRIDGE.mp_layer_destroy(layer.ptr)
    canvas.layers = []
    for layer in source.layers:
        ptr = _BRIDGE.mp_layer_create(source.width, source.height)
        canvas._np_to_layer(ptr, source._get_layer_rgba(layer).copy())
        canvas.layers.append(LayerMeta(layer.name, ptr, layer.mix_mode, layer.opacity, layer.visible,
                                       layer.has_clipping,
                                       oil=None if layer.oil is None else layer.oil.copy()))
    canvas.active_layer = source.active_layer
    canvas.oil_angle = source.oil_angle
    canvas.oil_strength = source.oil_strength
    canvas.palette_info = source.palette_info
    canvas.harmony_lock = source.harmony_lock
    canvas.guides_visible = False
    canvas._lineart_orig_rgba = None if source._lineart_orig_rgba is None else source._lineart_orig_rgba.copy()
    canvas._highlight_mask = None if source._highlight_mask is None else source._highlight_mask.copy()
    return canvas


def fingerprint(canvas):
    """Hash layers, oil film and session counters without rendering.

    render() may rewrite the lineart layer through cel anti-clipping, so a
    no-pollution check must never render the canvas it is checking.
    """
    layers = [dict(name=l.name, mix_mode=l.mix_mode, opacity=float(l.opacity), visible=bool(l.visible),
                   clipping=bool(l.has_clipping),
                   rgba=hashlib.sha256(canvas._get_layer_rgba(l).tobytes()).hexdigest(),
                   oil=None if l.oil is None else hashlib.sha256(l.oil.tobytes()).hexdigest())
              for l in canvas.layers]
    selection = canvas.selection_mask
    return dict(layers=layers, undo=len(canvas._undo_stack), frames=len(canvas.timeline),
                active=canvas.active_layer,
                reference=None if canvas._ref_rgb is None else
                hashlib.sha256(canvas._ref_rgb.tobytes()).hexdigest(),
                selection=None if selection is None else
                hashlib.sha256(np.ascontiguousarray(selection, dtype=np.float32).tobytes()).hexdigest())


def _select(canvas, layer, paths, options, mask, reference, before, *, retry, specialize, sequences, goal, review=None):
    if canvas._undo_stack or canvas.timeline:
        raise ValueError("Trial requires a fresh experiment canvas")
    target = features(reference)
    baseline = measure(target, before, mask)
    trials = []
    winner = None
    def consider(result, name, commands, route):
        nonlocal winner
        candidate = result['score'], name, commands, route
        if result['eligible']:
            if winner is None or candidate[0] > winner[0]:
                winner = candidate
        elif review is not None and (not review or candidate[0] > review['candidate'][0]):
            review.update(candidate=candidate, reason=result['decision'])

    promising = np.zeros(mask.shape, bool)
    choices = [(name, 'shared', paths) for name in options]
    if specialize:
        idx = canvas._find_idx(layer)
        film = canvas.layers[idx].oil if idx >= 0 else None
        for name in options:
            if name != 'flat':
                planned = plan(name, paths, reference, before, mask, film)
                if planned:
                    choices.append((name, 'specialized', planned))
    def judge():
        candidate = np.asarray(canvas.render())
        diff = cv2.absdiff(reference,before).mean(axis=2)-cv2.absdiff(reference,candidate).mean(axis=2)
        local,overall = float(diff[mask].mean()),float(diff.mean())
        quality = measure(target, candidate, mask)
        edge = quality['edge_f1'] - baseline['edge_f1']
        texture = baseline['texture_mae'] - quality['texture_mae']
        direction = baseline['direction_error'] - quality['direction_error']
        ok,reason = verdict(local,overall,edge_gain=edge,texture_gain=texture,
                            direction_gain=direction)
        return dict(local_gain=local, global_gain=overall, edge_gain=edge,
                    texture_gain=texture, direction_gain=direction,
                    score=rank(goal, local, edge, texture, direction),
                    eligible=ok, decision=reason)

    for name, route, lines in choices:
        if name == 'flat':
            brush, strokes = 'oil_flat', [dict(s, thickness=.13) for s in lines]
        else:
            brush, strokes = prepare(name, lines)
        try:
            count = draw(canvas, layer, brush, strokes, technique=name)
            result = judge()
            if route == 'shared' and retry and not result['eligible'] and len(paths) >= 30:
                candidate = np.asarray(canvas.render())
                diff = cv2.absdiff(reference,before).mean(2)-cv2.absdiff(reference,candidate).mean(2)
                promising |= promising_centers(target, before, candidate, diff)
            trials.append(dict(technique=name, planner=route, paths=len(lines), drawn=count, **result))
            if count:
                consider(result, name, [(brush, strokes)], route)
        finally:
            restore(canvas)
    log = dict(trials=trials)
    if not winner and retry and len(paths) >= 30:
        h, w = mask.shape
        subset = []
        for stroke in paths:
            x, y = stroke['points'][len(stroke['points'])//2][:2]
            if 0 <= x < 1 and 0 <= y < 1 and promising[int(y*h), int(x*w)]:
                subset.append(stroke)
        if not subset:
            subset = detail_paths(target, before, paths)
        if 0 < len(subset) < len(paths):
            winner, log = _select(canvas, layer, subset, options, mask, reference, before,
                                  retry=False, specialize=specialize, sequences=False, goal=goal, review=review)
            log.update(retry_input=len(subset), initial_trials=trials)
    if sequences:
        for name in options:
            if name == 'flat':
                continue
            lines = next((p for n,r,p in choices if n == name and r == 'specialized'), paths)
            attempt = evaluate(canvas, layer, workflow(name, lines), judge)
            if attempt is None:
                log.setdefault('incomplete', []).append(name)
                continue
            history, commands = attempt
            result = history[-1]
            label = '+'.join(step['step'] for step in history)
            log.setdefault('sequences', []).append(dict(technique=label, steps=history,
                                                        paths=min(128,len(lines))))
            consider(result, label, commands, 'sequence')
    return winner, log


def compete(canvas, layer, paths, options, mask, reference, before, *,
            retry=True, specialize=False, sequences=False, goal='balanced', expose_commands=False,
            painter_review=False):
    """Only on an isolated preview canvas, render a fallback for explicit review."""
    review = {} if painter_review else None
    winner, log = _select(canvas, layer, paths, options, mask, reference, before,
                          retry=retry, specialize=specialize, sequences=sequences, goal=goal, review=review)
    recommended = winner is not None
    if not recommended and review:
        winner = review['candidate']
        log['review_reason'] = review['reason']
    count = 0
    name = route = None
    commands = []
    if winner:
        _, name, commands, route = winner
        try:
            for brush, strokes in commands:
                drawn = draw(canvas, layer, brush, strokes, technique=name, commit=True)
                if not drawn:
                    raise RuntimeError('Failed to replay accepted workflow')
                count += drawn
            if recommended and getattr(canvas, 'oil_journal', None):
                canvas.oil_journal.write('accepted', technique=name, planner=route)
        except BaseException:
            restore(canvas)
            raise
        canvas._undo_stack.clear()
        canvas.timeline.clear()
    log.update(technique=name, planner=route, drawn=count, keep=bool(count) and recommended)
    if expose_commands:
        log['commands'] = [dict(brush=brush, strokes=strokes) for brush, strokes in commands]
    return np.asarray(canvas.render()), log


def trial_step(canvas, layer, paths, options, mask, reference, before, *,
               remaining_budget=None, retry=True, specialize=False, sequences=True, goal='balanced'):
    """Compare stop, single-step, and sequence gains from the same initial state.

    Returns (rendered_rgb, log) where log['action'] is one of:
    - 'commit': a winning single-step or sequence improved the region within budget
    - 'switch_region': no candidate beat the stop baseline ('no_gain')
    - 'stop': budget exhausted ('over_budget') or failure recovered ('failure_restored')
    """
    before_fp = fingerprint(canvas)
    stop_baseline = {'action': 'stop', 'score': 0.0, 'local_gain': 0.0, 'global_gain': 0.0, 'cost': 0}
    base_log = {
        'action': 'stop',
        'reason': 'over_budget',
        'keep': False,
        'drawn': 0,
        'technique': None,
        'planner': None,
        'stop_baseline': stop_baseline,
        'best_single': None,
        'best_sequence': None,
        'restored': True,
    }
    if remaining_budget is not None and remaining_budget <= 0:
        return np.asarray(canvas.render()), base_log
    if not paths:
        base_log['reason'] = 'no_paths'
        base_log['action'] = 'switch_region'
        return np.asarray(canvas.render()), base_log

    bounded_paths = paths[:remaining_budget] if remaining_budget is not None else paths
    exp = mirror(canvas)
    try:
        _, log = compete(
            exp, layer, bounded_paths, options, mask, reference, before,
            retry=retry, specialize=specialize, sequences=sequences, goal=goal, expose_commands=True,
        )
    except BaseException as exc:
        restore(canvas)
        base_log['reason'] = 'failure_restored'
        base_log['error'] = str(exc)
        base_log['restored'] = fingerprint(canvas) == before_fp
        return np.asarray(canvas.render()), base_log

    trials = log.get('trials', [])
    seq_logs = log.get('sequences', [])
    best_single = max(trials, key=lambda t: t.get('score', float('-inf')), default=None)
    best_sequence = max(
        (s['steps'][-1] | {'technique': s['technique'], 'paths': s['paths']} for s in seq_logs if s.get('steps')),
        key=lambda s: s.get('score', float('-inf')),
        default=None,
    )
    log['stop_baseline'] = stop_baseline
    log['best_single'] = best_single
    log['best_sequence'] = best_sequence

    if not log.get('keep'):
        log.update(action='switch_region', reason='no_gain', drawn=0, keep=False, restored=fingerprint(canvas) == before_fp)
        return np.asarray(canvas.render()), log

    if remaining_budget is not None and log.get('drawn', 0) > remaining_budget:
        log.update(action='stop', reason='over_budget', drawn=0, keep=False, restored=fingerprint(canvas) == before_fp)
        return np.asarray(canvas.render()), log

    undo_before = len(canvas._undo_stack)
    try:
        committed = 0
        for cmd in log.get('commands', []):
            count = draw(canvas, layer, cmd['brush'], cmd['strokes'], technique=log.get('technique'), commit=True)
            if not count:
                raise RuntimeError('Failed to commit winning trial commands')
            committed += count
    except BaseException as exc:
        while len(canvas._undo_stack) > undo_before:
            canvas.undo(1)
        log.update(
            action='stop',
            reason='failure_restored',
            error=str(exc),
            drawn=0,
            keep=False,
            restored=fingerprint(canvas) == before_fp,
        )
        return np.asarray(canvas.render()), log

    log.update(action='commit', reason='accepted', drawn=committed, keep=True, restored=False)
    return np.asarray(canvas.render()), log
