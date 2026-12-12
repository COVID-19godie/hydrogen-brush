"""Compare whole batches on a dedicated experiment canvas, not a live user session."""
import cv2
import numpy as np

from .quality import features, measure, detail_paths, promising_centers
from . import prepare
from .planners import plan
from .decision import verdict, rank
from .sequences import workflow, evaluate, restore, draw


def _select(canvas, layer, paths, options, mask, reference, before, *, retry, specialize, sequences, goal):
    if canvas._undo_stack or canvas.timeline:
        raise ValueError("Trial requires a fresh experiment canvas")
    target = features(reference)
    baseline = measure(target, before, mask)
    trials = []
    winner = None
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
            count = draw(canvas, layer, brush, strokes)
            result = judge()
            if route == 'shared' and retry and not result['eligible'] and len(paths) >= 30:
                candidate = np.asarray(canvas.render())
                diff = cv2.absdiff(reference,before).mean(2)-cv2.absdiff(reference,candidate).mean(2)
                promising |= promising_centers(target, before, candidate, diff)
            trials.append(dict(technique=name, planner=route, paths=len(lines), drawn=count, **result))
            if count and result['eligible'] and (winner is None or result['score'] > winner[0]):
                winner = result['score'], name, [(brush, strokes)], route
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
                                  retry=False, specialize=specialize, sequences=False, goal=goal)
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
            if result['eligible'] and (winner is None or result['score'] > winner[0]):
                winner = result['score'], label, commands, 'sequence'
    return winner, log


def compete(canvas, layer, paths, options, mask, reference, before, *,
            retry=True, specialize=False, sequences=False, goal='balanced'):
    winner, log = _select(canvas, layer, paths, options, mask, reference, before,
                          retry=retry, specialize=specialize, sequences=sequences, goal=goal)
    count = 0
    name = route = None
    if winner:
        _, name, commands, route = winner
        try:
            for brush, strokes in commands:
                drawn = draw(canvas, layer, brush, strokes)
                if not drawn:
                    raise RuntimeError('Failed to replay accepted workflow')
                count += drawn
        except Exception:
            restore(canvas)
            raise
        canvas._undo_stack.clear()
        canvas.timeline.clear()
    log.update(technique=name, planner=route, drawn=count, keep=bool(count))
    return np.asarray(canvas.render()), log
