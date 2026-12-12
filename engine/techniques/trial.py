"""Compare whole batches on a dedicated experiment canvas, not a live user session."""
import cv2
import numpy as np

from .quality import features, measure, detail_paths
from . import prepare
from .decision import verdict


def compete(canvas, layer, paths, options, mask, reference, before, *, retry=True):
    if canvas._undo_stack or canvas.timeline:
        raise ValueError("Trial requires a fresh experiment canvas")
    target = features(reference)
    baseline = measure(target, before, mask)
    trials = []
    winner = None
    for name in options:
        if name == 'flat':
            brush, strokes = 'oil_flat',[dict(s, thickness=.13) for s in paths]
        else:
            brush,strokes = prepare(name,paths)
        count = canvas.draw_brush_strokes(layer,'detail',brush,strokes,capture_every=0)
        candidate = np.asarray(canvas.render())
        diff = cv2.absdiff(reference,before).mean(axis=2)-cv2.absdiff(reference,candidate).mean(axis=2)
        local,overall = float(diff[mask].mean()),float(diff.mean())
        quality = measure(target, candidate, mask)
        edge = quality['edge_f1'] - baseline['edge_f1']
        texture = baseline['texture_mae'] - quality['texture_mae']
        ok,reason = verdict(local,overall,edge_gain=edge,texture_gain=texture)
        score = local + texture + 100*edge
        trials.append(dict(technique=name,drawn=count,local_gain=local,global_gain=overall,
                           edge_gain=edge,texture_gain=texture,score=score,eligible=ok,decision=reason))
        if count and ok and (winner is None or score>winner[0]):
            winner = score,name,brush,strokes
        if count:
            canvas.undo()
        canvas.timeline.clear()
    if not winner and retry and len(paths) >= 30:
        subset = detail_paths(target, before, paths)
        if 0 < len(subset) < len(paths):
            result, log = compete(canvas, layer, subset, options, mask, reference, before, retry=False)
            log['retry_input'] = len(subset)
            log['initial_trials'] = trials
            return result, log
    count = 0
    name = None
    if winner:
        _,name,brush,strokes = winner
        count = canvas.draw_brush_strokes(layer,'detail',brush,strokes,capture_every=0)
        canvas._undo_stack.clear()
        canvas.timeline.clear()
    return np.asarray(canvas.render()),dict(technique=name,drawn=count,keep=bool(count),trials=trials)
