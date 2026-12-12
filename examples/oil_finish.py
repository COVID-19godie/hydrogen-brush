"""Run after oil_benchmark. Add real edge strokes, keeping the base ORA intact."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import bristles
from examples.oil_benchmark import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path)
    p.add_argument('run', type=Path)
    args = p.parse_args()
    path = args.run
    info = json.loads((path/'report.json').read_text())
    if hashlib.sha256(args.image.read_bytes()).hexdigest() != info['sha256']:
        p.error('Expected the same reference as the base run')
    ref = Image.open(args.image).convert('RGB')
    ref.thumbnail(info['size'], Image.Resampling.LANCZOS)
    target = np.array(ref)
    c = MyPaintCanvas.from_ora(path/'D.ora')
    c.set_paper_style('canvas', grain=0)
    rng = np.random.default_rng(2026)
    native = max(ref.size)>1200
    c.create_layer('bristle highlights and shadows')
    current = np.array(c.render())
    before = metrics(target,current)
    log = dict(start=before, rounds=[])
    for width in ([6,4,4] if native else [4,4]):
        strokes = bristles(target,current,rng,12000 if native else 5700,width)
        if not strokes:
            break
        n = c.draw_brush_strokes('bristle highlights and shadows','detail',
                                 'smudge_paint',strokes,capture_every=0)
        candidate = np.array(c.render())
        m = metrics(target,candidate)
        keep = m['rgb_mae']<before['rgb_mae'] and m['edge_f1']>before['edge_f1']
        log['rounds'].append(dict(count=n,metrics=m,kept=bool(keep)))
        if keep:
            before,current = m,candidate
        else:
            c.undo()
            current = np.array(c.render())
            before = metrics(target,current)
        c.timeline.clear()
        c._undo_stack.clear()
    log['final'] = before
    print(log)
    Image.fromarray(current).save(path/'finish.png')
    c.export_ora(path/'finish.ora')
    (path/'finish.json').write_text(json.dumps(log,indent=2))
    c.close()


if __name__ == '__main__':
    main()
