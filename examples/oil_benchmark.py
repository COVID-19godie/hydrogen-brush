"""Physical stroke benchmark. Run with python -m examples.oil_benchmark IMAGE OUT."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from engine.oil_planner import plan
from engine.techniques.quality import features, measure
from engine.mypaint_canvas import MyPaintCanvas

# Brush diameter (at 900px), target blurred channel MAE, maximum rounds.
STAGES = [(62, 16, 6), (32, 12, 6), (16, 10, 6), (8, 8, 6), (4, 7, 7), (2, 6, 8)]


def metrics(ref, image):
    def lab(x):
        return cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    delta = lab(ref) - lab(image)
    return dict(rgb_mae=float(cv2.absdiff(ref, image).mean()),
                deltaE76=float(np.linalg.norm(delta, axis=2).mean()),
                lightness_mae=float(np.abs(delta[:, :, 0]).mean()),
                **measure(features(ref), image))


def blur(img, size):
    return cv2.GaussianBlur(img, (0, 0), max(.65, size/5))


def propose(target, error, size, rng):
    """Sample high-error cells, following the local structure tensor tangent."""
    h, w = error.shape
    gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = [cv2.Sobel(gray, cv2.CV_32F, i, 1-i) for i in (1, 0)]
    angle = .5*np.arctan2(blur(2*gx*gy, size), blur(gx*gx-gy*gy, size)) + np.pi/2
    step = max(4, int(size*1.15))
    score = error * rng.uniform(.55, 1, error.shape)
    rows, cols = (h+step-1)//step, (w+step-1)//step
    score = np.pad(score, ((0,rows*step-h),(0,cols*step-w)), constant_values=-1)
    cells = score[:rows*step, :cols*step].reshape(rows, step, cols, step)
    best = cells.transpose(0, 2, 1, 3).reshape(rows*cols, -1).argmax(axis=1)
    ids = np.arange(len(best))
    ys = ids//cols*step + best//step
    xs = ids%cols*step + best%step
    strokes = []
    for i in np.argsort(-score[ys, xs])[:min(12000, len(ids))]:
        y, x = int(ys[i]), int(xs[i])
        if error[y, x] < 5:
            continue
        a = angle[y, x] + rng.normal(0, .13)
        if gx[y,x]**2 + gy[y,x]**2 < 16:
            a = rng.uniform(-.65, .35)
        dx, dy = float(np.cos(a)), float(np.sin(a))
        width = max(3., size*rng.uniform(.76, 1.16))
        length = width*rng.uniform(.85, 1.55)
        col = target[y, x].astype(float)
        for sign in (-1, 1):
            xx = int(np.clip(x+sign*dx*length, 0, w-1))
            yy = int(np.clip(y+sign*dy*length, 0, h-1))
            if np.linalg.norm(target[yy, xx]-col) > 35:
                length = max(width*.72, length*.66)
        bend = width*rng.uniform(-.17, .17)
        pts = [[(x+t*dx-k*dy)/w, (y+t*dy+k*dx)/h, pressure]
               for t,k,pressure in [(-length,0,.76),(0,bend,.96),(length,0,.72)]]
        strokes.append(dict(points=pts, color=col.astype(int).tolist(), size_px=width,
                            taper=False, organic=.14, opacity=.89))
    return strokes


def main():
    from engine.hybrid_painter import paint_layered_oil_underpainting, paint_pt_region
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--baseline', type=Path)
    ap.add_argument('--size', type=int, default=900)
    ap.add_argument('--review', action='store_true')
    ap.add_argument('--adaptive', action='store_true')
    args = ap.parse_args()
    out = args.out
    src = Image.open(args.image).convert('RGB')
    src.thumbnail((args.size, args.size), Image.Resampling.LANCZOS)
    w, h = src.size
    if min(w,h)<128:
        ap.error('short edge must be at least 128px')
    out.mkdir(parents=True, exist_ok=False)
    ref = np.array(src)
    report = dict(sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
                  size=[w,h], stages=[], results={})
    def save():
        (out/'report.json').write_text(json.dumps(report, indent=2))
    def record(key, image, **kw):
        image.save(out/f'{key}.png')
        data = dict(**metrics(ref, np.asarray(image)), **kw)
        report['results'][key] = data
        print(key, data, flush=True)
        save()
    if args.baseline:
        base = Image.open(args.baseline).convert('RGB')
        if abs(base.width/base.height-w/h)>.005:
            ap.error('baseline aspect ratio mismatch')
        record('A', base.resize((w,h), Image.Resampling.LANCZOS))
    for key in ('B','C'):
        start = time.monotonic()
        c = MyPaintCanvas(w,h,grain=0)
        # Only the analysis buffer holds the reference. Never add a reference layer.
        c._ref_rgb = ref.copy()
        if key == 'B':
            info = paint_pt_region(c, str(args.image), brush_type='blend_paint',
                                   max_strokes=100000, max_layers=5)
        else:
            info = paint_layered_oil_underpainting(c, str(args.image), max_layers=5)
        c.timeline.clear()
        c._undo_stack.clear()
        record(key, c.render(), seconds=time.monotonic()-start, info=info)
        if key == 'B':
            c.close()
    refine(c, ref, report, out, record, save, args.review, args.adaptive)
    c.close()


def refine(c, ref, report, out, record, save, review, adaptive=False):
    start = time.monotonic()
    rng = np.random.default_rng(2026)
    accepted = 0
    raw = np.asarray(c.render())
    for idx,(diameter,goal,limit) in enumerate(STAGES,1):
        size = min(min(ref.shape[:2])//3, max(3,round(diameter*max(ref.shape[:2])/900)))
        target = blur(ref, size)
        layer = f'pass_{idx}'
        c.create_layer(layer)
        def residual(img):
            return cv2.absdiff(target, blur(img, size)).mean(axis=2)
        error = residual(raw)
        stage = dict(size=size, goal=goal, initial=float(error.mean()), rounds=[])
        report['stages'].append(stage)
        stale = 0
        status = 'budget'
        for iteration in range(limit):
            if adaptive:
                budget = (400,1200,2900,5400,7900,9600)[idx-1]
                strokes = plan(target, raw, size, rng, budget)
            else:
                strokes = propose(target, error, size, rng)
            if not strokes:
                status = 'goal' if error.mean() <= goal else 'empty'
                break
            brush = 'blend_paint' if iteration%3 != 2 or diameter > 20 else 'calligraphy'
            n = c.draw_brush_strokes(layer, 'refine', brush, strokes, capture_every=0)
            candidate = np.asarray(c.render())
            after = residual(candidate)
            gain = float(error.mean()-after.mean())
            keep = gain>0 and cv2.absdiff(ref,candidate).mean() < cv2.absdiff(ref,raw).mean()
            stage['rounds'].append(dict(brush=brush, count=n, gain=gain, kept=bool(keep)))
            if keep:
                accepted += n
                raw, error = candidate, after
            else:
                c.undo()
                raw = np.asarray(c.render())
                error = residual(raw)
            c.timeline.clear()
            c._undo_stack.clear()
            stale = stale+1 if not keep or gain<.035 else 0
            if error.mean() <= goal and iteration >= 3:
                status = 'goal'
                break
            if stale>=2:
                status = 'stalled'
                break
        stage.update(status=status, final=float(error.mean()))
        Image.fromarray(raw).save(out/f'{layer}.png')
        Image.fromarray(np.clip(error*5,0,255).astype('uint8')).save(out/f'{layer}_error.png')
        save()
        print(layer,status,error.mean(),flush=True)
        if review:
            import sys
            answer = input('Review checkpoint. Enter next to advance, or stop: ').strip() if sys.stdin.isatty() else 'stop'
            stage['review'] = answer
            if answer != 'next':
                break
        elif status != 'goal':
            break
    record('D',c.render(),added_strokes=accepted,seconds_including_review=time.monotonic()-start)
    c.export_ora(out/'D.ora')


if __name__ == '__main__':
    main()
