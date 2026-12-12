"""A/B test on a frozen set of planned paths over the same physical painting."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import plan, bristles
from examples.oil_benchmark import metrics


def swatches(out):
    c = MyPaintCanvas(840, 475, grain=0)
    for i,load in enumerate([1.,1.,.65,.35,0.]):
        y = .11+i*.195
        stroke = dict(points=[[.055,y,.87],[.36,y-.03,.94],[.63,y+.03,.84],[.94,y,.78]],
                      size_px=66, paint_load=load, taper=False, organic=.06, seed=20,
                      color=[34,80,105])
        c.draw_brush_strokes('swatches','detail','blend_paint' if not i else 'oil_bristle',[stroke])
    c.render().save(out/'swatches.png')
    c.close()


def measure(target, img):
    result = metrics(target,img)
    def contrast(a):
        gray = cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.GaussianBlur(np.abs(gray-cv2.GaussianBlur(gray,(0,0),1.4)),(0,0),5)
    result['texture_mae'] = float(np.abs(contrast(target)-contrast(img)).mean())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--edge',action='store_true')
    args = p.parse_args()
    info = json.loads((args.run/'report.json').read_text())
    if info['sha256'] != hashlib.sha256(args.image.read_bytes()).hexdigest():
        p.error('Reference mismatch')
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    swatches(out)
    ref = Image.open(args.image).convert('RGB')
    ref.thumbnail(info['size'],Image.Resampling.LANCZOS)
    target = np.array(ref)
    rng = np.random.default_rng(2026)
    def load():
        c = MyPaintCanvas.from_ora(args.run/'focus.ora')
        c.set_paper_style('canvas',grain=0)
        return c
    c = load()
    base = np.array(c.render())
    c.close()
    strokes = (bristles(target,base,rng,9000,6) if args.edge
               else plan(target,base,6,rng,6000))
    for i,st in enumerate(strokes):
        st.update(seed=i, paint_load=.38)
        if args.edge:
            st.update(opacity=.48,bristle_count=3)
    digest = hashlib.sha256(json.dumps(strokes,sort_keys=True).encode()).hexdigest()
    results = dict(reference=info['sha256'],path_hash=digest,paths=len(strokes),base=measure(target,base))
    for brush in ['blend_paint','oil_bristle']:
        c = load()
        start = time.monotonic()
        c.draw_brush_strokes('surface','detail',brush,strokes,capture_every=0)
        duration = time.monotonic()-start
        im = c.render()
        im.save(out/f'{brush}.png')
        results[brush] = dict(**measure(target,np.array(im)),seconds=duration)
        if brush == 'oil_bristle':
            # Keep the raw control. Evaluate whole paths, never copy pixel patches.
            c.export_ora(out/'raw.ora')
            gain = (cv2.absdiff(target,base).astype(float)-cv2.absdiff(target,np.asarray(im))).mean(2)
            def gradient_error(image):
                def gradient(img):
                    gray = cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype(np.float32)
                    return np.hypot(cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1))
                return np.abs(gradient(target)-gradient(image))
            gain += .32*(gradient_error(base)-gradient_error(np.asarray(im)))
            accepted = []
            h,w = gain.shape
            for st in strokes:
                points = np.rint(np.array(st['points'])[:,:2]*[w,h]).astype(np.int32)
                x,y,bw,bh = cv2.boundingRect(points)
                pad = int(st['size_px'])+2
                roi = gain[max(0,y-pad):y+bh+pad,max(0,x-pad):x+bw+pad]
                coverage = np.zeros(roi.shape,np.uint8)
                local = points-[max(0,x-pad),max(0,y-pad)]
                cv2.polylines(coverage,[local.astype(np.int32)],False,1,max(1,pad-3))
                if (roi*coverage).sum()>0:
                    accepted.append(st)
            c.close()
            c = load()
            c.draw_brush_strokes('surface','detail',brush,accepted,capture_every=0)
            im = c.render()
            results['filtered'] = dict(**measure(target,np.array(im)),paths=len(accepted))
            im.save(out/'filtered.png')
            c.export_ora(out/'filtered.ora')
            im.thumbnail((724,900),Image.Resampling.LANCZOS)
            im.save(out/'preview.png')
        c.close()
        print(brush,results[brush],flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
