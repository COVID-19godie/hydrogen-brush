"""Local refinement in chosen x0,y0,x1,y1 pixel boxes of a finished ORA."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import plan
from examples.oil_benchmark import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('--region',nargs=4,type=int,action='append',required=True)
    args = p.parse_args()
    path = args.run
    info = json.loads((path/'report.json').read_text())
    if hashlib.sha256(args.image.read_bytes()).hexdigest() != info['sha256']:
        p.error('Reference does not match the base run')
    c = MyPaintCanvas.from_ora(path/'finish.ora')
    c.set_paper_style('canvas',grain=0)
    ref = Image.open(args.image).convert('RGB')
    ref.thumbnail(info['size'],Image.Resampling.LANCZOS)
    ref = np.array(ref)
    rng = np.random.default_rng(2026)
    current = np.array(c.render())
    log = []
    for i,(left,top,right,bottom) in enumerate(args.region):
        if not (0<=left<right<=c.width and 0<=top<bottom<=c.height):
            p.error('Region outside canvas')
        box = np.s_[top:bottom,left:right]
        target = ref[box]
        h,w = target.shape[:2]
        layer = f'focus_{i}'
        c.create_layer(layer)
        result = dict(box=args.region[i],before=metrics(target,current[box]),rounds=[])
        for size in (4,3,3):
            strokes = plan(target,current[box],size,rng,720)
            if not strokes:
                break
            for stroke in strokes:
                for pt in stroke['points']:
                    pt[0],pt[1] = (left+pt[0]*w)/c.width,(top+pt[1]*h)/c.height
                stroke['size_px'] *= 1.18
            n = c.draw_brush_strokes(layer,'detail','smudge_paint',strokes,capture_every=0)
            candidate = np.array(c.render())
            def better(area):
                return cv2.absdiff(ref[area],candidate[area]).sum()<cv2.absdiff(ref[area],current[area]).sum()
            keep = better(box) and better(np.s_[:,:])
            if keep:
                current = candidate
            else:
                c.undo()
                current = np.array(c.render())
            c.timeline.clear()
            c._undo_stack.clear()
            result['rounds'].append(dict(count=n,kept=bool(keep)))
        result['after'] = metrics(target,current[box])
        log.append(result)
    summary = dict(regions=log,final=metrics(ref,current))
    (path/'focus.json').write_text(json.dumps(summary,indent=2))
    c.render().save(path/'focus.png')
    c.export_ora(path/'focus.ora')
    c.close()


if __name__=='__main__':
    main()
