"""Revisit marked details on a separate paint layer and audit all labeled regions."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import plan
from engine.oil_structure import Structure
from examples.oil_benchmark import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('control',type=Path)
    args = parser.parse_args()
    folder = args.run
    labels = np.asarray(Image.open(folder/'labels.png'))
    regions = json.loads((folder/'regions.json').read_text())
    src = Image.open(args.reference).convert('RGB')
    src.thumbnail((900,900),Image.Resampling.LANCZOS)
    ref = np.asarray(src)
    c = MyPaintCanvas.from_ora(folder/'oil.ora')
    canvas = np.asarray(c.render())
    base = np.asarray(Image.open(args.control/'oil.png').convert('RGB'))
    if base.shape != ref.shape or canvas.shape != ref.shape or labels.shape != ref.shape[:2]:
        raise ValueError('Reference, base, labels and painting must match in size')
    def score(img):
        diff = cv2.absdiff(ref,img).mean(axis=2)
        return dict(**metrics(ref,img),regions={r['name']:float(diff[labels==i].mean())
                    for i,r in enumerate(regions) if np.any(labels==i)})
    audit = dict(control=score(base),guided=score(canvas),rounds=[])
    rng = np.random.default_rng(317)
    # Box-confined small brush work. The frame beyond each silhouette is protected.
    for i,region in enumerate(regions):
        if region['kind'] not in ('detail','line','cloth'):
            continue
        mask = labels==i
        if not mask.any():
            continue
        x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
        roi = np.s_[y:y+h,x:x+w]
        crop = ref[roi]
        local = dict(region,box=[0,0,1,1])
        local.pop('point',None)
        local.pop('line',None)
        guide = Structure(crop,[],dict(regions=[local]))
        c.selection_mask = mask.astype(np.float32)[:,:,None]
        for size in (3,2):
            budget = min(1400,max(60,int(mask.sum()/12)))
            proposals = plan(crop,canvas[roi],size,rng,budget,focus=mask[roi],structure=guide)
            if not proposals:
                break
            for s in proposals:
                for point in s['points']:
                    point[0] = (x+point[0]*w)/c.width
                    point[1] = (y+point[1]*h)/c.height
                s.update(thickness=.13,opacity=.54,organic=.025)
            n = c.draw_brush_strokes('05 local review','detail','oil_flat',proposals,capture_every=0)
            new = np.asarray(c.render())
            diff = cv2.absdiff(ref,new).mean(axis=2)-cv2.absdiff(ref,canvas).mean(axis=2)
            keep = bool(diff[mask].mean()<0 and diff.sum()<0)
            if n and not keep:
                c.undo()
            c.timeline.clear()
            c._undo_stack.clear()
            canvas = np.asarray(c.render())
            audit['rounds'].append(dict(name=region['name'],size=size,count=n,keep=keep))
    c.clear_selection()
    audit['reviewed'] = score(canvas)
    (folder/'review.json').write_text(json.dumps(audit,indent=2))
    c.render().save(folder/'review.png')
    c.export_ora(folder/'review.ora')
    c.close()


if __name__=='__main__':
    main()
