"""Independent oil rasterizer from blank linen, no PT or prior painting."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import plan
from examples.oil_benchmark import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--push',type=float,default=0.)
    parser.add_argument('--elasticity',type=float,default=0.)
    parser.add_argument('--regions',type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    img = Image.open(args.reference).convert('RGB')
    img.thumbnail((900,900),Image.Resampling.LANCZOS)
    ref = np.asarray(img)
    structure = None
    if args.regions:
        from engine.hybrid_painter import segment_reference_fastsam
        from engine.oil_structure import Structure
        seg = segment_reference_fastsam(ref,preview_path=str(out/'segments.png'))
        structure = Structure(ref,seg['_masks'],json.loads(args.regions.read_text()))
        (out/'regions.json').write_text(json.dumps(structure.items,indent=2))
        Image.fromarray(structure.labels.astype(np.uint8)).save(out/'labels.png')
    c = MyPaintCanvas(*img.size,bg_color=(163,151,128),grain=0)
    c.oil_strength = .23
    rng = np.random.default_rng(2026)
    canvas = np.asarray(c.render())
    stats = []
    begin = time.monotonic()
    for d,budget,rounds,brush,layer in [
        (70,300,3,'oil_flat','01 ground'),(34,800,3,'oil_flat','01 ground'),
        (17,1650,3,'oil_flat','02 form'),(9,3600,3,'oil_flat','02 form'),
        (5,5200,3,'oil_flat','03 detail'),(3,6200,3,'oil_impasto','04 accents')]:
        target = cv2.GaussianBlur(ref,(0,0),max(.5,d*.16))
        for i in range(rounds):
            strokes = plan(target,canvas,d,rng,budget,structure=structure)
            if not strokes:
                break
            for j,st in enumerate(strokes):
                st.update(seed=j,paint_load=.95,wetness=.6,push=args.push,elasticity=args.elasticity)
                if brush=='oil_impasto':
                    st['thickness'] = .62
            count = c.draw_brush_strokes(layer,'detail',brush,strokes,capture_every=0)
            candidate = np.asarray(c.render())
            keep = cv2.absdiff(ref,candidate).mean()<cv2.absdiff(ref,canvas).mean()
            if not keep and count:
                c.undo()
            canvas = np.asarray(c.render())
            c.timeline.clear()
            c._undo_stack.clear()
            stats.append(dict(size=d,push=args.push,elasticity=args.elasticity,brush=brush,paths=count,keep=bool(keep),
                              seconds=time.monotonic()-begin,**metrics(ref,canvas)))
            if structure:
                stats[-1]['regions'] = structure.errors(ref,canvas)
            print(d,i,count,keep,stats[-1]['rgb_mae'],flush=True)
            if not keep:
                break
        Image.fromarray(canvas).save(out/f'pass_{d}.png')
        (out/'stats.json').write_text(json.dumps(stats,indent=2))
    c.render().save(out/'oil.png')
    c.render(relief=False).save(out/'flat.png')
    c.render(light_angle=135).save(out/'reverse.png')
    c.export_ora(out/'oil.ora')
    c.close()


if __name__=='__main__':
    main()
