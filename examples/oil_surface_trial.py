"""Compare the new oil kernel on frozen Monet paths without re-planning."""
import hashlib
import json
import time
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import bristles
from examples.oil_tuft_trial import measure


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ref', type=Path)
    ap.add_argument('base', type=Path)
    ap.add_argument('control', type=Path)
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    prev = json.loads((args.control/'results.json').read_text())
    assert prev['reference'] == hashlib.sha256(args.ref.read_bytes()).hexdigest()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    c = MyPaintCanvas.from_ora(args.base/'focus.ora')
    c.set_paper_style('canvas', grain=0)
    ref = np.array(Image.open(args.ref).convert('RGB'))
    base = np.array(c.render())
    strokes = bristles(ref, base, np.random.default_rng(2026), 9000, 6)
    for i, st in enumerate(strokes):
        st.update(seed=i, paint_load=.38, opacity=.48, bristle_count=3)
    digest = hashlib.sha256(json.dumps(strokes,sort_keys=True).encode()).hexdigest()
    assert digest == prev['path_hash']
    result = dict(paths=len(strokes), path_hash=digest, control=prev['oil_bristle'], base=prev['base'])
    t = time.monotonic()
    n = c.draw_brush_strokes('oil_surface','detail','oil_impasto',strokes,capture_every=0)
    result.update(painted=n, seconds=time.monotonic()-t)
    c._undo_stack.clear()
    c.timeline.clear()
    for name, options in [('flat',dict(relief=False)),('reverse',dict(light_angle=135)),('oil',{})]:
        img = c.render(**options)
        result[name] = measure(ref,np.array(img))
        img.save(out/f'{name}.png')
    img.thumbnail((724,900),Image.Resampling.LANCZOS)
    img.save(out/'preview.png')
    c.export_ora(out/'oil.ora')
    layer = c.layers[c._find_idx('oil_surface')]
    Image.fromarray(np.clip(layer.oil[:,:,0]*155,0,255).astype('uint8')).save(out/'height.png')
    reopened = MyPaintCanvas.from_ora(out/'oil.ora')
    np.testing.assert_array_equal(layer.oil,reopened.layers[reopened._find_idx('oil_surface')].oil)
    result['reload_max_error'] = int(np.abs(np.array(c.render(),dtype=int)-np.array(reopened.render())).max())
    (out/'results.json').write_text(json.dumps(result,indent=2))
    print(result)
    reopened.close()
    c.close()


if __name__=='__main__':
    main()
