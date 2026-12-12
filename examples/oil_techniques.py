"""Apply one bounded, region-aware technique pass to a reviewed ORA."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from engine.techniques.proposals import groups
from engine.techniques.trial import compete
from examples.oil_benchmark import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--budget',type=int,default=8500)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--control',action='store_true')
    mode.add_argument('--rules-only',action='store_true')
    args = p.parse_args()
    if args.budget<1:
        p.error('budget must be positive')
    src,out = args.run,args.out
    c = MyPaintCanvas.from_ora(src/'review.ora')
    labels = np.asarray(Image.open(src/'labels.png'))
    items = json.loads((src/'regions.json').read_text())
    img = Image.open(args.reference).convert('RGB')
    img.thumbnail((c.width,c.height),Image.Resampling.LANCZOS)
    ref = np.asarray(img)
    current = np.asarray(c.render())
    if current.shape!=ref.shape or labels.shape!=ref.shape[:2]:
        p.error('Image, masks and project must align')
    out.mkdir(parents=True,exist_ok=False)
    layer = next((l for l in reversed(c.layers) if l.oil is not None and l.name=='04 accents'),None)
    if layer is None:
        layer = next(l for l in reversed(c.layers) if l.oil is not None)
    trace = dict(before=metrics(ref,current),batches=[])
    work = list(groups(ref,current,labels,items,layer.oil[:,:,1],args.budget))
    for i,choice,paths in work:
        mask = labels==i
        c.selection_mask = mask.astype(np.float32)[:,:,None]
        material = choice.name in ('wet_on_wet','sgraffito')
        target = layer.name if material else '06 technique'
        options = ['flat'] if args.control else [choice.name]
        if not args.control and not args.rules_only:
            options.append('flat')
        current,batch = compete(c,target,paths,options,mask,ref,current)
        trace['batches'].append(dict(region=items[i]['name'],reason=choice.reason,
                                     suggested=choice.name,input=len(paths),**batch))
    c.clear_selection()
    trace['after'] = metrics(ref,current)
    trace['accepted'] = sum(b['drawn'] for b in trace['batches'] if b['keep'])
    trace['proposed'] = sum(b['input'] for b in trace['batches'])
    (out/'report.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2))
    Image.fromarray(current).save(out/'painting.png')
    c.export_ora(out/'painting.ora')
    print(trace['before'],trace['after'],trace['accepted'])
    c.close()


if __name__=='__main__':
    main()
