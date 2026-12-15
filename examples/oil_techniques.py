"""Apply one bounded, region-aware technique pass to a reviewed ORA."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from engine.techniques.proposals import groups
from engine.techniques.decision import GOALS
from engine.techniques.trial import compete
from engine.techniques.replay import Journal, identity, sources
from examples.oil_benchmark import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--budget',type=int,default=8500)
    p.add_argument('--seed',type=int,default=0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--control',action='store_true')
    mode.add_argument('--rules-only',action='store_true')
    p.add_argument('--shared-only',action='store_true',help='Disable technique-specific path trials')
    p.add_argument('--single-only', action='store_true')
    p.add_argument('--region', help='Only refine a named region')
    p.add_argument('--goal', choices=GOALS, default='balanced')
    args = p.parse_args()
    if args.budget<1:
        p.error('budget must be positive')
    src,out = args.run,args.out
    t_start = time.perf_counter()
    inputs = sources(args.reference, src)
    signature = identity(inputs)
    c = MyPaintCanvas.from_ora(inputs['review.ora'])
    labels = np.asarray(Image.open(inputs['labels.png']))
    items = json.loads(inputs['regions.json'].read_text())
    if args.region and args.region not in {item['name'] for item in items}:
        p.error('Available regions: ' + ', '.join(item['name'] for item in items))
    img = Image.open(args.reference).convert('RGB')
    img.thumbnail((c.width,c.height),Image.Resampling.LANCZOS)
    ref = np.asarray(img)
    current = np.asarray(c.render())
    if current.shape!=ref.shape or labels.shape!=ref.shape[:2]:
        p.error('Image, masks and project must align')
    load_s = round(time.perf_counter() - t_start, 4)
    out.mkdir(parents=True,exist_ok=False)
    journal = c.oil_journal = Journal(out, signature, vars(args))
    try:
        run(args, c, labels, items, ref, current, out, journal, signature=signature, load_s=load_s, t_start=t_start)
    except BaseException as exc:
        journal.write('failed', error=str(exc))
        raise
    finally:
        c.close()


def run(args, c, labels, items, ref, current, out, journal, *, signature=None, load_s=0.0, t_start=None):
    t_run = time.perf_counter()
    layer = next((l for l in reversed(c.layers) if l.oil is not None and l.name=='04 accents'),None)
    if layer is None:
        layer = next(l for l in reversed(c.layers) if l.oil is not None)
    trace = dict(
        goal=args.goal,
        region=args.region,
        seed=getattr(args, 'seed', 0),
        budget=args.budget,
        inputs_sha256=(signature or {}).get('inputs', {}),
        before=metrics(ref,current),
        batches=[],
    )
    t_prop0 = time.perf_counter()
    work = list(groups(ref,current,labels,items,layer.oil[:,:,1],args.budget,args.region))
    proposals_s = round(time.perf_counter() - t_prop0, 4)
    t_trial0 = time.perf_counter()
    for i,choice,paths in work:
        journal.region = int(i)
        mask = labels==i
        c.selection_mask = mask.astype(np.float32)[:,:,None]
        material = choice.name in ('wet_on_wet','sgraffito')
        target = layer.name if material else '06 technique'
        options = ['flat'] if args.control else [choice.name]
        if not args.control and not args.rules_only:
            options.append('flat')
        current,batch = compete(c,target,paths,options,mask,ref,current,specialize=not args.shared_only,
                                sequences=not (args.single_only or args.control or args.shared_only), goal=args.goal)
        trace['batches'].append(dict(region=items[i]['name'],reason=choice.reason,
                                     suggested=choice.name,input=len(paths),**batch))
    trial_s = round(time.perf_counter() - t_trial0, 4)
    c.clear_selection()
    t_exp0 = time.perf_counter()
    # End this finite pass only. Completion belongs to the painter.
    trace['action'] = 'keep' if any(b['keep'] for b in trace['batches']) else 'review'
    trace['review_required'] = True
    trace['after'] = metrics(ref,current)
    trace['accepted'] = sum(b['drawn'] for b in trace['batches'] if b['keep'])
    trace['proposed'] = sum(b['input'] for b in trace['batches'])
    Image.fromarray(current).save(out/'painting.png')
    c.export_ora(out/'painting.ora')
    export_s = round(time.perf_counter() - t_exp0, 4)
    total_s = round(time.perf_counter() - (t_start if t_start is not None else t_run), 4)
    trace['timings'] = dict(load_s=load_s, proposals_s=proposals_s, trial_s=trial_s, export_s=export_s, total_s=total_s)
    (out/'report.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2))
    kept = [b for b in trace['batches'] if b['keep']]
    summary = dict(action=trace['action'], review_required=True, goal=args.goal, region=args.region,
                   batches=len(work), kept=len(kept), sequences=sum(b['planner']=='sequence' for b in kept),
                   strokes=trace['accepted'], timings=trace['timings'], output=str(out/'painting.ora'))
    journal.finish(c)
    print(json.dumps(summary, ensure_ascii=False))


if __name__=='__main__':
    main()
