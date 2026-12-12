"""Propose strokes grouped by region and required technique."""
from collections import defaultdict

import cv2
import numpy as np

from engine.oil_planner import plan
from .decision import choose


def groups(ref, current, labels, items, wet, budget, region=None):
    """Freeze candidate paths before painting so brush choices can be compared."""
    residual = cv2.absdiff(ref,current).mean(axis=2)
    gray = cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY).astype(np.float32)
    delta = gray-cv2.cvtColor(current,cv2.COLOR_RGB2GRAY).astype(np.float32)
    texture = np.abs(gray-cv2.GaussianBlur(gray,(0,0),2))
    rng = np.random.default_rng(2026)
    remaining = budget
    for i,item in enumerate(items):
        if remaining<=0:
            break
        if region and item['name'] != region:
            continue
        mask = labels==i
        if not mask.any() or residual[mask].mean()<2:
            continue
        x,y,w,h = cv2.boundingRect(mask.astype('uint8'))
        roi = np.s_[y:y+h,x:x+w]
        kind = item['kind']
        size = 2 if kind in ('detail','line') else 3
        paths = plan(ref[roi],current[roi],size,rng,
                     min(remaining,max(30,int(budget*mask.mean()))),focus=mask[roi])
        batches = defaultdict(list)
        for j,st in enumerate(paths):
            for pt in st['points']:
                pt[0],pt[1] = (x+w*pt[0])/labels.shape[1],(y+h*pt[1])/labels.shape[0]
            mx,my,_ = st['points'][1]
            iy,ix = int(my*labels.shape[0]),int(mx*labels.shape[1])
            if not (0<=iy<labels.shape[0] and 0<=ix<labels.shape[1] and mask[iy,ix]):
                continue
            st.update(seed=j,opacity=.58,organic=.04)
            choice = choose(kind,bright=delta[iy,ix]>12,wet=wet[iy,ix]>.25,
                            textured=texture[iy,ix]>7,
                            groove=kind=='grass' and delta[iy,ix]<-25 and texture[iy,ix]>13)
            batches[choice].append(st)
        for choice,strokes in batches.items():
            remaining -= len(strokes)
            yield i,choice,strokes
