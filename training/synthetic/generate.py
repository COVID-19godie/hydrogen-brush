#!/usr/bin/env python3
"""Reproducible one-stroke physical-paint samples, sharded by seed."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from training.synthetic.render_sample import render


def sample(seed: int, size: int) -> tuple[Image.Image, Image.Image, dict]:
    rng = random.Random(seed)
    bg = tuple(rng.randrange(32, 225) for _ in range(3))
    before = Image.new("RGB", (size,size), bg)
    # Broad legal ranges, one continuous trajectory, deterministic seed.
    x, y = rng.uniform(.15, .85), rng.uniform(.15, .85)
    dx, dy = rng.uniform(-.18, .18), rng.uniform(-.18, .18)
    points = [[x, y, .65, 0.0], [max(.03,min(.97,x+dx)),max(.03,min(.97,y+dy)),.8,.12]]
    color = [rng.randrange(20, 236) for _ in range(3)]
    brush = "oil_flat"
    action = {"layer":"midground","stage":"training","brush_type":brush,"strokes":[{"points":points,"color":color,"size_px":rng.uniform(3, max(4,size*.18)),"opacity":rng.uniform(.45,.95),"paint_load":rng.uniform(.55,1.0)}],"capture_every":0}
    after = render(seed,size,list(bg),action["strokes"][0])
    return before, after, action


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--count",type=int,default=100)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--size",type=int,default=64)
    p.add_argument("--seed",type=int,default=260612)
    a=p.parse_args()
    if a.count<1 or a.count>10000 or a.start<0 or a.size not in (64,128):p.error("count 1..10000, start >= 0, size 64 or 128")
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    manifest=root/'manifest.jsonl'
    existing=set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            existing.add(json.loads(line)['id'])
    with manifest.open('a') as log:
        for i in range(a.start,a.start+a.count):
            sid=a.seed+i; key=f"s{sid:010d}"
            if key in existing:continue
            tic=time.perf_counter();before,after,action=sample(sid,a.size)
            pair=root/key;pair.mkdir(exist_ok=False)
            before.save(pair/'before.png');after.save(pair/'after.png')
            rec={"id":key,"seed":sid,"size":a.size,"engine":"git-source","action":action,"elapsed_s":round(time.perf_counter()-tic,6),"sha256":{"before":hashlib.sha256((pair/'before.png').read_bytes()).hexdigest(),"after":hashlib.sha256((pair/'after.png').read_bytes()).hexdigest()}}
            log.write(json.dumps(rec,separators=(',',':'))+'\n');log.flush()

if __name__=='__main__':main()
