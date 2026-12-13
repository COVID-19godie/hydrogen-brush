"""Windows compatible CPU renderer for generated synthetic stroke samples."""
from __future__ import annotations
import numpy as np
from PIL import Image
from engine.oil_engine import deposit, linen

def render(seed:int,size:int,bg:list[int],stroke:dict)->Image.Image:
    rng=np.random.default_rng(seed)
    fabric=linen(size,size)
    rgba=np.zeros((size,size,4),dtype=np.uint8)
    fields=np.zeros((size,size,2),dtype=np.float32)
    deposit(rgba,fields,fabric,"oil_flat",stroke,stroke["color"],stroke["size_px"],stroke["opacity"],seed)
    rgb=np.broadcast_to(np.asarray(bg,dtype=np.uint8),(size,size,3)).copy()
    alpha=rgba[:,:,3:4].astype(np.float32)/255
    rgb=np.clip(rgba[:,:,:3]*alpha+rgb*(1-alpha),0,255).astype(np.uint8)
    return Image.fromarray(rgb,"RGB")
