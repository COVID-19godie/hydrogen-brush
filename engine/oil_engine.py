"""CPU relief painter. All distances are canvas pixels, heights are relative units."""
import math

import cv2
import numpy as np

from engine.oil_dynamics import TuftSprings, displace
from engine.canvas_geometry import _densify_polyline, _sample_quad_bezier, _build_canvas_grain
from engine.mps_accel import oil_light_mps, should_use_mps

# nominal thickness, tuft relief, contact threshold, fore-aft radius
PRESETS = {
    "oil_flat": (.28, .25, .08, .52),
    "oil_dry": (.14, .62, .42, .38),
    "oil_impasto": (1.15, .36, .02, .56),
    "oil_knife": (.85, .05, .04, .30),
}


def linen(h, w):
    fiber = _build_canvas_grain(h, w)[:, :, 0]
    yarn = cv2.GaussianBlur(fiber, (5,5), .64)
    return np.clip(.5 + .72*yarn + .09*fiber, 0, 1)


def light(height, fabric, angle=-45., strength=.32):
    """Zero response for a level surface. Fabric relief fades under thick paint."""
    if should_use_mps(height.shape[0], height.shape[1], min_pixels=4_000_000):
        try:
            return oil_light_mps(height, fabric, angle=angle, strength=strength)
        except Exception:
            pass
    surface = height + .32*(fabric-.5)*np.exp(-height*2)
    smooth = cv2.GaussianBlur(surface, (5,5), .78)
    x,y = (cv2.Sobel(smooth, cv2.CV_32F, i, 1-i, scale=.125) for i in (1,0))
    az = math.radians(angle)
    slope = (math.cos(az)*x + math.sin(az)*y)/np.sqrt(1+x*x+y*y)
    return (-strength*slope*np.minimum(height*10,1))[:,:,None]


def path_for(st, w, h, size, seed):
    b = st.get('bezier')
    if b:
        pts = _sample_quad_bezier(b['x0'], b['y0'], b['cx'], b['cy'], b['x1'], b['y1'])
    else:
        pts = [(float(p[0]),float(p[1]),float(p[2]) if len(p)>2 else .85)
               for p in st.get('points',[]) if len(p)>=2]
    if not pts:
        return None
    return _densify_polyline(pts, max_step_px=min(3.,size*.22), w=w,h=h,
                              sharp=st.get('sharp',False),taper=st.get('taper',False),
                              organic=float(st.get('organic',.08)),seed=seed)


def deposit(rgba, fields, fabric, brush, st, color, size, opacity, seed, selection=None):
    """Sweep a flexible tuft profile. One coverage envelope per pass avoids
    making the paint thicker simply because a tablet reports more samples.
    """
    thickness, texture, threshold, depth = PRESETS[brush]
    load = float(np.clip(st.get('paint_load',1.),0,1))
    strength = float(np.clip(st.get('thickness',thickness),0,5))
    wet = float(np.clip(st.get('wetness',.8),0,1))
    pickup = float(np.clip(st.get('pickup',0),0,1))
    push = float(np.clip(st.get('push',0.),0,1))
    elastic = float(np.clip(st.get('elasticity',0.),0,1)) if brush!='oil_knife' else 0.
    scrape = brush=='oil_knife' and st.get('scrape',False)
    if scrape:
        load, strength, pickup = 1., 0., 0.
        push = float(np.clip(st.get('push',.8),0,1))
    h,w = fabric.shape
    points = path_for(st,w,h,size,seed)
    if points is None or min(opacity,load)<=0 or (strength<=0 and not scrape):
        return False
    xy = points[:,:2]
    pressure = np.clip(points[:,2],0,1)
    distance = np.r_[0., np.linalg.norm(np.diff(xy,axis=0),axis=1)]
    spent = np.cumsum(distance*(.25+.75*pressure))/(size*12.)
    radius = size*.5
    pad = int(radius*1.4)+3
    left,top = np.maximum(0,np.floor(xy.min(0)).astype(int)-pad)
    right,bottom = np.minimum([w,h],np.ceil(xy.max(0)).astype(int)+pad)
    if right<=left or bottom<=top:
        return False
    roi = np.s_[top:bottom,left:right]
    old = rgba[roi]
    height, moisture = fields[roi].transpose(2,0,1)
    weave = fabric[roi]
    mask = selection[roi][:,:,0] if selection is not None else None
    envelope = np.zeros_like(height)
    moving = push>0 and np.any(moisture>0)
    if moving:
        motion = np.zeros((*height.shape,2),np.float32)
        force = np.zeros_like(height)
    tint = np.empty_like(old[:,:,:3],dtype=np.float32) if pickup else None
    paint = np.asarray(color,dtype=np.float32)
    if pickup:
        from .oil_pigment import absorption, reflectance, sample_film, wet_contact
        fresh = absorption(paint)
        mix = fresh.copy()
    rng = np.random.default_rng(seed)
    bundles = max(1,min(64,int(st.get('bristle_count',math.ceil(size/1.6)))))
    profile = rng.uniform(1-texture,1+texture,bundles).astype(np.float32)
    spring = TuftSprings(bundles,elastic,rng) if elastic else None
    # The direction lags behind the hand on bends; a knife stays rigid.
    tangent = np.gradient(xy,axis=0) if len(xy)>1 else np.array([[1.,0.]])
    angles = np.unwrap(2*np.arctan2(tangent[:,1],tangent[:,0]))*.5
    heading = angles[0]
    axis = np.arange(-pad,pad+1,dtype=np.float32)
    for (x,y), p, angle, step, used in zip(xy,pressure,angles,distance,spent):
        remaining = 1. if scrape else load-used
        if remaining<=0:
            break
        if p<=0 and not spring:
            continue
        heading += (angle-heading)*(1. if brush=='oil_knife' else 1-math.exp(-step/(size*.16)))
        if spring:
            offsets = spring.advance(step/radius, math.sin(angle-heading)*p, p)
            if p<=0:
                continue
        dx,dy = math.cos(heading),math.sin(heading)
        ix,iy = int(round(x)),int(round(y))
        x0,y0 = max(left,ix-pad),max(top,iy-pad)
        x1,y1 = min(right,ix+pad+1),min(bottom,iy+pad+1)
        if x1<=x0 or y1<=y0:
            continue
        box = np.s_[y0-top:y1-top,x0-left:x1-left]
        X = axis[x0-ix+pad:x1-ix+pad][None,:]+(ix-x)
        Y = axis[y0-iy+pad:y1-iy+pad][:,None]+(iy-y)
        r = radius*(.52+.48*p)
        u = (X*dx+Y*dy)/(r*depth)
        v = (Y*dx-X*dy)/r
        if spring:
            # Interpolate per-tuft deflection into a continuous contact surface.
            v = v - np.interp(v, spring.centers, offsets).astype(np.float32)
        shape = np.maximum(abs(u),abs(v)) if brush=='oil_knife' else np.sqrt(u*u+v*v)
        footprint = np.clip((1-shape)*r+.5,0,1)
        tuft = profile[np.clip(((v+1)*(.5*bundles)).astype(int),0,bundles-1)]
        # Peaks touch first; accumulated paint fills canvas valleys.
        contact = np.clip((weave[box]+np.minimum(height[box],.5)*.7
                           +.52*p+.44*remaining-threshold-.58)*3.6,0,1)
        amount = footprint*tuft*contact*p*min(1.,remaining*4.)*opacity
        if mask is not None:
            amount *= mask[box]
        if moving:
            # Push the contacted film laterally, converging near both shoulders.
            press = footprint*p*opacity*push
            if mask is not None:
                press *= mask[box]
            update = press > force[box]
            shift = np.where(v>=0,1.,-1.)*r*(.20+.16*np.abs(v))*p
            motion[box][:,:,0][update] = -dy*shift[update]
            motion[box][:,:,1][update] = dx*shift[update]
            np.maximum(force[box],press,out=force[box])
        if pickup:
            # Fresh paint feeds the tip as carried pigment is left behind.
            mix += (fresh-mix)*(1-math.exp(-step/(r*3.5)))
            availability, under = sample_film(old[box], height[box], moisture[box], amount)
            if under is not None:
                fraction = pickup*availability*(1-math.exp(-step/(r*2.4)))
                mix += (under-mix)*fraction
            paint = reflectance(mix)
            tint[box][amount>envelope[box]] = paint
        np.maximum(envelope[box],amount,out=envelope[box])
    moved = moving and displace(old,height,moisture,force,motion,mask)
    if scrape:
        return moved
    active = envelope>.002
    if not active.any():
        return moved
    amount = envelope[active]
    alpha = 1-np.exp(-amount*3.4)
    dst = old[active].astype(np.float32)
    retained = dst[:,3]/255*(1-alpha)
    out_a = alpha+retained
    added = amount*strength
    src = paint
    if pickup:
        src = wet_contact(tint[active], dst, height[active], moisture[active], added, pickup)
    dst[:,:3] = (src*alpha[:,None]+dst[:,:3]*retained[:,None])/out_a[:,None]
    dst[:,3] = out_a*255
    old[active] = np.clip(np.rint(dst),0,255).astype(np.uint8)
    moisture[active] = (moisture[active]*height[active]+wet*added)/(height[active]+added)
    height[active] += added
    return True


class OilMixin:
    @property
    def canvas_height(self):
        if getattr(self,'_linen',None) is None:
            self._linen = linen(self.height,self.width)
        return self._linen

    def dry_oil(self, layer, fraction=1.):
        idx = self._find_idx(layer)
        if idx<0:
            raise ValueError(f'Layer not found: {layer}')
        if self.layers[idx].oil is not None:
            self._push_undo()
            self.layers[idx].oil[:,:,1] *= 1.-float(np.clip(fraction,0,1))

    def _draw_oil(self, layer, stage, brush, strokes, color, size_px, opacity, note, capture_every):
        idx = self._find_idx(layer)
        meta = self.layers[idx] if idx>=0 else None
        rgba = self._get_layer_rgba(meta).copy() if meta else np.zeros((self.height,self.width,4),np.uint8)
        fields = meta.oil.copy() if meta and meta.oil is not None else np.zeros((*rgba.shape[:2],2),np.float32)
        drawn = 0
        def sync():
            meta.oil = fields
            self._np_to_layer(meta.ptr,rgba)
            self._mark_dirty(idx)
        for i, st in enumerate(strokes):
            size = float(st.get('size_px') or size_px or 20)
            op = st.get('opacity')
            if op is None:
                op = opacity if opacity is not None else 1.
            col = self._harmonize_color(st.get('color') or color or [25,25,30])
            if not deposit(rgba,fields,self.canvas_height,brush,st,col,
                           max(1.,min(512.,size)),float(np.clip(op,0,1)),
                           int(st.get('seed',i)),self.selection_mask):
                continue
            if not drawn:
                self._push_undo()
                if meta is None:
                    self.create_layer(layer)
                    idx = self._find_idx(layer)
                    meta = self.layers[idx]
            drawn += 1
            if capture_every>0 and drawn%capture_every==0 and i+1<len(strokes):
                sync()
                self.capture_frame(stage,layer,note)
        if drawn:
            sync()
            self.capture_frame(stage,layer,note or f'{brush} ({drawn})')
        return drawn
