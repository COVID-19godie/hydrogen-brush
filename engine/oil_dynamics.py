"""Distance-driven tuft springs and conservative wet-film redistribution."""
import numpy as np


class TuftSprings:
    """Critically damped lateral springs, integrated in brush radii travelled."""
    def __init__(self, count, elasticity, rng):
        self.offset = np.zeros(count)
        self.velocity = np.zeros(count)
        self.edges = np.linspace(-1., 1., count+1)
        self.centers = (self.edges[:-1]+self.edges[1:])*.5
        self.flex = elasticity*rng.uniform(.72, 1., count)
        self.rate = rng.uniform(3., 6., count)

    def advance(self, travel, bend, pressure):
        # A turn drags the tips to one side. Splay relaxes on pressure release.
        target = self.flex*(.38*bend + .16*(pressure-.55)*self.centers)
        residual = self.offset-target
        slope = self.velocity+self.rate*residual
        decay = np.exp(-self.rate*travel)
        self.offset = target+(residual+slope*travel)*decay
        self.velocity = (self.velocity-self.rate*slope*travel)*decay
        return self.offset


def displace(rgba, height, moisture, force, motion, mask):
    """Scatter wet volume between pixels. Refuse transfers across the boundary.

    motion contains a signed side displacement in pixels. Repeated destinations
    collect volume, wet content, volume-weighted RGB and optical depth together.
    """
    h,w = height.shape
    y,x = np.nonzero((force>.002) & (height>0) & (moisture>0))
    if not len(x):
        return False
    dx,dy = motion[y,x].T
    tx,ty = x+dx, y+dy
    valid = (tx>=0)&(ty>=0)&(tx<w)&(ty<h)
    fraction = np.minimum(force[y,x],.85)*moisture[y,x]
    if mask is not None:
        # Reject trajectories that would jump an unselected strip.
        steps = int(np.ceil(np.maximum(abs(dx),abs(dy)).max()))
        for j in range(1,steps+1):
            ix = np.rint(x+dx*(j/steps)).astype(int).clip(0,w-1)
            iy = np.rint(y+dy*(j/steps)).astype(int).clip(0,h-1)
            fraction = np.minimum(fraction,mask[iy,ix])
    valid &= fraction>0
    if not valid.any():
        return False
    y,x,tx,ty,fraction = [a[valid] for a in (y,x,tx,ty,fraction)]
    ix,iy = np.floor(tx).astype(int),np.floor(ty).astype(int)
    fx,fy = tx-ix,ty-iy
    # Bilinear deposition avoids holes along diagonals. Blocked shares stay put.
    delta = np.zeros((h,w,6),np.float64)
    def contents(row,col):
        depth = height[row,col].astype(float)
        alpha = rgba[row,col,3].astype(float)/255.
        tau = -np.log(np.maximum(1-alpha,1e-5))
        return np.column_stack((depth,depth*moisture[row,col],
                                depth[:,None]*rgba[row,col,:3],tau))
    moving = contents(y,x)*fraction[:,None]
    for col,wx in ((ix,1-fx),(ix+1,fx)):
        for row,wy in ((iy,1-fy),(iy+1,fy)):
            weight = wx*wy
            safe = (weight>0)&(col<w)&(row<h)&((col!=x)|(row!=y))
            if mask is not None:
                safe &= mask[row.clip(0,h-1),col.clip(0,w-1)]>0
            part = moving[safe]*weight[safe,None]
            np.add.at(delta,(row[safe],col[safe]),part)
            delta[y[safe],x[safe]] -= part
    pos = np.nonzero(delta[:,:,0:2].any(axis=2) | delta[:,:,2:].any(axis=2))
    if not len(pos[0]):
        return False
    state = contents(*pos)+delta[pos]
    volume = np.maximum(state[:,0],1e-12)
    height[pos] = volume
    moisture[pos] = np.clip(state[:,1]/volume,0,1)
    pixels = np.column_stack((state[:,2:5]/volume[:,None],-255*np.expm1(-state[:,5])))
    rgba[pos] = np.rint(pixels).clip(0,255).astype(np.uint8)
    return True
