"""Trace coherent paths through a technique-specific priority field."""
import cv2
import numpy as np
from ..direction import orientation


class Scene:
    def __init__(self, ref, before, mask, film):
        self.mask = mask
        self.ref = ref.astype(np.float32)
        self.delta = self.ref - before
        self.gray = cv2.cvtColor(self.ref, cv2.COLOR_RGB2GRAY)
        self.light = cv2.cvtColor(self.delta, cv2.COLOR_RGB2GRAY)
        self.error = np.abs(self.delta).mean(2)
        self.detail = np.abs(self.gray - cv2.GaussianBlur(self.gray, (0, 0), 1.3))
        self.film = film
        a, b = orientation(ref)
        self.angle = .5*np.arctan2(b, a) + np.pi/2
        self.weak = np.hypot(a, b) < .15

    def trace(self, seeds, priority, reach, width, pressure, tolerance, correction=.2):
        h, w = self.mask.shape
        available = self.mask & (priority > 0)
        used = np.zeros_like(available)
        output = []
        for seed in seeds:
            a, mid, b = seed['points']
            x, y = int(mid[0]*w), int(mid[1]*h)
            if not (0 <= x < w and 0 <= y < h):
                continue
            # Snap to a nearby viable ridge without crossing the region boundary.
            l, t = max(0, x-1), max(0, y-1)
            box = np.s_[t:y+2, l:x+2]
            weights = priority[box] * (available[box] & ~used[box])
            if weights.max() <= 0:
                continue
            j, i = np.unravel_index(weights.argmax(), weights.shape)
            x, y = int(l+i), int(t+j)
            angle = self.angle[y,x]
            if self.weak[y,x]:
                angle = np.arctan2((b[1]-a[1])*h, (b[0]-a[0])*w)
            ux, uy = np.cos(angle), np.sin(angle)
            ends = []
            samples = [self.ref[y,x]]
            for sign in (-1, 1):
                px, py = x, y
                vx, vy = sign*ux, sign*uy
                for _ in range(reach):
                    nx, ny = px+vx, py+vy
                    ix, iy = round(nx), round(ny)
                    if not (0 <= ix < w and 0 <= iy < h and available[iy,ix]):
                        break
                    if abs(self.gray[iy,ix]-self.gray[y,x]) > tolerance:
                        break
                    px, py = nx, ny
                    samples.append(self.ref[iy,ix])
                    if not self.weak[iy,ix]:
                        theta = self.angle[iy,ix]
                        dx, dy = np.cos(theta), np.sin(theta)
                        k = .35 if dx*vx+dy*vy >= 0 else -.35
                        vx, vy = vx+k*dx, vy+k*dy
                        norm = np.hypot(vx,vy)
                        vx, vy = vx/norm, vy/norm
                ends.append((px,py))
            if len(samples) < 3:
                continue
            points = [[px/w, py/h, p] for (px,py),p in zip([ends[0],(x,y),ends[1]],pressure)]
            color = np.mean(samples,axis=0) + correction*self.delta[y,x]
            output.append(dict(seed, points=points, size_px=seed['size_px']*width,
                               color=np.clip(np.rint(color),0,255).astype(int).tolist()))
            used[y,x] = True
        return output
