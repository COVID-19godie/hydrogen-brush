"""Convert optional art direction and anonymous masks into stroke constraints."""
import cv2
import numpy as np

# prior angle (degrees), prior weight, length multiplier, priority
PROFILES = {
    'generic': (-18,0.,1.,1.),
    'sky': (-17,.28,1.32,.96),
    'radial': (0,.55,1.18,1.1),
    'figure': (85,.15,.94,1.35),
    'cloth': (-45,.23,1.48,1.25),
    'grass': (73,.36,1.22,1.04),
    'detail': (0,0.,.77,3.6),
    'line': (0,.96,1.65,4.),
}


def locate(shape, masks, rules):
    """Resolve anchor points to the smallest enclosing mask. Later hints win."""
    h,w = shape
    labels = np.zeros(shape,np.int32)
    items = [dict(name='background',kind=rules.get('background','generic'))]
    for rule in rules.get('regions',[]):
        item = dict(rule)
        region = np.zeros(shape,np.uint8)
        if 'point' in item:
            x,y = item['point']
            if not (0<=x<1 and 0<=y<1):
                raise ValueError('Anchor outside reference')
            candidates = [i for i,m in enumerate(masks) if m[int(y*h),int(x*w)]]
            if not candidates:
                raise ValueError(f"No mask at {item['name']}. Adjust the anchor or use a box.")
            i = min(candidates,key=lambda j: np.count_nonzero(masks[j]))
            item['mask_id'] = i
            region = masks[i]
        elif 'box' in item:
            x0,y0,x1,y1 = item['box']
            if not (0<=x0<x1<=1 and 0<=y0<y1<=1):
                raise ValueError('Invalid region box')
            region[int(y0*h):int(y1*h),int(x0*w):int(x1*w)] = 1
        elif 'line' in item:
            a,b = np.rint(np.array(item['line'])*[w,h]).astype(int)
            cv2.line(region,tuple(a),tuple(b),1,max(1,round(item['width']*min(w,h))))
            item['direction'] = float(np.degrees(np.arctan2(*(b-a)[::-1])))
        else:
            raise ValueError('Expected point, box or line')
        labels[region!=0] = len(items)
        items.append(item)
    return labels,items


class Structure:
    def __init__(self, ref, masks, rules):
        h,w = ref.shape[:2]
        self.labels,self.items = locate((h,w),masks,rules)
        self.prior = np.zeros((h,w),np.float32)
        self.weight = np.zeros_like(self.prior)
        self.priority = np.ones_like(self.prior)
        self.length = np.ones_like(self.prior)
        self.fine = np.zeros((h,w),bool)
        for i,item in enumerate(self.items):
            m = self.labels==i
            kind = item['kind']
            direction,weight,length,priority = PROFILES[kind]
            self.prior[m] = np.radians(item.get('direction',direction))
            if kind=='radial':
                x,y = item['origin']
                yy,xx = np.nonzero(m)
                self.prior[m] = np.arctan2(yy-y*h,xx-x*w)
            self.weight[m], self.length[m] = weight,length
            self.priority[m] = priority
            self.fine[m] = kind in ('detail','line')
        gray = cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx,gy = [cv2.Sobel(gray,cv2.CV_32F,i,1-i) for i in (1,0)]
        def smooth(a):
            return cv2.GaussianBlur(a,(0,0),max(1.2,min(h,w)*.006))
        self.u = smooth(gy*gy-gx*gx)
        self.v = smooth(-2*gx*gy)
        self.confidence = np.hypot(self.u,self.v)/(smooth(gx*gx+gy*gy)+100)

    def angles(self, theta):
        # Double angles keep opposite directions on the same axis.
        detail = self.confidence
        weight = self.weight*(1-.68*detail)
        x = np.cos(2*theta)+.85*detail*np.cos(np.arctan2(self.v,self.u))
        y = np.sin(2*theta)+.85*detail*np.sin(np.arctan2(self.v,self.u))
        return .5*np.arctan2(y*(1-weight)+weight*np.sin(2*self.prior),
                             x*(1-weight)+weight*np.cos(2*self.prior))

    def errors(self, ref, canvas):
        diff = cv2.absdiff(ref,canvas).mean(axis=2)
        return {it['name']:float(diff[self.labels==i].mean())
                for i,it in enumerate(self.items) if np.any(self.labels==i)}
