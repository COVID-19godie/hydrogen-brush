"""Plan strokes in pixel coordinates. No reference pixels are written to a canvas."""
import cv2
import numpy as np


def plan(target, canvas, size, rng, budget, focus=None, structure=None):
    """Estimate RGB error reduction along short and long tangent paths."""
    h, w = target.shape[:2]
    gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = [cv2.Sobel(gray, cv2.CV_32F, i, 1-i) for i in (1, 0)]
    def smooth(x):
        return cv2.GaussianBlur(x, (0, 0), max(.8, size*.38))
    xx, xy = smooth(gx*gx-gy*gy), smooth(2*gx*gy)
    theta = .5*np.arctan2(xy, xx) + np.pi/2
    theta[np.hypot(xx, xy)<12] = -.32
    error = cv2.absdiff(target, canvas).mean(axis=2).astype(np.float32)
    score = (.45*error+.55*smooth(error))*rng.uniform(.75,1,error.shape)
    guided = structure is not None and size<=17
    if guided:
        theta = structure.angles(theta)
        focus = structure.priority if focus is None else focus*structure.priority
    if focus is not None:
        score *= focus
    step = max(3, int(size*.85))
    rows, cols = (h+step-1)//step, (w+step-1)//step
    cells = np.pad(score, ((0,rows*step-h),(0,cols*step-w)), constant_values=-1)
    offsets = cells.reshape(rows, step, cols, step).transpose(0,2,1,3).reshape(-1,step**2).argmax(1)
    ids = np.arange(len(offsets))
    y, x = ids//cols*step+offsets//step, ids%cols*step+offsets%step
    pick = np.argsort(-score[y,x])[:budget*4]
    x,y = x[pick],y[pick]
    a = theta[y,x]+rng.normal(0,.085,len(x))
    width = np.maximum(3, size*rng.uniform(.8,1.18,len(x)))
    if guided:
        fine = structure.fine[y,x]
        width[fine] = np.maximum(2.,width[fine]*.56)
        width[~fine] *= .92
        lengths = structure.length[y,x]
    dx,dy = np.cos(a)*width, np.sin(a)*width
    # Estimate the footprint on a sparse 7 by 3 grid instead of scoring only the center.
    def assess(length):
        t = np.repeat(np.linspace(-1,1,7),3)
        k = np.tile([-.29,0,.29],7)
        sx = np.clip(np.rint(x[:,None]+np.outer(dx*length,t)-np.outer(dy,k)).astype(int),0,w-1)
        sy = np.clip(np.rint(y[:,None]+np.outer(dy*length,t)+np.outer(dx,k)).astype(int),0,h-1)
        samples = target[sy,sx].astype(np.float32)
        color = samples.mean(1)*.6+target[y,x]*.4
        diff = np.abs(samples-color[:,None]).mean(2)
        gain = (error[sy,sx]-diff).mean(1)
        if guided:
            crosses = structure.labels[sy,sx]!=structure.labels[y,x,None]
            gain -= crosses.mean(1)*18
        return gain*length**.56, color
    short, sc = assess(.9)
    reach = 1.85*lengths if guided else 1.85
    long, lc = assess(reach)
    use_long = long > short
    gain = np.maximum(short,long)
    color = np.where(use_long[:,None],lc,sc)
    rank = gain if focus is None else gain*focus[y,x]
    blocked = np.zeros((h,w),np.uint8)
    strokes = []
    for i in np.argsort(-rank):
        if len(strokes)>=budget:
            break
        if gain[i]<1.5 or blocked[y[i],x[i]]:
            continue
        length = (reach[i] if guided else 1.85) if use_long[i] else .9
        bend = rng.uniform(-.14,.14)
        if guided:
            # Follow curvature of the local tangent field; straight lines keep their bearing.
            xx = np.rint(x[i]+np.array([-1,1])*length*dx[i]).astype(int).clip(0,w-1)
            yy = np.rint(y[i]+np.array([-1,1])*length*dy[i]).astype(int).clip(0,h-1)
            change = theta[yy[1],xx[1]]-theta[yy[0],xx[0]]
            bend = 0. if fine[i] else -.16*length*np.sin(2*change)
        points = [[(x[i]+t*dx[i]-b*dy[i])/w,(y[i]+t*dy[i]+b*dx[i])/h,p]
                  for t,b,p in [(-length,0,.8),(0,bend,.98),(length,0,.74)]]
        strokes.append(dict(points=points,color=np.rint(color[i]).astype(int).tolist(),
                            size_px=float(width[i]),taper=False,organic=.11,opacity=.96))
        cv2.ellipse(blocked,(int(x[i]),int(y[i])),(round(width[i]*length*.83),
                    max(1,round(width[i]*.55))),float(np.degrees(a[i])),0,360,1,-1)
    return strokes


def bristles(ref, current, rng, count, width=4):
    """Lay two narrow parallel marks along an edge, with independent pigment loads."""
    h, w = ref.shape[:2]
    gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    canvas_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
    def grad(x):
        a = cv2.GaussianBlur(x, (0,0), .7)
        return cv2.Sobel(a,cv2.CV_32F,1,0), cv2.Sobel(a,cv2.CV_32F,0,1)
    gx,gy = grad(gray)
    cx,cy = grad(canvas_gray)
    mag = np.hypot(gx,gy)
    missing = np.maximum(0, mag-(gx*cx+gy*cy)/(mag+.001))
    score = cv2.GaussianBlur(missing,(5,5),1)*rng.uniform(.78,1,mag.shape)
    # One center per neighborhood. Tangent from the structure tensor to stabilize noisy edges.
    def blur(x):
        return cv2.GaussianBlur(x,(0,0),width*.45)
    a = .5*np.arctan2(blur(2*gx*gy),blur(gx*gx-gy*gy)) + np.pi/2
    y,x = np.where((score==cv2.dilate(score,np.ones((5,5),np.uint8))) & (score>17))
    order = np.argsort(-score[y,x])[:count]
    y,x = y[order],x[order]
    dx,dy = np.cos(a[y,x]),np.sin(a[y,x])
    strokes = []
    for side in [-1,1]:
        offset = side*rng.uniform(.28,.44,len(x))*width
        X,Y = x-dy*offset,y+dx*offset
        length = width*rng.uniform(.73,1.25,len(x))
        t = np.outer(length,[-.67,-.33,0,.33,.67])
        sx = np.rint(X[:,None]+t*dx[:,None]).astype(int).clip(0,w-1)
        sy = np.rint(Y[:,None]+t*dy[:,None]).astype(int).clip(0,h-1)
        colors = ref[sy,sx].astype(float)
        mean = colors.mean(1)
        correction = mean-current[sy,sx].mean(1)
        gain = np.mean(np.abs(correction),1)
        spread = np.abs(colors-mean[:,None]).mean((1,2))
        pigment = np.clip(np.rint(mean+.32*correction),0,255).astype(int)
        for i in np.flatnonzero((gain>5)&(gain>spread*.6)):
            bend = rng.uniform(-.13,.13)*width
            pts = [[(X[i]+k*dx[i]-b*dy[i])/w,(Y[i]+k*dy[i]+b*dx[i])/h,p]
                   for k,b,p in [(-length[i],0,.65),(0,bend,.99),(length[i],0,.72)]]
            strokes.append(dict(points=pts, color=pigment[i].tolist(), size_px=width*.54,
                                opacity=.89, organic=.06, taper=False,paint_load=rng.uniform(.68,1)))
    return strokes
