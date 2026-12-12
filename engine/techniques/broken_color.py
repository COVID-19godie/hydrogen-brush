"""沿路径分出冷暖短笔，中间留底色。适合草叶、反光和跳色。"""
BRUSH = 'oil_flat'


def paths(s):
    pts = s['points']
    def point(t):
        pos = (len(pts)-1)*t
        i = min(len(pts)-2,int(pos))
        a,b = pts[i:i+2]
        return [a[k]+(b[k]-a[k])*(pos-i) for k in range(2)] + [.88]
    color = s.get('color') or [100,120,64]
    for j,(a,b) in enumerate(((0.,.43),(.57,1.))):
        sign = 1 if (s['seed']+j)%2 else -1
        tint = [max(0,min(255,int(c+sign*d))) for c,d in zip(color,[6,1,-6])]
        yield dict(s,points=[point(a),point((a+b)/2),point(b)],color=tint,
                   seed=s['seed']*2+j,size_px=max(1.6,s['size_px']*.63),
                   thickness=.21,opacity=s['opacity']*.68,elasticity=.35)
