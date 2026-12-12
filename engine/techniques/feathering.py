"""沿轮廓轻扫，两端收锋。避免在五官边界反复涂抹。"""
BRUSH = 'oil_flat'


def paths(s):
    yield dict(s,taper=True,elasticity=.6,thickness=.07,wetness=.17,
               size_px=s['size_px']*.83,opacity=s['opacity']*.42)
