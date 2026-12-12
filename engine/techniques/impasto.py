"""用高载量堆出亮部脊线。以短笔为主，换光检查厚度。"""
BRUSH = 'oil_impasto'


def paths(s):
    yield dict(s,thickness=1.18,paint_load=1.,wetness=.93,
               push=.13,elasticity=.38,opacity=s['opacity']*.78)
