"""用浅色轻擦粗糙表面。短程低载量让布纹露出，已有干底效果最好。"""
BRUSH = 'oil_dry'


def paths(s):
    yield dict(s,paint_load=.52,wetness=.08,thickness=.14,
               opacity=s['opacity']*.65,elasticity=.52)
