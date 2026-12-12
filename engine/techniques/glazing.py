"""在干底上薄罩一层。颜色偏差大时分次试画，避免覆盖底色和纹理。"""
BRUSH = 'oil_flat'


def paths(s):
    yield dict(s,paint_load=1.,pickup=0.,wetness=.12,thickness=.03,
               opacity=s['opacity']*.105,bristle_count=1,organic=.03)
