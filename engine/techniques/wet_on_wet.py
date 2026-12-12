"""在同一图层的湿颜料上叠色，携带少量底色。空层只能铺色。"""
BRUSH = 'oil_flat'


def paths(s):
    yield dict(s,pickup=.42,push=.12,wetness=1.,elasticity=.55,
               thickness=.23,opacity=s['opacity']*.52)
