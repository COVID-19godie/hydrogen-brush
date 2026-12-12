"""只推开同一图层的湿颜料，不添加颜色。干层或空层没有效果。"""
BRUSH = 'oil_knife'


def paths(s):
    yield dict(s,scrape=True,push=.73,size_px=max(2.,s['size_px']*.54))
