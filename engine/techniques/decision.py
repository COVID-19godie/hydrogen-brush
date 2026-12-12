"""Rules only. No brush implementation or image model is imported here."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    name: str
    reason: str


def choose(kind, *, bright=False, wet=False, textured=False, groove=False):
    if groove and wet:
        return Choice('sgraffito','湿层有刻线需求，移开表面颜料')
    if kind in ('detail','figure'):
        return Choice('feathering','人物过渡需要收锋')
    if bright and kind in ('grass','cloth','radial','line'):
        return Choice('impasto','局部缺少亮色笔脊')
    if kind == 'grass':
        return Choice('broken_color','草地需要冷暖短笔与间隙')
    if kind == 'sky' and (bright or textured):
        return Choice('scumbling','云层保留底色和布纹')
    if wet and kind in ('cloth','sky') and not textured:
        return Choice('wet_on_wet','同层颜料仍湿，连接平缓过渡')
    return Choice('glazing','保留底层结构，薄调颜色')


def verdict(local_gain, global_gain, minimum=.005, *, edge_gain=0., texture_gain=0., direction_gain=0.):
    if global_gain <= 0:
        return False,'全图误差未下降'
    if local_gain < minimum:
        return False,'局部改善低于阈值'
    if edge_gain < 0:
        return False,'全图边缘 F1 下降'
    if texture_gain < 0:
        return False,'区域纹理误差上升'
    if direction_gain < 0:
        return False,'区域笔触方向误差上升'
    return True,'颜色改善且边缘、纹理与方向未退化'


# Preferences affect ranking only. All quality gates remain mandatory.
GOALS = {'balanced': (1, 100, 1, 10), 'contours': (1, 250, 1, 10),
         'texture': (1, 100, 3, 30)}


def rank(goal, local, edge, texture, direction):
    c, e, t, d = GOALS[goal]
    return c*local + t*texture + e*edge + d*direction
