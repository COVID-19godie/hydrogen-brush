"""Small public index. Import a technique only when selected."""
from importlib import import_module

INDEX = {
    'scumbling': '干擦 · 云层、粗糙亮面',
    'glazing': '罩染 · 透明调整色调',
    'impasto': '厚涂 · 小面积高光',
    'broken_color': '碎色 · 草地、树叶',
    'feathering': '羽化 · 肤色、柔边',
    'sgraffito': '刮画 · 湿层刻线',
    'wet_on_wet': '湿画 · 同层混色',
}


def load(name):
    if name not in INDEX:
        raise ValueError(f"Unknown technique {name!r}. Choose from {', '.join(INDEX)}")
    return import_module(f'{__name__}.{name}')


def describe(name=None):
    if not name:
        return '\n'.join(f'{key}  {value}' for key,value in INDEX.items())
    module = load(name)
    return f"{INDEX[name]} ({module.BRUSH})\n{module.__doc__}\nc.technique('paint', '{name}', strokes)"


def prepare(name, strokes):
    """Convert centerlines into ordinary engine strokes without changing caller data."""
    module = load(name)
    output = []
    for i, source in enumerate(strokes):
        if not source.get('points') or len(source['points']) < 2:
            raise ValueError('Each technique path needs at least two points')
        stroke = dict(source)
        stroke.setdefault('size_px',12)
        stroke.setdefault('seed',i)
        stroke.setdefault('opacity',1.)
        if stroke['opacity'] <= 0:
            continue
        output.extend(module.paths(stroke))
    return module.BRUSH,output
