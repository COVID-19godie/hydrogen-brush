"""Build new paths from shared error seeds, importing one policy at a time."""
from importlib import import_module
from .. import INDEX


def plan(name, seeds, reference, before, mask, film=None):
    if name not in INDEX:
        raise ValueError(name)
    from .trace import Scene
    scene = Scene(reference, before, mask, film)
    policy = import_module(f'{__name__}.{name}')
    return policy.plan(scene, seeds)
