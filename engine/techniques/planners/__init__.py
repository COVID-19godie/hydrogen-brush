"""Build new paths from shared error seeds, importing one policy at a time."""
from importlib import import_module
from .. import INDEX, prepare


def plan(name, seeds, reference, before, mask, film=None):
    if name not in INDEX:
        raise ValueError(name)
    from .trace import Scene
    scene = Scene(reference, before, mask, film)
    policy = import_module(f'{__name__}.{name}')
    return policy.plan(scene, seeds)


def _auto_seeds(scene, mask, budget: int, size_px: float, seed: int, min_len_px: float):
    import numpy as np

    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or budget <= 0:
        return []
    weights = scene.error[ys, xs].astype(np.float64) + 1e-3
    probs = weights / weights.sum()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(xs), size=min(budget, len(xs)), replace=False, p=probs)
    half = max(3.0, min_len_px * 0.6)
    seeds = []
    for idx in chosen:
        x, y = int(xs[idx]), int(ys[idx])
        theta = float(scene.angle[y, x])
        dx, dy = float(np.cos(theta)) * half, float(np.sin(theta)) * half
        ax, ay = float(np.clip((x - dx) / w, 0.0, 1.0)), float(np.clip((y - dy) / h, 0.0, 1.0))
        mx, my = x / w, y / h
        bx, by = float(np.clip((x + dx) / w, 0.0, 1.0)), float(np.clip((y + dy) / h, 0.0, 1.0))
        color = np.clip(np.rint(scene.ref[y, x]), 0, 255).astype(int).tolist()
        seeds.append({"points": [[ax, ay, 0.65], [mx, my, 0.9], [bx, by, 0.65]], "size_px": size_px, "color": color, "opacity": 0.72, "seed": int(seed)})
    return seeds


def _pick_auto_technique(scene, mask, film, goal: str) -> str:
    import numpy as np
    from ..decision import choose

    bright = float(scene.light[mask].mean()) > 12.0 if mask.any() else False
    textured = float(scene.detail[mask].mean()) > 7.0 if mask.any() else False
    wet = bool(film is not None and np.any(film[..., 1][mask] > 0.25)) if mask.any() else False
    if goal == "contours":
        kind = "detail"
    elif goal == "texture":
        kind = "grass"
    else:
        kind = "cloth"
    return choose(kind, bright=bright, wet=wet, textured=textured).name


def plan_region(
    technique: str,
    reference,
    before,
    mask,
    *,
    film=None,
    seeds=None,
    budget: int = 32,
    size_px: float = 4.0,
    seed: int = 0,
    goal: str = "balanced",
    min_length_px: float | None = None,
):
    """Plan executable non-stamp strokes for a region using one of the 7 oil policies."""
    import numpy as np
    from .trace import Scene

    msk = np.asarray(mask, dtype=bool)
    scene = Scene(reference, before.astype(np.float32), msk, film)
    chosen = _pick_auto_technique(scene, msk, film, goal) if technique == "auto" else technique
    if chosen not in INDEX:
        raise ValueError(chosen)

    eff_min_len = float(min_length_px) if min_length_px is not None else max(2.5, min(4.0, size_px * 0.75))
    seed_list = seeds if seeds is not None else _auto_seeds(scene, msk, budget, size_px, seed, eff_min_len)
    policy = import_module(f"{__name__}.{chosen}")
    planned = [
        st for st in policy.plan(scene, seed_list)
        if len(st.get("points") or []) >= 3
        and float(np.hypot(np.diff([p[0] * msk.shape[1] for p in st["points"]]), np.diff([p[1] * msk.shape[0] for p in st["points"]])).sum()) >= eff_min_len
    ]
    brush, prepared = prepare(chosen, planned)

    h, w = msk.shape
    strokes = []
    for st in prepared:
        pts = st.get("points") or []
        if len(pts) < 3:
            continue
        xy = np.array([[p[0] * w, p[1] * h] for p in pts], dtype=np.float32)
        arc = float(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).sum())
        if arc <= 0.5:
            continue
        strokes.append(st)
    return {"technique": chosen, "brush": brush, "goal": goal, "strokes": strokes, "count": len(strokes)}
