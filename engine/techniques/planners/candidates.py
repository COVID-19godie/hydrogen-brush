"""Generate and compare candidate stroke paths and brush parameters.

Each candidate varies curvature, path length, orientation relative to local
structure, and pigment load, while enforcing continuous multi-point paths so
large forms are never filled with stamp-like dots.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .trace import Scene

DEFAULT_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "name": "straight_long_medium",
        "curvature": 0.0,
        "reach": 10,
        "angle_offset": 0.0,
        "load": 0.72,
        "width": 1.0,
        "opacity": 0.78,
        "pressure": (0.6, 0.9, 0.65),
        "organic": 0.04,
    },
    {
        "name": "curved_long_heavy",
        "curvature": 0.65,
        "reach": 12,
        "angle_offset": 0.0,
        "load": 0.95,
        "width": 1.15,
        "opacity": 0.92,
        "pressure": (0.7, 1.0, 0.75),
        "organic": 0.07,
    },
    {
        "name": "curved_medium_light",
        "curvature": 0.45,
        "reach": 7,
        "angle_offset": 0.0,
        "load": 0.40,
        "width": 0.85,
        "opacity": 0.48,
        "pressure": (0.45, 0.75, 0.5),
        "organic": 0.05,
    },
    {
        "name": "cross_short_medium",
        "curvature": 0.25,
        "reach": 5,
        "angle_offset": float(np.pi / 2),
        "load": 0.68,
        "width": 0.9,
        "opacity": 0.72,
        "pressure": (0.55, 0.85, 0.55),
        "organic": 0.06,
    },
    {
        "name": "diagonal_medium_heavy",
        "curvature": 0.35,
        "reach": 8,
        "angle_offset": float(np.pi / 4),
        "load": 0.88,
        "width": 1.05,
        "opacity": 0.86,
        "pressure": (0.65, 0.95, 0.65),
        "organic": 0.05,
    },
)


def _validate_inputs(reference: np.ndarray, current: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = np.asarray(reference)
    cur = np.asarray(current)
    msk = np.asarray(mask, dtype=bool)
    if ref.ndim != 3 or ref.shape[2] != 3:
        raise ValueError("reference must be HxWx3 RGB")
    if ref.shape != cur.shape or msk.shape != ref.shape[:2]:
        raise ValueError("reference, current, and mask shapes must align")
    return ref, cur, msk


def _sample_seeds(scene: Scene, mask: np.ndarray, budget: int, seed: int) -> list[tuple[int, int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or budget <= 0:
        return []
    weights = scene.error[ys, xs].astype(np.float64) + 1e-3
    probs = weights / weights.sum()
    rng = np.random.default_rng(seed)
    count = min(budget, len(xs))
    chosen = rng.choice(len(xs), size=count, replace=False, p=probs)
    return [(int(xs[i]), int(ys[i])) for i in chosen]


def _extract_seed_xy(seeds: list[Any], w: int, h: int) -> list[tuple[int, int]]:
    coords: list[tuple[int, int]] = []
    for s in seeds:
        if isinstance(s, dict) and "points" in s and s["points"]:
            pts = s["points"]
            mid = pts[len(pts) // 2]
            coords.append((int(np.clip(round(mid[0] * w), 0, w - 1)), int(np.clip(round(mid[1] * h), 0, h - 1))))
        elif isinstance(s, (tuple, list)) and len(s) >= 2:
            coords.append((int(np.clip(round(s[0]), 0, w - 1)), int(np.clip(round(s[1]), 0, h - 1))))
    return coords


def _march_half(
    scene: Scene,
    mask: np.ndarray,
    x: int,
    y: int,
    ux: float,
    uy: float,
    reach: int,
    curvature: float,
    angle_offset: float,
    tolerance: float,
) -> tuple[list[tuple[float, float]], list[np.ndarray]]:
    h, w = mask.shape
    px, py = float(x), float(y)
    vx, vy = ux, uy
    pts: list[tuple[float, float]] = []
    samples: list[np.ndarray] = []
    for _ in range(reach):
        nx, ny = px + vx, py + vy
        ix, iy = round(nx), round(ny)
        if not (0 <= ix < w and 0 <= iy < h and mask[iy, ix]):
            break
        if abs(float(scene.gray[iy, ix]) - float(scene.gray[y, x])) > tolerance:
            break
        px, py = nx, ny
        pts.append((px, py))
        samples.append(scene.ref[iy, ix])
        if curvature > 0.0 and not scene.weak[iy, ix]:
            theta = float(scene.angle[iy, ix]) + angle_offset
            dx, dy = np.cos(theta), np.sin(theta)
            sign = 1.0 if (dx * vx + dy * vy) >= 0.0 else -1.0
            vx = vx + curvature * sign * dx
            vy = vy + curvature * sign * dy
            norm = float(np.hypot(vx, vy))
            if norm > 1e-6:
                vx, vy = vx / norm, vy / norm
    return pts, samples


def _path_geometry(pts: list[tuple[float, float]]) -> tuple[float, float]:
    if len(pts) < 2:
        return 0.0, 0.0
    arr = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    arc_len = float(seg_lens.sum())
    if len(arr) < 3 or arc_len <= 1e-6:
        return arc_len, 0.0
    valid = seg_lens > 1e-6
    if valid.sum() < 2:
        return arc_len, 0.0
    dirs = diffs[valid] / seg_lens[valid, None]
    dots = np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1), -1.0, 1.0)
    turn = float(np.arccos(dots).sum())
    return arc_len, turn / arc_len


def _resample_polyline(pts: list[tuple[float, float]], target_n: int = 5) -> list[tuple[float, float]]:
    if len(pts) <= target_n:
        return pts
    idx = np.linspace(0, len(pts) - 1, target_n).round().astype(int)
    return [pts[i] for i in idx]


def _trace_stroke(
    scene: Scene,
    mask: np.ndarray,
    x: int,
    y: int,
    profile: dict[str, Any],
    base_size_px: float,
    tolerance: float,
    min_length_px: float,
    stroke_seed: int,
) -> tuple[dict[str, Any], float, float] | None:
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h and mask[y, x]):
        return None
    angle_offset = float(profile.get("angle_offset", 0.0))
    theta0 = float(scene.angle[y, x]) + angle_offset
    ux, uy = float(np.cos(theta0)), float(np.sin(theta0))
    reach = int(profile.get("reach", 8))
    curvature = float(profile.get("curvature", 0.3))

    back_pts, back_samples = _march_half(scene, mask, x, y, -ux, -uy, reach, curvature, angle_offset, tolerance)
    fwd_pts, fwd_samples = _march_half(scene, mask, x, y, ux, uy, reach, curvature, angle_offset, tolerance)

    full_pts = list(reversed(back_pts)) + [(float(x), float(y))] + fwd_pts
    if len(full_pts) < 3:
        return None

    arc_len, curv = _path_geometry(full_pts)
    if arc_len < min_length_px:
        return None

    sampled = _resample_polyline(full_pts, target_n=5 if len(full_pts) >= 5 else len(full_pts))
    p0, pmid, p1 = profile.get("pressure", (0.6, 0.9, 0.6))
    pressures = np.interp(
        np.linspace(0.0, 1.0, len(sampled)),
        [0.0, 0.5, 1.0],
        [p0, pmid, p1],
    )
    points = [
        [round(px / w, 6), round(py / h, 6), round(float(np.clip(pr, 0.05, 1.0)), 4)]
        for (px, py), pr in zip(sampled, pressures)
    ]

    all_samples = back_samples + [scene.ref[y, x]] + fwd_samples
    color = np.mean(all_samples, axis=0) + 0.25 * scene.delta[y, x]
    stroke = {
        "points": points,
        "color": np.clip(np.rint(color), 0, 255).astype(int).tolist(),
        "size_px": round(float(base_size_px * profile.get("width", 1.0)), 3),
        "opacity": round(float(profile.get("opacity", 0.75)), 4),
        "paint_load": round(float(profile.get("load", 0.75)), 4),
        "organic": float(profile.get("organic", 0.05)),
        "taper": False,
        "seed": int(stroke_seed),
    }
    return stroke, arc_len, curv


def generate(
    reference: np.ndarray,
    current: np.ndarray,
    mask: np.ndarray,
    seeds: list[Any] | None = None,
    *,
    profiles: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    budget: int = 24,
    size_px: float = 4.0,
    seed: int = 0,
    tolerance: float = 26.0,
    min_length_px: float | None = None,
) -> list[dict[str, Any]]:
    """Generate candidate stroke sets across curvature, length, direction, and load."""
    ref, cur, msk = _validate_inputs(reference, current, mask)
    if budget < 1:
        raise ValueError("budget must be positive")
    if size_px <= 0:
        raise ValueError("size_px must be positive")

    scene = Scene(ref, cur.astype(np.float32), msk, None)
    h, w = msk.shape
    seed_xy = _extract_seed_xy(seeds, w, h) if seeds is not None else _sample_seeds(scene, msk, budget, seed)
    active_profiles = tuple(profiles) if profiles is not None else DEFAULT_PROFILES
    eff_min_len = float(min_length_px) if min_length_px is not None else max(4.0, size_px * 1.25)

    results: list[dict[str, Any]] = []
    for p_idx, profile in enumerate(active_profiles):
        strokes: list[dict[str, Any]] = []
        lengths: list[float] = []
        curvatures: list[float] = []
        for s_idx, (x, y) in enumerate(seed_xy[:budget]):
            traced = _trace_stroke(
                scene,
                msk,
                x,
                y,
                profile,
                size_px,
                tolerance,
                eff_min_len,
                stroke_seed=seed * 1000 + p_idx * 100 + s_idx,
            )
            if traced is None:
                continue
            stroke, arc_len, curv = traced
            strokes.append(stroke)
            lengths.append(arc_len)
            curvatures.append(curv)

        results.append(
            {
                "name": str(profile.get("name", f"candidate_{p_idx}")),
                "params": {
                    "curvature": float(profile.get("curvature", 0.0)),
                    "reach": int(profile.get("reach", 8)),
                    "angle_offset": float(profile.get("angle_offset", 0.0)),
                    "load": float(profile.get("load", 0.75)),
                    "width": float(profile.get("width", 1.0)),
                    "opacity": float(profile.get("opacity", 0.75)),
                },
                "strokes": strokes,
                "metrics": {
                    "count": len(strokes),
                    "mean_length_px": round(float(np.mean(lengths)), 4) if lengths else 0.0,
                    "min_length_px": round(float(np.min(lengths)), 4) if lengths else 0.0,
                    "mean_curvature": round(float(np.mean(curvatures)), 6) if curvatures else 0.0,
                    "mean_load": float(profile.get("load", 0.75)),
                    "mean_opacity": float(profile.get("opacity", 0.75)),
                    "mean_size_px": round(float(size_px * profile.get("width", 1.0)), 3),
                },
            }
        )
    return results


def compare(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize and rank generated candidates by stroke count, length, and load."""
    rows: list[dict[str, Any]] = []
    for cand in candidates:
        m = cand["metrics"]
        p = cand["params"]
        rows.append(
            {
                "name": cand["name"],
                "count": m["count"],
                "mean_length_px": m["mean_length_px"],
                "min_length_px": m["min_length_px"],
                "mean_curvature": m["mean_curvature"],
                "angle_offset": p["angle_offset"],
                "load": p["load"],
                "opacity": p["opacity"],
                "executable": m["count"] > 0 and all(len(s["points"]) >= 3 for s in cand["strokes"]),
            }
        )
    rows.sort(key=lambda r: (-int(r["executable"]), -r["count"], -r["mean_length_px"], r["name"]))
    return rows
