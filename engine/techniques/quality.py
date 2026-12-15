"""Reference-relative contour and fine texture checks on rendered RGB."""
import cv2
import numpy as np

from .direction import orientation, mismatch

SCORING_VERSION = "multiscale-1.0"


def features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    # Local mean absolute high-frequency contrast, in grayscale levels.
    gray = gray.astype(np.float32)
    detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 1.4))
    return edges, cv2.blur(detail, (7, 7)), orientation(rgb)


def measure(target, image, mask=None):
    a, texture, direction = target
    b, candidate, actual = features(image)
    kernel = np.ones((5, 5), np.uint8)

    def overlap(x, y):
        return np.count_nonzero(x & cv2.dilate(y, kernel)) / max(1, np.count_nonzero(x))

    p, r = overlap(b, a), overlap(a, b)
    error = cv2.absdiff(texture, candidate)
    angles = mismatch(direction, actual)
    return dict(edge_f1=2*p*r/max(p+r, 1e-9),
                direction_error=float((angles if mask is None else angles[mask]).mean()),
                texture_mae=float((error if mask is None else error[mask]).mean()))


def detail_paths(target, image, paths):
    """Retry only centers lacking contrast outside existing or target contours."""
    edges, texture = target[:2]
    current, contrast, _ = features(image)
    protected = cv2.dilate(edges | current, np.ones((9, 9), np.uint8))
    safe = (protected == 0) & (texture > contrast)
    h, w = safe.shape
    selected = []
    for stroke in paths:
        x, y = stroke['points'][len(stroke['points'])//2][:2]
        if 0 <= x < 1 and 0 <= y < 1 and safe[int(y*h), int(x*w)]:
            selected.append(stroke)
    return selected


def promising_centers(target, before, candidate, rgb_gain):
    """Find neighborhoods improved by a rendered trial, including excess detail."""
    _, texture, direction = target
    _, old, first = features(before)
    _, new, last = features(candidate)
    contrast = cv2.absdiff(texture, old) - cv2.absdiff(texture, new)
    alignment = mismatch(direction, first) - mismatch(direction, last)
    def gain(field):
        return cv2.blur(field, (9, 9)) > 0
    return gain(rgb_gain) & gain(contrast) & gain(alignment)


def _rgb_metrics(ref, cand, mask=None):
    diff = np.abs(ref.astype(np.float32) - cand.astype(np.float32))
    luma_ref = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    luma_cand = cv2.cvtColor(cand, cv2.COLOR_RGB2GRAY).astype(np.float32)
    luma_sq = (luma_ref - luma_cand) ** 2
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.any():
            return float(diff[m].mean()), float(np.sqrt(luma_sq[m].mean()))
    return float(diff.mean()), float(np.sqrt(luma_sq.mean()))


def _stroke_metrics(strokes, shape):
    if not strokes:
        return {
            "count": 0,
            "mean_points": 0.0,
            "mean_length_px": 0.0,
            "stamp_ratio": 0.0,
            "mean_size_px": 0.0,
            "mean_opacity": 0.0,
        }
    h, w = shape[:2]
    lengths, point_counts, sizes, opacities = [], [], [], []
    stamps = 0
    for st in strokes:
        pts = st.get("points") or []
        point_counts.append(len(pts))
        sizes.append(float(st.get("size_px", 0.0)))
        opacities.append(float(st.get("opacity", 1.0)))
        if len(pts) >= 2:
            xy = np.array([[p[0] * w, p[1] * h] for p in pts], dtype=np.float32)
            arc = float(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).sum())
        else:
            arc = 0.0
        lengths.append(arc)
        if len(pts) < 3 or arc < 2.0:
            stamps += 1
    n = len(strokes)
    return {
        "count": n,
        "mean_points": round(float(np.mean(point_counts)), 4),
        "mean_length_px": round(float(np.mean(lengths)), 4),
        "stamp_ratio": round(stamps / n, 4),
        "mean_size_px": round(float(np.mean(sizes)), 4),
        "mean_opacity": round(float(np.mean(opacities)), 4),
    }


def multiscale(reference, candidate, *, mask=None, strokes=None, cost=None, scales=(1.0, 0.5, 0.25)):
    """Measure raw quality and cost metrics across global, local, stroke, and cost dimensions."""
    ref = np.asarray(reference)
    cand = np.asarray(candidate)
    if ref.shape != cand.shape or ref.ndim != 3 or ref.shape[2] != 3:
        raise ValueError("reference and candidate must be matching HxWx3 RGB arrays")

    target = features(ref)
    global_m = measure(target, cand)
    g_mae, g_rmse = _rgb_metrics(ref, cand)
    scale_mae = {}
    h, w = ref.shape[:2]
    for s in scales:
        if s == 1.0:
            scale_mae[str(s)] = round(g_mae, 4)
        else:
            nw, nh = max(4, int(round(w * s))), max(4, int(round(h * s)))
            r_s = cv2.resize(ref, (nw, nh), interpolation=cv2.INTER_AREA)
            c_s = cv2.resize(cand, (nw, nh), interpolation=cv2.INTER_AREA)
            scale_mae[str(s)] = round(float(np.abs(r_s.astype(np.float32) - c_s.astype(np.float32)).mean()), 4)

    msk = np.asarray(mask, dtype=bool) if mask is not None else None
    if msk is not None and msk.shape != ref.shape[:2]:
        raise ValueError("mask shape must match reference HxW")
    local_m = measure(target, cand, mask=msk)
    l_mae, l_rmse = _rgb_metrics(ref, cand, mask=msk)

    stroke_m = _stroke_metrics(strokes, ref.shape)
    cost_in = dict(cost or {})
    cost_m = {
        "stroke_count": int(cost_in.get("stroke_count", stroke_m["count"])),
        "elapsed_ms": round(float(cost_in.get("elapsed_ms", 0.0)), 3),
        "tokens": int(cost_in.get("tokens", 0)),
        "pixels_touched": int(cost_in.get("pixels_touched", int(msk.sum()) if msk is not None else h * w)),
    }

    return {
        "version": SCORING_VERSION,
        "global": {
            "rgb_mae": round(g_mae, 4),
            "luma_rmse": round(g_rmse, 4),
            "edge_f1": round(global_m["edge_f1"], 6),
            "direction_error": round(global_m["direction_error"], 6),
            "texture_mae": round(global_m["texture_mae"], 6),
            "scales": scale_mae,
        },
        "local": {
            "has_mask": msk is not None,
            "area_ratio": round(float(msk.mean()), 6) if msk is not None else 1.0,
            "rgb_mae": round(l_mae, 4),
            "luma_rmse": round(l_rmse, 4),
            "edge_f1": round(local_m["edge_f1"], 6),
            "direction_error": round(local_m["direction_error"], 6),
            "texture_mae": round(local_m["texture_mae"], 6),
        },
        "stroke": stroke_m,
        "cost": cost_m,
    }
