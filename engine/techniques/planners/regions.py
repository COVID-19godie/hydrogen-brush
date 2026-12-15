"""Rank painting regions by remaining error, coverage and boundary confidence.

Region statistics come from a seeded pixel sample, so the same seed and inputs
always produce the same ordering while large canvases stay cheap.
"""
from typing import Any

import cv2
import numpy as np

DEFAULT_SAMPLES = 4096
DEFAULT_TOLERANCE = 6.0
DEFAULT_NOISE_FLOOR = 2.0
DEFAULT_MIN_AREA = 48
DEFAULT_MIN_CONFIDENCE = 0.15
# Mean RGB step across a mask border that counts as a fully trustworthy boundary.
BORDER_CONTRAST = 24.0

_KERNEL = np.ones((3, 3), np.uint8)


def _round(value: float) -> float:
    return round(float(value), 6)


def _boundary(reference: np.ndarray, mask: np.ndarray) -> tuple[float | None, float, int]:
    """Cross-border contrast and shape compactness of a region mask, both in 0..1.

    `border` is None when the region spans the canvas and has no outer rim to
    compare against, so only its shape can be judged.
    """
    solid = mask.astype(np.uint8)
    inner = mask & ~(cv2.erode(solid, _KERNEL) > 0)
    outer = (cv2.dilate(solid, _KERNEL) > 0) & ~mask
    border = None
    if inner.any() and outer.any():
        step = np.abs(reference[inner].astype(np.float32).mean(0) - reference[outer].astype(np.float32).mean(0)).mean()
        border = min(1.0, float(step) / BORDER_CONTRAST)
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    compact = min(1.0, 4 * np.pi * float(mask.sum()) / max(perimeter ** 2, 1e-6))
    return border, compact, len(contours)


def rank(reference, current, labels, items, *, seed: int = 0, samples: int = DEFAULT_SAMPLES,
         tolerance: float = DEFAULT_TOLERANCE, noise_floor: float = DEFAULT_NOISE_FLOOR,
         min_area: int = DEFAULT_MIN_AREA, min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> list[dict[str, Any]]:
    """Score every labelled region and order it by remaining error.

    score = error * (1 - coverage) * boundary, where coverage is the share of
    region pixels the canvas already reproduces within `tolerance` and boundary
    is how far the mask border follows a real step in the reference. Skipped
    regions keep their metrics and sort last, so callers can log why.
    """
    reference = np.asarray(reference)
    current = np.asarray(current)
    labels = np.asarray(labels)
    if reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("Reference and canvas must be HxWx3 RGB")
    if reference.shape != current.shape or labels.shape != reference.shape[:2]:
        raise ValueError("Reference, canvas and labels must align")
    if samples < 1:
        raise ValueError("samples must be positive")
    if any(not isinstance(item, dict) for item in items):
        raise ValueError("Each region item must be a dict")

    flat_reference = reference.reshape(-1, 3)
    flat_current = current.reshape(-1, 3)
    total = float(labels.size)
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        mask = labels == index
        area = int(mask.sum())
        record: dict[str, Any] = {
            "index": index,
            "name": item.get("name", f"region_{index}"),
            "kind": item.get("kind"),
            "area": area,
            "share": _round(area / total),
        }
        if not area:
            record.update(error=0.0, error_se=0.0, coverage=0.0, border=0.0, compact=0.0, components=0,
                          boundary=0.0, confidence=0.0, score=0.0, skip=True, reason="empty")
            records.append(record)
            continue

        flat = np.flatnonzero(mask)
        taken = min(area, samples)
        pick = rng.choice(flat, size=taken, replace=False) if taken < area else flat
        delta = np.abs(flat_reference[pick].astype(np.int16) - flat_current[pick].astype(np.int16)).mean(axis=1)
        error = float(delta.mean())
        error_se = float(delta.std(ddof=1) / np.sqrt(taken)) if taken > 1 else 0.0
        coverage = float((delta <= tolerance).mean())
        border, compact, components = _boundary(reference, mask)
        # A region spanning the canvas has no rim to verify, so only its shape counts.
        boundary = compact if border is None else border * compact
        stability = 1.0 - min(1.0, error_se / max(error, 1.0))
        confidence = boundary * stability

        reason = None
        if area < min_area:
            reason = "too_small"
        elif error < noise_floor:
            reason = "satisfied"
        elif confidence < min_confidence:
            reason = "low_confidence"
        record.update(error=_round(error), error_se=_round(error_se), coverage=_round(coverage),
                      border=None if border is None else _round(border), compact=_round(compact),
                      components=components, boundary=_round(boundary), confidence=_round(confidence),
                      score=_round(error * (1.0 - coverage) * boundary),
                      skip=reason is not None, reason=reason)
        records.append(record)

    records.sort(key=lambda r: (r["skip"], -r["score"], r["index"]))
    return records


def select(reference, current, labels, items, **options: Any) -> list[int]:
    """Paint order for the regions that survive the size, noise and confidence gates."""
    return [r["index"] for r in rank(reference, current, labels, items, **options) if not r["skip"]]
