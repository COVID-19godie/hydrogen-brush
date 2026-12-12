"""Lineart normalization + gap (broken-stroke) diagnostics.

Pure numpy/OpenCV, independent of the canvas. Works on any lineart source (diffusion model output, user file,
agent vector strokes). The input is never modified; auto-closing returns a *new* image.

Conventions: ``gray`` is uint8 HxW with dark ink on a white background.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

INK_THRESHOLD = 205  # same threshold analyze_reference() uses to seal lines


# --------------------------------------------------------------------------- normalization
def normalize_lineart(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert gray/RGB/RGBA into dark-ink-on-white uint8 gray and report what was fixed.

    Handles: transparent background (alpha), inverted (light ink on dark), and gray/off-white paper
    (levels stretched so the paper becomes pure white).
    """
    notes: list[str] = []
    if img.ndim == 2:
        gray = img.astype(np.float32)
    elif img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        if float(a.min()) < 0.98:
            notes.append("alpha_flattened_on_white")
            # Transparent-bg lineart: ink lives in alpha when colour is uniform, otherwise composite on white.
            rgb = rgb * a + 255.0 * (1.0 - a)
        gray = rgb.mean(axis=2)
    else:
        gray = img[:, :, :3].astype(np.float32).mean(axis=2)

    inverted = False
    if float(np.median(gray)) < 110.0:
        gray = 255.0 - gray
        inverted = True
        notes.append("inverted_light_ink_on_dark")

    paper = float(np.percentile(gray, 90))
    stretched = False
    if paper < 235.0 and paper > 60.0:
        # Gray / tinted paper: map paper level to white, keep ink darkness.
        ink_lvl = float(np.percentile(gray, 1))
        span = max(1.0, paper - ink_lvl)
        gray = np.clip((gray - ink_lvl) / span * 255.0, 0.0, 255.0)
        stretched = True
        notes.append(f"paper_level_{int(paper)}_stretched_to_white")

    out = np.clip(gray, 0, 255).astype(np.uint8)
    ink_ratio = float(np.mean(out < INK_THRESHOLD))
    if ink_ratio > 0.45:
        notes.append("ink_ratio_very_high_check_source")
    if ink_ratio < 0.002:
        notes.append("ink_ratio_very_low_check_source")
    return out, {
        "inverted": inverted,
        "paper_stretched": stretched,
        "ink_ratio": round(ink_ratio, 4),
        "changed": bool(inverted or stretched or "alpha_flattened_on_white" in notes),
        "notes": notes,
    }


# --------------------------------------------------------------------------- sealed mask / regions
def sealed_mask(gray: np.ndarray) -> np.ndarray:
    """Binary wall mask (1 = ink), mirroring analyze_reference(): threshold, 3x3 close, border sealing."""
    hh, ww = gray.shape
    s = (gray < INK_THRESHOLD).astype(np.uint8)
    s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    s[0:2, :] = 1
    s[max(0, hh - 5):, :] = 1
    s[:, 0:2] = 1
    s[:, max(0, ww - 2):] = 1
    return s


def _components(sealed: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    interior = (sealed == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    return n, labels, stats


def region_quality(gray: np.ndarray) -> dict[str, Any]:
    """Region statistics on the sealed lineart (before any SAM passes)."""
    hh, ww = gray.shape
    total = float(hh * ww)
    n, _, stats = _components(sealed_mask(gray))
    min_area = max(32, int(total * 0.00003))
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    paintable = [a for a in areas if a >= min_area and a / total <= 0.38]
    outer = [a for a in areas if a / total > 0.38]
    tiny = [a for a in areas if a < min_area]
    big = [a for a in paintable if a / total > 0.2]
    return {
        "region_count": len(paintable),
        "outer_background_components": len(outer),
        "tiny_specks": len(tiny),
        "large_regions_over_20pct": len(big),
        "largest_region_ratio": round(max(paintable) / total, 4) if paintable else 0.0,
        "median_region_ratio": round(float(np.median(paintable)) / total, 5) if paintable else 0.0,
    }


# --------------------------------------------------------------------------- gaps
def _skeleton_endpoints(sealed: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize

    skel = skeletonize(sealed > 0).astype(np.uint8)
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int16)
    nbrs = cv2.filter2D(skel.astype(np.int16), cv2.CV_16S, k, borderType=cv2.BORDER_CONSTANT)
    ys, xs = np.where((skel == 1) & (nbrs == 1))
    return np.stack([xs, ys], axis=1) if len(xs) else np.zeros((0, 2), dtype=int)


def find_gaps(gray: np.ndarray, max_gap_px: float | None = None, max_gaps: int = 60) -> dict[str, Any]:
    """Locate probable broken strokes.

    A *gap* is a pair of skeleton endpoints closer than ``max_gap_px`` that are not already connected by a
    wall. A gap is *critical* when bridging it increases the number of enclosed regions, i.e. colour would
    leak through it.
    """
    hh, ww = gray.shape
    if max_gap_px is None:
        max_gap_px = max(16.0, 0.02 * min(ww, hh))
    sealed = sealed_mask(gray)
    base_n, _, _ = _components(sealed)
    ends = _skeleton_endpoints(sealed)
    margin = 6
    if len(ends):
        keep = (ends[:, 0] > margin) & (ends[:, 0] < ww - margin) & (ends[:, 1] > margin) & (ends[:, 1] < hh - margin - 3)
        ends = ends[keep]

    pairs: list[tuple[float, int, int]] = []
    if 2 <= len(ends) <= 1500:
        d = np.linalg.norm(ends[:, None, :] - ends[None, :, :], axis=2)
        iu, ju = np.where((d >= 2.0) & (d <= max_gap_px) & np.triu(np.ones_like(d, dtype=bool), k=1))
        pairs = sorted((float(d[i, j]), int(i), int(j)) for i, j in zip(iu, ju))

    used: set[int] = set()
    gaps: list[dict[str, Any]] = []
    for dist, i, j in pairs:
        if i in used or j in used:
            continue
        p, q = ends[i], ends[j]
        # Endpoints of the same short stroke (tiny dangling segment) are not a gap: require a wall-free midline.
        mid = ((int(p[0]) + int(q[0])) // 2, (int(p[1]) + int(q[1])) // 2)
        if sealed[mid[1], mid[0]]:
            continue
        used.update((i, j))
        gaps.append({"p1": [int(p[0]), int(p[1])], "p2": [int(q[0]), int(q[1])], "distance_px": round(dist, 1)})
        if len(gaps) >= max_gaps:
            break

    for g in gaps:
        trial = sealed.copy()
        cv2.line(trial, tuple(g["p1"]), tuple(g["p2"]), 1, thickness=2)
        n2, _, _ = _components(trial)
        g["critical"] = bool(n2 > base_n)
        g["new_regions_if_closed"] = int(max(0, n2 - base_n))

    dangling = max(0, len(ends) - 2 * len(gaps))
    crit = sum(1 for g in gaps if g["critical"])
    return {
        "max_gap_px": round(float(max_gap_px), 1),
        "gaps": gaps,
        "gap_count": len(gaps),
        "critical_gap_count": crit,
        "dangling_endpoints": int(dangling),
    }


def closure_score(gap_info: dict[str, Any]) -> int:
    """0-100: 100 = no leak risk. Critical gaps cost 8 each, harmless ones 2 each (floor 0)."""
    crit = gap_info["critical_gap_count"]
    minor = gap_info["gap_count"] - crit
    return int(max(0, 100 - 8 * crit - 2 * minor))


# --------------------------------------------------------------------------- closing + overlay
def close_gaps(gray: np.ndarray, gaps: list[dict[str, Any]], only_critical: bool = True, thickness: int = 2) -> np.ndarray:
    """Return a NEW gray image with the chosen gaps bridged by ink lines (input is untouched)."""
    out = gray.copy()
    for g in gaps:
        if only_critical and not g.get("critical"):
            continue
        cv2.line(out, tuple(g["p1"]), tuple(g["p2"]), 0, thickness=thickness, lineType=cv2.LINE_AA)
    return out


def render_overlay(gray: np.ndarray, gaps: list[dict[str, Any]], out_path: str | Path) -> str:
    """Save a diagnostic PNG: lineart + red circles (critical) / orange circles (harmless) at each gap."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    vis = cv2.addWeighted(vis, 0.55, np.full_like(vis, 255), 0.45, 0)
    r0 = max(8, int(0.012 * min(gray.shape)))
    for g in gaps:
        col = (0, 0, 230) if g["critical"] else (0, 140, 255)
        cx = (g["p1"][0] + g["p2"][0]) // 2
        cy = (g["p1"][1] + g["p2"][1]) // 2
        cv2.line(vis, tuple(g["p1"]), tuple(g["p2"]), (0, 180, 0), 2, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), r0 + int(g["distance_px"]) // 2, col, 2, cv2.LINE_AA)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)
    return str(out)


def diagnose(
    img: np.ndarray,
    max_gap_px: float | None = None,
    overlay_path: str | Path | None = None,
    closed_path: str | Path | None = None,
    trusted_closed: bool = False,
) -> dict[str, Any]:
    """Full report: normalization, region quality, gaps, closure score (+ optional overlay / closed copy)."""
    gray, norm = normalize_lineart(img)
    report: dict[str, Any] = {"normalize": norm, "size": [int(gray.shape[1]), int(gray.shape[0])]}
    report["regions"] = region_quality(gray)
    if trusted_closed:
        report.update({"gap_count": 0, "critical_gap_count": 0, "gaps": [], "closure_score": 100, "verdict": "trusted_source_skipped"})
        return report
    gi = find_gaps(gray, max_gap_px=max_gap_px)
    report.update(gi)
    report["closure_score"] = closure_score(gi)
    cs, crit = report["closure_score"], gi["critical_gap_count"]
    report["verdict"] = "ok" if cs >= 85 and crit == 0 else ("fix_recommended" if cs >= 50 else "fix_required")
    if overlay_path:
        report["overlay_png"] = render_overlay(gray, gi["gaps"], overlay_path)
    if closed_path and crit:
        cv2.imwrite(str(closed_path), close_gaps(gray, gi["gaps"]))
        report["closed_png"] = str(closed_path)
    return report
