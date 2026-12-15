"""Coherent local line orientation, independent of contrast polarity."""
import cv2
import numpy as np


def orientation(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x, y = cv2.spatialGradient(gray)
    x, y = x.astype(np.float32)/8, y.astype(np.float32)/8
    def smooth(a):
        return cv2.GaussianBlur(a, (11, 11), 2.)
    # Double angles identify opposite stroke directions. Suppress weak gradients.
    energy = smooth(x*x+y*y) + 4.
    return smooth(x*x-y*y)/energy, smooth(2*x*y)/energy


def mismatch(target, current):
    a, b = target
    x, y = current
    return .5 * cv2.magnitude(a-x, b-y)


def reliability_map(
    rgb: np.ndarray,
    *,
    low_coherence_thresh: float = 0.35,
    low_energy_thresh: float = 8.0,
    contour_mag_thresh: float = 8.0,
    contour_ratio_thresh: float = 0.35,
) -> dict[str, object]:
    """Separate structural contours from local texture and flag low-coherence regions.

    Returns a dict with:
      - ``orientation``: ``(cos_2theta, sin_2theta)`` from ``orientation(rgb)``
      - ``coherence``: float32 array in [0, 1]
      - ``energy``: float32 local gradient energy (fine scale)
      - ``coarse_mag``: float32 coarse-scale gradient magnitude
      - ``contour_mask``: bool array of coherent, coarse-persistent structural contours
      - ``texture_mask``: bool array of coherent local texture outside contours
      - ``low_coherence_mask``: bool array where ``coherence < low_coherence_thresh``
      - ``low_texture_mask``: bool array of flat/weak-gradient low-coherence regions
      - ``conflict_mask``: bool array of high-energy, low-coherence regions
        (e.g., cross-hatching, corners, T-junctions)
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x, y = cv2.spatialGradient(gray)
    x = x.astype(np.float32) / 8.0
    y = y.astype(np.float32) / 8.0

    def smooth(a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(a, (11, 11), 2.0)

    raw_energy = smooth(x * x + y * y)
    denom = raw_energy + 4.0
    c2 = smooth(x * x - y * y) / denom
    s2 = smooth(2.0 * x * y) / denom
    coherence = np.hypot(c2, s2).astype(np.float32)

    coarse = cv2.GaussianBlur(gray.astype(np.float32), (11, 11), 2.5)
    cx = cv2.Sobel(coarse, cv2.CV_32F, 1, 0, scale=0.125)
    cy = cv2.Sobel(coarse, cv2.CV_32F, 0, 1, scale=0.125)
    coarse_mag = np.hypot(cx, cy).astype(np.float32)
    contour_ratio = coarse_mag / (np.sqrt(np.maximum(raw_energy, 0.0)) + 1e-6)

    low_coherence_mask = coherence < low_coherence_thresh
    low_texture_mask = raw_energy < low_energy_thresh
    conflict_mask = low_coherence_mask & (~low_texture_mask)

    coherent = ~low_coherence_mask
    contour_mask = (
        coherent
        & (coarse_mag >= contour_mag_thresh)
        & (contour_ratio >= contour_ratio_thresh)
    )
    texture_mask = coherent & (~contour_mask)

    return {
        "orientation": (c2, s2),
        "coherence": coherence,
        "energy": raw_energy,
        "coarse_mag": coarse_mag,
        "contour_mask": contour_mask,
        "texture_mask": texture_mask,
        "low_coherence_mask": low_coherence_mask,
        "low_texture_mask": low_texture_mask,
        "conflict_mask": conflict_mask,
    }


KIND_COLORS = {
    "contour": (230, 70, 60),
    "texture": (70, 140, 230),
    "conflict": (245, 170, 40),
    "low_texture": (150, 150, 150),
    "mixed": (190, 120, 200),
}
# A cell with a usable stroke direction is "reliable"; flat or conflicting cells are not.
RELIABLE_KINDS = ("contour", "texture")


def _cell_means(field, cells):
    return cv2.resize(field.astype(np.float32), (cells, cells), interpolation=cv2.INTER_AREA)


def _kind(contour, texture, conflict, flat):
    if contour >= 0.2:
        return "contour"
    if flat >= 0.6:
        return "low_texture"
    if conflict >= 0.4:
        return "conflict"
    if texture >= 0.4:
        return "texture"
    return "mixed"


def direction_grid(rgb, cells=16):
    """Per-cell stroke direction, coherence and reliability shares on a cells x cells grid.

    ``angle`` is the direction a stroke should run along, in degrees within [0, 180):
    0 is horizontal, 90 is vertical, i.e. perpendicular to the dominant gradient. It is
    averaged over double-angle components weighted by gradient energy, so flat pixels
    in a cell cannot drag the direction of the structure that is actually there.
    """
    res = reliability_map(rgb)
    c2, s2 = res["orientation"]
    energy = res["energy"]
    weight = _cell_means(energy, cells) + 1e-6
    mc2 = _cell_means(c2 * energy, cells) / weight
    ms2 = _cell_means(s2 * energy, cells) / weight
    angle = (np.degrees(0.5 * np.arctan2(ms2, mc2)) + 90.0) % 180.0
    shares = {name: _cell_means(res[f"{name}_mask"], cells)
              for name in ("contour", "texture", "conflict", "low_texture")}
    kind = np.empty((cells, cells), object)
    for y in range(cells):
        for x in range(cells):
            kind[y, x] = _kind(shares["contour"][y, x], shares["texture"][y, x],
                               shares["conflict"][y, x], shares["low_texture"][y, x])
    return dict(angle=angle, coherence=_cell_means(res["coherence"], cells), shares=shares, kind=kind)


def direction_report(rgb, cells=16):
    """Full per-cell direction records plus whole-image direction and reliability summary."""
    grid = direction_grid(rgb, cells)
    step = 1.0 / cells
    regions = []
    for y in range(cells):
        for x in range(cells):
            kind = grid["kind"][y, x]
            regions.append(dict(
                bbox=[round(x * step, 4), round(y * step, 4), round((x + 1) * step, 4), round((y + 1) * step, 4)],
                kind=kind,
                reliable=kind in RELIABLE_KINDS,
                angle_deg=round(float(grid["angle"][y, x]), 1),
                coherence=round(float(grid["coherence"][y, x]), 4),
                **{name: round(float(share[y, x]), 4) for name, share in grid["shares"].items()},
            ))
    weight = np.where(np.isin(grid["kind"], RELIABLE_KINDS), grid["coherence"], 0.0) + 1e-6
    rad = np.radians(grid["angle"])
    c, s = float((np.cos(2 * rad) * weight).sum()), float((np.sin(2 * rad) * weight).sum())
    summary = dict(
        angle_deg=round(float(np.degrees(0.5 * np.arctan2(s, c)) % 180.0), 1),
        coherence=round(float(grid["coherence"].mean()), 4),
        reliable_ratio=round(float(np.isin(grid["kind"], RELIABLE_KINDS).mean()), 4),
        **{name: round(float(share.mean()), 4) for name, share in grid["shares"].items()},
    )
    return dict(regions=regions, summary=summary, grid=grid)


def flow_field_rgb(rgb, grid):
    """Stroke-direction segments over a dimmed grayscale view, coloured by cell reliability."""
    h, w = rgb.shape[:2]
    cells = grid["angle"].shape[0]
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * 0.35
    canvas = cv2.cvtColor(view.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    reach = 0.4 * min(h, w) / cells
    for y in range(cells):
        for x in range(cells):
            kind = grid["kind"][y, x]
            color = KIND_COLORS[kind]
            cx, cy = (x + 0.5) * w / cells, (y + 0.5) * h / cells
            if kind not in RELIABLE_KINDS:
                cv2.circle(canvas, (int(cx), int(cy)), max(1, int(reach / 4)), color, -1, cv2.LINE_AA)
                continue
            dx, dy = np.cos(np.radians(grid["angle"][y, x])), np.sin(np.radians(grid["angle"][y, x]))
            p0 = (int(cx - dx * reach), int(cy - dy * reach))
            p1 = (int(cx + dx * reach), int(cy + dy * reach))
            cv2.line(canvas, p0, p1, color, 2, cv2.LINE_AA)
    return canvas

