"""Reference-relative contour and fine texture checks on rendered RGB."""
import cv2
import numpy as np


def features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    # Local mean absolute high-frequency contrast, in grayscale levels.
    gray = gray.astype(np.float32)
    detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 1.4))
    return edges, cv2.blur(detail, (7, 7))


def measure(target, image, mask=None):
    a, texture = target
    b, candidate = features(image)
    kernel = np.ones((5, 5), np.uint8)

    def overlap(x, y):
        return np.count_nonzero(x & cv2.dilate(y, kernel)) / max(1, np.count_nonzero(x))

    p, r = overlap(b, a), overlap(a, b)
    error = cv2.absdiff(texture, candidate)
    return dict(edge_f1=2*p*r/max(p+r, 1e-9),
                texture_mae=float((error if mask is None else error[mask]).mean()))


def detail_paths(target, image, paths):
    """Retry only centers lacking contrast outside existing or target contours."""
    edges, texture = target
    current, contrast = features(image)
    protected = cv2.dilate(edges | current, np.ones((9, 9), np.uint8))
    safe = (protected == 0) & (texture > contrast)
    h, w = safe.shape
    selected = []
    for stroke in paths:
        x, y = stroke['points'][len(stroke['points'])//2][:2]
        if 0 <= x < 1 and 0 <= y < 1 and safe[int(y*h), int(x*w)]:
            selected.append(stroke)
    return selected
