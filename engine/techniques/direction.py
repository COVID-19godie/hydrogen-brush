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
