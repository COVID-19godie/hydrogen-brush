"""Three-band Kubelka–Munk approximation for wet brush pickup."""
import numpy as np


def absorption(rgb):
    # Map black to a finite reflectance floor so traces cannot blacken a load.
    r = 0.02 + 0.98 * rgb.astype(np.float32) / 255.
    return (1-r)**2 / (2*r)


def reflectance(ks):
    r = 1 / (1 + ks + np.sqrt(ks*ks + 2*ks))
    return np.clip((r - .02) * (255 / .98), 0., 255.)


def wet_contact(src, dst, height, moisture, added, pickup):
    """Tint fresh paint at the contact point without moving the dry substrate."""
    fraction = pickup * moisture * (dst[:, 3]/255.) * height / (height + added + .1)
    wet = fraction > 0
    if not wet.any():
        return src
    result = src.copy()
    fresh = absorption(src[wet])
    under = absorption(dst[wet, :3])
    result[wet] = reflectance(fresh + (under-fresh)*fraction[wet, None])
    return result


def sample_film(rgba, height, moisture, contact):
    """Return contact fraction and pigment. A thin film supplies less paint."""
    weights = contact * moisture * (rgba[..., 3] / 255.) * (height / (height + .1))
    mass = weights.sum()
    if mass <= 0:
        return 0., None
    # Mix absorption coefficients before converting back to reflectance.
    pigment = (absorption(rgba[..., :3]) * weights[..., None]).sum((0, 1)) / mass
    return min(1., float(mass / contact.sum())), pigment
