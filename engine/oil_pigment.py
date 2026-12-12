"""Three-band Kubelka–Munk approximation for wet brush pickup."""
import numpy as np


def absorption(rgb):
    # Keep white exact and avoid division by zero at black.
    r = np.maximum(rgb.astype(np.float32) / 255., 1e-5)
    return (1-r)**2 / (2*r)


def reflectance(ks):
    return 255 / (1 + ks + np.sqrt(ks*ks + 2*ks))


def sample_film(rgba, height, moisture, contact):
    """Return contact fraction and pigment. A thin film supplies less paint."""
    weights = contact * moisture * (rgba[..., 3] / 255.) * (height / (height + .1))
    mass = weights.sum()
    if mass <= 0:
        return 0., None
    # Mix absorption coefficients before converting back to reflectance.
    pigment = (absorption(rgba[..., :3]) * weights[..., None]).sum((0, 1)) / mass
    return min(1., float(mass / contact.sum())), pigment
