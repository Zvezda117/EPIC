"""Real separable baseline weights for use with an unmodified power imager.

Each mode is one real per-antenna multiplier. signed sums of power maps are
evaluated before point-source normalization. The three nontrivial modes use
exactly four (quadrants) or five (quadratic, sphere) calls to job.image().
Only the offline reference uses a dense pair matrix.
"""

import numpy as np

MODES = ("uniform", "quadratic", "sphere", "quadrants")
CONTROL = "cut5"


def coefficients(xyz, mode):
    """Return C[K,N] and signs s[K]. Sum_k s_k C_ki C_kj gives pair weights.
    The uniform mode relies on the imager's standard autocorrelation removal.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("expected finite [N,3] array in wavelengths")
    y = xyz - xyz.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum(y * y, axis=1)))
    if not (scale > 0):
        raise ValueError("zero aperture")
    u = y / scale
    p = np.sum(u * u, axis=1)
    ones = np.ones_like(p)
    if mode == "uniform":
        return ones[None], np.ones(1)
    if mode == "quadrants":
        e = np.where(y[:, 0] >= 0, 1.0, -1.0)
        n = np.where(y[:, 1] >= 0, 1.0, -1.0)
        return np.stack((ones, e, n, e * n)), np.array([0.75, -0.25, -0.25, -0.25])
    if mode in ("quadratic", "sphere"):
        c = np.vstack([1 + p, 1 - p, 2 * u.T])
        if mode == "sphere":
            c = c / (1 + p)
        return c, np.array([0.5, -0.5, -0.5, -0.5, -0.5])
    raise ValueError(mode)


def dense_weights(xyz, mode):
    """Independent CPU reference, including the 5 wavelength hard cut."""
    y = xyz - xyz.mean(axis=0)
    r2 = np.sum(y * y, axis=1)
    d2 = np.sum((xyz[:, None] - xyz[None, :]) ** 2, axis=2)
    if mode == "uniform":
        return 1 - np.eye(len(xyz))
    if mode == "quadrants":
        group = (y[:, 0] >= 0).astype(int) + 2 * (y[:, 1] >= 0)
        return (group[:, None] != group[None, :]).astype(float)
    if mode == "quadratic":
        return d2 / r2.mean()
    if mode == "sphere":
        return d2 * r2.mean() / np.outer(r2.mean() + r2, r2.mean() + r2)
    if mode == CONTROL:
        return (d2 >= 25).astype(float)
    raise ValueError(mode)


def normalization(c, signs, active):
    """Per-hand factor at a matched unit source, computed in O(KN)."""
    active = np.asarray(active, dtype=bool)
    n = active.sum(0)
    denom = signs @ ((c @ active) ** 2 - (c * c) @ active)
    if (denom <= 0).any() or (n < 2).any():
        raise ValueError("too few weighted baselines")
    return n * (n - 1) / denom


def parallel_hands(job, voltage, xyz, mode, active):
    """Return the weighted XX and YY maps with ordinary self-pair removal.

    job.image(voltage[T,N,2]) returns at least two power planes. For the
    template pass the input is sqrt(alpha)*b with shape [1,N,2]. Use the
    same active mask (N,2) for the data and template passes. The caller
    calibrates the inputs before this step and zeros missing feeds.
    """
    c, signs = coefficients(xyz, mode)
    factors = normalization(c, signs, active)
    out = 0.0
    for mult, sign in zip(c, signs):
        z = np.asarray(voltage) * mult[None, :, None].astype(voltage.real.dtype)
        out = out + sign * np.asarray(job.image(z)[:, :2], dtype=float)
    return out * factors
