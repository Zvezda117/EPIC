"""Physical baseline high-pass weights and signed power fields. Units: wavelengths."""

import numpy as np

SIGMAS = (2.5, 5.0)
RANKS = (4, 8)


def highpass(xyz, sigma):
    """Use all three components before gridding. expm1 is accurate near d=0."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("expected finite ENU coordinates in wavelengths")
    if not (0 < sigma < np.inf):
        raise ValueError("invalid Gaussian width")
    d2 = np.sum((xyz[:, None] - xyz[None, :]) ** 2, axis=2)
    return -np.expm1(-d2 / (2 * sigma**2))


def eigenfields(w, rank):
    """Real per-antenna factors and signs in descending absolute eigenvalue order.

    Geometry only. Apply the usual physical self-pair subtraction on every
    power map. The off-diagonal restriction is applied AFTER truncation.
    """
    if not 0 < rank <= len(w):
        raise ValueError("invalid field count")
    ev, basis = np.linalg.eigh(w)
    idx = np.argsort(-np.abs(ev))[:rank]
    c = np.sqrt(np.abs(ev[idx]))[:, None] * basis[:, idx].T
    return c, np.sign(ev[idx])


def constrained(c, signs):
    """Keep negative fields and restore the zero diagonal of the high-pass.

    A Gaussian Gram matrix is positive semidefinite, so 11^T-G has only
    one positive eigenvalue. Its Perron eigenvector can be chosen positive.
    For each antenna set that positive coefficient to the length of the
    retained negative coefficient vector. Then the signed inner products
    are nonnegative and have a vanishing diagonal without increasing rank.
    """
    if len(signs) < 2 or signs[0] != 1 or not np.all(signs[1:] == -1):
        raise ValueError("expected one positive and K-1 negative fields")
    fixed = c.copy()
    fixed[0] = np.linalg.norm(c[1:], axis=0)
    return fixed


def power_weight(c, signs):
    w = (c.T * signs) @ c
    np.fill_diagonal(w, 0)
    return w


def geometry_weights(xyz):
    yield "uniform", 0.0, 0, 1 - np.eye(len(xyz)), None
    y = xyz - xyz.mean(0)
    g = (y[:, 0] >= 0).astype(int) + 2 * (y[:, 1] >= 0)
    yield "quadrants", 0.0, 4, (g[:, None] != g[None, :]).astype(float), None
    for sigma in SIGMAS:
        w = highpass(xyz, sigma)
        yield f"gauss{sigma:g}", sigma, 0, w, w
        c, signs = eigenfields(w, max(RANKS))
        for n in RANKS:
            yield f"gauss{sigma:g}_r{n}", sigma, n, power_weight(c[:n], signs[:n]), w
            z = constrained(c[:n], signs[:n])
            if np.max(np.abs(signs[:n] @ (z * z))) > 2e-14:
                raise ArithmeticError("nonzero diagonal")
            corrected = power_weight(z, signs[:n])
            if corrected.min() < -2e-14:
                raise ArithmeticError("negative pair weight")
            yield f"gauss{sigma:g}_z{n}", sigma, n, corrected, w
