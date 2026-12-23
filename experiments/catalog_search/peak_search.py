"""Matched voltage scenes, exact power updates and local maxima on the unit sphere."""

from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion, maximum_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sky_validation"))
from sky import directions, separation, vectors

LEVELS = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
BUDGETS = (3, 5, 10)
WEIGHTS = ("full", "quadrant")
SCORES = ("height", "contrast", "local")
SIZE = 256
SPACING = 0.5 * np.sin(np.deg2rad(45.0)) / np.sin(np.deg2rad(55.0))


def draw(avoid, scenes, rng):
    """Solid-angle rejection sampling with a 1.5 degree border for matching."""
    src = np.empty((scenes, len(LEVELS), 2))
    strengths = np.empty(src.shape[:2])
    for j, points in enumerate(src):
        for k in range(len(points)):
            while True:
                az = rng.uniform(0, 2 * np.pi)
                za = rng.uniform(np.cos(np.deg2rad(53.5)), 1.0)
                pos = np.sqrt(1 - za**2) * np.array([np.sin(az), np.cos(az)])
                if np.all(separation(pos, avoid) >= 11.5) and np.all(
                    separation(pos, points[:k]) >= 6
                ):
                    points[k] = pos
                    break
        strengths[j] = rng.permutation(LEVELS)
    return src, strengths


def moments(v, shape, rng):
    """Per hand, estimate C=E[x x^H], U=E[x s^H], Q=E[s s^H] for every scene."""
    t, n = v.shape
    scenes, count = shape
    c = np.zeros((n, n), complex)
    u = np.zeros((scenes, count, n), complex)
    q = np.zeros((scenes, count, count), complex)
    for start in range(0, t, 4096):
        x = np.ascontiguousarray(v[start : start + 4096], dtype=complex)
        z = rng.standard_normal((len(x), scenes, count, 2))
        s = (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2.0)
        c += x.T @ x.conj()
        u += (s.reshape(len(x), -1).conj().T @ x).reshape(u.shape)
        q += np.einsum("tji,tjk->jik", s, s.conj())
    return c / t, u / t, q / t


def dirty(c, a):
    """Exact steering has unit modulus at all antennas."""
    return ((a @ c) * a.conj()).sum(1).real - c.trace().real


def delta(b, d, a):
    """Project B D^H + D B^H. Input vectors are stored in rows."""
    z = b.reshape(-1, b.shape[-1]) @ a.T
    z *= (d.reshape(-1, d.shape[-1]) @ a.T).conj()
    term = z.real.reshape(*b.shape[:2], len(a)).sum(1)
    return 2 * (term - (b * d.conj()).sum((1, 2)).real[:, None])


def project(c, u, q, b, a, tags, subtract):
    """Return [weight, background followed by scenes, direction] for one hand.

    If subtract is set, the last steering row is the solar direction. It is
    used to re-estimate the amplitude in each scene before removing its PSF.
    """
    # D = U + B Q / 2 with antenna last. Q includes all inter-source terms.
    d = u + 0.5 * q.swapaxes(1, 2) @ b
    valid = c.diagonal().real > 0
    n = int(valid.sum())
    pairs = n * (n - 1)
    full = np.vstack([dirty(c, a), delta(b, d, a)])
    full[1:] += full[0]
    quad = full.copy()
    if subtract:
        sun = a[-1].conj() * valid
        psf = abs(a @ sun) ** 2 - n
        quad_psf = psf.copy()
    retained = pairs
    for tag in np.unique(tags[valid]):
        ix = (tags == tag) & valid
        m = int(ix.sum())
        local = a[:, ix]
        bg = dirty(c[np.ix_(ix, ix)], local)
        quad -= bg
        quad[1:] -= delta(b[:, :, ix], d[:, :, ix], local)
        retained -= m * (m - 1)
        if subtract:
            quad_psf -= abs(local @ sun[ix]) ** 2 - m
    if subtract:
        alpha = np.maximum(0.0, full[:, -1:]) / pairs
        full = full[:, :-1] - alpha * psf[:-1]
        quad = quad[:, :-1] - alpha * quad_psf[:-1]
    return np.stack([full, quad * (pairs / retained)])


class Field:
    def __init__(self, avoid):
        lm, idx = directions(SIZE, SPACING, 55.0)
        keep = (separation(lm[:, None, :], avoid) >= 10).all(1)
        self.lm = lm[keep]
        self.idx = idx[keep]
        self.vec = vectors(self.lm)
        self.tree = cKDTree(self.vec)
        mask = np.zeros(SIZE * SIZE, bool)
        mask[self.idx] = True
        inside = binary_erosion(
            mask.reshape(SIZE, SIZE), structure=np.ones((3, 3), bool)
        )
        self.interior = inside.ravel()[self.idx]
        self.rings = {}

    def background(self, image, indices):
        med = np.empty(len(indices))
        mad = np.empty(len(indices))
        for k, i in enumerate(indices):
            if i not in self.rings:
                ids = np.asarray(
                    self.tree.query_ball_point(self.vec[i], 2 * np.sin(np.deg2rad(4.0)))
                )
                self.rings[i] = ids[
                    self.vec[ids] @ self.vec[i] <= np.cos(np.deg2rad(4.0))
                ]
            x = image[self.rings[i]]
            med[k] = np.median(x)
            mad[k] = 1.4826 * np.median(abs(x - med[k]))
        return med, mad

    def scale(self, image, rng):
        weight = 1 / self.vec[:, 2]
        idx = rng.choice(len(weight), 512, p=weight / weight.sum())
        return float(np.median(self.background(image, idx)[1]))

    def rank(self, image):
        pad = np.full(SIZE * SIZE, -np.inf)
        pad[self.idx] = image
        ring = np.ones((3, 3), bool)
        ring[1, 1] = False
        other = maximum_filter(pad.reshape(SIZE, SIZE), footprint=ring).ravel()[
            self.idx
        ]
        peaks = np.flatnonzero(self.interior & (image > other))
        med, mad = self.background(image, peaks)
        if np.any(mad <= 0):
            raise ValueError("empty local scale")
        contrast = image[peaks] - med
        result = {}
        for name, score in zip(SCORES, [image[peaks], contrast, contrast / mad]):
            selected = []
            for j in np.argsort(-score, kind="stable"):
                if selected and np.any(
                    self.vec[peaks[selected]] @ self.vec[peaks[j]]
                    > np.cos(np.deg2rad(3.0))
                ):
                    continue
                selected.append(j)
                if len(selected) == max(BUDGETS):
                    break
            result[name] = dict(
                ix=peaks[selected],
                score=score[selected],
                median=med[selected],
                mad=mad[selected],
            )
        return result
