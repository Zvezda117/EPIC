"""Independent FP64 response model for the common sky of two aperture grids."""

import csv
from pathlib import Path

import numpy as np

C = 299792458.0
PLANES = ("XX", "YY", "ReXY", "ImXY")
GRIDS = {
    "linear64": (64, 2),
    "linear128": (128, 2),
    "cubic64": (64, 4),
    "cubic128": (128, 4),
}
AXIS = np.arange(-32, 32) / 32
EAST, NORTH = np.meshgrid(AXIS, AXIS)
DISK = EAST**2 + NORTH**2 <= 1
DIRECTIONS = np.column_stack((EAST[DISK], NORTH[DISK]))
FIELDS = {
    r: np.sum(DIRECTIONS**2, axis=1) <= np.sin(np.deg2rad(r)) ** 2
    for r in (10, 25, 45, 90)
}


def save_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def coordinates(enu, hz):
    return (enu - np.mean(enu, axis=0)) * (hz / C)


def exact(xyz, lm):
    dz = np.sqrt(np.maximum(0, 1 - (lm**2).sum(1))) - 1
    return np.exp(2j * np.pi * (np.column_stack((lm, dz)) @ xyz.T))


def interpolated(xyz, lm, size, taps):
    """Derive weights by solving moment equations independently of the imager."""
    step = 32 / size
    offsets = np.arange(taps) - (taps // 2 - 1)
    moments = np.arange(taps)[:, None]
    vandermonde = offsets[None, :] ** moments
    response = np.ones((len(lm), len(xyz)), complex)
    for position, direction in zip(xyz[:, :2].T, lm.T):
        pos = position / step
        origin = np.floor(pos).astype(int)
        weights = np.linalg.solve(vandermonde, (pos - origin)[None, :] ** moments)
        cells = origin[None, :] + offsets[:, None]
        if np.any((weights != 0) & ((cells < -size // 2) | (cells >= size // 2))):
            raise ValueError("footprint exceeds grid")
        d, idx = np.unique(direction, return_inverse=True)
        phasors = np.exp(2j * np.pi * step * d[:, None, None] * cells)
        response *= (phasors * weights).sum(1)[idx]
    return response


def project(field, cov):
    """Time-averaged dirty powers with all physical self-pairs removed."""
    matrices = np.array(cov, dtype=np.complex128, copy=True)
    for matrix in matrices:
        np.fill_diagonal(matrix, 0)
    p = [((field @ r) * field.conj()).sum(1) for r in matrices]
    if len(p) == 1:
        return p[0].real[:, None]
    return np.column_stack((p[0].real, p[1].real, p[2].real, p[2].imag))


def model_images(enu, hz, cov, directions=DIRECTIONS):
    xyz = coordinates(enu, hz)
    ideal = project(exact(xyz, directions), cov)
    plane = project(np.exp(2j * np.pi * (directions @ xyz[:, :2].T)), cov)
    images = {"ideal": ideal, "plane": plane}
    for name, (size, taps) in GRIDS.items():
        images[name] = project(interpolated(xyz, directions, size, taps), cov)
    if not all(np.isfinite(im).all() for im in images.values()):
        raise ValueError("non-finite reference")
    return images


def relative(diff, ref):
    scale = np.linalg.norm(ref)
    return float(np.linalg.norm(diff) / scale) if scale else None


def point_response(enu, hz, active, radii=(0, 10, 25, 45)):
    """A unit source per direction. No peak search, gain fit or image sampling."""
    xyz = coordinates(enu, hz)
    n = int(active.sum())
    if n < 2:
        raise ValueError("need at least one cross baseline")
    for r in radii:
        az = np.arange(360 if r else 1)
        lm = np.sin(np.deg2rad(r)) * np.column_stack(
            (np.sin(np.deg2rad(az)), np.cos(np.deg2rad(az)))
        )
        voltage = exact(xyz, lm)[:, active].conj()
        for name, (size, taps) in GRIDS.items():
            a = interpolated(xyz, lm, size, taps)[:, active]
            z = a * voltage
            power = abs(z.sum(1)) ** 2 - (abs(z) ** 2).sum(1)
            bias = power / (n * (n - 1)) - 1
            worst = np.argmax(abs(bias))
            yield dict(
                grid=name,
                radius=r,
                directions=len(az),
                median_bias=np.median(bias),
                worst_bias=bias[worst],
                worst_azimuth_deg=az[worst],
                pass_count=np.sum(abs(bias) <= 0.05),
            )
