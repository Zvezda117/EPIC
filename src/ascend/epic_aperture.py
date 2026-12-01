"""EPIC++'s pixel-integrated spheroidal aperture on the offline imager's sky grid."""

from functools import lru_cache
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
from scipy.special import pro_ang1_cv, pro_cv

# Reuse the very same power correction used by the CUDA Python bridge.
_spec = spec_from_file_location(
    "imaging_math", Path(__file__).resolve().parents[1] / "python" / "imaging_math.py"
)
_math = module_from_spec(_spec)
_spec.loader.exec_module(_math)
correction_grid = _math.correction_grid

C = 299792458.0


def epic_texture_dim(first_freq_hz, aeff_m2=25.0):
    """Initial texture dimension for one frequency block / hardware shard."""
    if not np.isfinite(first_freq_hz) or first_freq_hz <= 0:
        raise ValueError("first channel frequency must be positive and finite")
    if not np.isfinite(aeff_m2) or aeff_m2 <= 0:
        raise ValueError("effective area must be positive and finite")
    return max(
        1,
        int(np.sqrt(aeff_m2) * 10),
        int(np.ceil(np.sqrt(0.1313) * C / first_freq_hz * 10)),
    )


@lru_cache(maxsize=8)
def _profile(dim):
    # The CUDA texture is separable. Its outermost row and column are zero.
    u = np.arange(dim, dtype=np.float32) / dim
    c = float(np.float32(5.356 * np.pi / 2))
    cv = float(np.float32(pro_cv(0, 0, c)))
    radial = np.sqrt(1 - u * u) * pro_ang1_cv(0, 0, c, cv, u.astype(np.float64))[0]
    radial[-1] = 0
    return radial


def _integral_1d(pixel, position, scale_dm, profile):
    # Unnormalised CUDA texture coordinates put texel 0 at 0.5. Linear
    # filtering uses 8 fractional bits, and loads clamp at the borders.
    result = np.zeros(pixel.shape, np.float64)
    for midpoint in np.arange(5, dtype=np.float32) * 0.2 + 0.1:
        coord = np.abs(pixel.astype(np.float32) - position + midpoint) * scale_dm
        coord = np.clip(coord - 0.5, 0, len(profile) - 1)
        lower = np.floor(coord).astype(int)
        fraction = np.rint((coord - lower) * 256) / 256
        upper = np.minimum(lower + 1, len(profile) - 1)
        result += profile[lower] * (1 - fraction) + profile[upper] * fraction
    return result


def _footprints(xy, size, support, distance_dm, profile):
    offset = np.arange(support) - support // 2
    x, y = xy[:, 0, None], xy[:, 1, None]
    # C++ int truncates toward zero, including footprints across the grid edge.
    px = np.trunc(x + offset).astype(np.int64)
    py = np.trunc(y - offset).astype(np.int64)
    # The installed CUDA GcfPixelIntegral takes unsigned int d_per_pixel.
    scale = int(np.float32(distance_dm))
    wx = _integral_1d(px, x, scale, profile) * ((px >= 0) & (px < size))
    wy = _integral_1d(py, y, scale, profile) * ((py >= 0) & (py < size))
    weights = wy[:, :, None] * wx[:, None, :]
    total = weights.sum(axis=(1, 2), keepdims=True)
    np.divide(weights, total, out=weights, where=total > 0)
    return py[:, :, None] * size + px[:, None, :], weights


def epic_grid_response(
    enu, freq, size, spacing, support=2, texture_dim=50, oversample=2
):
    """Return cell antenna indices/weights, matched field response and DC=1 correction.

    Positions are ENU metres. Spacing is in wavelengths, and outputs use
    fftshifted [y,x] coordinates and positive complex steering. Antenna gains
    must already be applied to the voltage. The correction applies to power.
    """
    enu = np.asarray(enu, dtype=np.float64)
    if (
        enu.ndim != 2
        or enu.shape[0] == 0
        or enu.shape[1] != 3
        or not np.isfinite(enu).all()
        or not np.isfinite(freq)
        or freq <= 0
        or not np.isfinite(spacing)
        or spacing <= 0
    ):
        raise ValueError(
            "require finite ENU positions and positive frequency and spacing"
        )
    if (
        not all(
            isinstance(v, (int, np.integer))
            for v in (size, support, texture_dim, oversample)
        )
        or size < 2
        or size % 2
        or not 1 <= support <= 9
        or texture_dim < 1
        or oversample < 1
        or oversample & (oversample - 1)
        or support * oversample > 32
        or support > size // 2
    ):
        raise ValueError("invalid image, support, texture dimension or oversampling")
    planar = enu[:, :2]
    center = (planar.min(axis=0) + planar.max(axis=0)) / 2
    xy = ((planar - center) * (freq / (C * spacing)) + size / 2).astype(np.float32)
    profile = _profile(texture_dim)
    distance_dm = (
        np.float32(C) / np.float32(freq) * np.float32(spacing) * np.float32(10)
    )
    cells, footprint = _footprints(xy, size, support, distance_dm, profile)
    ants, rows, cols = np.nonzero(footprint)
    if not len(ants):
        raise ValueError("no aperture illumination falls inside the image grid")
    absent = np.flatnonzero(~np.any(footprint, axis=(1, 2)))
    if len(absent):
        raise ValueError(
            f"antenna footprint outside the aperture grid at input indices {absent.tolist()}"
        )
    active = cells[ants, rows, cols]
    cell_weights = footprint[ants, rows, cols].astype(np.float32)
    order = np.argsort(active, kind="stable")
    active, ants, cell_weights = active[order], ants[order], cell_weights[order]
    occupancy = np.bincount(active, minlength=size * size)
    starts = np.cumsum(occupancy) - occupancy
    slot = np.arange(len(active)) - starts[active]
    indices = np.zeros((size * size, occupancy.max()), dtype=np.int64)
    weights = np.zeros(indices.shape, dtype=np.float32)
    indices[active, slot], weights[active, slot] = ants, cell_weights

    aperture = np.zeros((len(enu), size * size), np.float64)
    np.add.at(aperture, (ants, active), cell_weights)
    field = np.fft.ifft2(aperture.reshape(-1, size, size), axes=(-2, -1)) * size**2
    response = np.fft.fftshift(field, axes=(-2, -1)).reshape(len(enu), -1).T

    # Production holds antenna positions and the boundary grid fixed for the
    # fine kernel, changing support and physical distance per pixel only.
    _, fine = _footprints(
        xy, size, support * oversample, distance_dm / oversample, profile
    )
    mean_kernel = fine.sum(axis=0)
    if mean_kernel.sum() == 0:
        mean_kernel.flat[mean_kernel.size // 2] = 1
    raw = correction_grid(mean_kernel, size, support * oversample, 1, oversample)[0]
    centered = np.fft.fftshift(raw.T)
    correction = centered / centered[size // 2, size // 2]
    return indices, weights, response, correction
