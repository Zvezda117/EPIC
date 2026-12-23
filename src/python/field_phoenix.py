"""Host arrays matching LWA_EPIC 670d6da's complex 5x5 and correction layouts."""

import numpy as np
from field_kernel import C, OFFSETS, design, directions


def phoenix_tables(
    antpos_freq,
    heights_m,
    chan0,
    grid_size,
    grid_res_deg,
    *,
    radius_deg=45.0,
    oversample=4,
):
    """Return (complex64[C,256,25], float32[C,kx,ky]).

    Positions are float32 grid coordinates from ResetAntpos, heights are the
    residuals in metres from array_frame. Weights use the upstream simulated
    voltage sign. Supply both tables together instead of also applying the
    existing taper. Pixels outside the requested disk are masked to zero.
    """
    pos = np.asarray(antpos_freq, dtype=np.float32)
    heights = np.asarray(heights_m, float)
    if (
        pos.ndim != 3
        or not len(pos)
        or pos.shape[1:] != (256, 3)
        or heights.shape != (256,)
    ):
        raise ValueError("expected LWA-SV [C,256,3] positions and 256 heights")
    if not (0 < grid_res_deg < 180 and chan0 > 0 and oversample > 0):
        raise ValueError("invalid EPIC grid parameters")
    s = 1 / (2 * grid_size * np.sin(np.deg2rad(grid_res_deg) / 2))
    lm, _ = directions(grid_size, s, radius_deg)
    k = np.rint(lm * s * grid_size).astype(int)
    out = np.empty((len(pos), 256, 25), np.complex64)
    corr = np.zeros((len(pos), grid_size, grid_size), np.float32)
    for c, p in enumerate(pos):
        hz = (chan0 + c) * 196e6 / 8192
        xyz = np.column_stack(
            ((p[:, :2].astype(float) - grid_size // 2) * s, heights * (hz / C))
        )
        ap = design(xyz, grid_size, s, radius_deg)
        # The production gridder truncates after adding offsets in float32.
        placed = np.trunc(p[:, None, :2] + OFFSETS.astype("f")).astype(int)
        if not np.array_equal(placed, ap.origins[:, None] + OFFSETS):
            raise ValueError("float32 address boundary is ambiguous")
        out[c] = ap.weights.conj()
        corr[c, -k[:, 0], -k[:, 1]] = (
            ap.inverse(lm) ** 2 * (grid_size * oversample) ** 4
        )
    return out, corr
