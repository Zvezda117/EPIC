"""Exploratory deapodization test. Use no fitted array or sky parameters."""

from pathlib import Path
import sys
import numpy as np

from models import (
    GRIDS,
    DIRECTIONS,
    FIELDS,
    coordinates,
    exact,
    interpolated,
    model_images,
    save_csv,
)
from study import measure, records, summarize

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/ascend"))
from interpolation import power_correction


def correction(name, lm):
    n, width = GRIDS[name]
    return power_correction(*lm.T, 32 / n, "bilinear" if width == 2 else "cubic")


def points(enu, hz, feeds):
    xyz = coordinates(enu, hz)
    n = int(feeds.sum())
    for radius in (0, 10, 25, 45):
        az = np.arange(360 if radius else 1)
        lm = np.sin(np.deg2rad(radius)) * np.column_stack(
            (np.sin(np.deg2rad(az)), np.cos(np.deg2rad(az)))
        )
        signal = exact(xyz, lm)[:, feeds].conj()
        for name, (size, taps) in GRIDS.items():
            z = signal * interpolated(xyz, lm, size, taps)[:, feeds]
            gain = (abs(z.sum(1)) ** 2 - (abs(z) ** 2).sum(1)) / (n * (n - 1))
            corrected = gain * correction(name, lm)
            for a, b, c in zip(az, gain, corrected):
                yield dict(
                    grid=name,
                    radius=radius,
                    azimuth_deg=a,
                    bias=b - 1,
                    corrected_bias=c - 1,
                )


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, injections = [], []
    factors = {k: correction(k, DIRECTIONS)[:, None] for k in GRIDS}
    save_csv(
        out / "power_factors.csv",
        [
            dict(grid=g, radius=r, max_factor=f[take].max())
            for g, f in factors.items()
            for r, take in FIELDS.items()
        ],
    )
    for station, ch, hz, enu, active, cov, *_ in records(root, {}):
        images = model_images(enu, hz, cov)
        for key in GRIDS:
            images[key] *= factors[key]
        if (station, ch) in (("TART64", 256), ("AAVS2", 16)):
            injections.extend(
                dict(station=station, hz=hz, **p) for p in points(enu, hz, active)
            )
        measure(rows, station, ch, hz, images)
    save_csv(out / "corrected_channels.csv", rows)
    save_csv(out / "corrected_summary.csv", summarize(rows))
    save_csv(out / "point_azimuth.csv", injections)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.data, args.out)
