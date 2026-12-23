"""Rotate the electric-field aperture, then resample its integrated trigonometric polynomial."""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from north import (
    vectors,
    RADIUS,
    SPACING,
    directions,
    channels,
    coords,
    zenith,
    exact_field,
    CAP,
    padded,
    transferred,
    save_csv,
    raw_covariance,
    project,
    TIMES,
    BANDS,
)


from power_resample import PowerSampler


def tangent(xyz, lm):
    """Apply the shortest rotation carrying the reference normal onto +z."""
    normal = np.linalg.svd(xyz - xyz.mean(0), full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    axis = np.cross(normal, [0, 0, 1])
    a = np.linalg.norm(axis)
    theta = np.arctan2(a, normal[2])
    rot = Rotation.from_rotvec(axis * theta / a if a else axis)
    if theta >= np.deg2rad(90 - RADIUS):
        raise ValueError("target cap extends behind the chosen tangent plane")
    return rot.apply(xyz), rot.apply(vectors(lm))[:, :2], RADIUS + np.rad2deg(theta)


def prepare(ap, xy, device):
    import torch
    from bounded_cuda import CudaImager

    job = CudaImager(padded(ap, 2 * ap.size), device)
    p = job.size
    # _block returns unshifted, uncompensated powers on the entire periodic grid.
    job.npix = p * p
    job.pixels = torch.arange(p * p, device=device, dtype=torch.int32)

    def fp(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=device
        )

    sample = PowerSampler(p, ap.spacing, xy, device)
    auto = fp(abs(ap.response(xy)) ** 2)
    corr = fp(ap.inverse(xy)[:, None] ** 2)

    def apply(v):
        power = diag = 0
        samples = torch.as_tensor(
            np.ascontiguousarray(v), device=device, dtype=torch.complex64
        )
        for block in samples.split(1024):
            y, d = job._block(block)
            power = power + y
            diag = diag + d
        grids = power.T.reshape(4, p, p)
        z = sample(grids)
        return ((z * corr - auto @ diag) / len(samples)).cpu().numpy()

    return apply


def run(root, out, device):
    from field_imager import configure
    from drift import metrics

    configure(device)
    lm, _ = directions(256, SPACING, RADIUS)
    rows = []
    maps = {}
    for t in TIMES:
        meta, raw = channels(root / f"lwa_{t}.tbn", t)
        for band, b in zip(BANDS, raw):
            x = coords(meta["enu"], meta["hz"][band])
            local, xy, radius = tangent(x, lm)
            v = zenith(b, local)
            cv = raw_covariance(v)
            ref = project(exact_field(x, lm), raw_covariance(zenith(b, x)))
            for tag in ("tilt", "flat"):
                fitted = local.copy()
                if tag == "flat":
                    fitted[:, 2] = 0.0
                ap = transferred(fitted, radius, budget=CAP)
                # Flat ablation retains exact zenith phase, drops only residual w(n-1).
                model = project(ap.response(xy), cv)
                apply = prepare(ap, xy, device)
                img = apply(v)
                row = metrics(t, band, tag, img, ref, model)
                row.update(
                    radius=radius,
                    before_m=np.std(meta["enu"][:, 2]),
                    after_m=np.std(local[:, 2]) * 299792458 / meta["hz"][band],
                )
                rows.append(row)
                maps[f"{t}_{band}_{tag}"] = img
                print(t, band, tag, row["mean"], row["implementation_max"], flush=True)
                del apply
    save_csv(out / "tilt.csv", rows)
    np.savez_compressed(out / "tilt.npz", **maps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.raw, args.out, args.device)
