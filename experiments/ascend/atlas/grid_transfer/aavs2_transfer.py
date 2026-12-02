"""Apply the frozen TART bilinear grid to one published AAVS2 solar integration in FP64."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLANES = ("XX", "YY", "ReXY", "ImXY")
SIZE, SPACING, CHANNEL = 128, 0.25, 16
C = 299792458.0


def project(response, covariance):
    p = [np.sum((response @ r) * response.conj(), axis=1) for r in covariance]
    return np.column_stack((p[0].real, p[1].real, p[2].real, p[2].imag))


def bilinear(coords, east, north):
    # Keep the physical cell labels, including the FFT-grid origin; its common phase cancels in each image.
    xyz = coords[:, :2] / SPACING + SIZE // 2
    low = np.floor(xyz).astype(int)
    frac = xyz - low
    field = np.zeros((len(east), len(coords)), complex)
    bounds = []
    for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
        ij = low + np.array([di, dj])
        w = (frac[:, 0] if di else 1 - frac[:, 0]) * (
            frac[:, 1] if dj else 1 - frac[:, 1]
        )
        active = w > 0
        if np.any((ij[active] < 0) | (ij[active] >= SIZE)):
            raise ValueError("Footprint exceeds frozen finite grid")
        bounds.append(ij[active])
        field += w * np.exp(
            2j
            * np.pi
            * SPACING
            * (east[:, None] * ij[:, 0] + north[:, None] * ij[:, 1])
        )
    pix = np.concatenate(bounds)
    return field, np.stack([pix.min(0), pix.max(0)])


def figure(out, axis, images, mask25, metrics):
    fig, axs = plt.subplots(4, 6, figsize=(14, 9.2), layout="constrained")
    shown = np.flatnonzero(abs(axis) <= np.sin(np.deg2rad(25)) + 0.032)
    sl = slice(shown[0], shown[-1] + 1)
    extent = np.array([axis[shown[0]] - 1 / 64, axis[shown[-1]] + 1 / 64] * 2)
    labels = (
        "Exact 3D",
        "Exact plane",
        "Bilinear",
        "Plane − 3D",
        "Bilinear − plane",
        "Bilinear − 3D",
    )
    stack = [
        images["exact_3d"],
        images["exact_plane"],
        images["bilinear"],
        images["exact_plane"] - images["exact_3d"],
        images["bilinear"] - images["exact_plane"],
        images["bilinear"] - images["exact_3d"],
    ]
    caps = np.sin(np.deg2rad([10, 25]))
    theta = np.linspace(0, 2 * np.pi, 300)
    sun = images["sun_enu"]
    for i, plane in enumerate(PLANES):
        vals = [m[..., i] for m in stack]
        shared = max(np.max(abs(v[mask25])) for v in vals[:3])
        errs = max(np.max(abs(v[mask25])) for v in vals[3:])
        for j, v in enumerate(vals):
            a = axs[i, j]
            limit = shared if j < 3 else errs
            a.imshow(
                np.where(mask25, v, np.nan)[sl, sl],
                origin="lower",
                extent=extent,
                vmin=-limit,
                vmax=limit,
                cmap="RdBu_r",
                interpolation="nearest",
            )
            a.plot(
                caps[0] * np.cos(theta),
                caps[0] * np.sin(theta),
                color="#555555",
                ls=":",
                lw=0.7,
            )
            a.plot(
                caps[1] * np.cos(theta),
                caps[1] * np.sin(theta),
                color="#a0a0a0",
                lw=0.65,
            )
            a.set(xticks=[], yticks=[])
            if i == 0:
                a.set_title(labels[j], fontsize=12, weight="bold")
            if j == 0:
                a.set_ylabel(plane, weight="bold")
            a.set_xlabel(f"±{limit:.3g}", fontsize=8, labelpad=1)
            if i < 2 and j < 3:
                a.plot(sun[0], sun[1], marker="+", ms=5, mew=0.7, color="#424242")
    xx = next(
        r
        for r in metrics
        if r["zenith_deg"] == 25
        and r["plane"] == "XX"
        and r["contrast"] == "bilinear_minus_3d"
    )
    fig.suptitle(
        f"AAVS2  •  Frozen TART grid 128 × 128 at 0.25 λ   |   XX, 25°: {xx['relative_l2']:.2%} (limit 5%)\n159.375 MHz · external UVFITS projection · blue negative / red positive · dotted circle 10° · cross marks the Sun",
        fontsize=13,
        weight="bold",
    )
    fig.savefig(out / "transfer.png", dpi=155)
    fig.savefig(
        out / "transfer.pdf",
        metadata={
            "Title": "Cross-array grid transfer, AAVS2 solar fine channel 17",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input",
        type=Path,
        help="aavs2/full_comparison.h5 from the complete data package",
    )
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.input) as h:
        group = h["axes"]
        enu = group["enu_m"][:]
        freq = group["physical_hz"][CHANNEL]
        feed = group["feed_mask"][:] & group["gain_valid"][:]
        sun = group["sun_enu"][:]
        prev = h["reference/solar_ideal"][CHANNEL]
        prevsky = group["valid_sky"][:]
        prevaxis = group["center_axis"][:]
        cov = h["reference/solar_R"][CHANNEL]
        frames = int(group["frames"][()])
        interval = float(group["interval_s"][()])
        utc = float(group["utc_start_unix"][()])
        names = [x.decode() for x in group["plane_names"][:]]
    if (
        freq != 159375000
        or cov.shape != (3, 256, 256)
        or frames != 4100
        or tuple(names) != PLANES
        or not np.array_equal(feed.sum(0), [239, 226])
    ):
        raise ValueError("Wrong integration or feed flags")
    for mat, (p, q) in zip(cov, [(0, 0), (1, 1), (0, 1)]):
        if np.any(mat[~(feed[:, p, None] & feed[None, :, q])] != 0):
            raise ValueError("Unexpected unmasked reference covariance")
        np.fill_diagonal(mat, 0)
    axis = np.fft.fftshift(np.fft.fftfreq(SIZE, d=SPACING))
    ee, nn = np.meshgrid(axis, axis)
    r2 = ee * ee + nn * nn
    valid = r2 <= 1
    e = ee[valid]
    n = nn[valid]
    coords = (enu - enu.mean(0)) * freq / C
    plane_phase = 2 * np.pi * (e[:, None] * coords[:, 0] + n[:, None] * coords[:, 1])
    w_phase = (
        2 * np.pi * (np.sqrt(np.maximum(0, 1 - r2[valid])) - 1)[:, None] * coords[:, 2]
    )
    footprint, extent = bilinear(coords, e, n)
    images = {"sun_enu": sun}
    for key, response in [
        ("exact_3d", np.exp(1j * (plane_phase + w_phase))),
        ("exact_plane", np.exp(1j * plane_phase)),
        ("bilinear", footprint),
    ]:
        arr = np.full((SIZE, SIZE, 4), np.nan)
        arr[valid] = project(response, cov)
        images[key] = arr
    refidx = np.searchsorted(axis, prevaxis)
    np.testing.assert_array_equal(axis[refidx], prevaxis)
    aligned = images["exact_3d"][np.ix_(refidx, refidx)][prevsky]
    published = prev[prevsky]
    np.testing.assert_allclose(aligned, published, rtol=1e-8, atol=1e-7)
    contrasts = [
        ("plane_minus_3d", "exact_plane", "exact_3d"),
        ("bilinear_minus_plane", "bilinear", "exact_plane"),
        ("bilinear_minus_3d", "bilinear", "exact_3d"),
    ]
    mrows = []
    windows = {a: r2 <= np.sin(np.deg2rad(a)) ** 2 for a in (10, 25)}
    for angle, mask in windows.items():
        for pi, plane in enumerate(PLANES):
            denom = images["exact_3d"][..., pi][mask]
            norm = np.linalg.norm(denom)
            for label, model, ref in contrasts:
                diff = (images[model][..., pi] - images[ref][..., pi])[mask]
                reference = images[ref][..., pi][mask]
                mrows.append(
                    dict(
                        zenith_deg=angle,
                        plane=plane,
                        contrast=label,
                        pixels=diff.size,
                        relative_l2=float(np.linalg.norm(diff) / norm),
                        relative_to_own_reference_l2=float(
                            np.linalg.norm(diff) / np.linalg.norm(reference)
                        ),
                        diff_l2_native=float(np.linalg.norm(diff)),
                        exact3d_l2_native=float(norm),
                        max_abs_diff=float(np.max(abs(diff))),
                    )
                )
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mrows[0]))
        w.writeheader()
        w.writerows(mrows)
    np.savez_compressed(
        out / "maps.npz",
        axis=axis,
        valid_sky=valid,
        zenith10=windows[10],
        zenith25=windows[25],
        rf_hz=freq,
        plane_names=np.array(PLANES),
        plane_minus_3d=images["exact_plane"] - images["exact_3d"],
        bilinear_minus_plane=images["bilinear"] - images["exact_plane"],
        bilinear_minus_3d=images["bilinear"] - images["exact_3d"],
        enu_m=enu,
        active_feeds=feed,
        **images,
    )
    row = next(
        r
        for r in mrows
        if r["zenith_deg"] == 25
        and r["plane"] == "XX"
        and r["contrast"] == "bilinear_minus_3d"
    )
    height_span = np.ptp(enu[feed.any(1), 2])
    with args.input.open("rb") as f:
        input_hash = hashlib.file_digest(f, "sha256").hexdigest()
    summary = dict(
        input_sha256=input_hash,
        source_dataset="reference/solar_R[16]",
        rf_hz=float(freq),
        frames=frames,
        interval_s=interval,
        utc_start_unix=utc,
        feeds_XY=feed.sum(0).tolist(),
        fully_mapped_footprint_minmax_xy=extent.tolist(),
        active_height_span_m=float(height_span),
        sampled_longest_vertical_phase_bound_at_zenith_deg={
            a: float(
                np.rad2deg(
                    2 * np.pi * height_span * freq / C * (1 - np.cos(np.deg2rad(a)))
                )
            )
            for a in windows
        },
        previous_exact3d_horizon_pixels=int(prevsky.sum()),
        previous_exact3d_max_abs_delta=float(np.max(abs(aligned - published))),
        threshold=0.05,
        xx25_relative_l2=row["relative_l2"],
        xx25_pass=bool(row["relative_l2"] <= 0.05),
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    figure(out, axis, images, windows[25], mrows)


if __name__ == "__main__":
    main()
