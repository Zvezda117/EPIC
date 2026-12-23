"""Recheck archived device products, then evaluate all four grids in FP64."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from models import (
    AXIS,
    DISK,
    FIELDS,
    GRIDS,
    PLANES,
    model_images,
    point_response,
    relative,
    save_csv,
)

FILES = {
    "tart/tart-comparisons.h5": "a49f0295c1bfc9e41b9f56a3cbd05ae40daf20cfea21e5ca37686641b809d91d",
    "aavs2/full_comparison.h5": "dadd01ecf0a994cb6e4f8f9e9a7394ad2c9110eb170eafce0b40f335e4f962ed",
}


def check_file(path, expected):
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected input: {path}")


def verify_aavs2(h):
    """Reconstruct the archived phased visibility directly from the NPU raw R."""
    axes = h["axes"]
    i, j = axes["i"][:], axes["j"][:]
    ww = axes["ww_s"][:].astype(float)
    np.testing.assert_array_equal(axes["center_axis"][:], AXIS)
    np.testing.assert_array_equal(axes["valid_sky"][:], DISK)
    np.testing.assert_array_equal(axes["plane_names"][:].astype(str), PLANES)
    np.testing.assert_array_equal(
        axes["polarization_codes"][:].astype(str), ["XX", "YY", "XY", "YX"]
    )
    count = 0
    peak = 0.0
    for ch, hz in enumerate(axes["archive_hz"][:]):
        xx, yy, xy = h["device/raw_R"][ch].astype(complex)
        vis = np.column_stack((xx[i, j], yy[i, j], xy[i, j], xy[j, i].conj()))
        vis *= np.exp(-2j * np.pi * hz * ww)[:, None]
        ref = h["visibility/published"][ch]
        positive = h["visibility/weight"][ch] > 0
        for p in range(4):
            valid = positive[:, p] & (i != j)
            count += int(valid.sum())
            peak = max(peak, relative((vis - ref)[valid, p], ref[valid, p]))
    if count != 3595072 or peak > 4.46e-7:
        raise ValueError("published visibilities do not reproduce")
    return {"positive_cross": count, "max_per_channel_hand_l2": peak}


def records(root, audit):
    for file, sha in FILES.items():
        check_file(root / file, sha)
    with h5py.File(root / "tart/tart-comparisons.h5") as h:
        g = h["all_513"]
        enu = g["enu_m"][:]
        mask = np.ones(len(enu), bool)
        freq = g["device/freq_hz"][:]
        np.testing.assert_array_equal(g["device/direction_cosine_axis"][:], AXIS)
        np.testing.assert_array_equal(g["device/valid_sky"][:], DISK)
        for ch, hz in enumerate(freq):
            yield (
                "TART",
                ch,
                hz,
                enu,
                mask,
                g["reference/R_pre_mask_XX_YY_XY"][ch, :1],
                g["reference/fx_3d"][ch, ..., :1][DISK],
                g["device/moff"][ch, ..., :1][DISK],
                g["reference/moff"][ch, ..., :1][DISK],
            )
        g = h["current_bilinear"]
        yield (
            "TART64",
            256,
            freq[256],
            enu,
            mask,
            g["reference/R_pre_mask_XX_YY_XY"][0, :1],
            g["reference/fx_3d"][0, ..., :1][DISK],
            g["device/moff"][0, ..., :1][DISK],
            g["reference/moff"][0, ..., :1][DISK],
        )
    with h5py.File(root / "aavs2/full_comparison.h5") as h:
        audit["visibility"] = verify_aavs2(h)
        enu = h["axes/enu_m"][:]
        mask = (h["axes/feed_mask"][:] & h["axes/gain_valid"][:])[:, 0]
        for ch, hz in enumerate(h["axes/physical_hz"][:]):
            yield (
                "AAVS2",
                ch,
                hz,
                enu,
                mask,
                h["reference/solar_R"][ch],
                h["reference/solar_ideal"][ch][DISK],
                h["device/solar_epic_compact"][ch][DISK],
                h["reference/solar_epic"][ch][DISK],
            )


def check_center(root, station, hz, images):
    file = (
        "grid_transfer/device-aavs2-bilinear128.npz"
        if station == "AAVS2"
        else "grid_sampling/device-bilinear-n128-s025.npz"
    )
    with np.load(root / file) as z:
        np.testing.assert_array_equal(z["direction_cosine_axis"][32:96], AXIS)
        np.testing.assert_equal(z["freq_hz"].item(), hz)
        measured = z["moff"][0, 32:96, 32:96][DISK][
            :, : images["ideal"].shape[1]
        ].astype(float)
    take = FIELDS[25]
    ref = images["ideal"][take, 0]
    matched = images["linear128"][take]
    return dict(
        model_xx_l2=relative(measured[take, 0] - ref, ref),
        matched_max_l2=max(
            relative(d, r) for d, r in zip((measured[take] - matched).T, matched.T)
        ),
    )


def measure(rows, station, ch, hz, im):
    for radius, take in FIELDS.items():
        for name in GRIDS:
            ref = im["ideal"][take]
            plane = im["plane"][take]
            grid = im[name][take]
            for k, band in enumerate(PLANES[: ref.shape[1]]):
                actual = ref[:, k]
                diff = grid[:, k] - actual
                rows.append(
                    dict(
                        station=station,
                        ch=ch,
                        hz=hz,
                        grid=name,
                        radius=radius,
                        pixels=len(actual),
                        plane=band,
                        reference_norm=np.linalg.norm(actual),
                        geometric_l2=relative(plane[:, k] - actual, actual),
                        interpolation_l2=relative(grid[:, k] - plane[:, k], actual),
                        total_l2=relative(diff, actual),
                        max_abs=abs(diff).max(),
                    )
                )


def summarize(rows):
    data = defaultdict(dict)
    for r in rows:
        for p in (r["plane"], "all"):
            key = r["station"], r["grid"], r["radius"], p
            channel = data[key].setdefault(r["ch"], [])
            if r["total_l2"] is not None:
                channel.append(r["total_l2"])
    summary = []
    for (station, grid, radius, plane), channels in data.items():
        values = {ch: max(v) for ch, v in channels.items() if v}
        if not values:
            continue
        vals = np.array(list(values.values()))
        summary.append(
            dict(
                station=station,
                grid=grid,
                radius=radius,
                plane=plane,
                count=len(vals),
                median=np.median(vals),
                p95=np.percentile(vals, 95),
                worst=vals.max(),
                worst_ch=max(values, key=values.get),
                passed=int((vals <= 0.05).sum()),
            )
        )
    return summary


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, points = [], []
    audit = {
        "sha256": FILES,
        "protocol_sha256": hashlib.sha256(
            Path(__file__).with_name("PROTOCOL.md").read_bytes()
        ).hexdigest(),
    }
    for station, ch, hz, enu, active, cov, ref, device, matched in records(root, audit):
        if ch % 64 == 0:
            print(station, ch, flush=True)
        images = model_images(enu, hz, cov)
        delta = abs(images["ideal"] - ref).max()
        np.testing.assert_allclose(images["ideal"], ref, atol=1e-9, rtol=1e-11)
        old = audit.setdefault(
            station, dict(ideal_max_abs=0.0, archived_moff_matched_max_l2=0.0)
        )
        old["ideal_max_abs"] = max(old["ideal_max_abs"], float(delta))
        for m, d in zip(matched.T, device.T):
            old["archived_moff_matched_max_l2"] = max(
                old["archived_moff_matched_max_l2"], relative(d - m, m)
            )
        if (station, ch) in (("TART64", 256), ("AAVS2", 16)):
            old["historical_center_25deg"] = check_center(root, station, hz, images)
            points.extend(
                dict(station=station, hz=hz, **p)
                for p in point_response(enu, hz, active)
            )
        measure(rows, station, ch, hz, images)
    save_csv(out / "channels.csv", rows)
    save_csv(out / "summary.csv", summarize(rows))
    save_csv(out / "point_gain.csv", points)
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)
