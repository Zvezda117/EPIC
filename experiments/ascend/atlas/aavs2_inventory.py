"""Audit complete AAVS2 axes, coverage, array finiteness, metrics and file digests."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil

import h5py
import numpy as np


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ranges(rows, keys, metric):
    result = {}
    for r in rows:
        if r[metric] == "":
            continue
        group = "/".join(r[k] for k in keys)
        result.setdefault(group, []).append((float(r[metric]), int(r["ch"])))
    return {
        key: {
            "min": min(values)[0],
            "max": max(values)[0],
            "worst_channel_1based": max(values)[1] + 1,
        }
        for key, values in result.items()
    }


def inspect(large, small):
    vis = csv_rows(large / "visibility_metrics.csv")
    image = csv_rows(large / "image_metrics.csv")
    solar = csv_rows(large / "solar_peaks.csv")
    summary = {}
    summary["visibility_l2_by_hand_and_weight_domain"] = ranges(
        vis, ("control", "domain", "hand"), "l2"
    )
    summary["solar_offsets_deg"] = ranges(solar, ("input", "hand"), "sun_offset_deg")
    summary["solar_pixel_deg"] = ranges(solar, ("input", "hand"), "pixel_error_deg")
    summary["image_l2_by_mode"] = ranges(
        image, ("variant", "device", "target", "window"), "l2"
    )
    summary["solar_device_peak_at_public_gain_channel"] = [
        r for r in solar if r["ch"] == "31" and r["input"] == "device"
    ]
    d = []
    for a, b in zip(solar[::2], solar[1::2]):
        assert (
            a["input"] == "public_uvfits"
            and b["input"] == "device"
            and (a["ch"], a["hand"]) == (b["ch"], b["hand"])
        )
        vec = []
        for row in (a, b):
            east, north = (float(row[k]) for k in ("l", "m"))
            vec.append([east, north, np.sqrt(1 - east * east - north * north)])
        d.append(
            float(
                np.rad2deg(np.arctan2(np.linalg.norm(np.cross(*vec)), np.dot(*vec)))
                * 3600
            )
        )
    summary["device_public_continuous_solar_peak_max_arcsec"] = max(d)
    with h5py.File(large / "full_comparison.h5") as h:
        all_names = []
        h.visititems(
            lambda n, obj: (
                all_names.append(n) if isinstance(obj, h5py.Dataset) else None
            )
        )
        with (small / "arrays.tsv").open("w") as f:
            f.write("path\tdtype\tshape\n")
            f.writelines(
                f"{name}\t{h[name].dtype}\t{list(h[name].shape)}\n"
                for name in all_names
            )
        assert len(all_names) == 94 and h["device/raw_R"].shape == (32, 3, 256, 256)
        count = np.zeros((3, 4), int)
        nvalidphase = 0
        delta_zero = {key: 0.0 for key in h["implementation_difference"]}
        cov = {k: 0.0 for k in ("raw", "flagged", "solar")}
        for ch in range(32):
            weights = h["visibility/weight"][ch]
            ok = weights > 0
            count += np.vstack(
                [(weights > 0).sum(0), (weights < 0).sum(0), (weights == 0).sum(0)]
            )
            assert np.array_equal(np.isfinite(h["visibility/difference"][ch]), ok)
            nvalidphase += int(
                np.isfinite(h["visibility/phase_difference_rad"][ch]).sum()
            )
            for g in (
                "device",
                "reference",
                "cpu",
                "image_difference",
                "implementation_difference",
                "covariance_difference",
            ):
                for key in h[g]:
                    assert np.isfinite(h[g][key][ch]).all(), (g, key, ch)
            for k in delta_zero:
                delta_zero[k] = max(
                    delta_zero[k],
                    float(abs(h["implementation_difference/" + k][ch]).max()),
                )
            for k in cov:
                reference = (
                    h["cpu/raw_R"][ch] if k == "raw" else h["reference/" + k + "_R"][ch]
                )
                delta = h[
                    "covariance_difference/"
                    + ("raw_npu_minus_cpu" if k == "raw" else k)
                ][ch]
                cov[k] = max(
                    cov[k], float(np.linalg.norm(delta) / np.linalg.norm(reference))
                )
        summary.update(
            visibility_weight_counts_by_hand={
                name: value.tolist()
                for name, value in zip(("positive", "negative", "zero"), count)
            },
            finite_positive_phase_count=nvalidphase,
            device_covariance_full_matrix_worst_channel_l2=cov,
            fullgrid_dense_compact_max_absolute=delta_zero,
            hdf5_dataset_count=len(all_names),
            horizon_pixels=int(h["axes/valid_sky"][:].sum()),
            zenith10_pixels=int(h["axes/zenith_10deg"][:].sum()),
            physical_hz_min_max=h["axes/physical_hz"][:][[0, -1]].tolist(),
            uvfits_hz_min_max=h["axes/archive_hz"][:][[0, -1]].tolist(),
        )
    (small / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for name in ("image_metrics", "visibility_metrics", "solar_peaks"):
        data = (large / (name + ".csv")).read_bytes()
        (small / (name + ".csv.gz")).write_bytes(gzip.compress(data, mtime=0))


def digest(large, small):
    files = sorted(
        p
        for p in large.rglob("*")
        if p.is_file()
        and p.name != "SHA256SUMS"
        and p.resolve() != (small / "manifest.tsv").resolve()
    )
    rows = []
    tsv = ["file\tbytes\tsha256"]
    for path in files:
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        k = path.relative_to(large).as_posix()
        rows.append(f"{sha}  {k}")
        tsv.append(f"{k}\t{path.stat().st_size}\t{sha}")
    (large / "SHA256SUMS").write_text("\n".join(rows) + "\n")
    (small / "manifest.tsv").write_text("\n".join(tsv) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument(
        "--legacy-inputs",
        type=Path,
        help="optional existing centre-channel replay directory",
    )
    p.add_argument(
        "--no-manifest",
        action="store_true",
        help="prepare the metrics before PDF jobs finish",
    )
    a = p.parse_args()
    a.index.mkdir(parents=True, exist_ok=True)
    if a.legacy_inputs:
        legacy = a.data / "legacy"
        reports = legacy / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        for path in sorted(a.legacy_inputs.glob("aavs2*.npz")):
            shutil.copy2(path, legacy / path.name)
        src = Path(__file__).resolve().parents[1] / "results"
        for path in [
            *sorted(src.glob("aavs2*")),
            src / "full-array-compact-grid-npu1.json",
        ]:
            shutil.copy2(path, reports / path.name)
    inspect(a.data, a.index)
    if not a.no_manifest:
        for filename, pages in [
            ("all_channels.pdf", 160),
            ("all_visibilities.pdf", 32),
        ]:
            pdf = (a.data / filename).read_bytes()
            assert (
                pdf.rstrip().endswith(b"%%EOF")
                and len(re.findall(rb"/Type /Page\b", pdf)) == pages
            ), filename
        digest(a.data, a.index)


if __name__ == "__main__":
    main()
