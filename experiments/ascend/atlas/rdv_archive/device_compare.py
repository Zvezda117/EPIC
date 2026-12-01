"""Three-way, cell-complete RDV70 comparison of actual Ascend products, CPU, and SWIN."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from compare_full import (
    AUTO,
    CROSS,
    TRI,
    angle,
    closure,
    compressed_csv,
    rel,
    rho,
    shape,
)
from swin_inventory import NAMES, PAIRS


def metric(x, y):
    err = np.abs(x - y)
    return {
        "relative_l2": rel(x, y),
        "absolute_max": float(err.max()),
        "absolute_rms": float(np.sqrt(np.mean(err**2))),
    }


def phase_metrics(x, y):
    a = np.abs(angle(x, y))
    if not np.isfinite(a).all():
        raise ValueError("Undefined phase")
    return {
        "median_deg": float(np.median(a)),
        "p90_deg": float(np.percentile(a, 90)),
        "p99_deg": float(np.percentile(a, 99)),
        "max_deg": float(a.max()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "device_output", "charts"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--three-station-npu",
        type=Path,
        help="independent earlier three-station device covariance NPY",
    )
    a = p.parse_args()
    aref = np.load(a.data / "six_station_comparison.npz")
    times = aref["centers_sod"]
    info = json.loads((a.device_output / "device_run.json").read_text())
    if info["device"] != "npu:1" or not np.array_equal(info["centers_sod"], times):
        raise ValueError("Incomplete run")
    sums = []
    counts = []
    masks = []
    for t in times:
        with np.load(a.device_output / f"npu_{t}.npz") as z:
            if int(z["center_sod"]) != t or not np.array_equal(
                z["rf_hz"], aref["rf_hz"]
            ):
                raise ValueError("Wrong join")
            m = z["station_active_bitset"]
            n = z["valid_fft_count"]
            s = z["raw_sum"]
            if len(m) != 500000 or np.any(m >= 64) or s.shape != (8, 32, 6, 6):
                raise ValueError("Invalid shape or mask")
            station_mask = np.array([(m & (1 << i)) != 0 for i in range(6)], np.int32)
            if not np.array_equal(station_mask @ station_mask.T, n):
                raise ValueError("Per-pair support mismatch")
            sums.append(s)
            counts.append(n)
            masks.append(m)
    sums, counts, masks = map(np.stack, (sums, counts, masks))
    pairs = np.array(PAIRS)
    packed = sums[:, :, :, pairs[:, 0], pairs[:, 1]].transpose(0, 3, 1, 2)
    support = counts[:, pairs[:, 0], pairs[:, 1]]
    if not np.array_equal(support, aref["valid_window_ffts"]):
        raise ValueError("Independent CPU support mismatch")
    nd = packed / support[:, :, None, None]
    cd = aref["cpu_cov"]
    dx = aref["difx_cov"]
    if not np.isfinite(nd).all():
        raise ValueError("Nonfinite device covariance")
    nc = rho(nd)
    cc = aref["cpu_rho"]
    dc = aref["difx_rho"]
    ns = shape(nd)
    cs = aref["cpu_auto_shape"]
    ds = aref["difx_auto_shape"]
    nt = closure(nc)
    ct = aref["cpu_triple_product"]
    dt = aref["difx_triple_product"]
    # Native DiFX amplitudes and digital FFT products use different units.
    identity = {
        "mjd": 54656,
        "centers_sod": times,
        "stations": NAMES,
        "pairs": PAIRS,
        "triangles": TRI,
        "rf_hz": aref["rf_hz"],
        "polarization": "RR",
    }
    np.savez_compressed(
        a.charts / "npu_all_cells.npz",
        **identity,
        npu_raw_sum=sums,
        npu_valid_fft_count=counts,
        station_active_bitset=masks,
        device=info["device"],
        block=info["block"],
    )
    np.savez_compressed(
        a.data / "six_station_device_comparison.npz",
        **identity,
        npu_raw_sum=sums,
        npu_valid_fft_count=counts,
        station_active_bitset=masks,
        npu_cov=nd,
        cpu_cov=cd,
        difx_cov=dx,
        npu_minus_cpu_cov=nd - cd,
        npu_rho=nc,
        cpu_rho=cc,
        difx_rho=dc,
        npu_minus_cpu_rho=nc - cc,
        npu_minus_difx_rho=nc - dc,
        cpu_minus_difx_rho=cc - dc,
        npu_auto_shape=ns,
        cpu_auto_shape=cs,
        difx_auto_shape=ds,
        npu_triple_product=nt,
        cpu_triple_product=ct,
        difx_triple_product=dt,
        npu_cpu_baseline_phase_deg=angle(nc, cc),
        npu_difx_baseline_phase_deg=angle(nc, dc),
        npu_cpu_closure_phase_deg=angle(nt, ct),
        npu_difx_closure_phase_deg=angle(nt, dt),
        difx_spectrum_weight=aref["difx_weight"],
    )
    meta = {
        "device": info,
        "computed_full_matrix_complex_cells": int(sums.size),
        "upper_triangle_cells": int(nd.size),
        "unique_cross_cells": int(nc[:, CROSS].size),
        "auto_cells": int(ns.size),
        "derived_closure_cells": int(nt.size),
        "per_frame_station_validity_bits": int(masks.size * 6),
        "retained_mask_bytes_before_compression": int(masks.nbytes),
        "maximum_raw_sum_hermitian_difference": float(
            np.max(abs(sums - sums.swapaxes(-1, -2).conj()))
        ),
        "first_center_station_frames": dict(
            zip(NAMES, np.diag(counts[0]).tolist(), strict=True)
        ),
    }
    if a.three_station_npu:
        previous = np.load(a.three_station_npu)
        names = [0, 4, 5]
        differences = [[], []]
        for wi, center in enumerate([75017, 75019]):
            ti = int(np.flatnonzero(times == center)[0])
            for pi, left in enumerate(names):
                for pj in range(pi, len(names)):
                    right = names[pj]
                    pair = PAIRS.index((left, right))
                    val = rel(nd[ti, pair, [0, 4]], previous[wi, :, :, pi, pj])
                    differences[int(pi == pj)].append(val)
        meta["three_station_device_overlap"] = {
            "packed_unique_cells": 768,
            "maximum_per_baseline_raw_cross_l2": max(differences[0]),
            "maximum_per_baseline_raw_auto_l2": max(differences[1]),
        }
    for term, sel in [
        ("all", slice(None)),
        ("partial", slice(0, 1)),
        ("full", slice(1, None)),
    ]:
        metrics = {}
        for name, freq in [
            ("X", slice(0, 4)),
            ("S", slice(4, 8)),
            ("all", slice(None)),
        ]:
            key = (sel, CROSS, freq)
            auto = (sel, slice(None), freq)
            packed_auto = (sel, AUTO, freq)
            metrics[name] = {
                "npu_cpu_raw_cross": metric(nd[key], cd[key]),
                "npu_cpu_raw_auto": metric(nd[packed_auto], cd[packed_auto]),
                "npu_cpu_rho_cross": metric(nc[key], cc[key]),
                "npu_difx_rho_cross": metric(nc[key], dc[key]),
                "cpu_difx_rho_cross": metric(cc[key], dc[key]),
                "npu_difx_rho_amplitude": metric(abs(nc[key]), abs(dc[key])),
                "npu_cpu_auto_shape": metric(ns[auto], cs[auto]),
                "npu_difx_auto_shape": metric(ns[auto], ds[auto]),
                "npu_cpu_baseline_phase": phase_metrics(nc[key], cc[key]),
                "npu_difx_baseline_phase": phase_metrics(nc[key], dc[key]),
                "npu_cpu_closure": phase_metrics(nt[auto], ct[auto]),
                "npu_difx_closure": phase_metrics(nt[auto], dt[auto]),
            }
        meta[term] = metrics
    with (a.charts / "device_spectra_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "center_sod",
                "left",
                "right",
                "if",
                "frames",
                "difx_weight",
                "raw_npu_cpu_l2",
                "rho_npu_cpu_l2",
                "rho_npu_difx_l2",
                "rho_cpu_difx_l2",
            ]
        )
        for ti, pair, b in np.ndindex(nd.shape[:3]):
            i, j = PAIRS[pair]
            k = ti, pair, b
            w.writerow(
                [
                    times[ti],
                    NAMES[i],
                    NAMES[j],
                    b,
                    support[ti, pair],
                    aref["difx_weight"][k],
                    rel(nd[k], cd[k]),
                    rel(nc[k], cc[k]),
                    rel(nc[k], dc[k]),
                    rel(cc[k], dc[k]),
                ]
            )
    with compressed_csv(a.data / "six_station_npu_cells.csv.gz") as f:
        w = csv.writer(f)
        header = [
            "mjd",
            "center_sod",
            "left",
            "right",
            "if",
            "bin",
            "rf_hz",
            "common_frames",
            "difx_weight",
        ]
        labels = [
            "npu_cov",
            "cpu_cov",
            "difx_native",
            "npu_minus_cpu_cov",
            "npu_rho",
            "cpu_rho",
            "difx_rho",
            "npu_minus_cpu_rho",
            "npu_minus_difx_rho",
        ]
        w.writerow(
            header
            + [v + "_" + c for v in labels for c in ("re", "im")]
            + ["npu_cpu_phase_deg", "npu_difx_phase_deg"]
        )
        cp_phase = angle(nc, cc)
        dx_phase = angle(nc, dc)
        for ti, pi, b, k in np.ndindex(nd.shape):
            i, j = PAIRS[pi]
            q = (ti, pi, b, k)
            v = (
                nd[q],
                cd[q],
                dx[q],
                nd[q] - cd[q],
                nc[q],
                cc[q],
                dc[q],
                nc[q] - cc[q],
                nc[q] - dc[q],
            )
            w.writerow(
                [
                    54656,
                    times[ti],
                    NAMES[i],
                    NAMES[j],
                    b,
                    k,
                    int(aref["rf_hz"][b, k]),
                    support[ti, pi],
                    aref["difx_weight"][ti, pi, b],
                    *(part for value in v for part in (value.real, value.imag)),
                    cp_phase[q],
                    dx_phase[q],
                ]
            )
    with compressed_csv(a.data / "six_station_npu_closure.csv.gz") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "center_sod",
                "a",
                "b",
                "c",
                "if",
                "fine_channel",
                "npu_phase_deg",
                "cpu_phase_deg",
                "difx_phase_deg",
                "npu_cpu_residual_deg",
                "npu_difx_residual_deg",
            ]
        )
        pa, pb, pc = (
            np.angle(nt, deg=True),
            np.angle(ct, deg=True),
            np.angle(dt, deg=True),
        )
        ns1, ns2 = angle(nt, ct), angle(nt, dt)
        for t, tri, b, k in np.ndindex(nt.shape):
            q = (t, tri, b, k)
            w.writerow(
                [
                    times[t],
                    *(NAMES[i] for i in TRI[tri]),
                    b,
                    k,
                    pa[q],
                    pb[q],
                    pc[q],
                    ns1[q],
                    ns2[q],
                ]
            )
    (a.charts / "device_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    (a.charts / "device_run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
