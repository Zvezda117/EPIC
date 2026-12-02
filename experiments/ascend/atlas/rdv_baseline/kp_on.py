"""Attribute the held-out KP–ON coherence residual in the existing RDV70 observation."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rdv_delay"))
from station_delay import fit, read_inputs, csv_file  # noqa: E402

BANDS = {
    "S+X": slice(None),
    "X": slice(4),
    "S": slice(4, 8),
    **{f"IF{i}": slice(i, i + 1) for i in range(8)},
}


def decomp(n, d):
    delta = np.angle(n * d.conj())
    a = (abs(n) - abs(d)) ** 2
    phase = 4 * abs(n) * abs(d) * np.sin(delta / 2) ** 2
    np.testing.assert_allclose(a + phase, abs(n - d) ** 2, rtol=1e-9, atol=1e-22)
    return a, phase, delta


def stats(n, d):
    a, p, delta = decomp(n, d)
    sa = float(a.sum())
    sp = float(p.sum())
    power = float((abs(d) ** 2).sum())
    sse = sa + sp
    return dict(
        cells=d.size,
        amplitude_sse=sa,
        phase_sse=sp,
        reference_power=power,
        complex_l2=np.sqrt(sse / power),
        amplitude_fraction=sa / sse,
        phase_fraction=sp / sse,
        amplitude_rms_ratio=np.linalg.norm(n) / np.linalg.norm(d),
        median_abs_phase_deg=np.median(abs(np.rad2deg(delta))),
    )


def amp_factors(n, d, pairs, others):
    # The unitless factor predicts normalized coherence modulus. Six identifiable node sums
    # on the connected non-bipartite 14-edge graph, one common set across four X IFs.
    design = np.eye(6)[pairs[:, 0]] + np.eye(6)[pairs[:, 1]]
    x = design[others]
    if np.linalg.matrix_rank(x) != 6:
        raise ValueError("Underidentified amplitude model")
    a = np.sum(abs(n[:, others, :4]) ** 2, axis=(0, 2, 3))
    q = np.sum(abs(n[:, others, :4]) * abs(d[:, others, :4]), axis=(0, 2, 3))
    a = np.sqrt(a)

    def weighted(params):
        return a * np.exp(x @ params)

    sol = least_squares(
        lambda g: weighted(g) - q / a,
        np.zeros(6),
        jac=lambda g: weighted(g)[:, None] * x,
        gtol=1e-14,
        ftol=1e-13,
        xtol=1e-13,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.exp(sol.x), np.exp(design @ sol.x)


def triangles(n, d, pairs, stations, target):
    lookup = {tuple(edge): j for j, edge in enumerate(pairs)}
    rows = []
    groups = []
    angles = []
    amps = []
    for i, j, k in combinations(range(6), 3):
        edges = [lookup[x] for x in ((i, j), (j, k), (i, k))]
        a, b, c = edges
        dn, dd = (v[:, a, :4] * v[:, b, :4] * v[:, c, :4].conj() for v in (n, d))
        angle = abs(np.angle(dn * dd.conj(), deg=True)).ravel()
        power = abs(dd).ravel()
        member = target in edges
        if np.any(power == 0) or np.any(abs(dn) == 0):
            raise ValueError("Undefined closure phase")
        groups.append(member)
        angles.append(angle)
        amps.append(power)
        rows.append(
            dict(
                triangle="–".join(stations[[i, j, k]]),
                contains_target=member,
                cells=angle.size,
                median_abs_deg=np.median(angle),
                p90_abs_deg=np.percentile(angle, 90),
                median_reference_triple_modulus=np.median(power),
            )
        )
    groups = np.array(groups)
    angles = np.array(angles)
    amps = np.array(amps)
    # Match within the same time/IF/bin; do not use either closure angle to choose a control.
    target_strength = amps[groups]
    other_strength = amps[~groups]
    mismatch = np.abs(np.log(target_strength)[:, None] - np.log(other_strength)[None])
    idx = mismatch.argmin(axis=1)
    cell = np.arange(idx.shape[1])
    matched = angles[~groups][idx, cell]
    strength = other_strength[idx, cell]

    def q(v):
        return dict(
            cells=v.size, median_abs_deg=np.median(v), p90_abs_deg=np.percentile(v, 90)
        )

    ratios = np.maximum(strength / target_strength, target_strength / strength)
    summary = {
        "target": q(angles[groups]),
        "other": q(angles[~groups]),
        "modulus_matched_other": q(matched),
        "matched_strength_factor_median": np.median(ratios),
        "matched_strength_factor_p90": np.percentile(ratios, 90),
        "unique_matched_control_triangle_cells": int(
            len(np.unique(idx * idx.shape[1] + cell))
        ),
    }
    return rows, summary


def make_plot(out, ifs, frequency, time_sods, n, d, tri, control):
    fig, ax = plt.subplots(2, 2, figsize=(11.8, 7.6), layout="constrained")
    a, b, c, e = ax.flat
    amp_color = "#007c82"
    phase_color = "#bd662b"
    ref_color = "#485b75"
    for j, row in enumerate(ifs):
        a.bar(
            j,
            row["amplitude_sse"] / row["reference_power"],
            color=amp_color,
            label="Modulus" if j == 0 else None,
        )
        a.bar(
            j,
            row["phase_sse"] / row["reference_power"],
            bottom=row["amplitude_sse"] / row["reference_power"],
            color=phase_color,
            label="Phase" if j == 0 else None,
        )
    a.set_xticks(
        range(4), [f"IF {i}\n{f[0] / 1e9:.3f} GHz" for i, f in enumerate(frequency)]
    )
    a.set_ylabel("Contribution to squared relative L2")
    a.set_title("A   KP–ON error budget by X-band IF", loc="left", weight="bold")
    a.legend(frameon=False)
    # Interleave the two five-window maps in separate inset rows with the same physically interpretable colour scale.
    aa, pp, _ = decomp(n, d)
    den = np.mean(abs(d) ** 2)
    combined = np.vstack((aa.reshape(5, 128), pp.reshape(5, 128))) / den
    im = b.imshow(
        combined,
        cmap="magma",
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=combined.max(),
    )
    b.axhline(4.5, color="white", lw=1.1)
    for line in [31.5, 63.5, 95.5]:
        b.axvline(line, color="white", alpha=0.6, lw=0.6)
    b.set_yticks(
        [0, 2, 4, 5, 7, 9],
        [f"M :{t % 60:02d}" for t in time_sods[::2]]
        + [f"P :{t % 60:02d}" for t in time_sods[::2]],
    )
    b.set_xticks([15.5, 47.5, 79.5, 111.5], ["IF 0", "IF 1", "IF 2", "IF 3"])
    b.set_xlabel("32 fine channels per IF • UTC 20:50")
    b.set_title("B   Modulus (M) and phase (P) per cell", loc="left", weight="bold")
    fig.colorbar(
        im, ax=b, label="Cell squared error / mean X reference power", shrink=0.8
    )
    rows = sorted(tri, key=lambda r: r["median_abs_deg"])
    xx = np.arange(len(rows))
    colors = [phase_color if r["contains_target"] else ref_color for r in rows]
    c.hlines(0, -0.5, 19.5, color="gray", lw=0.5)
    c.vlines(
        xx,
        [r["median_abs_deg"] for r in rows],
        [r["p90_abs_deg"] for r in rows],
        color=colors,
    )
    c.scatter(xx, [r["median_abs_deg"] for r in rows], c=colors, s=23)
    c.set_xticks(
        xx, [r["triangle"].replace("–", "-") for r in rows], rotation=80, fontsize=7
    )
    c.set_ylabel("Absolute closure residual (degrees)")
    c.set_title("C   20 triangles: median (dot) to P90", loc="left", weight="bold")
    c.text(
        0.02, 0.93, "Orange: includes KP–ON", transform=c.transAxes, color=phase_color
    )
    labels = [
        "Fixed delays\n15 baselines",
        "Delays from\nother 14",
        "Other 14 delays\n+ modulus fit",
    ]
    for j, row in enumerate(control):
        aterm = row["amplitude_sse"] / row["reference_power"]
        pterm = row["phase_sse"] / row["reference_power"]
        e.bar(j, aterm, color=amp_color)
        e.bar(j, pterm, bottom=aterm, color=phase_color)
        e.text(
            j,
            aterm + pterm + 0.002,
            f"L2 {row['complex_l2']:.3f}",
            ha="center",
            fontsize=9,
        )
    e.set_xticks(range(3), labels)
    e.set_ylim(0, max(r["complex_l2"] ** 2 for r in control) * 1.19)
    e.set_ylabel("Squared relative L2")
    e.set_title(
        "D   Late KP–ON • training excludes target in last two",
        loc="left",
        weight="bold",
        fontsize=10,
    )
    fig.suptitle(
        "RDV70   |   What remains on KP–ON after station-delay correction?",
        fontsize=15,
        weight="bold",
    )
    fig.savefig(out / "kp_on.png", dpi=155)
    fig.savefig(
        out / "kp_on.pdf",
        metadata={
            "Title": "RDV70 held-out KP–ON residual diagnostics",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "rdv_archive")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t, st, pairs, hz, counts, n, d, w, mjd, pol, digests = read_inputs(args.data)
    if (
        mjd != 54656
        or pol != "RR"
        or not np.array_equal(t, np.arange(75015, 75036, 2))
        or not np.array_equal(st, ["KK", "KP", "LA", "NL", "NY", "ON"])
        or not (w[1:] > 0).all()
        or not (counts[1:] == 500000).all()
    ):
        raise ValueError("Unexpected integration dates, antennas, support or flags")
    it = int(np.flatnonzero((pairs == [1, 5]).all(axis=1)).item())
    others = np.arange(len(pairs)) != it
    omega = 2 * np.pi * hz * 1e-12
    design = np.eye(6)[pairs[:, 0]] - np.eye(6)[pairs[:, 1]]
    with (HERE.parent / "rdv_delay/stations.csv").open() as f:
        station_map = {
            r["station"]: float(r["delay_correction_ps"]) for r in csv.DictReader(f)
        }
    full = np.array([station_map[name] for name in st])
    early = slice(1, 6)
    late = slice(6, 11)
    x = n[late]
    ref = d[late]
    lo = np.r_[0, fit(n[early, others], d[early, others], omega, design[others, 1:])[0]]
    scale, pairscale = amp_factors(n[early], d[early], pairs, others)

    def rotate(delay):
        return x * np.exp(1j * (design @ delay)[:, None, None] * omega)

    fulln = rotate(full)
    lon = rotate(lo)
    targetn = fulln[:, it]
    targetd = ref[:, it]
    rows = []
    ifs = []
    for i, (p, q) in enumerate(pairs):
        for band, sl in BANDS.items():
            record = dict(
                baseline="–".join(st[[p, q]]),
                band=band,
                **stats(fulln[:, i, sl], ref[:, i, sl]),
            )
            rows.append(record)
            if i == it and band in [f"IF{k}" for k in range(4)]:
                ifs.append(record)
    csv_file(out / "baseline_budget.csv", rows)
    cells = []
    slices = []
    for k, center in enumerate(t[late]):
        slices.append(
            dict(
                scope="window",
                center_sod=int(center),
                if_index="",
                bin="",
                rf_hz="",
                **stats(targetn[k, :4], targetd[k, :4]),
            )
        )
        for i in range(4):
            for j in range(32):
                N = targetn[k, i, j]
                D = targetd[k, i, j]
                a, p, ang = decomp(N, D)
                cells.append(
                    dict(
                        center_sod=int(center),
                        if_index=i,
                        bin=j,
                        rf_hz=hz[i, j],
                        device_modulus=abs(N),
                        difx_modulus=abs(D),
                        signed_modulus_diff=abs(N) - abs(D),
                        wrapped_phase_deg=np.rad2deg(ang),
                        amplitude_sse=a,
                        phase_sse=p,
                        ref_power=abs(D) ** 2,
                    )
                )
    for i in range(4):
        for j in range(32):
            slices.append(
                dict(
                    scope="fine_channel",
                    center_sod="",
                    if_index=i,
                    bin=j,
                    rf_hz=hz[i, j],
                    **stats(targetn[:, i, j], targetd[:, i, j]),
                )
            )
    csv_file(out / "kp_on_cells.csv", cells)
    csv_file(out / "kp_on_slices.csv", slices)
    closures, closure_summary = triangles(fulln, ref, pairs, st, it)
    csv_file(out / "closure_triangles.csv", closures)
    baseline_trials = []
    for key, result in [
        ("previous_delays", targetn[:, :4]),
        ("other14_delays", lon[:, it, :4]),
        ("other14_delays_modulus", lon[:, it, :4] * pairscale[it]),
    ]:
        baseline_trials.append(dict(model=key, **stats(result, targetd[:, :4])))
    csv_file(out / "transfer.csv", baseline_trials)
    csv_file(
        out / "station_models.csv",
        [
            dict(
                station=s,
                previous_delay_ps=f,
                other14_delay_ps=loo_delay,
                other14_X_modulus_factor=g,
            )
            for s, f, loo_delay, g in zip(st, full, lo, scale)
        ],
    )
    budgets = [r for r in rows if r["band"] == "X"]
    tar = budgets[it]
    ss = tar["amplitude_sse"] + tar["phase_sse"]
    summary = dict(
        input_sha256=digests,
        closure=closure_summary,
        target_X_fraction_of_all_X_SSE=ss
        / sum(r["amplitude_sse"] + r["phase_sse"] for r in budgets),
        largest_single_finechannel_fraction_X_SSE=max(
            (r["amplitude_sse"] + r["phase_sse"]) / ss
            for r in slices
            if r["scope"] == "fine_channel"
        ),
        largest_single_cell_fraction_X_SSE=max(
            (r["amplitude_sse"] + r["phase_sse"]) / ss for r in cells
        ),
        target_modulus_factor_other14=pairscale[it],
        fraction_target_X_amplitude_sse_removed_by_other14_modulus=1
        - baseline_trials[-1]["amplitude_sse"] / baseline_trials[1]["amplitude_sse"],
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    make_plot(
        out,
        ifs,
        hz[:4],
        t[late],
        targetn[:, :4],
        targetd[:, :4],
        closures,
        baseline_trials,
    )


if __name__ == "__main__":
    main()
