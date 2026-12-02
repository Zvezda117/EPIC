"""Train five constant station-delay corrections on five early integrations and score five later ones."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

SPLIT = {"fit": slice(1, 6), "holdout": slice(6, 11)}
BANDS = {"S+X": slice(None), "S": slice(4, 8), "X": slice(0, 4)}
IF_MASKS = {
    **BANDS,
    **{f"{'X' if i < 4 else 'S'}-IF{i}": slice(i, i + 1) for i in range(8)},
}


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fit(train, reference, omega, design):
    # Sum over time only: the full complex fit retains spectral structure and measured amplitudes.
    product = (train * reference.conj()).sum(axis=0)
    power = float(np.vdot(reference, reference).real)

    def objective(params):
        rotated = product * np.exp(1j * (design @ params)[:, None, None] * omega)
        value = -2 * rotated.real.sum() / power
        gradient = 2 * design.T @ (rotated.imag * omega).sum(axis=(1, 2)) / power
        return value, gradient

    # Primary local solution is seeded at zero. Repeat entirely on training data to check local consistency.
    rng = np.random.default_rng(54656)
    seeds = [np.zeros(5), *rng.uniform(-20, 20, (16, 5))]
    solutions = []
    for initial in seeds:
        answer = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-50, 50)] * 5,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 1000, "maxls": 40},
        )
        if not answer.success:
            raise RuntimeError(answer.message)
        solutions.append(answer.x)
    primary = solutions[0]
    difference = max(np.max(abs(p - primary)) for p in solutions)
    return primary, {
        "starts": len(seeds),
        "largest_parameter_displacement_across_starts_ps": float(difference),
        "max_absolute_gradient_at_primary": float(
            np.max(np.abs(objective(primary)[1]))
        ),
    }


def metrics(raw, adjusted, ref):
    norm = np.linalg.norm(ref)
    before = np.linalg.norm(raw - ref) / norm
    after = np.linalg.norm(adjusted - ref) / norm
    return dict(
        cells=ref.size,
        before_l2=float(before),
        after_l2=float(after),
        fraction_squared_residual_removed=float(1 - (after / before) ** 2),
        amplitude_only_lower_bound_l2=float(np.linalg.norm(abs(raw) - abs(ref)) / norm),
    )


def plot(path, metrics_rows, pair_rows, stations, delay):
    fig, ax = plt.subplots(
        1,
        3,
        figsize=(13.5, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [0.9, 1.25, 1.6]},
    )
    palette = {"S+X": "#202e47", "X": "#006c79", "S": "#bb5d22"}
    ax[0].axvline(0, color="#65727b", lw=0.8)
    ax[0].barh(list(stations), delay, color=["#9099a0"] + ["#006c79"] * 5)
    ax[0].invert_yaxis()
    ax[0].set_title("A   Fitted station correction", loc="left", weight="bold")
    ax[0].set_xlabel("Delay relative to KK (ps)")
    for k, (split, label) in enumerate(
        (("fit", "Early • fit"), ("holdout", "Late • held out"))
    ):
        for j, (b, color) in enumerate(palette.items()):
            r = next(
                row
                for row in metrics_rows
                if row["split"] == split and row["band"] == b
            )
            x = k * 4 + j
            ax[1].plot([x, x], [r["before_l2"], r["after_l2"]], color=color, lw=2)
            ax[1].scatter(
                x, r["before_l2"], facecolor="white", edgecolor=color, s=55, zorder=3
            )
            ax[1].scatter(x, r["after_l2"], color=color, s=42, zorder=4)
    ax[1].set_xticks([0, 1, 2, 4, 5, 6], ["S+X", "X", "S"] * 2)
    ax[1].axvline(3, lw=0.8, color="#ccd4d8")
    ax[1].set_xlabel("Early fit                 Late holdout")
    ax[1].set_ylabel("Complex relative L2")
    ax[1].set_title("B   Before ○  /  after ●", loc="left", weight="bold")
    ax[1].set_ylim(bottom=0)
    ax[1].grid(axis="y", alpha=0.2)
    base = [r for r in pair_rows if r["split"] == "holdout" and r["band"] == "S+X"]
    base.sort(key=lambda r: r["before_l2"])
    idx = np.arange(len(base))
    for k, row in enumerate(base):
        col = "#28786d" if row["after_l2"] <= row["before_l2"] else "#b95142"
        ax[2].plot([row["before_l2"], row["after_l2"]], [k, k], color=col)
        ax[2].scatter(row["before_l2"], k, edgecolor=col, facecolor="white", s=32)
        ax[2].scatter(row["after_l2"], k, color=col, s=24)
    ax[2].set_yticks(idx, [r["pair"] for r in base], fontsize=8)
    ax[2].set_xlabel("Held-out complex relative L2")
    ax[2].set_title("C   All 15 baselines, S+X", loc="left", weight="bold")
    ax[2].grid(axis="x", alpha=0.2)
    ax[2].set_xlim(left=0)
    fig.suptitle(
        "RDV70   |   Can five fixed station delays predict the later DiFX coherences?",
        fontsize=14,
        weight="bold",
    )
    fig.savefig(path, dpi=150)
    fig.savefig(
        path.with_suffix(".pdf"),
        metadata={
            "Title": "RDV70 fixed station delays: temporal holdout",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def read_inputs(path):
    def coherences(cov, pairs):
        left, right = pairs.T
        power = cov[:, left == right].real
        return cov / np.sqrt(power[:, left] * power[:, right])

    if path.is_dir():
        paths = [path / "npu_all_cells.npz", path / "all_cells.npz"]
    else:
        paths = [path]
    with np.load(paths[0], allow_pickle=False) as obj:
        t, stations, pairs, hz, counts = (
            obj[k]
            for k in (
                "centers_sod",
                "stations",
                "pairs",
                "rf_hz",
                "npu_valid_fft_count",
            )
        )
        mjd = int(obj["mjd"])
        pol = str(obj["polarization"])
        if path.is_dir():
            left, right = pairs.T
            sums = obj["npu_raw_sum"][:, :, :, left, right].transpose(0, 3, 1, 2)
            raw = coherences(sums / counts[:, left, right, None, None], pairs)
            with np.load(paths[1], allow_pickle=False) as public:
                for k in ("mjd", "polarization", "stations", "pairs", "rf_hz"):
                    np.testing.assert_array_equal(public[k], obj[k])
                present = public["present"].all(axis=(1, 2))
                np.testing.assert_array_equal(
                    public["requested_centers_sod"][present], t
                )
                ref = coherences(
                    public["difx_visibility"][present].astype(np.complex128), pairs
                )
                weights = public["difx_weight"][present]
        else:
            raw = obj["npu_rho"]
            ref = obj["difx_rho"]
            weights = obj["difx_spectrum_weight"]
    digests = {}
    for f in paths:
        with f.open("rb") as stream:
            digests[f.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    cross = pairs[:, 0] != pairs[:, 1]
    return (
        t,
        stations,
        pairs[cross],
        hz,
        counts,
        raw[:, cross],
        ref[:, cross],
        weights[:, cross],
        mjd,
        pol,
        digests,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(__file__).resolve().parents[1] / "rdv_archive"
    ap.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=default_dir,
        help="directory containing repository NPZ pair (default), or six_station_device_comparison.npz",
    )
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t, stations, pairs, hz, n, raw, ref, weights, mjd, pol, digests = read_inputs(
        args.input
    )
    if (
        not np.array_equal(t, np.arange(75015, 75036, 2))
        or not np.array_equal(stations, ["KK", "KP", "LA", "NL", "NY", "ON"])
        or raw.shape != (11, 15, 8, 32)
        or not np.array_equal(pairs, np.array(np.triu_indices(6, 1)).T)
        or pol != "RR"
        or mjd != 54656
    ):
        raise ValueError("Unexpected scan geometry or ordering")
    if not (
        (n[1:] == 500000).all()
        and (n[0] < 500000).all()
        and (weights > 0).all()
        and np.isfinite(raw).all()
        and np.isfinite(ref).all()
        and (hz[:4] > 8e9).all()
        and (hz[4:] < 3e9).all()
    ):
        raise ValueError("Incomplete or misordered data")
    design = np.eye(6)[pairs[:, 0]] - np.eye(6)[pairs[:, 1]]
    omega = 2 * np.pi * hz * 1e-12
    fitted, diag = fit(raw[SPLIT["fit"]], ref[SPLIT["fit"]], omega, design[:, 1:])
    dt = np.r_[0, fitted]
    rotated = raw * np.exp(1j * (design @ dt)[:, None, None] * omega)
    np.testing.assert_allclose(abs(rotated), abs(raw), rtol=1e-14, atol=0)
    mrows = []
    prows = []
    wrows = []
    for name, sl in SPLIT.items():
        for band, b in IF_MASKS.items():
            args3 = [a[sl, :, b, :] for a in (raw, rotated, ref)]
            mrows.append(dict(split=name, band=band, **metrics(*args3)))
            for k, (i, j) in enumerate(pairs):
                prows.append(
                    dict(
                        split=name,
                        band=band,
                        pair=f"{stations[i]}–{stations[j]}",
                        **metrics(*(v[:, k] for v in args3)),
                    )
                )
            for k, center in enumerate(t[sl]):
                wrows.append(
                    dict(
                        split=name,
                        band=band,
                        center_sod=int(center),
                        **metrics(*(v[k] for v in args3)),
                    )
                )
    csv_file(args.out / "metrics.csv", mrows)
    csv_file(args.out / "baselines.csv", prows)
    csv_file(args.out / "integrations.csv", wrows)
    csv_file(
        args.out / "stations.csv",
        [
            dict(station=s, reference=(s == "KK"), delay_correction_ps=float(x))
            for s, x in zip(stations, dt)
        ],
    )
    diag.update(
        input_sha256=digests,
        mjd=mjd,
        polarization=pol,
        excluded_center_sod=int(t[0]),
        fit_centers_sod=t[SPLIT["fit"]].tolist(),
        holdout_centers_sod=t[SPLIT["holdout"]].tolist(),
        phase_convention="NPU times exp(+2 pi i RF_Hz (d_i-d_j) 1e-12), d in ps",
        bound_ps_per_station=50,
    )
    (args.out / "fit.json").write_text(
        json.dumps(diag, indent=2, allow_nan=False) + "\n"
    )
    plot(args.out / "heldout.png", mrows, prows, stations, dt)


if __name__ == "__main__":
    main()
