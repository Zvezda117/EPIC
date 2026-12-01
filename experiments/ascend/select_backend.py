"""Freeze a Ghana-trained rule before benchmarking a different station, or score its frozen decisions."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "ascend"))
from dual_imager import exact_response, grid_response


def cases(archive):
    with np.load(archive, allow_pickle=False) as f:
        # Predictions read only station geometry, RF, and the available shape.
        enu, freq = f["enu_m"], float(f["freq_hz"][0])
    take = np.random.default_rng(394).permutation(len(enu))
    for n in sorted({min(8, len(enu)), len(enu)}):
        start = perf_counter()
        axis = np.fft.fftshift(np.fft.fftfreq(64, 0.5))
        l, m = np.meshgrid(axis, axis)
        a = exact_response(enu[take[:n]], freq, l, m)
        _, _, b = grid_response(enu[take[:n]], freq, 64, 0.5, l, m)
        common = (a.conj() * b).sum(-1, keepdims=True)
        phase = np.divide(
            common, abs(common), out=np.ones_like(common), where=abs(common) > 0
        )
        mismatch = np.linalg.norm(b - phase * a, axis=1) / np.sqrt(n)
        for radius in (10, 90):
            msk = (l * l + m * m).ravel() <= np.sin(np.deg2rad(radius)) ** 2
            delta = float(np.sqrt(np.mean(mismatch[msk] ** 2)))
            # Cheap, worst-case bilinear interpolation + scalar w phase scale.
            u = np.deg2rad(radius)
            proxy = min(
                2.0,
                (np.pi * 0.5 * np.sin(u)) ** 2
                + 2
                * np.pi
                * np.ptp(enu[take[:n], 2])
                * freq
                / 299792458
                * (1 - np.cos(u)),
            )
            elapsed = 1000 * (perf_counter() - start)
            yield n, radius, delta, proxy, elapsed


def median_cases(files):
    groups = {}
    for file in files:
        for case in json.loads(Path(file).read_text())["cases"]:
            groups.setdefault((case["n"], case["t"]), []).append(case)
    return {
        key: {
            k: float(np.median([np.median(c["resident_ms"][k]) for c in group]))
            for k in ("moff_cached", "fx_3d")
        }
        | {"quality": group[0]["model_relative_l2_xx"]}
        for key, group in groups.items()
    }


def features(backend, n, t):
    return (
        [1.0, t, t * n / 24]
        if backend == "moff_cached"
        else [1.0, (n / 24) ** 2, t * (n / 24) ** 2]
    )


def predict(args):
    train = median_cases(args.timings)
    models = {}
    for backend in ("moff_cached", "fx_3d"):
        models[backend] = nnls(
            np.array([features(backend, *k) for k in train]),
            np.array([row[backend] for row in train.values()]),
        )[0]
    # A scalar calibration per proxy, training station only.
    xs, ys = [], []
    for n, r, p, q, _ in cases(args.train):
        for t in (8, 64):
            xs.append([p, q])
            ys.append(train[n, t]["quality"][str(r)])
    x = np.asarray(xs)
    y = np.asarray(ys)
    slopes = (x * y[:, None]).sum(0) / np.maximum((x * x).sum(0), 1e-16)
    result = []
    for n, r, p, q, setup_ms in cases(args.target):
        for t in (8, 64):
            tm, tf = [float(np.dot(features(k, n, t), v)) for k, v in models.items()]
            faster = "moff_cached" if tm < tf else "fx_3d"
            flop_m = t * (4 * n + 4096 * np.log2(4096))
            flop_f = (t + 4096) * 3 * n * n
            decisions = {
                "always_fx": "fx_3d",
                "always_moff": "moff_cached",
                "operation_count": "moff_cached" if flop_m < flop_f else "fx_3d",
                "device_only": faster,
                "cheap_geometry": faster if slopes[1] * q <= 0.05 else "fx_3d",
                "footprint": faster if slopes[0] * p <= 0.05 else "fx_3d",
            }
            result.append(
                dict(
                    n=n,
                    t=t,
                    radius=r,
                    choices=decisions,
                    model_ms=[tm, tf],
                    footprint_predicted_xx=float(slopes[0] * p),
                    cheap_predicted_xx=float(slopes[1] * q),
                    cpu_response_setup_ms=setup_ms,
                )
            )
    return dict(
        train_input=Path(args.train).name,
        target_input=Path(args.target).name,
        quality_gate="XX relative L2 in circular field <= 0.05; FX defines the ideal reference",
        fitted_coefficients={k: v.tolist() for k, v in models.items()},
        proxy_slopes=slopes.tolist(),
        predictions=result,
    )


def score(args):
    frozen = json.loads(Path(args.predictions).read_text())
    measured = median_cases(args.timings)
    rows = []
    for c in frozen["predictions"]:
        truth = measured[c["n"], c["t"]]
        q = truth["quality"][str(c["radius"])]
        optimal = (
            min(truth["moff_cached"], truth["fx_3d"]) if q <= 0.05 else truth["fx_3d"]
        )
        for rule, choice in c["choices"].items():
            ok = choice == "fx_3d" or q <= 0.05
            setup = c["cpu_response_setup_ms"] if rule == "footprint" else 0.0
            rows.append(
                dict(
                    rule=rule,
                    n=c["n"],
                    t=c["t"],
                    radius=c["radius"],
                    choice=choice,
                    accepted_correctly=ok,
                    xx_l2=q,
                    hot_ratio=truth[choice] / optimal,
                    ratio_first_use=(setup + truth[choice]) / optimal,
                )
            )
    summary = {}
    for rule in frozen["predictions"][0]["choices"]:
        sub = [r for r in rows if r["rule"] == rule]
        valid = [r for r in sub if r["accepted_correctly"]]
        summary[rule] = dict(
            total=len(sub),
            incorrect=len(sub) - len(valid),
            coverage=1.0,
            p95_hot_qualified=float(np.percentile([r["hot_ratio"] for r in valid], 95))
            if valid
            else None,
            p95_first_use_qualified=float(
                np.percentile([r["ratio_first_use"] for r in valid], 95)
            )
            if valid
            else None,
        )
    return dict(summary=summary, comparisons=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("predict")
    prep.add_argument("--train", required=True)
    prep.add_argument("--target", required=True)
    val = commands.add_parser("score")
    val.add_argument("--predictions", required=True)
    for cmd in (prep, val):
        cmd.add_argument("--timings", nargs="+", required=True)
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = predict(args) if args.mode == "predict" else score(args)
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
