"""Post-hoc gap CDF and direct voltage checks independent of the moment update."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sky_validation"))
from eda import recorded
from sky import (
    aav_input,
    eda_input,
    exact_field,
    targets,
    directions,
    separation,
    save_csv,
    vectors,
)
from survey import positions
from wide import off_plane


def mask_matrix(xyz):
    """Four signed images expressed as one real baseline-weight matrix."""
    en = np.where(xyz[:, :2] - xyz[:, :2].mean(0) >= 0, 1, -1)
    signs = np.column_stack([np.ones(len(xyz)), en, en.prod(1)])
    return (signs * [0.75, -0.25, -0.25, -0.25]) @ signs.T


def response(b, pix, sun, valid, w):
    """One-hand unit-source power at the closest allowed pixel. No injected data."""
    solar = sun.conj() * valid
    n = int(valid.sum())
    m = n * (n - 1)
    mw = valid.astype(float) @ w @ valid
    z = b @ sun
    projected = b - z[:, None] * solar / n
    leak = (abs(z) ** 2 - n) / m

    def full(v):
        return (abs((pix * v).sum(1)) ** 2 - np.sum(abs(v) ** 2, axis=-1)) / m

    def weighted(v):
        t = pix * v
        return ((t @ w) * t.conj()).sum(1).real / mw

    raw = full(b)
    return dict(
        raw=raw,
        subtract=raw - leak * full(solar),
        null=full(projected),
        quadrant=weighted(b) - leak * weighted(solar),
    )


def predict(gap, grid, observed):
    """Compare the two CDFs with recovered fractions, averaging over nonzero levels."""
    rows = []
    for f, count in sorted(observed.items()):
        plain = np.mean(gap < f)
        corrected = np.mean(grid < f)
        actual = count / len(gap)
        rows.append(
            dict(
                fraction=f,
                eligible=len(gap),
                recovered=count,
                actual=actual,
                plain=plain,
                grid=corrected,
                ae=abs(actual - plain),
                grid_ae=abs(actual - corrected),
            )
        )
    errors = np.array([[r["ae"], r["grid_ae"]] for r in rows if r["fraction"]])
    return rows, dict(
        mae=errors[:, 0].mean(),
        grid_mae=errors[:, 1].mean(),
        max_ae=errors[:, 0].max(),
        max_grid_ae=errors[:, 1].max(),
    )


def covariance(x):
    c = np.zeros((x.shape[1], x.shape[1]), complex)
    for i in range(0, len(x), 4096):
        v = x[i : i + 4096].astype(complex)
        c += v.T @ v.conj()
    return c / len(x)


def direct(x, b, solar, scale, rng):
    """Explicitly add trial zero to the recorded time series. Recompute the nulls."""
    c0, cp, cz = np.zeros((3, x.shape[1], x.shape[1]), complex)
    n = np.count_nonzero(solar)
    for i in range(0, len(x), 4096):
        v = x[i : i + 4096].astype(complex)
        g = rng.standard_normal((len(v), len(b), 2))
        wave = (g[:, 0, 0] + 1j * g[:, 0, 1]) / np.sqrt(2)
        y = v + np.sqrt(scale) * wave[:, None] * b[0]
        u = v - (v @ solar.conj())[:, None] * solar / n
        z = y - (y @ solar.conj())[:, None] * solar / n
        c0 += u.T @ u.conj()
        cp += y.T @ y.conj()
        cz += z.T @ z.conj()
    return c0 / len(x), cp / len(x), cz / len(x)


def project(c, z, sun, valid, w, field):
    """Independent baseline-space implementation, including the four-sign mask."""
    n = int(valid.sum())
    m = n * (n - 1)
    solar = sun.conj() * valid
    coef = max(0.0, ((sun @ c @ sun.conj()).real - c.trace().real) / m)
    sub = c - coef * np.outer(solar, solar.conj())
    quad = sub * w * (m / (valid.astype(float) @ w @ valid))
    for mode, mat in [
        ("raw", c.copy()),
        ("subtract", sub),
        ("null", z),
        ("quadrant", quad),
    ]:
        np.fill_diagonal(mat, 0)
        yield mode, np.einsum("ij,ij->i", field @ mat, field.conj()).real


def diagnose(name, xyz, t, v, trials, check_fraction):
    """Do not use recovery outcomes or injected powers when making either prediction."""
    idx = ("EDA2", "AAVS2").index(name)
    rows = [r for r in trials if r["method"] == "raw" and float(r["fraction"]) == 0]
    rows.sort(key=lambda r: int(r["trial"]))
    eligible = np.array([bool(int(r["eligible"])) for r in rows])
    src = np.array([[float(r["l"]), float(r["m"])] for r in rows])
    a = targets(t)[0]
    lm = directions(256, 0.5 * np.sin(np.pi / 4) / np.sin(np.deg2rad(55)), 55.0)[0]
    lm = lm[off_plane(lm, positions(lm, t).galactic.b.deg, a)]
    nearest = (vectors(src) @ vectors(lm).T).argmax(1)
    errors = separation(lm[nearest], src)
    field = exact_field(xyz, np.vstack([lm, src]))
    sun = exact_field(xyz, a[None])[0]
    w = mask_matrix(xyz)
    cov = [covariance(v[:, :, h]) for h in range(2)]
    masks = [c.diagonal().real > 0 for c in cov]
    pairs = [int(mask.sum()) * (int(mask.sum()) - 1) for mask in masks]
    p0 = np.mean(
        [((sun @ c @ sun.conj()).real - c.trace().real) / m for c, m in zip(cov, pairs)]
    )
    scale = sum(pairs) * p0
    total = {}
    gain = {}
    for h, (c, valid, m) in enumerate(zip(cov, masks, pairs)):
        rng = np.random.default_rng([20261223, idx, h + 1])
        b = field[len(lm) :].conj() * valid
        for mode, g in response(b, field[nearest], sun, valid, w).items():
            gain[mode] = gain.get(mode, 0) + g * m / sum(pairs)
        c0, cp, cz = direct(v[:, :, h], b, sun.conj() * valid, p0 * check_fraction, rng)
        for frac, y, z in [(0.0, c, c0), (check_fraction, cp, cz)]:
            for mode, image in project(y, z, sun, valid, w, field):
                key = (mode, frac)
                total[key] = total.get(key, 0) + image / scale

    gaps = []
    predictions = []
    metrics = []
    for mode, g in gain.items():
        subset = [r for r in trials if r["method"] == mode]
        base = total[mode, 0.0]
        peak = base[: len(lm)].max()
        gap = peak - base[len(lm) :]
        if np.min(g) <= 0:
            raise ValueError("nearest-pixel response must be positive")
        grid = (peak - base[nearest]) / g
        for j in range(len(src)):
            gaps.append(
                dict(
                    station=name,
                    method=mode,
                    trial=j,
                    eligible=int(eligible[j]),
                    peak=peak,
                    background=base[len(lm) + j],
                    gap=gap[j],
                    pixel_offset=errors[j],
                    pixel_background=base[nearest[j]],
                    pixel_response=g[j],
                    grid_gap=grid[j],
                )
            )

        observed = {}
        for r in subset:
            f = float(r["fraction"])
            observed[f] = observed.get(f, 0) + int(r["eligible"]) * int(r["hit"])
        series, stats = predict(gap[eligible], grid[eligible], observed)
        predictions.extend(dict(station=name, method=mode, **r) for r in series)

        peak_error = 0.0
        for f in (0.0, check_fraction):
            r = next(
                r for r in subset if int(r["trial"]) == 0 and float(r["fraction"]) == f
            )
            image = total[mode, f]
            pick = image[: len(lm)].argmax()
            np.testing.assert_allclose(
                lm[pick], [float(r["peak_l"]), float(r["peak_m"])], rtol=0, atol=1e-14
            )
            peak_error = max(peak_error, abs(image[pick] - float(r["peak"])))
        transfer = (image[len(lm)] - base[len(lm)]) / check_fraction
        transfer_error = abs(transfer - float(r["transfer"]))
        if not (peak_error < 1e-12 and transfer_error < 1e-11):
            raise ValueError((name, mode, peak_error, transfer_error))
        p10, p50, p90 = np.quantile(gap[eligible], [0.1, 0.5, 0.9])
        metrics.append(
            dict(
                station=name,
                method=mode,
                eligible=int(eligible.sum()),
                peak=peak,
                gap10=p10,
                gap50=p50,
                gap90=p90,
                **stats,
                check_fraction=check_fraction,
                peak_error=peak_error,
                transfer_error=transfer_error,
            )
        )
    return gaps, predictions, metrics


def run(root, output):
    with (output / "injection.csv").open() as f:
        trials = list(csv.DictReader(f))
    results = [[], [], []]
    for name, fraction in [("EDA2", 0.05), ("AAVS2", 0.01)]:
        if name == "EDA2":
            xyz, _, t, g = eda_input(root)
            v, _ = recorded(root)
            np.multiply(v, g, out=v)
        else:
            xyz, _, t, v, _ = aav_input(root)
        local = [r for r in trials if r["station"] == name]
        for table, rows in zip(results, diagnose(name, xyz, t, v, local, fraction)):
            table.extend(rows)
        print(
            name,
            "direct waveform injection and signed-pair projection checked",
            flush=True,
        )
        del v
    for key, table in zip(("gap", "predict", "background"), results):
        save_csv(output / f"injection_{key}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="sky_validation archive")
    parser.add_argument("output", type=Path, help="directory containing injection.csv")
    args = parser.parse_args()
    run(args.root, args.output)
