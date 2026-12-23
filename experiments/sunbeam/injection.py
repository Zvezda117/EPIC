"""Paired off-grid source injections into two calibrated snapshots (CPU, FP64)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sky_validation"))
from acquire import sha
from eda import recorded
from sky import (
    HERE as SKY,
    aav_input,
    directions,
    eda_input,
    exact_field,
    save_csv,
    separation,
    targets,
)
from survey import positions
from wide import off_plane

SEED = 20261223
COUNT = 256
FRACTIONS = np.array([0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08])
SPACING = 0.5 * np.sin(np.deg2rad(45.0)) / np.sin(np.deg2rad(55.0))
MODES = ("raw", "subtract", "null", "quadrant")


def sources(t, sun, count, rng):
    """Uniform solid angle in the visible part of the search mask."""
    chunks = []
    left = count
    while left:
        x, y = rng.random((2 * count, 2)).T
        floor = np.cos(np.deg2rad(55.0))
        r = np.sqrt(1 - (floor + (1 - floor) * x) ** 2)
        lm = r[:, None] * np.column_stack(
            [np.sin(2 * np.pi * y), np.cos(2 * np.pi * y)]
        )
        keep = off_plane(lm, positions(lm, t).galactic.b.deg, sun)
        chunk = lm[keep][:left]
        chunks.append(chunk)
        left -= len(chunk)
    return np.vstack(chunks)


def moments(v, count, rng):
    """One polarization. s columns are independent circular Gaussian source waves."""
    t, n = v.shape
    cov = np.zeros((n, n), complex)
    u = np.zeros((n, count), complex)
    q = np.zeros(count)
    for start in range(0, t, 4096):
        x = np.ascontiguousarray(v[start : start + 4096], dtype=complex)
        z = rng.standard_normal((len(x), count, 2))
        s = (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2.0)
        cov += x.T @ x.conj()
        u += x.T @ s.conj()
        q += np.sum(abs(s) ** 2, axis=0)
    return cov / t, u / t, q / t


def coefficients(cov, u, q, b, field):
    """Coefficients of 1, sqrt(P), P after physical auto removal for exact beams."""
    base = ((field @ cov) * field.conj()).sum(1).real[:, None] - cov.trace().real
    z = field @ b
    cross = 2 * ((z * (field @ u).conj()).real - (b * u.conj()).sum(0).real)
    self_power = q * (abs(z) ** 2 - np.sum(abs(b) ** 2, axis=0))
    return base, cross, self_power


def evaluate(coef, power):
    base, cross, signal = coef
    return base + np.sqrt(power) * cross + power * signal


def quadrants(xyz):
    """The geometric center includes flagged stands, common to both polarizations."""
    east, north = (xyz[:, :2] - xyz[:, :2].mean(0)).T
    return (east >= 0).astype(int) + 2 * (north >= 0)


def planes(cov, u, q, b, sun, field, powers, tags):
    """Yield images over [direction, trial]. Re-estimate the Sun after each injection."""
    valid = cov.diagonal().real > 0
    n = int(valid.sum())
    if n < 2:
        raise ValueError("need at least two working feeds")
    solar = valid * sun.conj()
    psf = (abs(field @ solar) ** 2 - n)[:, None]
    raw = coefficients(cov, u, q, b, field)
    beam = coefficients(cov, u, q, b, sun[None])
    proj = np.eye(len(sun)) - np.outer(solar, solar.conj()) / n
    null = coefficients(proj @ cov @ proj, proj @ u, q, proj @ b, field)
    # Full-array powers minus the four same-quadrant powers retain only cross pairs.
    quad = [term.copy() for term in raw]
    quad_psf = psf.copy()
    retained = n * (n - 1)
    for tag in np.unique(tags[valid]):
        subset = (tags == tag) & valid
        m = int(subset.sum())
        retained -= m * (m - 1)
        local = field[:, subset]
        terms = coefficients(
            cov[np.ix_(subset, subset)], u[subset], q, b[subset], local
        )
        for total, term in zip(quad, terms):
            total -= term
        quad_psf[:, 0] -= abs(local @ solar[subset]) ** 2 - m
    if retained <= 0:
        raise ValueError("need valid stands in more than one quadrant")
    norm = n * (n - 1) / retained
    for p in powers:
        image = evaluate(raw, p)
        alpha = np.maximum(0.0, evaluate(beam, p)) / (n * (n - 1))
        yield dict(
            raw=image,
            subtract=image - psf * alpha,
            null=evaluate(null, p),
            quadrant=(evaluate(quad, p) - quad_psf * alpha) * norm,
        )


def summarize(trials, rng):
    """Common denominator across all treatments. Bootstrap *paired* directions."""
    baseline = {
        (r["trial"], r["method"]): r["hit"] for r in trials if r["fraction"] == 0
    }
    exclude = {j for (j, m), hit in baseline.items() if hit}
    groups = {}
    for r in trials:
        r["baseline_hit"] = baseline[r["trial"], r["method"]]
        r["eligible"] = int(r["trial"] not in exclude)
        groups.setdefault((r["fraction"], r["method"]), []).append(r)
    eligible = len(groups[0.0, "raw"]) - len(exclude)
    if not eligible:
        raise ValueError("all injected positions coincide with pre-existing peaks")
    sample = rng.integers(0, eligible, size=(4000, eligible))
    summary = []
    for (fraction, mode), rows in groups.items():
        matched = sorted((r for r in rows if r["eligible"]), key=lambda r: r["trial"])
        base = {r["trial"]: r["hit"] for r in groups[fraction, "raw"]}
        diff = np.array([r["hit"] - base[r["trial"]] for r in matched])
        lo, hi = np.quantile(diff[sample].mean(1), [0.025, 0.975])
        offsets = [r["offset"] for r in matched if r["hit"]]
        summary.append(
            dict(
                station=rows[0]["station"],
                fraction=fraction,
                method=mode,
                n=len(rows),
                hits=sum(r["hit"] for r in rows),
                baseline_hits=sum(r["baseline_hit"] for r in rows),
                eligible=eligible,
                recovered=len(offsets),
                rate=len(offsets) / eligible,
                gain=int((diff > 0).sum()),
                loss=int((diff < 0).sum()),
                delta=diff.mean(),
                lo=lo,
                hi=hi,
                offset50=np.median(offsets) if offsets else None,
                offset90=np.quantile(offsets, 0.9) if offsets else None,
                transfer50=(
                    np.median([r["transfer"] for r in rows]) if fraction else None
                ),
            )
        )
    return summary


def measure(image, lm, source):
    """Rank only the masked grid. The appended continuous directions are diagnostics."""
    search = image[: len(lm)]
    idx = np.argmax(search, axis=0)
    peak = lm[idx]
    return (
        peak,
        separation(peak, source),
        search[idx, np.arange(len(source))],
        image[len(lm) :].diagonal(),
    )


def experiment(name, xyz, t, v, reference, count=COUNT):
    station_id = ("EDA2", "AAVS2").index(name)

    def rng(stream):
        return np.random.default_rng([SEED, station_id, stream])

    sun = targets(t)[0]
    a = exact_field(xyz, sun[None])[0]
    lm, _ = directions(256, SPACING, 55.0)
    lm = lm[off_plane(lm, positions(lm, t).galactic.b.deg, sun)]
    source = sources(t, sun, count, rng(0))
    zenith = separation(source, [0, 0])
    distance = separation(source, sun)
    field = exact_field(xyz, np.vstack([lm, source]))
    tags = quadrants(xyz)
    quadrant_feeds = []
    inputs = []
    alpha = []
    pairs = []
    feeds = []
    errors = []
    for pol in (0, 1):
        cov, u, q = moments(v[:, :, pol], count, rng(1 + pol))
        error = np.linalg.norm(cov - reference[pol]) / np.linalg.norm(reference[pol])
        if not error < 1.0e-6:
            raise ValueError(f"{name} covariance mismatch in hand {pol}: {error}")
        errors.append(float(error))
        valid = cov.diagonal().real > 0
        n = int(valid.sum())
        feeds.append(n)
        quadrant_feeds.append(np.bincount(tags[valid], minlength=4).tolist())
        pairs.append(n * (n - 1))
        alpha.append(float(((a @ cov @ a.conj()).real - cov.trace().real) / pairs[-1]))
        b = field[len(lm) :].conj().T * valid[:, None]
        inputs.append((cov, u, q, b))
    p0 = float(np.mean(alpha))
    if not p0 > 0:
        raise ValueError("missing solar reference")
    scale = p0 * np.mean(pairs)
    streams = [planes(*args, a, field, FRACTIONS * p0, tags) for args in inputs]
    rows = []
    blank = {}
    for f, x, y in zip(FRACTIONS, *streams, strict=True):
        for method in MODES:
            image = (x[method] + y[method]) * 0.5
            peak, offset, value, response = measure(image, lm, source)
            if not f:
                blank[method] = response.copy()
            for j in range(count):
                transfer = (response[j] - blank[method][j]) / (scale * f) if f else None
                rows.append(
                    dict(
                        station=name,
                        trial=j,
                        fraction=f,
                        method=method,
                        zenith=zenith[j],
                        sun_distance=distance[j],
                        l=source[j, 0],
                        m=source[j, 1],
                        q_x=inputs[0][2][j],
                        q_y=inputs[1][2][j],
                        peak_l=peak[j, 0],
                        peak_m=peak[j, 1],
                        offset=offset[j],
                        hit=int(offset[j] < 3.0),
                        peak=value[j] / scale,
                        transfer=transfer,
                    )
                )
    summary = summarize(rows, rng(3))
    meta = dict(
        time_unix=t,
        shape=list(v.shape),
        feeds=feeds,
        quadrant_feeds=quadrant_feeds,
        directions=len(lm),
        alpha=alpha,
        p0=p0,
        peak_denominator=float(scale),
        covariance_relative_l2=errors,
        eligible=summary[0]["eligible"],
    )
    return rows, summary, meta


def station(root, name):
    if name == "EDA2":
        xyz, ref, t, g = eda_input(root)
        v, utc = recorded(root)
        if t != utc:
            raise ValueError("EDA2 timestamp mismatch")
        np.multiply(v, g, out=v)
    else:
        xyz, ref, t, v, _ = aav_input(root)
    return experiment(name, xyz, t, v, ref)


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    raw = "eda2/data_ch_191/channel_cont_20191123_43184_0.hdf5"
    inputs = [raw, "eda.npz", "../inputs/aavs2-all-32.npz", "../inputs/published.npy"]
    meta = dict(
        seed=SEED,
        directions_per_station=COUNT,
        fractions=FRACTIONS.tolist(),
        numpy=np.__version__,
        aperture_spacing=float(SPACING),
        inputs={f: sha(root / f) for f in inputs},
        sources={f: sha(HERE / f) for f in ["INJECTION.md", "injection.py"]},
        sky_sources={
            f: sha(SKY / f) for f in ["sky.py", "eda.py", "wide.py", "survey.py"]
        },
        stations={},
        outputs={},
    )
    rows = []
    summary = []
    for name in ["EDA2", "AAVS2"]:
        result, table, meta["stations"][name] = station(root, name)
        rows.extend(result)
        summary.extend(table)
        print(name, meta["stations"][name], flush=True)
    for file, data in [("injection.csv", rows), ("injection_summary.csv", summary)]:
        save_csv(output / file, data)
        meta["outputs"][file] = sha(output / file)
    (output / "injection.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="existing sky_validation archive")
    parser.add_argument("output", type=Path, help="destination for tables and manifest")
    args = parser.parse_args()
    run(args.root, args.output)
