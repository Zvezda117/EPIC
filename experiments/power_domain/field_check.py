"""Physical voltage check at the catalog position and distinct measured peaks."""

from pathlib import Path
import csv
import argparse
import numpy as np

from physical_study import (
    HERE,
    REPO,
    IN_TREE,
    prepare,
    exact_field,
    project,
    targets,
    save_csv,
    eda_input,
    aav_input,
)
from physical_weights import SIGMAS, RANKS, highpass, eigenfields, constrained
from wide import cen
from eda import recorded


def bank(xyz):
    """For each width share the negative fields across ranks and constraints."""
    fields = []
    combinations = []
    for sigma in SIGMAS:
        c, s = eigenfields(highpass(xyz, sigma), max(RANKS))
        off = len(fields)
        fields.extend(c)
        for k in RANKS:
            constrained_c = constrained(c[:k], s[:k])
            idx = np.arange(k) + off
            combinations.append((f"gauss{sigma:g}_r{k}", idx.copy(), s[:k]))
            idx[0] = len(fields)
            fields.append(constrained_c[0])
            combinations.append((f"gauss{sigma:g}_z{k}", idx, s[:k]))
    return np.array(fields), combinations


def direct(v, gain, a, b, fields):
    """Accumulate powers from the measured voltages only. No visibilities."""
    weights = (fields[:, None, :] * a[None, :, :]).reshape(-1, v.shape[1])
    flat = np.vstack([weights, b.conj()])
    pow_sum = np.zeros((len(flat), 2))
    auto_sum = np.zeros((v.shape[1], 2))
    for start in range(0, len(v), 2048):
        x = v[start : start + 2048].astype(complex)
        if gain is not None:
            x *= gain
        for h in (0, 1):
            z = np.ascontiguousarray(x[:, :, h])
            pow_sum[:, h] += (abs(z @ flat.T) ** 2).sum(0)
            auto_sum[:, h] += (abs(z) ** 2).sum(0)
    valid = auto_sum > 0
    n = valid.sum(0)
    count = n * (n - 1)
    alpha = (pow_sum[-1] - auto_sum.sum(0)) / (len(v) * count)
    source = b[:, None] * valid * np.sqrt(alpha)
    raw = pow_sum[:-1] / len(v)
    template = abs(weights @ source) ** 2
    auto = (abs(weights) ** 2) @ (auto_sum / len(v) - abs(source) ** 2)
    shape = (len(fields), len(a), 2)
    return (raw - template).reshape(shape), auto.reshape(shape), valid, count * alpha


def check(name, data, rows):
    if name == "EDA2":
        xyz, cov, t, gain = eda_input(data / "sky")
        r, valid, sun, _ = prepare(xyz, None, cov[:2], t)
        v, ut = recorded(data / "sky")
        if ut != t:
            raise ValueError("timestamp mismatch")
    else:
        xyz, _, t, v, _ = aav_input(data / "sky")
        r, valid, sun, _ = prepare(xyz, v, None, t)
        gain = None
    lm = np.unique(
        np.array(
            [
                (float(x["peak_l"]), float(x["peak_m"]))
                for x in rows
                if x["station"] == name
            ]
        ),
        axis=0,
    )
    a = exact_field(xyz, np.vstack([cen(t), lm]))
    b = exact_field(xyz, targets(t)[0][None])[0].conj()
    fields, combinations = bank(xyz)
    raw, auto, used, scale = direct(v, gain, a, b, fields)
    np.testing.assert_array_equal(valid, used)
    np.testing.assert_allclose(scale, sun, rtol=1e-11)
    n = valid.sum(0)
    m = n * (n - 1)
    for mode, idx, s in combinations:
        c = fields[idx]
        denom = s @ ((c @ valid) ** 2 - (c * c) @ valid)
        if not np.all(denom > 0):
            raise ArithmeticError(mode)
        adjusted = np.einsum("k,kph->ph", s, (raw - auto)[idx]) * m / denom
        # For the constrained fields auto terms already cancel in the signed sum.
        uncorrected = np.einsum("k,kph->ph", s, raw[idx]) * m / denom
        w = (c.T * s) @ c
        np.fill_diagonal(w, 0)
        wanted = (
            np.column_stack([project(a, (w * z)[None])[:, 0] for z in r]) * m / denom
        )
        err = np.max(abs(adjusted - wanted) / sun)
        bare = np.max(abs(uncorrected - wanted) / sun)
        if err > 1e-11 or ("_z" in mode and bare > 1e-11):
            raise ArithmeticError((name, mode, err, bare))
        yield dict(
            station=name,
            mode=mode,
            n_pxl=len(a),
            n_samples=len(v),
            max_alpha_relative_error=max(abs(scale / sun - 1)),
            max_error_over_sun=err,
            without_auto_correction_over_sun=bare,
        )


def main(data, out):
    with (out / "physical_exact.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = []
    for name in ("AAVS2", "EDA2"):
        result.extend(check(name, data, rows))
        print(
            name,
            max(x["max_error_over_sun"] for x in result if x["station"] == name),
            flush=True,
        )
    save_csv(out / "field_check.csv", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", type=Path, default=REPO.parent / "epic-data")
    ap.add_argument(
        "out", nargs="?", type=Path, default=HERE / "results" if IN_TREE else HERE
    )
    args = ap.parse_args()
    main(args.data, args.out)
