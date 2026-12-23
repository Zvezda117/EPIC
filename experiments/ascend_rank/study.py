"""Re-fit fixed-budget zero-diagonal fields, then evaluate AAVS2 residuals."""
# ruff: noqa: E402

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
sys.path[:0] = [str(EX / "sunbeam"), str(EX / "power_domain")]
from fit import fit, voltage_power
from physical_weights import highpass, eigenfields, constrained, power_weight
from weight_study import (
    C,
    sha,
    exact_field,
    targets,
    positions,
    off_plane,
    cen,
    separation,
    save_csv,
    prepare,
)
from sky import directions


COUNTS = (4, 8, 16)
METHODS = ("original", "absolute", "relative", "shared")
SKY = EX / "sky_validation/results"
ARCHIVE = EX / "bounded_window/results"


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def input_hashes(pilot):
    """SHA-256 of the two known 32-channel NPZ files for this window."""
    old = EX / "epic_compute/results"
    rebuilt = json.loads((EX / "ascend_power/results/inputs.json").read_text())
    # Each device file has a separate hash. Its source is the complete NPZ.
    if pilot:
        record = json.loads((old / "metadata.json").read_text())
        return {record["inputs"]["aavs2"]["sha256"], rebuilt["first"]["source"]}
    tail = json.loads((old / "tail_metadata.json").read_text())
    sources = {rebuilt[f"tail{ch:02}"]["source"] for ch in range(32)}
    if len(sources) != 1:
        raise ValueError("inconsistent AAVS2 tail source hashes in inputs.json")
    return sources | {tail["input16"]["source"]}


def load(path, pilot):
    if sha(path) not in input_hashes(pilot):
        window = "first" if pilot else "tail"
        raise ValueError(f"unrecognized AAVS2 {window} NPZ SHA-256: {path}")
    with np.load(path) as z:
        enu, hz, v = z["enu_m"], z["freq_hz"], z["voltage"]
    start = json.loads((ARCHIVE / "reference.json").read_text())["start_unix"]
    t = start + ((0 if pilot else 4100 * 32) + (len(v) * 32 - 1) / 2) * 1.08e-6
    lm = directions(
        128 if pilot else 256,
        json.loads((SKY / "wide.json").read_text())["spacing"],
        55,
    )[0]
    lm = lm[off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])]
    if len(lm) != (4150 if pilot else 16599):
        raise ValueError("unexpected sky mask")
    xyz = (enu - enu.mean(0))[None] * hz[:, None, None] / C
    return xyz, v, lm, t


def models(w, shared, pilot, residual):
    init, signs = eigenfields(w, max(COUNTS))
    for k in COUNTS:
        yield k, "original", (constrained(init[:k], signs[:k]), signs[:k], 0)
        for exp in [0, 1, 1.5, 2, 2.5, 3] if pilot else [0, 2]:
            name = {0: "absolute", 2: "relative"}.get(exp, f"exponent{exp:g}")
            yield k, name, fit(w, init[1:k], exp)
        if pilot:
            yield (
                k,
                "covariance",
                fit(w, init[1:k], metric=np.mean(abs(residual) ** 2, 0)),
            )
        else:
            yield k, "shared", shared[k]


def evaluate(a, residual, h, w):
    n = h.sum(0)
    scale = n * (n - 1) / (h * (w @ h)).sum(0)
    ac = a.conj()
    return (
        np.column_stack([np.einsum("ij,ij->i", a @ (r * w), ac).real for r in residual])
        * scale
    )


def channels(root, out, pilot=False):
    file = "aavs2-all-32.npz" if pilot else "aavs2-tail.npz"
    xyz, v, lm, t = load(root / file, pilot)
    offset = separation(lm, cen(t))
    shared = {}
    if not pilot:
        centre = highpass(xyz[16], 5)
        c, _ = eigenfields(centre, max(COUNTS))
        shared = {k: fit(centre, c[1:k]) for k in COUNTS}
    alpha = {
        int(row["ch"]): np.array([float(row["alpha_x"]), float(row["alpha_y"])])
        for row in table(SKY / "voltage_control.csv")
        if row["station"] == "AAVS2-tail"
        and row["method"] == "beam"
        and row["hand"] == "XX"
    }
    rows = []
    for ch in [16] if pilot else range(32):
        r, h, sun, model = prepare(xyz[ch], v[:, ch], None, t)
        n = h.sum(0)
        alpha_err = 0 if pilot else np.max(abs((sun / (n * (n - 1))) / alpha[ch] - 1))
        if alpha_err > 1e-9:
            raise ValueError("inconsistent solar scale")
        a = exact_field(xyz[ch], lm)
        w = highpass(xyz[ch], 5)
        target = evaluate(a, r, h, w)
        reference = np.column_stack((target, target.mean(1)))
        close = w < -np.expm1(-0.125)  # D < 2.5 wavelengths, sigma=5.
        for k, name, factors in [(0, "full", None), *models(w, shared, pilot, r)]:
            errs = {}
            if factors is None:
                z, nit = w, 0
                image = reference
            else:
                c, signs, nit = factors
                z = power_weight(c, signs)
                raw = evaluate(a, r, h, z)
                image = np.column_stack((raw, raw.mean(1)))
                if not pilot:
                    indices = np.unique(
                        np.r_[offset.argmin(), reference.argmax(0), image.argmax(0)]
                    )
                    for label, dtype in [
                        ("fp64", np.complex128),
                        ("fp32", np.complex64),
                    ]:
                        direct = voltage_power(
                            v[:, ch], a[indices], model, c, signs, dtype
                        )
                        delta = abs(direct - raw[indices])
                        errs[label] = np.max(delta / sun)
                        if not errs[label] < (1e-11 if label == "fp64" else 1e-4):
                            raise ValueError((ch, k, name, errs))
            loss = np.linalg.norm(image - reference, axis=0) / np.linalg.norm(
                reference, axis=0
            )
            peak = offset[image.argmax(axis=0)]
            mass = (h * (z @ h)).sum(0)
            noise = np.sqrt(n * (n - 1) * (h * ((z * z) @ h)).sum(0)) / mass
            rows.append(
                dict(
                    channel=ch,
                    fields=k,
                    method=name,
                    steps=nit,
                    xx_l2=loss[0],
                    yy_l2=loss[1],
                    mean_l2=loss[2],
                    xx_deg=peak[0],
                    yy_deg=peak[1],
                    mean_deg=peak[2],
                    normalized_weight_l2=np.linalg.norm(z * w.sum() / z.sum() - w)
                    / np.linalg.norm(w),
                    short_x=(h[:, 0] @ (z * close) @ h[:, 0]) / mass[0],
                    noise_x=noise[0],
                    noise_y=noise[1],
                    max_solar_rel=alpha_err if not pilot else "",
                    voltage_fp64_over_sun=errs.get("fp64", ""),
                    voltage_fp32_over_sun=errs.get("fp32", ""),
                )
            )
        save_csv(out / ("pilot.csv" if pilot else "channels.csv"), rows)
        print(
            file,
            ch,
            [round(x["mean_l2"], 5) for x in rows if x["channel"] == ch],
            flush=True,
        )
    return rows


def summarize(out, rows):
    summary = []
    base = {
        row["mode"]: row
        for row in table(EX / "power_domain/results/summary_exact.csv")
        if row["station"] == "AAVS2-tail"
    }
    for k in [0, *COUNTS]:
        for name in METHODS if k else ("full",):
            group = [x for x in rows if x["fields"] == k and x["method"] == name]
            if [x["channel"] for x in group] != list(range(32)):
                raise ValueError("incomplete or unordered channel table")

            def values(key):
                return np.array([float(x[key]) for x in group])

            if name == "original" and k in (4, 8):
                np.testing.assert_allclose(
                    np.median(values("mean_l2")),
                    float(base[f"gauss5_z{k}"]["rel_map_l2"]),
                    atol=1e-8,
                    rtol=0,
                )
            origin = np.array(
                [
                    x["mean_l2"]
                    for x in rows
                    if x["fields"] == k and x["method"] == "original"
                ]
            )
            summary.append(
                dict(
                    fields=k,
                    method=name,
                    **{
                        p + "_median": np.median(values(p + "_l2"))
                        for p in ("xx", "yy", "mean")
                    },
                    mean_max=values("mean_l2").max(),
                    lower_than_original=int(sum(values("mean_l2") < origin))
                    if k
                    else "",
                    **{
                        p + "_hits": int(sum(values(p + "_deg") < 3))
                        for p in ("xx", "yy", "mean")
                    },
                    normalized_weight_l2=np.median(values("normalized_weight_l2")),
                    short_x=np.median(values("short_x")),
                    noise_x=np.median(values("noise_x")),
                    at_limit=sum(values("steps") == 150)
                    if name in ("absolute", "relative")
                    else "",
                )
            )
    save_csv(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    channels(args.inputs, args.out, pilot=True)
    summarize(args.out, channels(args.inputs, args.out))
