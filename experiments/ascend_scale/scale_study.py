"""Score weighted XX/YY and mean images, then test two readout hypotheses."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from filter_grid import Reader, phase_residual, residual_change
from scale_oracle import ANCHORS, NAMES, SCALES, ref, sha
from sky import targets, separation
from survey import positions
from wide import cen, off_plane

METHODS = ("window", "first", "vertical", "phase", "second", "plain")
HANDS = ("XX", "YY", "mean")


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def relative(y, x):
    norm = np.linalg.norm(x)
    if not np.isfinite(y).all() or not (0 < norm < np.inf):
        raise ValueError("non-finite data or zero reference")
    return np.linalg.norm(y - x) / norm


def hand(image, index):
    return image[:, index] if index < 2 else image.mean(1)


@lru_cache(maxsize=3)
def geometry(t, spacing, search):
    lm, _ = ref.directions(256, spacing, 55)
    if not search:
        return lm, None, None
    mask = off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])
    return lm, mask, separation(lm[mask], cen(t))


def evaluate(name, z, mask, offset, rows, terms):
    for s in SCALES:
        gain = z[f"gain_{s}"]
        maps = {k: z[f"{k}_{s}"] * gain for k in (*METHODS, "goal", "exact")}
        for i, label in enumerate(HANDS):
            im = {k: hand(y, i) for k, y in maps.items()}
            goal, exact = im["goal"], im["exact"]
            for method in METHODS:
                y = im[method]
                scores = dict(
                    dataset=name,
                    sigma=s,
                    method=method,
                    hand=label,
                    same_kernel=relative(y, goal),
                    exact=relative(y, exact),
                    off_kernel="",
                    off_exact="",
                    peak_deg="",
                    same_pixel="",
                )
                if mask is not None:
                    p = np.argmax(y[mask])
                    scores.update(
                        off_kernel=relative(y[mask], goal[mask]),
                        off_exact=relative(y[mask], exact[mask]),
                        peak_deg=offset[p],
                        same_pixel=int(p == np.argmax(exact[mask])),
                    )
                rows.append(scores)
            if label == "mean":
                for start in ("first", "vertical"):
                    terms.append(
                        dict(
                            dataset=name,
                            sigma=s,
                            start=start,
                            **residual_change(im[start], im["second"], goal, exact),
                        )
                    )


def geometry_stats(name, kit, z, mask, offset, rows):
    xyz = kit["xyz"]
    short = np.linalg.norm(xyz[:, None] - xyz[None], axis=2) < 2.5
    for s in SCALES:
        w = ref.highpass(xyz, s)
        exact = z[f"exact_{s}"] * z[f"gain_{s}"]
        for i, label in enumerate(HANDS):
            row = dict(
                dataset=name,
                sigma=s,
                hand=label,
                short="",
                noise="",
                peak_deg="",
                margin="",
            )
            if i < 2:
                valid = z["valid"][:, i]
                a = w * np.outer(valid, valid)
                count = valid.sum() * (valid.sum() - 1)
                row.update(
                    short=a[short].sum() / a.sum(),
                    noise=np.sqrt(count * np.sum(a**2)) / a.sum(),
                )
            if mask is not None:
                y = hand(exact, i)[mask]
                near = offset < 3
                row.update(
                    peak_deg=offset[np.argmax(y)],
                    margin=(y[near].max() - y[~near].max()) / y.max(),
                )
            rows.append(row)


def alternatives(name, kit, z, lm, rows):
    spacing = float(kit["spacing"])
    ap = ref.transferred(kit["xyz"], 55, budget=ref.CAP)
    delta, outside = phase_residual(ref.periodic(ap), kit["xyz"], spacing)
    shifts = [
        ("original", 128, 0.0),
        ("fine", 256, 0.0),
        ("outside", 128, delta * outside),
        ("inside", 128, delta * ~outside),
        ("all", 128, delta),
    ]
    if name in ANCHORS:
        shifts.append(("finer", 512, 0.0))
    for mode, side, shift in shifts:
        reader = Reader(
            z["moments"], spacing, kit["weights"], kit["inv256"], lm, side, shift
        )
        for s in SCALES:
            gain = z[f"gain_{s}"]
            goal, exact = [(z[f"{k}_{s}"] * gain).mean(1) for k in ("goal", "exact")]
            for method, y in zip(("first", "second"), reader.images(s), strict=True):
                base = z[f"{method}_{s}"]
                if mode == "original" and relative(y, base) > 1e-10:
                    raise ArithmeticError("inconsistent 128² readout")
                image = (y * gain).mean(1)
                rows.append(
                    dict(
                        dataset=name,
                        sigma=s,
                        method=method,
                        variant=mode,
                        grid=side,
                        change=relative(image, (base * gain).mean(1)),
                        same_kernel=relative(image, goal),
                        exact=relative(image, exact),
                    )
                )


def study(root, out):
    out.mkdir(parents=True, exist_ok=True)
    source = root / "scale/oracle"
    manifest = json.loads((source / "checksums.json").read_text())
    if set(manifest) != set(NAMES):
        raise ValueError("Expect 34 FP64 files")
    rows, terms, probes, stats = [], [], [], []
    for name in NAMES:
        oracle, data = source / f"{name}.npz", root / f"kit/data/{name}.npz"
        checks = manifest[name]
        if sha(oracle) != checks["result"] or sha(data) != checks["input"]:
            raise ValueError(f"Changed input or reference {name}")
        with np.load(data) as kit, np.load(oracle) as b:
            lm, mask, offset = geometry(
                float(kit["t"]), float(kit["spacing"]), name != "eda23"
            )
            z = {k: b[k] for k in b.files if k not in ("all4", "uniform", "matched")}
            evaluate(name, z, mask, offset, rows, terms)
            geometry_stats(name, kit, z, mask, offset, stats)
            alternatives(name, kit, z, lm, probes)
        print(name, flush=True)
    write(out / "accuracy.csv", rows)
    write(out / "changes.csv", terms)
    write(out / "readout.csv", probes)
    write(out / "geometry.csv", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    study(args.root, args.out)
