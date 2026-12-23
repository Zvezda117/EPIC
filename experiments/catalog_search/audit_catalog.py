"""Check candidate accounting, then independently form the five-source example."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sky_validation"))
from acquire import sha
from sky import aav_input, separation, targets, vectors


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def counts(out):
    with (out / "catalog.json").open() as f:
        meta = json.load(f)
    for where, section in [(out, "outputs"), (HERE, "sources")]:
        for fn, digest in meta[section].items():
            if sha(where / fn) != digest:
                raise ValueError(f"changed {fn}")

    def group(r):
        return r["snapshot"], r["weight"], r["score"]

    peaks = rows(out / "catalog_peaks.csv")
    truth = rows(out / "catalog_truth.csv")
    slots = {(*group(r), r["scene"], r["rank"]): r for r in peaks}
    if (len(slots), len(peaks), len(truth)) != (19500, 19500, 9600):
        raise ValueError("incomplete trial table")
    for t in truth:
        if int(t["rank"]) == 0:
            continue
        r = slots[(*group(t), t["scene"], t["rank"])]
        d = separation([float(t["l"]), float(t["m"])], [float(r["l"]), float(r["m"])])
        if d >= 1.5 or abs(d - float(t["offset"])) > 1e-9 or r["source"] != t["source"]:
            raise ValueError("source match", t)
    summary = rows(out / "catalog_summary.csv")
    for r in summary:
        k = int(r["k"])
        included = [
            p
            for p in peaks
            if group(r) == group(p) and p["scene"] != "-1" and int(p["rank"]) <= k
        ]
        n = sum(int(s["eligible"]) for s in truth if group(s) == group(r))
        new = sum(int(p["eligible"]) for p in included)
        same = sum(int(p["source"]) >= 0 for p in included) - new
        repeat = sum(
            int(p["source"]) == -1 and 0 < int(p["baseline_rank"]) <= k
            for p in included
        )
        np.testing.assert_array_equal(
            [n, new, same, repeat, len(included) - new - same - repeat],
            [
                int(r[key])
                for key in ("eligible", "recovered", "coincident", "recurrent", "other")
            ],
        )
        np.testing.assert_allclose(new / n, float(r["rate"]), rtol=0, atol=1e-14)
    print(
        "Checked",
        len(summary),
        "summaries,",
        len(peaks),
        "slots and",
        len(truth),
        "source-method pairs.",
    )


def check_example(out, root):
    xyz, _, t, v, _ = aav_input(root / "sky")
    with np.load(out / "catalog_example.npz") as a:

        def steer(p):
            return np.exp(2j * np.pi * ((vectors(p) - [0, 0, 1]) @ xyz.T))

        field = steer(a["lm"])
        source = steer(a["source"]).conj()
        sun = steer(targets(t)[0])
        sid = int(a["scene"])
        power = a["levels"] * a["scale"]
        e, n = np.where(xyz[:, :2] >= 0, 1, -1).T
        z = np.column_stack([np.ones(len(xyz)), e, n, e * n])
        w = (z * [0.75, -0.25, -0.25, -0.25]) @ z.T
        image = np.zeros((2, len(field)))
        denom = 0
        for hand in range(2):
            x = v[:, :, hand].astype(complex)
            valid = np.any(x != 0, axis=0)
            num = valid.sum()
            m = num * (num - 1)
            denom += m
            g = np.random.default_rng([20261224, 1, hand + 3]).standard_normal(
                (len(x), 64, 5, 2)
            )
            s = (g[:, sid, :, 0] + 1j * g[:, sid, :, 1]) / np.sqrt(2)
            y = x + ((s * np.sqrt(power)) @ source) * valid
            alpha = max(
                0.0, np.mean(abs(y @ sun) ** 2 - np.sum(abs(y) ** 2, axis=1)) / m
            )
            b = valid * sun.conj()
            c = y.T @ y.conj() / len(y) - alpha * np.outer(b, b.conj())
            np.fill_diagonal(c, 0)
            for i, mat in enumerate((c, c * w * m / (valid.astype(float) @ w @ valid))):
                image[i] += np.einsum("ij,ij->i", field @ mat, field.conj()).real
        image /= denom
        errors = np.linalg.norm(image - a["image"], axis=1) / np.linalg.norm(
            a["image"], axis=1
        )
        if not np.all(errors < 1.0e-11):
            raise ValueError("direct voltage replay", errors)
        print("AAVS2 scene", sid, "direct voltage relative L2", errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path)
    p = parser.parse_args()
    counts(p.out)
    if p.root:
        check_example(p.out, p.root)
