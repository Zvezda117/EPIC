"""Score signed integrations and reconstruct every trial group from returned samples."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def rel(y, x):
    diff = np.linalg.norm(y - x)
    ref = np.linalg.norm(x)
    if not ref > 0 or not np.isfinite(diff):
        raise ValueError("non-finite or null comparison")
    return diff / ref


def summary(rows, group, seed):
    keys = {
        "times": ["dataset", "size", "n", "scales"],
        "subtract": ["dataset", "n"],
        "revisit": ["dataset", "pixels"],
    }[group]
    trials = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in keys)
        marker = (int(row["process"]), int(row["rep"]), int(row["position"]))
        if marker in trials[key] or not 0 < float(row["ms"]) < np.inf:
            raise ArithmeticError((key, marker))
        trials[key][marker] = row
    assert len(trials) == {"times": 11, "subtract": 3, "revisit": 10}[group]
    meta = []
    rngs = [np.random.default_rng(seed + i) for i in range(3)]
    for key, events in trials.items():
        if group == "times":
            modes = "fx split matrix1 matrix2 cycle1 cycle2 vertical".split()
            modes += (
                ["loop", "repeat", "fx_repeat"]
                if key[-1] == "4"
                else ["fx_single", "split_single", "cycle_single"]
            )
        elif group == "subtract":
            modes = "full_late full_early cycle_late cycle_early cycle_mixed".split()
        else:
            modes = "cache resident host".split() + (
                ["direct"] if int(key[-1]) <= 10 else []
            )
        assert len(events) == 27 * len(modes)
        cases = defaultdict(list)
        for i, rng in enumerate(rngs):
            for j in range(9):
                for pos, name in enumerate(rng.permutation(modes)):
                    row = events[i, j, pos]
                    if row["method"] != name:
                        raise ValueError((group, key, i, j, pos, row["method"], name))
                    cases[name].append(row)
        for name in modes:
            elements = cases[name]
            a = np.array([float(r["ms"]) for r in elements]).reshape(3, 9)
            med = np.median(a, axis=1)
            row = dict(zip(keys, key, strict=True))
            row.update(
                method=name,
                ms=np.median(med),
                run0=med[0],
                run1=med[1],
                run2=med[2],
                p10=np.quantile(a, 0.1),
                p90=np.quantile(a, 0.9),
            )
            for k in [
                "worst_vs_exact",
                "vs_cycle",
                "vs_late",
                "peak_error",
                "repeat_error",
            ]:
                if k in elements[0]:
                    row[k] = max(
                        (float(r[k]) for r in elements if r[k] != ""), default=""
                    )
            meta.append(row)
    return meta


def scores(root, out):
    data = []
    for name in ("first", "tail12", "eda23"):
        with np.load(root / "scale" / "oracle" / (name + ".npz")) as b:
            for stage in ("sky", "subtract"):
                path = root / "bank" / stage
                if stage == "subtract":
                    path = path / "run0"
                with np.load(path / (name + ".npz")) as a:
                    for i, s in enumerate((1.25, 2.5, 5, 10)):
                        norm = b[f"gain_{s}"]
                        for method in a.files:
                            ref = method.split("_")[-1]
                            if ref == "mixed":
                                ref = "vertical" if i == 0 else "second"
                            if ref in ("early", "late"):
                                ref = "second"
                            x = a[method][i].astype(float) * norm
                            oracle = b[f"{ref}_{s}"] * norm
                            exact = b[f"exact_{s}"] * norm
                            goal = b[f"goal_{s}"] * norm
                            for k, hand in enumerate(("XX", "YY", "mean")):
                                y, op, truth, target = [
                                    z[:, k] if k < 2 else z.mean(1)
                                    for z in (x, oracle, exact, goal)
                                ]
                                data.append(
                                    dict(
                                        stage=stage,
                                        dataset=name,
                                        method=method,
                                        sigma=s,
                                        hand=hand,
                                        matched=rel(y, op),
                                        exact=rel(y, truth),
                                        kernel=rel(y, target),
                                    )
                                )
    write(out / "accuracy.csv", data)


def verify_revisit(root):
    for name in ("tail12", "tail16"):
        with (
            np.load(root / "kit/data/rank.npz") as t,
            np.load(root / "scale/oracle" / (name + ".npz")) as ref,
        ):
            target = (ref["exact_5"] * ref["gain_5"])[t["mask"], 0]
        for i in range(3):
            with np.load(root / f"bank/revisit/run{i}" / (name + ".npz")) as q:
                ids = q["ids"]
                assert len(np.unique(ids)) == 4096
                a = target[ids]
                np.testing.assert_allclose(q["reference"], a, rtol=1e-9, atol=1e-7)
                for key in set(q.files) - {"ids", "reference"}:
                    y = q[key]
                    assert max(abs(a[: len(y)] - y)) / max(abs(a[: len(y)])) < 1e-4
                    assert np.argmax(y[:2]) == np.argmax(a[:2])


SEEDS = {"times": 231290, "subtract": 231300, "revisit": 231310}


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    base = root / "bank"
    manifest = {}
    for group, seed in SEEDS.items():
        raw = []
        for i in range(3):
            d = base / group / f"run{i}"
            info = json.loads((d / "run.json").read_text())
            assert (
                info["soc"] == "Ascend910_9362"
                and not info["hf32"]
                and info["seed"] == seed + i
            )
            raw.extend(dict(process=i, **r) for r in read(d / "samples.csv"))
        write(out / (group + "_samples.csv"), raw)
        write(out / (group + ".csv"), summary(raw, group, seed))
        print(group, len(raw))
    for folder in (*SEEDS, "sky"):
        for path in sorted((base / folder).rglob("*")):
            if path.is_file():
                manifest[str(path.relative_to(root))] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    (out / "device.json").write_text(
        json.dumps(
            dict(env=json.loads((base / "sky/run.json").read_text()), files=manifest),
            indent=2,
        )
        + "\n"
    )
    scores(root, out)
    verify_revisit(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
