"""Independent checks of shipped measurements. Only NumPy is needed."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
TAGS = {
    "Ghana-Aug": "tart-all-513",
    "AAVS2": "aavs2-all-32",
    "AAVS2-tail": "aavs2-tail",
    "Ghana-May": "ghana",
    "Bangladesh": "bd-iub",
    "Mauritius": "mu-udm",
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_times(rows, count):
    groups = defaultdict(list)
    for r in rows:
        groups[r["dataset"], int(r["frames"]), r["method"], int(r["rep"])].append(r)
    methods = ("FX", "DFT", "Triton", "Torch") if count == 4 else ("FX", "DFT", "FFT")
    expected = {
        (station, t, method, rep)
        for station in ("Ghana-Aug", "AAVS2")
        for t in (8, 32, 64, 128, 256, 512, 1024, 4100)
        if station == "AAVS2" or t <= 1024
        for method in methods
        for rep in range(3)
    }
    if set(groups) != expected:
        raise ValueError("missing or unexpected latency measurement")
    for g in groups.values():
        if (
            sorted(int(a["cycle"]) for a in g) != list(range(12))
            or sorted(int(a["slot"]) for a in g)
            != sorted(list(range(count)) * (12 // count))
            or any(
                not (0 < float(a["ms"]) < np.inf and 0 <= float(a["matched"]) < 1e-4)
                for a in g
            )
        ):
            raise ValueError("missing, duplicate or inaccurate timing sample")
    return groups


def check_mixed(rows, table):
    windows = (
        "gaussian",
        "kb6_ls",
        "kb_ls",
        "square6",
        "square10",
        "square14",
        "squareKB",
    )
    expected = {
        (station, f"{w}_{mode}")
        for station in ("AAVS2", "AAVS2-tail")
        for w in windows
        for mode in ("fp32", "grid16", "fft16")
    }
    if (
        len(table) != len(expected)
        or {(r["dataset"], r["method"]) for r in table} != expected
    ):
        raise ValueError("incomplete precision summary")
    data = defaultdict(dict)
    for r in rows:
        key = r["dataset"], r["method"]
        pair = int(r["ch"]), r["plane"]
        vals = float(r["total"]), float(r["matched"])
        if (
            pair in data[key]
            or key not in expected
            or not all(0 <= x < np.inf for x in vals)
            or (key[1].endswith("_fp32") and vals[1] >= 1e-4)
        ):
            raise ValueError("unexpected precision measurement")
        data[key][pair] = vals
    planes = ("XX", "YY", "ReXY", "ImXY")
    pairs = {(ch, h) for ch in range(32) for h in planes}
    for r in table:
        d = data[r["dataset"], r["method"]]
        if d.keys() != pairs or int(r["channels"]) != 32:
            raise ValueError("incomplete precision scan")
        worst = max(d, key=lambda k: d[k][0])
        if worst != (int(r["ch"]), r["plane"]):
            raise ValueError("wrong worst precision case")
        vals = [max(d[ch, h][0] for h in planes) for ch in range(32)]
        np.testing.assert_allclose(
            [float(r[k]) for k in ("median", "p95", "worst", "matched")],
            [*np.percentile(vals, [50, 95, 100]), max(x[1] for x in d.values())],
            rtol=1e-12,
            atol=0,
        )
    return len(rows)


def verify(results, archive=None):
    meta = json.loads((results / "run.json").read_text())
    for path, sha in meta["sources"].items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"source revision differs from run: {path}")
    mixed = json.loads((results / "mixed.json").read_text())
    for path, sha in mixed["sources"].items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"source revision differs from precision scan: {path}")
    inputs = {k: meta["inputs"][k]["input_sha256"] for k in ("AAVS2", "AAVS2-tail")}
    inputs["published"] = meta["inputs"]["AAVS2"]["reference_sha256"]
    if mixed["inputs"] != inputs:
        raise ValueError("precision scan inputs differ")
    mixed_rows = check_mixed(
        read(results / "mixed.csv"), read(results / "mixed_summary.csv")
    )
    old = read(HERE.parent / "epic_widefield/results/channels.csv")
    npu = {
        (r["station"], int(r["ch"]), r["plane"]): float(r["total_l2"])
        for r in old
        if r["radius"] == "45"
        and r["grid"] == "npu"
        and r["station"] in ("TART", "AAVS2", "AAVS2-tail")
    }
    diffs = []
    channels = planes = won = 0
    gaps = []
    summary = read(results / "summary.csv")
    if len(summary) != 84 or len({(r["dataset"], r["method"]) for r in summary}) != 84:
        raise ValueError("incomplete method table")
    for station, tag in TAGS.items():
        source = meta["inputs"][station]
        if archive is not None:
            paths = {
                "input_sha256": archive / "inputs" / (tag + ".npz"),
                "images_sha256": archive / "images" / (tag + ".npy"),
                "baseline_sha256": archive
                / "baseline"
                / ("tart" if station == "Ghana-Aug" else tag)
                / "run.json",
            }
            if station == "AAVS2":
                paths["reference_sha256"] = archive / "inputs/published.npy"
            for field, p in paths.items():
                if digest(p) != source[field]:
                    raise ValueError(f"unexpected archive bytes {p}")
        dual = station.startswith("AAVS2")
        hands = ("XX", "YY", "ReXY", "ImXY") if dual else ("XX",)
        n = 32 if dual else 513
        channels += n
        data = read(results / (tag + ".csv"))
        by_key = {}
        for r in data:
            idx = (r["method"], int(r["ch"]), r["plane"])
            if (
                idx in by_key
                or r["dataset"] != station
                or not (0 <= float(r["total"]) < np.inf)
            ):
                raise ValueError("corrupt channel record")
            by_key[idx] = float(r["total"])
            if r["method"].endswith("_cuda"):
                gaps.append(float(r["matched"]))
        if len(data) != 14 * n * len(hands):
            raise ValueError("incomplete plane table")
        for r in summary:
            if r["dataset"] != station:
                continue
            vals = [max(by_key[r["method"], i, h] for h in hands) for i in range(n)]
            np.testing.assert_allclose(
                [float(r[k]) for k in ("median", "p95", "worst")],
                np.percentile(vals, [50, 95, 100]),
                rtol=1e-12,
                atol=0,
            )
        for i in range(n):
            for h in hands:
                planes += 1
                before = by_key["gaussian_cuda", i, h]
                won += int(by_key["square_cuda", i, h] < before)
                if station == "Ghana-Aug" or dual:
                    diffs.append(
                        abs(before - npu["TART" if not dual else station, i, h])
                    )
    if len(diffs) != len(npu) or not np.all(
        (0 <= np.array(gaps)) & (np.array(gaps) < 1e-4)
    ):
        raise ValueError("invalid historical comparison or implementation mismatch")
    for raw, report, k in [
        ("samples", "times", 4),
        ("resident_samples", "resident", 3),
    ]:
        groups = check_times(read(results / (raw + ".csv")), k)
        table = read(results / (report + ".csv"))
        expected = {key[:3] for key in groups}
        actual = {(r["dataset"], int(r["frames"]), r["method"]) for r in table}
        if actual != expected or len(table) != len(expected):
            raise ValueError(f"missing or duplicate latency summary in {report}")
        for r in table:
            x = [
                [
                    float(s["ms"])
                    for s in groups[r["dataset"], int(r["frames"]), r["method"], i]
                ]
                for i in range(3)
            ]
            med = np.median(x, axis=1)
            np.testing.assert_allclose(
                [np.median(med), min(med), max(med), np.percentile(x, 95)],
                [
                    float(r[k])
                    for k in ("median_ms", "min_p50", "max_p50", "pooled_p95")
                ],
                rtol=1e-12,
                atol=0,
            )
    return dict(
        mixed_rows=mixed_rows,
        channels=channels,
        compared_planes=planes,
        improved_planes=won,
        legacy_planes=len(diffs),
        max_abs_delta_vs_npu_l2=max(diffs),
        max_matched=max(gaps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(RESULTS, a.archive), indent=2))
