"""Verify stored NPU results against the independent model and public references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from compensation import correction
from models import DIRECTIONS, FIELDS, PLANES, GRIDS, model_images, relative, save_csv
from study import check_file, records, summarize

METHODS = ("fx", *GRIDS, "cubic64_corrected")


def load_run(path, source):
    meta = json.loads((path / "run.json").read_text())
    check_file(source, meta["sha256"])
    if meta["fft"] != "asdsip" or meta["hf32"] or not meta["device"].startswith("npu"):
        raise ValueError("expected a native NPU measurement")
    for name, expected in meta["source_sha256"].items():
        here = Path(__file__).resolve()
        src = (
            here.with_name(name)
            if name in ("replay.py", "models.py")
            else here.parents[3] / "src/ascend" / name
        )
        check_file(src, expected)
    for item in meta["cases"]:
        check_file(path / item["output"], item["output_sha256"])
    return meta


def evaluate(file, station, ch, hz, frames, images, bench):
    directions = DIRECTIONS[FIELDS[25]] if bench else DIRECTIONS
    with np.load(file) as z:
        np.testing.assert_array_equal(z["lm"], directions)
        np.testing.assert_equal(z["hz"].item(), hz)
        np.testing.assert_equal(z["frames"].item(), frames)
        np.testing.assert_equal(z["channel"].item(), ch)
        cols = images["ideal"].shape[1]
        layers = {k: z[k].astype(float) for k in METHODS}
    for k, got in layers.items():
        if (
            got.shape != (len(directions), 4)
            or not np.isfinite(got).all()
            or np.any(got[:, cols:])
        ):
            raise ValueError(f"bad output {file} {k}")
        if k == "fx":
            target = images["ideal"]
        elif k == "cubic64_corrected":
            factor = correction("cubic64", directions)[:, None]
            target = images["cubic64"] * factor
            np.testing.assert_allclose(
                got, layers["cubic64"] * factor, rtol=3e-7, atol=1e-9
            )
        else:
            target = images[k]
        for radius in (25,) if bench else FIELDS:
            select = slice(None) if bench else FIELDS[radius]
            for index, plane in enumerate(PLANES[:cols]):
                data = got[select, index]
                ref = images["ideal"][select, index]
                match = target[select, index]
                value = relative(data - match, match)
                if value is None or value > 4e-5:
                    raise ValueError(f"same-response error {file} {k} {plane} {value}")
                yield dict(
                    station=station,
                    ch=ch,
                    hz=hz,
                    frames=frames,
                    grid=k,
                    radius=radius,
                    plane=plane,
                    matched_l2=value,
                    max_abs_matched=abs(data - match).max(),
                    total_l2=relative(data - ref, ref),
                )


def score_timing(data, out):
    timings, quality, samples = [], [], []
    for station, lengths in (("tart", [8, 64]), ("aavs2", [8, 64, 4100])):
        source = data / "inputs" / (station + ".npz")
        with np.load(source) as z:
            enu, v, hz = (
                z["enu_m"],
                z["voltage"][:, 0].astype(complex),
                z["freq_hz"].item(),
            )
        gold = {}
        for t in lengths:
            x, y = v[:t].transpose(2, 0, 1).copy()
            pairs = [(x, x)] if station == "tart" else [(x, x), (y, y), (x, y)]
            cov = np.array([a.T @ b.conj() / t for a, b in pairs])
            gold[t] = model_images(enu, hz, cov, DIRECTIONS[FIELDS[25]])
        for rep in range(3):
            d = data / "device" / f"{station}-{rep}"
            meta = load_run(d, source)
            if (meta["warm"], meta["repeat"], meta["replicate"]) != (6, 30, rep):
                raise ValueError("unexpected measurement settings")
            if [x["frames"] for x in meta["cases"]] != lengths:
                raise ValueError("missing window")
            for case in meta["cases"]:
                t = case["frames"]
                for row in evaluate(
                    d / case["output"], station, 0, hz, t, gold[t], True
                ):
                    quality.append(dict(replicate=rep, **row))
                for k in METHODS:
                    positions = [order.index(k) for order in case["order"]]
                    np.testing.assert_array_equal(
                        np.bincount(positions), np.full(len(METHODS), 5)
                    )
                    ms = np.array(case["samples_ms"][k])
                    if len(ms) != 30 or not np.all(np.isfinite(ms) & (ms > 0)):
                        raise ValueError("invalid timings")
                    key = dict(station=station, replicate=rep, frames=t, grid=k)
                    timings.append(
                        dict(
                            **key,
                            p50_ms=np.median(ms),
                            p95_ms=np.percentile(ms, 95),
                            joint_setup_ms=case["joint_setup_ms"],
                        )
                    )
                    samples.extend(
                        dict(**key, round=i, position=p, ms=m)
                        for i, (p, m) in enumerate(zip(positions, ms))
                    )
    save_csv(out / "timings.csv", timings)
    save_csv(out / "samples.csv", samples)
    save_csv(out / "timing_quality.csv", quality)


def score_tail(data):
    path = data / "device/aavs2-tail"
    source = data / "inputs/aavs2-tail.npz"
    run = load_run(path, source)
    if run["shape"] != [4092, 32, 256, 2] or [r["ch"] for r in run["cases"]] != list(
        range(32)
    ):
        raise ValueError("incomplete adjacent window")
    with np.load(source) as z:
        v, enu, hz = z["voltage"], z["enu_m"], z["freq_hz"]
    with np.load(data / "inputs/tail-reference.npz") as z:
        cov = z["R"]
        np.testing.assert_array_equal(z["hz"], hz)
        np.testing.assert_array_equal(z["enu"], enu)
    for ch, item in enumerate(run["cases"]):
        x, y = v[:, ch].astype(complex).transpose(2, 0, 1).copy()
        rebuilt = np.array(
            [a.T @ b.conj() / len(v) for a, b in [(x, x), (y, y), (x, y)]]
        )
        np.testing.assert_allclose(rebuilt, cov[ch], rtol=1e-11, atol=1e-11)
        yield from evaluate(
            path / item["output"],
            "AAVS2-tail",
            ch,
            hz[ch],
            4092,
            model_images(enu, hz[ch], cov[ch]),
            False,
        )


def score_channel(case):
    file, station, ch, hz, frames, enu, cov = case
    return list(
        evaluate(file, station, ch, hz, frames, model_images(enu, hz, cov), False)
    )


def score_bands(archive, data, out):
    rows = []
    meta = {}
    for station, length, frames in (("TART", 513, 1024), ("AAVS2", 32, 4100)):
        directory = data / "device" / (station.lower() + "-full")
        source = data / "inputs" / (station.lower() + f"-all-{length}.npz")
        run = load_run(directory, source)
        if run["shape"][:2] != [frames, length] or [
            c["ch"] for c in run["cases"]
        ] != list(range(length)):
            raise ValueError("incomplete output")
        meta[station] = directory, run, frames
    cases = []
    for station, ch, hz, enu, _, cov, *_ in records(archive, {}):
        if station in meta:
            d, run, frames = meta[station]
            file = d / run["cases"][ch]["output"]
            cases.append((file, station, ch, hz, frames, enu, cov))
    with ProcessPoolExecutor(max_workers=6) as pool:
        for group in pool.map(score_channel, cases):
            rows.extend(group)
    rows.extend(score_tail(data))
    save_csv(out / "device_channels.csv", rows)
    save_csv(out / "device_summary.csv", summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path, help="include full-band science images")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    score_timing(args.data, args.out)
    if args.archive:
        score_bands(args.archive, args.data, args.out)
