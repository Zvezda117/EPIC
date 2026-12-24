"""Measure LWA1 reference age and candidate load with a 20-second calibration."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from windows import (
    HERE,
    EX,
    COUNT,
    SEED,
    Field,
    digest,
    draw,
    injected,
    weights,
    exact_field,
    base_map,
)
from score import write, match, vectors, MATCH
import north
from decode_lwa import EPOCH, index

SECONDS = (*range(120, 140), 1800, 3540)
METHODS = ("uniform", "fit8")


def records(path):
    """Use only integer seconds and verify the archive identity and UTC ordering."""
    manifest = json.loads((EX / "lwa_sky/lwa_sources.json").read_text())
    for fn, times in [
        ("lwa_continuous.tbn", range(120, 132)),
        ("lwa_follow.tbn", range(132, 140)),
        ("lwa_1800.tbn", [1800]),
        ("lwa_3540.tbn", [3540]),
    ]:
        file = path / fn
        if digest(file) != manifest[fn]["sha256"]:
            raise ValueError("input mismatch", fn)
        ix = index(file)
        for sec in times:
            info, samples = north.channels(file, sec, ix=ix)
            if info["frames"] != 3125 or abs(info["utc"] - EPOCH - sec - 0.5) > 1e-4:
                raise ValueError("incorrect TBN cut")
            channels = []
            for band, x in zip(north.BANDS, samples):
                xyz = north.coords(info["enu"], info["hz"][band])
                y = north.zenith(x, xyz)
                channels.append((xyz, (y[:1562], y[1562:]), (None, None)))
            yield sec, info["utc"], channels


def upper_pairs(channel, w, band, trial=None):
    xyz, windows, _ = channel
    i, j = np.triu_indices(len(xyz), 1)
    tri = w[:, i, j]
    num = 2 + (COUNT if trial is not None else 0)
    output = np.zeros((len(w), num, len(i)), complex)
    norm = 0
    if trial is not None:
        grid, src, levels, scale, rng = trial
        steering = (
            exact_field(xyz, src.reshape(-1, 2)).conj().reshape(*levels.shape, -1)
        )
    for hand in range(2):
        for side, v in enumerate(windows):
            x = np.ascontiguousarray(v[:, :, hand], complex)
            c = x.T @ x.conj() / len(x)
            active = np.diag(c).real > 0
            if side == 0:
                mask = active
                n = int(active.sum())
                pairs = n * (n - 1)
                norm += pairs
                weight = (
                    tri * (pairs / (2 * tri[:, active[i] & active[j]].sum(1)))[:, None]
                )
            np.testing.assert_array_equal(active, mask)
            output[:, side] += weight * c[i, j]
            if side == 1 and trial is not None:
                b = steering * active * np.sqrt(levels * scale)[..., None]
                z = rng(3 + 2 * band + hand).standard_normal((len(x), *levels.shape, 2))
                wave = (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2)
                obs, _ = injected(x, c, wave, b, 4)
                output[:, 2:] += obs[:, i, j][None] * weight[:, None, :]
    return output * (2 / norm)


def project(xyz, lm, packed):
    i, j = np.triu_indices(len(xyz), 1)
    a = exact_field(xyz, lm)
    d = packed.conj().view(float).reshape(-1, 2 * len(i))
    im = np.empty((len(d), len(a)))
    for start in range(0, len(a), 192):
        part = a[start : start + 192].T.copy()
        steer = (part[i] * part[j].conj()).T.copy().view(float)
        im[:, start : start + len(steer)] = d @ steer.T
    return im.reshape(*packed.shape[:2], -1)


def build(path):
    triangles = [[], []]
    grids = {130: Field(north.targets(EPOCH + 130))}
    trials = {}
    where = {}
    for sec, utc, bands in records(path):
        if sec == 120:
            xyz = [row[0] for row in bands]
            bank = [weights(loc)[:2] for loc in xyz]
        trial = None
        if sec >= 1800:
            n = 3 if sec == 1800 else 4

            def rng(stream):
                return np.random.default_rng([SEED, n, stream])

            avoid = north.targets(utc)
            grid = grids[sec] = Field(avoid)
            src, levels = draw(avoid, COUNT, rng(0))
            base = np.mean([base_map(c, grid) for c in bands], axis=0)
            scale = grid.scale(base, rng(1))
            trial = (grid, src, levels, scale, rng)
            trials[sec] = (src, levels, scale)
        where[sec] = sum(t.shape[1] for t in triangles[0])
        for k, chan in enumerate(bands):
            np.testing.assert_array_equal(xyz[k], chan[0])
            triangles[k].append(upper_pairs(chan, bank[k], k, trial))
        print("loaded", sec, flush=True)
    # The search fields have different bright-source masks. Project once onto
    # the union of unmasked pixels while preserving each field's own ranks.
    idx = np.concatenate([g.idx for g in grids.values()])
    unique, select = np.unique(idx, return_index=True)
    lm = np.concatenate([g.lm for g in grids.values()])[select]
    all_images = 0.0
    for loc, rows in zip(xyz, triangles):
        all_images += project(loc, lm, np.concatenate(rows, axis=1)) / len(xyz)
        print("projected", flush=True)
    images = {}
    for sec in SECONDS:
        grid = grids[sec if sec >= 1800 else 130]
        pick = np.searchsorted(unique, grid.idx)
        np.testing.assert_array_equal(grid.lm, lm[pick])
        start = where[sec]
        count = 2 + COUNT if sec >= 1800 else 2
        block = all_images[:, start : start + count][:, :, pick]
        refs = {sec: block[:, 0]}
        if sec >= 1800:
            for other in (120, 1800):
                if other < sec:
                    refs[other] = all_images[:, where[other]][:, pick]
        images[sec] = block[:, 1:], refs
    return images, grids, trials


def calibrate(images, grid):
    rows = []
    group = {}
    for sec in range(120, 140):
        current, refs = images[sec]
        for mode, im in (
            ("static", current[:, 0]),
            ("diff", current[:, 0] - refs[sec]),
        ):
            for weight, img in zip(METHODS, im):
                peaks = grid.rank(img)["local"]
                for rank, p in enumerate(peaks["score"][:5], 1):
                    group.setdefault((mode, weight), []).append(p)
                    rows.append(
                        dict(
                            second=sec,
                            mode=mode,
                            weight=weight,
                            rank=rank,
                            score=p,
                            ix=peaks["ix"][rank - 1],
                        )
                    )
    cuts = {k: np.sort(values)[-21:-19].mean() for k, values in group.items()}
    for row in rows:
        cut = cuts[row["mode"], row["weight"]]
        row.update(cut=cut, selected=int(row["score"] > cut))
    for key, values in group.items():
        if sum(values > cuts[key]) != 20:
            raise ValueError("calibration tie")
    return cuts, rows


def test(sec, grid, current, refs, trial, cuts, out):
    source, levels, scale = trial
    catalogs = {}
    for ref in [0, *refs]:
        obs = current if not ref else current - refs[ref][:, None]
        for weight, maps in zip(METHODS, obs):
            peaks = [grid.rank(im)["local"] for im in maps]
            idx = np.stack([p["ix"][:5] for p in peaks])
            scores = np.stack([p["score"][:5] for p in peaks])
            catalogs[ref, weight] = (idx, scores, peaks[0]["ix"])
            if sec == 1800 and ref in (0, 1800):
                label = ("static" if not ref else "diff") + "_" + weight
                with np.load(out / "LWA1.npz") as prev:
                    np.testing.assert_array_equal(idx[1:], prev[label + "_0"][:, :5])
                    np.testing.assert_array_equal(prev["src"], source)
                    np.testing.assert_array_equal(prev["levels"], levels)
    null = grid.vec[np.concatenate([c[2] for c in catalogs.values()])]
    truth = vectors(source)
    keep = (truth @ null.T <= MATCH).all(2)
    rows, more = [], []
    for (ref, weight), (ix, scores, _) in catalogs.items():
        mode = "diff" if ref else "static"
        cut = cuts[mode, weight]
        r = match(grid.vec[ix[1:]], truth)
        passed = (scores > cut).sum(1)
        flagged = (r > 0) & (r <= passed[1:, None])
        valid = (r > 0) & keep
        tag = dict(
            second=sec,
            reference=ref,
            lag_s=sec - ref + 0.5 if ref else "",
            weight=weight,
            mode=mode,
        )
        rows.append(
            dict(
                **tag,
                scale=scale,
                eligible=keep.sum(),
                hits=valid.sum(),
                unmatched=COUNT * 5 - (r > 0).sum(),
                threshold=cut,
                null_slots=passed[0],
                flagged=passed[1:].sum(),
                flag_hits=(flagged & keep).sum(),
                flag_unmatched=passed[1:].sum() - flagged.sum()
            )
        )
        for scene in range(COUNT):
            more.append(
                dict(
                    **tag,
                    scene=scene,
                    eligible=keep[scene].sum(),
                    hits=valid[scene].sum(),
                    flagged=passed[scene + 1],
                    flag_hits=(flagged[scene] & keep[scene]).sum(),
                    flag_unmatched=passed[scene + 1] - flagged[scene].sum()
                )
            )
    return rows, more


def run(root, out, ascend):
    sys.path.insert(0, str(ascend / "experiments/ascend_rank"))
    images, grids, trials = build(root / "archive-search")
    cuts, cal = calibrate(images, grids[130])
    write(out / "calibration.csv", cal)
    total, details = [], []
    for sec in (1800, 3540):
        rows, more = test(sec, grids[sec], *images[sec], trials[sec], cuts, out)
        total.extend(rows)
        details.extend(more)
    write(out / "lags.csv", total)
    write(out / "lag_scenes.csv", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ascend", type=Path)
    args = p.parse_args()
    run(args.root, args.out, args.ascend or args.root / "ascend24")
