"""Compare post-subtraction physical baseline weights and predicted background gaps.

Run on CPU, from a sibling directory of sky/ and inputs/, or from
EPIC/experiments/power_domain/. Input data and output paths may be overridden.
"""

from pathlib import Path
import argparse
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
IN_TREE = (HERE.parent / "sunbeam/weight_study.py").is_file()
REPO = HERE.parents[1] if IN_TREE else HERE.parents[1] / "EPIC"
SUNBEAM = REPO / "experiments/sunbeam"
sys.path.insert(0, str(SUNBEAM))
from weight_study import input_sets, prepare
from sky import (
    exact_field,
    project,
    targets,
    save_csv,
    separation,
    eda_input,
    aav_input,
)
from wide import cen, off_plane, transferred, CAP
from survey import positions
from physical_weights import geometry_weights

LEVELS = np.array(
    [
        0.004,
        0.005,
        0.006,
        0.007,
        0.008,
        0.01,
        0.0125,
        0.015,
        0.02,
        0.025,
        0.03,
        0.04,
        0.05,
        0.06,
        0.08,
    ]
)


def datasets(data):
    xyz, r, t, _ = eda_input(data / "sky")
    yield "EDA2", 191, t, xyz, None, r[:2]
    xyz, _, t, v, _ = aav_input(data / "sky")
    yield "AAVS2", 16, t, xyz, v, None
    del v
    for item in input_sets(data):
        if item[0] != "AAVS2-tail":
            break
        yield item


def weighted_quantile(a, weight, q):
    idx = a.argsort()
    cdf = np.cumsum(weight[idx])
    return a[idx[np.searchsorted(cdf, np.asarray(q) * cdf[-1])]]


def study(data, out, style):
    out.mkdir(exist_ok=True, parents=True)
    rows, pred = [], []
    lm0 = np.load(data / "sky/AAVS2-55-256.npz")["lm"]
    first = True
    for name, ch, t, xyz, v, cov in datasets(data):
        if first or previous != t:
            previous = t
            first = False
            lm = lm0[off_plane(lm0, positions(lm0, t).galactic.b.deg, targets(t)[0])]
            off = separation(lm, cen(t))
            near = off < 3
            za = separation(lm, [0, 0])
        r, active, sun, _ = prepare(xyz, v, cov, t)
        n = active.sum(0)
        m = n * (n - 1)
        p0 = (sun / m).mean()
        norm = p0 * m.mean()
        field = (
            exact_field(xyz, lm)
            if style == "exact"
            else transferred(xyz, 55, budget=CAP).response(lm)
        )
        d2 = np.sum((xyz[:, None] - xyz[None, :]) ** 2, axis=-1)
        close = d2 < 2.5**2
        source_maps = {}
        reference = {}
        newrows = []
        for mode, sigma, rank, w, full in geometry_weights(xyz):
            sw = (active * (w @ active)).sum(0)
            if np.min(sw) <= 0:
                raise ValueError(mode)
            noise = np.sqrt(m * (active * ((w * w) @ active)).sum(0)) / sw
            short = (active * ((w * close) @ active)).sum(0) / sw
            im = np.column_stack(
                [project(field, (mat * w)[None])[:, 0] for mat in r]
            ) * (m / sw)
            source_maps[mode] = im.mean(1) / norm
            if rank == 0:
                reference[sigma] = im
            for i, hand in enumerate(("XX", "YY", "mean")):
                score = im[:, i] / sun[i] if i < 2 else source_maps[mode]
                j = score.argmax()
                target = score[near].max()
                other = score[~near].max()
                loss = negative = map_err = ""
                if full is not None:
                    loss = np.linalg.norm(w - full) / np.linalg.norm(full)
                    negative = (w < 0).sum() / (len(w) * (len(w) - 1))
                    xref = (
                        reference[sigma][:, i] / sun[i]
                        if i < 2
                        else reference[sigma].mean(1) / norm
                    )
                    map_err = np.linalg.norm(score - xref) / np.linalg.norm(xref)
                newrows.append(
                    dict(
                        station=name,
                        ch=ch,
                        mode=mode,
                        sigma=sigma,
                        rank=rank,
                        hand=hand,
                        eligible=len(lm),
                        within3=int(near[j]),
                        offset=off[j],
                        za=za[j],
                        peak_l=lm[j, 0],
                        peak_m=lm[j, 1],
                        target=target,
                        rival=other,
                        margin=target - other,
                        noise_ratio=noise[i] if i < 2 else "",
                        short_fraction=short[i] if i < 2 else "",
                        rel_weight_l2=loss,
                        negative=negative,
                        rel_map_l2=map_err,
                        p0=p0,
                    )
                )
        # For all methods pool the 3 degree exclusions around all zero-injection maxima.
        keep = np.ones(len(lm), bool)
        for z in source_maps.values():
            keep &= separation(lm, lm[z.argmax()]) >= 3
        area = 1 / np.sqrt(1 - (lm[keep] ** 2).sum(1))
        for mode, z in source_maps.items():
            gap = z.max() - z[keep]
            q = weighted_quantile(gap, area, [0.1, 0.5, 0.9])
            rates = np.average(gap[:, None] < LEVELS, weights=area, axis=0)
            pred.append(
                dict(
                    station=name,
                    ch=ch,
                    mode=mode,
                    eligible=keep.sum(),
                    peak=z.max(),
                    g10=q[0],
                    g50=q[1],
                    g90=q[2],
                    mean_tail_grid=rates[:12].mean(),
                    **{f"f{f:g}": x for f, x in zip(LEVELS, rates)},
                )
            )
        rows.extend(newrows)
        save_csv(out / f"physical_{style}.csv", rows)
        save_csv(out / f"predicted_{style}.csv", pred)
        print(
            name,
            ch,
            [
                (x["mode"], x["within3"], round(x["margin"] * 100, 4))
                for x in newrows
                if x["hand"] == "XX"
            ],
            flush=True,
        )
        if name != "AAVS2-tail":
            for x in pred[-len(source_maps) :]:
                print(
                    x["mode"],
                    "G50",
                    round(x["g50"], 6),
                    "R0.5/1/4/5",
                    *[round(x[f"f{f:g}"], 4) for f in (0.005, 0.01, 0.04, 0.05)],
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", type=Path, default=REPO.parent / "epic-data")
    ap.add_argument(
        "out", nargs="?", type=Path, default=HERE / "results" if IN_TREE else HERE
    )
    ap.add_argument("--style", choices=("exact", "bounded"), default="exact")
    args = ap.parse_args()
    study(args.data, args.out, args.style)
    from physical_summary import summarize

    summarize(args.out, args.style)
