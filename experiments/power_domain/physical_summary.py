"""Read both CSVs and collect the same metrics for each method."""

import csv
import sys
from pathlib import Path
import numpy as np


def summarize(out, style):
    def read(kind):
        with (out / f"{kind}_{style}.csv").open() as f:
            return list(csv.DictReader(f))

    phy, pred = read("physical"), read("predicted")
    assert len(phy) == 34 * 12 * 3 and len(pred) == 34 * 12
    rows = []
    for name in ("EDA2", "AAVS2", "AAVS2-tail"):
        modes = list(dict.fromkeys(r["mode"] for r in phy))
        for mode in modes:

            def filterrows(table):
                return [r for r in table if r["station"] == name and r["mode"] == mode]

            q = filterrows(pred)
            data = filterrows(phy)
            x, y, z = (
                [r for r in data if r["hand"] == h] for h in ("XX", "YY", "mean")
            )
            hit = lambda table: sum(int(r["within3"]) for r in table)
            avg = lambda table, k: (
                np.mean([float(r[k]) for r in table]) if table[0][k] else ""
            )
            med = lambda table, k: (
                np.median([float(r[k]) for r in table]) if table[0][k] else ""
            )
            rows.append(
                dict(
                    station=name,
                    mode=mode,
                    num_ch=len(q),
                    XX=hit(x),
                    YY=hit(y),
                    mean=hit(z),
                    median_xx_margin=med(x, "margin"),
                    min_xx_margin=min(float(r["margin"]) for r in x),
                    eta_x=avg(x, "noise_ratio"),
                    eta_y=avg(y, "noise_ratio"),
                    rel_weight_l2=med(z, "rel_weight_l2"),
                    rel_map_l2=med(z, "rel_map_l2"),
                    short_x=avg(x, "short_fraction"),
                    g50=avg(q, "g50"),
                    R_tail_levels=avg(q, "mean_tail_grid"),
                    **{k: avg(q, k) for k in q[0] if k.startswith("f")},
                )
            )
    with (out / f"summary_{style}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            *(v if isinstance(v, str) else round(v, 6) for v in list(r.values())[:17])
        )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    where = (
        here / "results"
        if (here.parent / "sunbeam/weight_study.py").is_file()
        else here
    )
    summarize(
        Path(sys.argv[1]) if len(sys.argv) > 1 else where,
        sys.argv[2] if len(sys.argv) > 2 else "exact",
    )
