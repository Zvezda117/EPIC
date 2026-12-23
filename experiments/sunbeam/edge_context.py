"""Exact beam follow-up at the five distinct XX misses plus the fixed Cen A position.
Keep both 32-channel windows, both parallel hands and signed dirty powers. Baseline
partitions sum to the original estimator. No changes to the search or the fit.
"""

import csv
import json
import numpy as np
from edge_scan import (
    DATA,
    OUT,
    SKY,
    C,
    cpu_paths,
    targets,
    cen,
    exact_field,
    save_csv,
    positions,
    separation,
    sha,
)
from survey import templates


def main(data=DATA, out=OUT):
    inputs = SKY.parent / "bounded_window/results"
    start = json.loads((inputs / "reference.json").read_text())["start_unix"]
    manifest = json.loads((inputs / "run.json").read_text())["inputs"]
    with (out / "edge_summary.csv").open() as stream:
        misses = {
            (float(row["old_l"]), float(row["old_m"])): None
            for row in csv.DictReader(stream)
            if row["original_within3"] == "0"
        }
    points = np.array(list(misses))
    tt = start + (4100 * 32 + (4092 * 32 - 1) / 2) * 1.08e-6
    lm = np.vstack([cen(tt), points])
    coord = positions(lm, tt)
    maps = templates(data / "sky", coord)
    rows = []
    for window, datafile, offset, count in [
        ("AAVS2", "aavs2-all-32", 0, 4100),
        ("AAVS2-tail", "aavs2-tail", 4100, 4092),
    ]:
        p = data / "inputs" / (datafile + ".npz")
        if sha(p) != manifest[window]["input_sha256"]:
            raise ValueError("voltage hash")
        with np.load(p) as arc:
            enu, hz, v = arc["enu_m"], arc["freq_hz"], arc["voltage"]
        t = start + (offset * 32 + (count * 32 - 1) / 2) * 1.08e-6
        sun = targets(t)[0]
        for hand, pol in enumerate(["XX", "YY"]):
            vals = []
            for ch, f in enumerate(hz):
                sample = v[:, ch, :, hand].astype(complex)
                valid = (abs(sample) ** 2).sum(0) > 0
                x = np.ascontiguousarray(sample[:, valid])
                xyz = (enu - enu.mean(0))[valid] * f / C
                n = len(xyz)
                a = exact_field(xyz, lm)
                b = exact_field(xyz, sun[None])[0].conj()
                alpha = max(
                    0.0,
                    ((abs(x @ b.conj()) ** 2).mean() - (abs(x) ** 2).sum() / len(x))
                    / (n * (n - 1)),
                )
                norm = n * (n - 1) * alpha
                cov = x.T @ x.conj() / len(x) - alpha * np.outer(b, b.conj())
                np.fill_diagonal(cov, 0)
                lengths = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)

                def evaluate(r):
                    return np.real(((a @ r) * a.conj()).sum(axis=1)) / norm

                full = evaluate(cov)
                short = evaluate(cov * (lengths < 5))
                long = evaluate(cov * (lengths >= 5))
                np.testing.assert_allclose(short + long, full, atol=1e-12)
                vals.append(np.stack([full, short, long], axis=-1))
            vals = np.array(vals)
            for i, (l, m) in enumerate(lm):
                means = vals[:, i].mean(0)
                row = dict(
                    window=window,
                    hand=pol,
                    point=i,
                    l=l,
                    m=m,
                    az_deg=np.degrees(np.arctan2(l, m)) % 360,
                    za_deg=separation(lm[i], [0, 0]),
                    ra_deg=coord[i].ra.deg,
                    dec_deg=coord[i].dec.deg,
                    gal_b_deg=coord[i].galactic.b.deg,
                    EDA159=maps["EDA159"][i],
                    LW150=maps["LW150"][i],
                    mean_all=means[0],
                    mean_lt5=means[1],
                    mean_ge5=means[2],
                    std_all=vals[:, i, 0].std(),
                    positive_ch=int((vals[:, i, 0] > 0).sum()),
                )
                print(
                    window,
                    pol,
                    i,
                    round(row["ra_deg"], 2),
                    round(row["dec_deg"], 2),
                    np.round(means * 1000, 3),
                    int(row["EDA159"]),
                    int(row["LW150"]),
                    row["positive_ch"],
                    flush=True,
                )
                rows.append(row)
        del v
    save_csv(out / "edge_context.csv", rows)


if __name__ == "__main__":
    main(*cpu_paths())
