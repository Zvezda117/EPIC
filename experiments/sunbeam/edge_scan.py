"""AAVS2 XX. CPU check at original winners, within search disk, and along a radial cut.
Use the same calibrated frames, active feeds and ephemeris as voltage_control.py.
The 55--70 deg cut is a diagnostic only. It never enters the original search.
"""

from pathlib import Path
import csv
import json
import argparse
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
# Allow a stand-alone working directory next to sky/ and inputs/ as well.
IN_TREE = (HERE.parent / "sky_validation/sky.py").is_file()
REPO = HERE.parents[1] if IN_TREE else HERE.parents[1] / "EPIC"
DATA = REPO.parent / "epic-data" if IN_TREE else HERE.parent
OUT = HERE / "results" if IN_TREE else HERE
SKY = REPO / "experiments/sky_validation"
sys.path.insert(0, str(SKY))
from sky import C, targets, exact_field, project, separation, save_csv
from wide import cen, off_plane, transferred, CAP
from survey import positions
from acquire import sha


def cpu_paths():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "data",
        nargs="?",
        type=Path,
        default=DATA,
        help="Directory containing inputs/ and sky/",
    )
    parser.add_argument(
        "out", nargs="?", type=Path, default=OUT, help="CPU results directory"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    return args.data.resolve(), args.out.resolve()


def voltage_evaluation(x, xyz, b, alpha, lm):
    """Independent exact sums from frames. x is T x valid N, b is incident field."""
    a = exact_field(xyz, lm)
    raw = (abs(x @ a.T) ** 2).mean(0) - np.vdot(x, x).real / len(x)
    solar = alpha * (abs(a @ b) ** 2 - len(b))
    return raw, solar, raw - solar


def main(data=DATA, out=OUT):
    inputs = SKY.parent / "bounded_window/results"
    p = data / "inputs/aavs2-tail.npz"
    if (
        sha(p)
        != json.loads((inputs / "run.json").read_text())["inputs"]["AAVS2-tail"][
            "input_sha256"
        ]
    ):
        raise ValueError("tail input mismatch")
    with np.load(p) as ar:
        enu, hz, v = ar["enu_m"], ar["freq_hz"], ar["voltage"]
    start = json.loads((inputs / "reference.json").read_text())["start_unix"]
    t = start + (4100 * 32 + (4092 * 32 - 1) / 2) * 1.08e-6
    with np.load(data / "sky/AAVS2-55-256.npz") as ar:
        lm = ar["lm"]
    with (SKY / "results/voltage_control.csv").open() as stream:
        control = {
            int(r["ch"]): r
            for r in csv.DictReader(stream)
            if r["station"] == "AAVS2-tail"
            and r["method"] == "beam"
            and r["hand"] == "XX"
        }
    sun, centre = targets(t)[0], cen(t)
    use = off_plane(lm, positions(lm, t).galactic.b.deg, sun)
    lm = lm[use]
    near = separation(lm, centre) < 3
    z = separation(lm, [0, 0])
    summary, cuts = [], []
    for ch in sorted(control, key=lambda i: (int(control[i]["within3"]), i)):
        f = hz[ch]
        ref = control[ch]
        old = np.array([float(ref["l"]), float(ref["m"])])
        i = np.argmin(np.linalg.norm(lm - old, axis=1))
        np.testing.assert_allclose(lm[i], old, atol=1e-14, rtol=0)
        xyz0 = (enu - enu.mean(0)) * f / C
        sample = v[:, ch, :, 0].astype(complex)
        valid = (abs(sample) ** 2).sum(0) > 0
        x = np.ascontiguousarray(sample[:, valid])
        xyz = xyz0[valid]
        n = len(xyz)
        b = exact_field(xyz, sun[None])[0].conj()
        alpha = max(
            0.0,
            ((abs(x @ b.conj()) ** 2).mean() - (abs(x) ** 2).sum() / len(x))
            / (n * (n - 1)),
        )
        np.testing.assert_allclose(alpha, float(ref["alpha_x"]), rtol=2e-12)
        norm = n * (n - 1) * alpha
        # Exact dirty residual at every one of the eligible pixels. Use CPU covariance
        # for this offline check only. Also cross-check critical pixels by frame sums.
        r = x.T @ x.conj() / len(x) - alpha * np.outer(b, b.conj())
        score = np.concatenate(
            [
                project(exact_field(xyz, block), r[None])[:, 0]
                for block in np.array_split(lm, 6)
            ]
        )
        j, k = np.argmax(score), np.argmax(np.where(near, score, -np.inf))
        h = np.argmax(np.where(~near, score, -np.inf))
        check = np.array([i, j, k, h])
        # Apply the same bounded kernel in FP64 at the four diagnostic points.
        a = transferred(xyz0, 55, budget=CAP).response(lm[check])[:, valid]
        bounded = project(a, r[None])[:, 0]
        # On failing channels the competitor equals the original winner unless
        # exact re-evaluation changes it. On others diagnose the top non-target.
        src = i if not int(ref["within3"]) else h
        direction = lm[src] / np.linalg.norm(lm[src])
        radial = np.arange(500, 701) / 10.0
        cut_lm = np.sin(np.deg2rad(radial[:, None])) * direction
        pts = np.vstack([lm[check], centre, cut_lm])
        raw, solar, residual = voltage_evaluation(x, xyz, b, alpha, pts)
        np.testing.assert_allclose(score[check], residual[:4], atol=1e-8, rtol=1e-10)
        peak = 5 + residual[5:].argmax()
        az = np.degrees(np.arctan2(*direction)) % 360
        print(
            ch,
            i == j,
            int(near[j]),
            "z,az",
            round(z[src], 2),
            round(az, 2),
            "ratio competitor/CenA grid",
            round(score[h] / score[k], 4),
            "cut max deg",
            radial[peak - 5],
            "ratio max/competitor",
            round(residual[peak] / score[h], 4),
            flush=True,
        )
        summary.append(
            dict(
                ch=ch,
                freq_hz=f,
                n=n,
                alpha=alpha,
                eligible=len(lm),
                original_within3=ref["within3"],
                exact_within3=int(near[j]),
                same_grid_peak=int(i == j),
                old_l=old[0],
                old_m=old[1],
                old_za=z[i],
                exact_l=lm[j, 0],
                exact_m=lm[j, 1],
                exact_offset=separation(lm[j], centre),
                original_pixel_raw=raw[0] / norm,
                original_pixel_solar=solar[0] / norm,
                original_pixel_exact=residual[0] / norm,
                original_pixel_bounded64=bounded[0] / norm,
                target_catalog=residual[4] / norm,
                target_grid=score[k] / norm,
                competitor_grid=score[h] / norm,
                competitor_over_target=score[h] / score[k],
                max_abs_kernel_diff_over_sun=np.max(abs(bounded - score[check])) / norm,
                cut_start_za=z[src],
                cut_az=az,
                cut_peak_za=radial[peak - 5],
                cut_peak_over_start=residual[peak] / score[src],
                cut70_over_start=residual[-1] / score[src],
                cut_peak_raw=raw[peak] / norm,
                cut_peak_solar=solar[peak] / norm,
                cut_peak=residual[peak] / norm,
            )
        )
        if not int(ref["within3"]):
            cuts.extend(
                dict(
                    ch=ch,
                    az=az,
                    za=za,
                    raw=raw[m] / norm,
                    solar=solar[m] / norm,
                    residual=residual[m] / norm,
                )
                for m, za in enumerate(radial, 5)
            )
        save_csv(out / "edge_summary.csv", sorted(summary, key=lambda row: row["ch"]))
        if len(summary) == 8:
            save_csv(out / "edge_cuts.csv", cuts)


if __name__ == "__main__":
    main(*cpu_paths())
