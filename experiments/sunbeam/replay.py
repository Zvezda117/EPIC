"""CUDA verification of spatial quadrant selection on all real-voltage cases."""

from pathlib import Path
import argparse
import numpy as np
from quad_cuda import Quadrant, transferred, configure
from weight_study import input_sets, prepare
from beam_weights import dense_weights
from imaging import data
from sky import save_csv, project, targets, separation, exact_field, directions
from survey import positions
from wide import off_plane, cen, CAP
from voltage_control import beam_scale


def run(root, out, device):
    print(configure(device), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    last = None
    for name, ch, t, xyz, v, cov in input_sets(root):
        if v is None:
            _, _, _, v, _ = data(root / "sky", name)
        residual, active, sun, _ = prepare(xyz, None if name == "EDA2" else v, cov, t)
        # The GPU path gets its amplitude exclusively from antenna voltages.
        a = exact_field(xyz, targets(t)[0][None])[0]
        alpha, valid = beam_scale(v, a)
        signals = valid * np.sqrt(alpha) * a.conj()[:, None]
        np.testing.assert_array_equal(valid, active)
        ap = transferred(xyz, 55, budget=CAP)
        job = Quadrant(ap, xyz, valid, device)
        lm = job.lm
        if last != t:
            last = t
            use = off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])
            dist = separation(lm, cen(t))
            near = dist < 3
        template = job.image(signals[None])
        actual = job.image(v)
        gpu = actual.astype(float) - template
        # Independent reference uses the physical baseline matrix, never the four FFT grids.
        n = active.sum(0)
        w = dense_weights(xyz, "quadrants")
        gain = n * (n - 1) / (active * (w @ active)).sum(0)
        weighted = residual * w * gain[:, None, None]
        f = ap.response(lm)
        ref = np.column_stack([project(f, z[None])[:, 0] for z in weighted])
        if name != "AAVS2-tail" or ch == 23:
            ideal = exact_field(xyz, lm)
            broad = np.column_stack([project(ideal, z[None])[:, 0] for z in residual])
            target = np.column_stack([project(ideal, z[None])[:, 0] for z in weighted])
            np.savez_compressed(
                out / f"{name}.npz",
                lm=lm,
                use=use,
                sun=sun,
                source=cen(t),
                idx=directions(256, ap.spacing, 55)[1],
                gpu=gpu,
                broad=broad,
                target=target,
                template=template,
            )
        for j, hand in enumerate(["XX", "YY", "mean"]):
            score = gpu[:, j] if j < 2 else gpu.mean(1)
            oracle = ref[:, j] if j < 2 else ref.mean(1)
            norm = sun[j] if j < 2 else sun.mean()
            pick = np.argmax(np.where(use, score, -np.inf))
            fp = np.argmax(np.where(use, oracle, -np.inf))
            margin = (score[use & near].max() - score[use & ~near].max()) / norm
            rows.append(
                dict(
                    station=name,
                    ch=ch,
                    hand=hand,
                    within3=int(near[pick]),
                    offset=dist[pick],
                    margin=margin,
                    peak_match=int(pick == fp),
                    rel=np.linalg.norm(score - oracle) / np.linalg.norm(oracle),
                    peak_normalized_max=np.max(abs(score - oracle)) / norm,
                    frames=len(v),
                )
            )
        print(name, ch, rows[-3]["margin"], rows[-3]["rel"], flush=True)
    save_csv(out / "gpu.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.data, args.output, args.device)
