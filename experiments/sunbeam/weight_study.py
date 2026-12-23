"""FP64 offline evaluation on the frozen sky mask. Does not require a GPU.
Default evaluates both hands of EDA2, AAVS2 pilot and 32 AAVS2 tail channels.
Use positional arguments DATA_ROOT RESULTS_DIR for alternative locations.
"""

import numpy as np
import json
from edge_scan import (
    DATA,
    OUT,
    SKY,
    C,
    cpu_paths,
    targets,
    exact_field,
    project,
    separation,
    save_csv,
    positions,
    sha,
)
from sky import eda_input, aav_input
from wide import cen, off_plane, transferred, CAP
from beam_weights import coefficients, dense_weights, normalization, MODES, CONTROL


def input_sets(data=DATA):
    p = data / "inputs/aavs2-tail.npz"
    inputs = SKY.parent / "bounded_window/results"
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
    for ch, f in enumerate(hz):
        xyz = (enu - enu.mean(0)) * f / C
        yield "AAVS2-tail", ch, t, xyz, v[:, ch], None
    del v
    xyz, _, t, v, _ = aav_input(data / "sky")
    yield "AAVS2", 16, t, xyz, v, None
    xyz, r, t, _ = eda_input(data / "sky")
    # Publisher-provided XX, YY for the independent EDA2 check.
    yield "EDA2", 191, t, xyz, None, r[:2]


def prepare(xyz, v, cov, t):
    sun = targets(t)[0]
    b = exact_field(xyz, sun[None])[0].conj()
    if v is not None:
        x, y = v.astype(complex).transpose(2, 0, 1)
    if cov is None:
        if v is None:
            raise ValueError("voltages or covariance required")
        cov = np.stack([z.T @ z.conj() / len(z) for z in (x, y)])
    active = np.diagonal(cov, axis1=1, axis2=2).real.T > 0
    xmodel = b[:, None] * active
    n = active.sum(0)
    p = n * (n - 1)
    if v is None:
        alpha = np.array([((b.conj() @ r @ b) - np.trace(r)).real for r in cov]) / p
    else:
        alpha = (
            np.array(
                [
                    ((abs(z @ b.conj()) ** 2).mean() - (abs(z) ** 2).sum() / len(z))
                    for z in (x, y)
                ]
            )
            / p
        )
    if not np.all(alpha > 0):
        raise ValueError("expected detected Sun")
    xmodel *= np.sqrt(alpha)
    residual = cov - np.array([np.outer(x, x.conj()) for x in xmodel.T])
    return residual, active, p * alpha, xmodel


def study(data=DATA, out=OUT):
    lm0 = np.load(data / "sky/AAVS2-55-256.npz")["lm"]
    oldtime = None
    result = []
    for name, ch, t, xyz, v, cov in input_sets(data):
        if oldtime != t:
            oldtime = t
            mask = off_plane(lm0, positions(lm0, t).galactic.b.deg, targets(t)[0])
            lm = lm0[mask]
            offset = separation(lm, cen(t))
            near = offset < 3
            z = separation(lm, [0, 0])
        residual, active, sun, _ = prepare(xyz, v, cov, t)
        ap = transferred(xyz, 55, budget=CAP)
        field = ap.response(lm)
        methods = (*MODES, CONTROL)
        noise, norms, cubes = [], [], []
        for mode in methods:
            w = dense_weights(xyz, mode)
            n = active.sum(0)
            count = n * (n - 1)
            sw = np.sum(active * (w @ active), axis=0)
            sw2 = np.sum(active * ((w**2) @ active), axis=0)
            scale = count / sw
            if mode != CONTROL:
                c, signs = coefficients(xyz, mode)
                prod = (c.T * signs) @ c
                np.fill_diagonal(prod, 0)
                np.testing.assert_allclose(prod, w, atol=2e-14, rtol=2e-14)
                np.testing.assert_allclose(
                    normalization(c, signs, active), scale, rtol=2e-14
                )
            noise.append(np.sqrt(count * sw2) / sw)
            norms.append(scale)
            # Full covariance is used only to evaluate candidate methods offline.
            cubes.extend([r * w * s for r, s in zip(residual, scale)])
        matrices = np.array(cubes)
        # One CPU block at a time. All hands use the same geometric responses.
        vals = np.array([project(field, r[None])[:, 0] for r in matrices])
        maps = vals.reshape((len(methods), 2, -1))
        entries = []
        for k, mode in enumerate(methods):
            for hand, idx in (("XX", 0), ("YY", 1), ("mean", 2)):
                if idx == 2:
                    score = maps[k].mean(0)
                    ref = sun.mean()
                else:
                    score = maps[k, idx]
                    ref = sun[idx]
                i = np.argmax(score)
                j = np.argmax(np.where(near, score, -np.inf))
                h = np.argmax(np.where(~near, score, -np.inf))
                verify = exact_field(xyz, lm[[i, j, h]])
                mats = matrices[2 * k : 2 * k + 2]
                oracle = np.array([project(verify, r[None])[:, 0] for r in mats])
                errs = (oracle.mean(0) if idx == 2 else oracle[idx]) - score[[i, j, h]]
                entries.append(
                    dict(
                        station=name,
                        ch=ch,
                        hand=hand,
                        mode=mode,
                        eligible=len(lm),
                        within3=int(near[i]),
                        offset_deg=offset[i],
                        za_deg=z[i],
                        peak_l=lm[i, 0],
                        peak_m=lm[i, 1],
                        target=score[j] / ref,
                        rival=score[h] / ref,
                        margin=(score[j] - score[h]) / ref,
                        rival_za=z[h],
                        max_error_at_peaks=max(abs(errs)) / ref,
                        white_noise_ratio="" if idx == 2 else noise[k][idx],
                        weight_factor="" if idx == 2 else norms[k][idx],
                    )
                )
        result.extend(entries)
        save_csv(out / "weights.csv", result)
        print(
            name,
            ch,
            "XX YY mean",
            *(
                mode
                + ":"
                + "".join(str(x["within3"]) for x in entries if x["mode"] == mode)
                for mode in methods
            ),
            flush=True
        )
    for mode in methods:
        print(mode)
        for hand in ("XX", "YY", "mean"):
            s = [
                x
                for x in result
                if x["station"] == "AAVS2-tail"
                and x["mode"] == mode
                and x["hand"] == hand
            ]
            print(
                hand,
                sum(x["within3"] for x in s),
                np.round(np.percentile([x["margin"] for x in s], [0, 50, 100]), 7),
                "noise",
                s[16]["white_noise_ratio"],
            )


if __name__ == "__main__":
    study(*cpu_paths())
