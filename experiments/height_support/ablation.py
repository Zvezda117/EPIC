"""FP64 readout ablation for EPIC research/ascend-910c-power 42ecc65.

EPIC_DATA locates the replay inputs. EPIC_ASCEND24 points to the 42ecc65 archive.
"""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(key, "3")
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
IN_REPO = HERE.parent.name == "experiments"
default_root = HERE.parents[1] if IN_REPO else HERE.parent.parent / "EPIC"
EPIC = Path(os.environ.get("EPIC_ROOT", default_root)).expanduser().resolve()
DATA = (
    Path(os.environ.get("EPIC_DATA", EPIC.parent / "epic-data")).expanduser().resolve()
)
ASC = Path(os.environ.get("EPIC_ASCEND24", DATA / "ascend24")).expanduser().resolve()
RESULTS = HERE / "results"
sys.path[:0] = [
    str(EPIC / "experiments" / p)
    for p in ["sky_validation", "power_domain", "power_domain/eda23"]
] + [str(ASC / "experiments/ascend_power")]
import oracle as ref
from sky import targets, C
from wide import CAP, transferred
from field_kernel import directions, exact_field
from physical_weights import highpass
from eda23 import after_sun

SIG = (1.25, 2.5, 5, 10)
R = np.sin(np.deg2rad(55))
PI2 = 2 * np.pi


def iterate(names):
    if "eda23" in names:
        with np.load(DATA / "independent-search/eda23.npz") as d:
            yield "eda23", d["xyz"], d["valid"].T, after_sun(d)[0]["cov"]
    first = json.loads((DATA / "inputs/reference.json").read_text())["start_unix"]
    for start, file in [(0, "aavs2-all-32"), (4100, "aavs2-tail")]:
        chans = [
            (n, int(n[4:]) if start else 16)
            for n in names
            if n.startswith("tail" if start else "first")
        ]
        if not chans:
            continue
        with np.load(DATA / "inputs" / f"{file}.npz") as a:
            x = a["enu_m"]
            freq = a["freq_hz"]
            v = a["voltage"]
        utc = first + (start * 32 + (len(v) * 32 - 1) / 2) * 1.08e-6
        sun = targets(utc)[0]
        for name, ch in chans:
            xyz = (x - x.mean(0)) * freq[ch] / C
            y = v[:, ch].astype(complex)
            good = np.any(y != 0, axis=0)
            n = good.sum(0)
            b = exact_field(xyz, sun[None])[0]
            alpha = (
                np.mean(abs(np.einsum("tnk,n->tk", y, b)) ** 2, 0)
                - np.sum(abs(y) ** 2, (0, 1)) / len(y)
            ) / (n * (n - 1))
            model = b.conj()[:, None] * good * np.sqrt(alpha)
            cov = np.stack(
                [
                    z.T @ z.conj() / len(y) - np.outer(m, m.conj())
                    for z, m in zip(y.transpose(2, 0, 1), model.T)
                ]
            )
            yield name, xyz, good, cov
        del v


def power(f, c):
    return np.einsum("ij,ij->i", f @ c, f.conj()).real


def moments(f, r, z):
    h = np.subtract.outer(z, z)
    return np.array(
        [
            [power(f, c * t).reshape(128, 128) for c in r]
            for t in (1, PI2 * 1j * h, h * h)
        ]
    )


def direction(q):
    return np.sqrt(np.maximum(1 - np.sum(q * q, 1), 0)) - 1


def axis(step):
    q = np.fft.fftfreq(128) / step
    return np.stack(np.meshgrid(q, q), -1).reshape(-1, 2)


def coherent(f, x, q):
    # scalar slope of phase error versus antenna height, in radians/(2πλ)
    z = x[:, 2] - x[:, 2].mean()
    b = f * np.exp(-2j * np.pi * np.column_stack((q, direction(q))) @ x.T)
    p = np.mean(abs(b) ** 2, 1)
    return ((b @ z) * b.mean(1).conj()).imag / (2 * np.pi * (z @ z) * p)


def low(m, step, idx, s, d, D):
    u, h, j = m
    data = [u, h, D * h, j, D * j, D * D * j]
    p, ph, dh, pj, dj, ddj = ref.smooth(np.stack(data), step, 256, idx, s).T
    first = p + d * ph - dh
    vert = first - 0.5 * pj / s**2
    quad = vert - 2 * np.pi**2 * (d**2 * pj - 2 * d * dj + ddj)
    return np.array([first, vert, quad])


def assess(name, x, good, r, extra=True):
    for a in r:
        np.fill_diagonal(a, 0)
    z = x[:, 2]
    ap = transferred(x, 55, budget=CAP)
    step = ap.spacing
    lm, idx = directions(256, step, 55)
    d = direction(lm)
    q = axis(step)
    D = direction(q).reshape(128, 128)
    outside = (np.sum(q * q, 1) > R * R + 1e-12).reshape(128, 128)
    a = ref.periodic(ap)
    u = ap.response(lm)
    gain = (abs(u) ** 2).mean(1)
    m0 = moments(a, r, z) / (abs(a) ** 2).mean(1).reshape(128, 128).clip(min=1e-6)
    qshift = coherent(a, x, q).reshape(128, 128)
    pshift = coherent(u, x, lm)
    del a
    if extra:
        fc = np.exp(2j * np.pi * np.column_stack((q, D.ravel())) @ x.T)
        ideal = moments(fc, r, z)
        del fc
    e = exact_field(x, lm)
    raw = np.array([power(u, c) for c in r])
    true_raw = np.array([power(e, c) for c in r])
    rows = []
    for s in SIG:
        w = highpass(x, s)
        n = good.sum(0)
        weights = n * (n - 1) / (good * (w @ good)).sum(0) / 2
        c = np.tensordot(weights, r, axes=1)
        target = power(e, c * w)
        matched = power(u, c * w)
        norm = np.linalg.norm(target)
        mask = np.sum(lm * lm, 1) > np.sin(np.deg2rad(45)) ** 2

        def write(mode, y):
            rows.append(
                dict(
                    name=name,
                    sigma=s,
                    mode=mode,
                    exact=np.linalg.norm(y - target) / norm,
                    kernel=np.linalg.norm(y - matched) / np.linalg.norm(matched),
                    edge=np.linalg.norm((y - target)[mask])
                    / np.linalg.norm(target[mask]),
                    inner=np.linalg.norm((y - target)[~mask])
                    / np.linalg.norm(target[~mask]),
                )
            )

        write("matched", matched)
        m = np.einsum("i,jikl->jkl", weights, m0)
        top = weights @ raw
        base = top - gain * low(m, step, idx, s, d, D)
        for k, y in zip(["first", "vertical", "second"], base):
            write(k, y)
        for k, dp, dq in [
            ("inside", pshift, qshift * (~outside)),
            ("both", pshift, qshift),
            ("outer", 0, qshift * outside),
            ("target", pshift, 0),
        ]:
            write(k, top - gain * low(m, step, idx, s, d + dp, D + dq)[2])
        if extra:
            im = np.einsum("i,jikl->jkl", weights, ideal)
            exacttop = weights @ true_raw
            best = exacttop - low(im, step, idx, s, d, D)
            for k, y in zip(["ideal1", "idealV", "ideal2"], best):
                write(k, y)
            # Additive decomposition of second-order error relative to the true weighted target.
            ideal_low = exacttop - best[2]
            effects = {
                "ideal": best[2] - target,
                "aperture": top - exacttop,
                "gain": (1 - gain) * ideal_low,
            }
            for k, part in [("q_in", ~outside), ("q_out", outside)]:
                effects[k] = -gain * low((m - im) * part, step, idx, s, d, D)[2]
            total = base[2] - target
            assert np.linalg.norm(sum(effects.values()) - total) < 1e-11 * norm
            for k, v in effects.items():
                write(k + "_removed", base[2] - v)
                rows[-1].update(
                    effect=np.linalg.norm(v) / norm,
                    signed=(v @ total) / (total @ total),
                )
        print(
            name,
            s,
            " ".join(
                f"{a['mode']}:{a['exact']*1e4:.3f}" for a in rows if a["sigma"] == s
            ),
            flush=True,
        )
    return rows


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=dict.fromkeys(k for r in rows for k in r), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    names = (
        ["first", "eda23", "tail12"]
        if not args.all
        else [f"tail{i:02}" for i in range(32)]
    )
    rows = []
    for xyz in iterate(names):
        rows.extend(assess(*xyz, extra=not args.all))
        save("ablation.csv" if not args.all else "full.csv", rows)
