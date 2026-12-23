"""Estimate an apparent solar amplitude from one voltage beam and verify a misplaced control."""

from pathlib import Path
import argparse, json
import numpy as np
from acquire import sha
from eda import recorded
from sky import (
    HERE,
    exact_field,
    targets,
    vectors,
    en,
    C,
    save_csv,
    eda_input,
    aav_input,
)
from wide import transferred, CAP
from wide_study import search_station
from imaging import configure, padded


def beam_scale(v, a):
    beam = np.zeros(2)
    autos = np.zeros(v.shape[1:])
    for start in range(0, len(v), 4096):
        x = v[start : start + 4096].astype(complex)
        autos += (np.abs(x) ** 2).sum(0)
        beam += (np.abs(np.einsum("tnp,n->tp", x, a)) ** 2).sum(0)
    valid = autos > 0
    n = valid.sum(0)
    if np.any(n < 2):
        raise ValueError("need at least two active antennas per hand")
    return (beam - autos.sum(0)) / (len(v) * n * (n - 1)), valid


def run(root, device):
    from bounded_cuda import CudaImager

    configure(device)
    rows = []

    def measure(name, ch, t, xyz, v, image, find):
        sun = targets(t)[0]
        vec = vectors(sun)
        east = np.array([1.0, 0.0, 0.0]) - vec * vec[0]
        th = np.deg2rad(10)
        shifted = (vec * np.cos(th) + east * np.sin(th) / np.linalg.norm(east))[:2]
        a = exact_field(xyz, np.array([sun, shifted]))
        alpha, valid = beam_scale(v, a[0])
        job = CudaImager(padded(transferred(xyz, 55, budget=CAP), 256), device)
        for mode, b in zip(("beam", "east10"), a):
            signals = valid * np.sqrt(np.maximum(alpha, 0)) * b[:, None].conj()
            psf = job.image(signals[None])[:, :2]
            residual = image[:, :2].astype(float) - psf
            for r in find(residual, mode, ch):
                rows.append(dict(r, alpha_x=alpha[0], alpha_y=alpha[1]))

    for name in ("EDA2", "AAVS2"):
        if name == "EDA2":
            xyz, _, t, g = eda_input(root)
            v, tt = recorded(root)
            assert t == tt
            np.multiply(v, g, out=v)
        else:
            xyz, _, t, v, _ = aav_input(root)
        with np.load(root / f"{name}-55-256.npz") as imgs:
            lm = imgs["lm"]
            measure(
                name,
                191 if name == "EDA2" else 16,
                t,
                xyz,
                v,
                imgs["bounded21"],
                search_station(lm, t, name),
            )
        del v
    path = root.parent / "inputs/aavs2-tail.npz"
    if (
        sha(path)
        != json.loads((HERE.parent / "bounded_window/results/run.json").read_text())[
            "inputs"
        ]["AAVS2-tail"]["input_sha256"]
    ):
        raise ValueError("tail input mismatch")
    with np.load(path) as ar:
        enu, hz, v = ar["enu_m"], ar["freq_hz"], ar["voltage"]
    t = (
        json.loads((HERE.parent / "bounded_window/results/reference.json").read_text())[
            "start_unix"
        ]
        + (4100 * 32 + (4092 * 32 - 1) / 2) * 1.08e-6
    )
    find = search_station(lm, t, "AAVS2-tail")
    imgs = np.load(root / "tail-55.npy", mmap_mode="r")
    for ch, f in enumerate(hz):
        measure(
            "AAVS2-tail", ch, t, (enu - enu.mean(0)) * f / C, v[:, ch], imgs[ch], find
        )
    save_csv(root / "voltage_control.csv", rows)
    for s in ("AAVS2", "EDA2", "AAVS2-tail"):
        for k in ("beam", "east10"):
            print(
                s,
                k,
                [
                    sum(
                        r["within3"]
                        for r in rows
                        if r["station"] == s and r["method"] == k and r["hand"] == h
                    )
                    for h in ("XX", "YY", "mean")
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.root, a.device)
