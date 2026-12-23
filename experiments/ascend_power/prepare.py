"""Prepare portable replay inputs from rebuilt AAVS2 and the BLINK visibility template."""

import argparse
import hashlib
import json

# ruff: noqa: E402
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / f) for f in ("sky_validation", "power_domain/eda23", "sunbeam")
]
from eda23 import after_sun
from sky import C, targets, exact_field
from wide import transferred, CAP


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def factor(data):
    # Separate columns of the two matrices into disjoint blocks. Cross hands
    # are unobserved and never used. Each parallel-hand Gram is preserved.
    cov = data["cov"]
    n = len(cov[0])
    v = np.zeros((2 * n, n, 2), complex)
    for k, (r, valid) in enumerate(zip(cov, data["valid"])):
        support = np.flatnonzero(valid)
        a = np.linalg.cholesky(r[np.ix_(support, support)])
        v[k * n : k * n + len(a), :, k][:, support] = a.T * np.sqrt(2 * n)
        np.testing.assert_allclose(
            v[:, :, k].T @ v[:, :, k].conj() / (2 * n), r, atol=2e-14
        )
    power = after_sun(data)[1]
    model = (
        exact_field(data["xyz"], data["sun"][None])[0].conj()[:, None]
        * data["valid"].T
        * np.sqrt(power)
    )
    return v.astype("c8"), model


def make(root):
    out = root / "kit" / "data"
    out.mkdir(parents=True, exist_ok=True)
    meta = {}

    def add(name, xyz, v, model, t, src):
        ap = transferred(xyz, 55, budget=CAP)
        path = out / (name + ".npz")
        np.savez(
            path,
            v=np.ascontiguousarray(v),
            xyz=xyz,
            model=model,
            t=t,
            origins=ap.origins,
            weights=ap.weights,
            spacing=ap.spacing,
            # Construct the same power window on both regular grids.
            **corrections(ap),
        )
        meta[name] = dict(
            hash=digest(path), source=src, frames=len(v), utc_unix=float(t)
        )

    with np.load(root / "eda23.npz") as d:
        v, model = factor(d)
        add(
            "eda23", d["xyz"], v, model, d["utc"], "BLINK 2023 covariance factorization"
        )
    base = root / "inputs"
    t0 = json.loads((base / "reference.json").read_text())["start_unix"]
    for file, start, channels in [
        ("aavs2-all-32", 0, [16]),
        ("aavs2-tail", 4100, range(32)),
    ]:
        path = base / (file + ".npz")
        src = digest(path)
        with np.load(path) as d:
            enu, hz, v = d["enu_m"], d["freq_hz"], d["voltage"]
        t = t0 + (start * 32 + (len(v) * 32 - 1) / 2) * 1.08e-6
        sun = targets(t)[0]
        for ch in channels:
            x = (enu - enu.mean(0)) * hz[ch] / C
            z = np.ascontiguousarray(v[:, ch])
            h = np.any(z != 0, axis=0)
            a = exact_field(x, sun[None])[0]
            y = z.astype(complex)
            n = h.sum(0)
            alpha = (
                np.mean(abs(np.einsum("tnk,n->tk", y, a)) ** 2, 0)
                - np.sum(abs(y) ** 2, (0, 1)) / len(y)
            ) / (n * (n - 1))
            if not np.all(alpha > 0):
                raise ValueError("solar amplitude")
            model = a.conj()[:, None] * h * np.sqrt(alpha)
            add(f"tail{ch:02}" if start else "first", x, z, model, t, src)
    (out / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n")


def corrections(ap):
    from field_kernel import directions

    return {
        f"inv{size}": ap.inverse(directions(size, ap.spacing, 55)[0])
        for size in [256, 512]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    make(p.parse_args().root)
