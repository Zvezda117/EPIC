"""Self-contained cross-backend replay of a one-channel input directory."""

import argparse
import json
from pathlib import Path
import numpy as np

from replay import run, sha
from field_kernel import C, design, directions


def project(a, v):
    x, y = v.astype(complex).transpose(2, 0, 1)

    def pair(u, w):
        r = u.T @ w.conj() / len(v)
        np.fill_diagonal(r, 0)
        return ((a @ r) * a.conj()).sum(-1)

    xy = pair(x, y)
    return np.column_stack((pair(x, x).real, pair(y, y).real, xy.real, xy.imag))


def verify(path, output):
    with np.load(path) as s:
        size, spacing, radius = s["grid"].tolist() if "grid" in s else (64, 0.5, 45.0)
        v = s["voltage"][:, 0]
        hz = s["freq_hz"].item()
        pos = s["enu_m"]
        origin = s["origin"] if "origin" in s else pos.mean(0)
    lm, idx = directions(int(size), spacing, radius)
    xyz = (pos - origin) * (hz / C)
    # Independent FP64 antenna-grid construction. Include all complex cells
    # explicitly in the FFT, unlike the analytic same-response reference.
    ap = design(xyz, int(size), spacing, radius)
    grid = np.zeros((len(pos), int(size) ** 2), complex)
    grid[np.arange(len(pos))[:, None], ap.cells()] = ap.weights
    f = np.fft.ifft2(grid.reshape(len(pos), int(size), int(size)), norm="forward")
    f = np.fft.fftshift(f, axes=(1, 2)).reshape(len(pos), -1)[:, idx].T
    matched = project(f * ap.inverse(lm)[:, None], v)
    sky = np.column_stack((lm, np.sqrt(1 - (lm * lm).sum(1)) - 1))
    ideal = project(np.exp(2j * np.pi * sky @ xyz.T), v)

    def error(x, y):
        n = np.linalg.norm(y, axis=0)
        if np.any(x[:, n == 0] != 0) or not np.any(n > 0) or not np.isfinite(x).all():
            raise ValueError("invalid image or unexpected missing feed")
        return float(max(np.linalg.norm((x - y)[:, n > 0], axis=0) / n[n > 0]))

    meta = json.loads((output / "run.json").read_text())
    with np.load(output / "ch000.npz") as z:
        np.testing.assert_array_equal(z["lm"], lm)
        info = dict(
            input=path.name,
            sha256=sha(path),
            device=meta["device"],
            matched_l2=error(z["image"], matched),
            total_l2=error(z["image"], ideal),
        )
        if meta["device"].startswith("cuda:"):
            info["native_fx_l2"] = error(z["cuda_fx"], ideal)
    if (
        info["matched_l2"] >= 1e-4
        or info.get("native_fx_l2", 0) >= 1e-4
        or info["total_l2"] > 0.05
    ):
        raise ValueError(info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    result = []
    paths = sorted(args.inputs.glob("*.npz"))
    if not paths:
        parser.error("no one-channel fixtures")
    for p in paths:
        out = args.out / p.stem
        run(p, out, args.device, 64)
        result.append(verify(p, out))
        print(result[-1], flush=True)
    (args.out / "check.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
