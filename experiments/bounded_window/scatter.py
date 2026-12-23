"""Compare approximation residuals with an empirical within-window scale."""

import argparse
from pathlib import Path
import numpy as np

from study import (
    C,
    PLANES,
    aperture,
    covariance,
    directions,
    exact_field,
    project,
    save_csv,
)


def _instantaneous(a, v):
    # Unit-modulus exact steering makes each physical auto direction-independent.
    np.testing.assert_allclose(abs(a), 1.0, rtol=0, atol=1e-12)
    out = np.empty((len(v), len(a), 4), float)
    for lo in range(0, len(v), 128):
        cut = slice(lo, lo + 128)
        x, y = v[cut].astype(complex).transpose(2, 0, 1)
        u, w = x @ a.T, y @ a.T
        cross = u * w.conj() - (x * y.conj()).sum(1, keepdims=True)
        out[cut, :, 0] = abs(u) ** 2 - (abs(x) ** 2).sum(1, keepdims=True)
        out[cut, :, 1] = abs(w) ** 2 - (abs(y) ** 2).sum(1, keepdims=True)
        out[cut, :, 2] = cross.real
        out[cut, :, 3] = cross.imag
    return out


def _summarize(samples, blocks):
    if blocks < 2 or len(samples) % blocks:
        raise ValueError("need at least two equal blocks")
    avg = samples.reshape(blocks, -1, *samples.shape[1:]).mean(1)
    return avg.mean(0), avg.std(0, ddof=1) / np.sqrt(blocks)


def block_reference(a, v, blocks):
    return _summarize(_instantaneous(a, v), blocks)


def run(path, out):
    with np.load(path) as z:
        enu, hz, full = z["enu_m"], z["freq_hz"], z["voltage"]
    lm = directions(64, 0.5, 45.0)[0]
    rows = []
    for ch, f in enumerate(hz):
        xyz = (enu - enu.mean(0)) * (f / C)
        v = full[:, ch]
        cov = covariance(v)
        a = exact_field(xyz, lm)
        samples = _instantaneous(a, v)
        ideal = project(a, cov)
        residuals = {
            k: abs(project(aperture(xyz, k).response(lm), cov) - ideal)
            for k in ("gaussian", "square", "edge", "kb_ls", "kb")
        }
        for blocks in (10, 20, 41):
            mean, scale = _summarize(samples, blocks)
            np.testing.assert_allclose(mean, ideal, atol=1e-8, rtol=1e-10)
            if not (scale > 0).all():
                raise ValueError("nonpositive empirical scatter")
            for method, res in residuals.items():
                for i, plane in enumerate(PLANES):
                    ratio = res[:, i] / scale[:, i]
                    rows.append(
                        dict(
                            ch=ch,
                            method=method,
                            blocks=blocks,
                            plane=plane,
                            relative_to_scatter=np.linalg.norm(res[:, i])
                            / np.linalg.norm(scale[:, i]),
                            pixel_p95=np.percentile(ratio, 95),
                            pixel_max=ratio.max(),
                            over_one=int((ratio > 1).sum()),
                        )
                    )
        del samples
        if ch % 4 == 0:
            print(ch, flush=True)
    save_csv(out / "scatter.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.inputs / "aavs2-all-32.npz", args.out)
