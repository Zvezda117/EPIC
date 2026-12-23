"""Physical pair weights versus post-integration lag processing on measured snapshots."""

from pathlib import Path
import argparse
import numpy as np
import torch
from physical_study import (
    datasets,
    prepare,
    project,
    transferred,
    CAP,
    targets,
    exact_field,
    positions,
    off_plane,
    cen,
    separation,
    save_csv,
)
from physical_weights import highpass, SIGMAS
from field_kernel import directions
from lag_power import Accumulator, Reader, GaussianBank
from imaging import configure


def frames(root):
    yield from datasets(root)
    with np.load(root / "independent-search/eda23.npz") as a:
        yield "EDA2-23", 204, a["utc"].item(), a["xyz"], None, a["cov"]


def reference(f, r):
    return np.column_stack([project(f, c[None])[:, 0] for c in r])


def spectrum(ap, r, device):
    """Evaluate the same uncorrected polynomial on its period, using the two measured covariances."""
    p = 128
    raw = np.zeros((len(ap.weights), p * p), complex)
    ij = ap.cells()
    j = (ij // 64 + 32) * p + ij % 64 + 32
    raw[np.arange(len(j))[:, None], j] = ap.weights
    f = np.fft.ifft2(raw.reshape(-1, p, p), norm="forward").reshape(-1, p * p).T.copy()
    xy = reference(f, r).T.reshape(2, p, p)
    data = np.zeros((4, p, p), complex)
    data[:2] = np.fft.fft2(xy, norm="forward")
    return torch.as_tensor(data, dtype=torch.complex64, device=device)


def rel(y, x):
    return np.linalg.norm(y - x) / np.linalg.norm(x)


def analyze(root, out, device):
    configure(device)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    prev = None
    for name, ch, t, x, v, cov in frames(root):
        r, active, solar, model = prepare(x, v, cov, t)
        n = active.sum(0)
        m = n * (n - 1)
        norm = (solar / m).mean() * m.mean()
        ap = transferred(x, 55, budget=CAP)
        lm, idx = directions(256, ap.spacing, 55)
        if prev != t:
            sun, gc = targets(t)
            eligible = off_plane(lm, positions(lm, t).galactic.b.deg, sun)
            za = separation(lm, [0, 0])
            off = separation(lm, cen(t))
            prev = t
        acc = Accumulator(ap, device)
        reader = Reader(ap, lm, 256, idx, device)
        lag = spectrum(ap, r, device) if v is None else acc(v) - acc(model[None])
        base = reader(lag).cpu().numpy()[:, :2]
        plain, corrected = [
            GaussianBank(acc, reader, SIGMAS, compensate=b)(lag).cpu().numpy()[:, :, :2]
            for b in [False, True]
        ]
        f = ap.response(lm)
        ef = exact_field(x, lm)
        fp64 = reference(f, r)
        images = dict(
            uniform=base / norm,
            idx=idx,
            lm=lm,
            eligible=eligible,
            cen=cen(t),
            sun=sun,
            gc=gc,
        )
        for j, s in enumerate(SIGMAS):
            w = highpass(x, s)
            gain = m / (active * (w @ active)).sum(0) / norm
            goal = reference(f, r * w) * gain
            exact = reference(ef, r * w) * gain
            maps = dict(physical=goal, plain=plain[j] * gain, comp=corrected[j] * gain)
            if s == 5:
                images.update(maps, exact=exact)
            for k, a in maps.items():
                for hand, h in enumerate(["XX", "YY", "mean"]):

                    def plane(z):
                        return z[:, hand] if hand < 2 else z.mean(1)

                    y, z, g = map(plane, [a, goal, exact])
                    winner = np.argmax(y[eligible])
                    offset = off[eligible][winner]
                    rows.append(
                        dict(
                            station=name,
                            ch=ch,
                            source="cov" if v is None else "voltage",
                            sigma=s,
                            mode=k,
                            hand=h,
                            baseline=rel(plane(base), plane(fp64)),
                            all=rel(y, z),
                            core=rel(y[za < 40], z[za < 40]),
                            edge=rel(y[za >= 50], z[za >= 50]),
                            search=rel(y[eligible], z[eligible]),
                            end_to_end=rel(y, g),
                            max_abs=np.max(abs(y - z)),
                            offset=offset,
                            hit=int(offset < 3) if name != "EDA2-23" else "",
                            identical=int(winner == np.argmax(g[eligible])),
                            peak=y[eligible][winner],
                        )
                    )
        print(
            name,
            ch,
            *[
                f"{r['mode']} {r['all']:.6g} {r['search']:.6g} {r['end_to_end']:.6g}"
                for r in rows[-9:]
                if r["hand"] == "mean"
            ],
            flush=True,
        )
        if name != "AAVS2-tail" or ch == 16:
            np.savez_compressed(out / (name + "-bank.npz"), **images)
        if name == "AAVS2-tail" and ch == 12:
            np.savez_compressed(out / "tail-12.npz", **images)
        save_csv(out / "reweight.csv", rows)
        del f, ef


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    analyze(a.root, a.out, a.device)
