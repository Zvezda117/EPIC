"""Independent AAVS2 injected voltages near the measured 50% transition."""

from pathlib import Path
import argparse
import numpy as np
import torch
from height import HeightBank, moments
from reweight import (
    reference,
    rel,
    configure,
    prepare,
    exact_field,
    targets,
    highpass,
    transferred,
    CAP,
    Accumulator,
    Reader,
    separation,
    save_csv,
)
from transfer import aav_input, sources


def run(root, out, device):
    configure(device)
    x, _, t, v, _ = aav_input(root / "sky")
    with np.load(out / "AAVS2-22-sources.npz") as d:
        ok = d["ok"]
        lm, idx = d["lm"][ok], d["idx"][ok]
        peaks = lm[d["maps"][:, ok].argmax(1)]
    r, active, sun, model = prepare(x, v, None, t)
    n = active.sum(0)
    m = n * (n - 1)
    p0 = (sun / m).mean()
    w = highpass(x, 5)
    scale = m / (active * (w @ active)).sum(0) / (p0 * m.mean())

    def gpu(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.complex64, device=device
        )

    f = gpu(exact_field(x, lm))
    g = gpu(w)
    ap = transferred(x, 55, budget=CAP)
    acc = Accumulator(ap, device)
    bank = HeightBank(acc, Reader(ap, lm, 256, idx, device), lm, [5])
    rng = np.random.default_rng(610022)
    q = sources(t, targets(t)[0], 640, rng)
    q = q[np.logical_and.reduce([separation(q, p) >= 3 for p in peaks])][:512]
    assert len(q) == 512
    truth = []
    for i, sky in enumerate(q):
        level = 0.0055 if i % 2 == 0 else 0.006
        s = (
            rng.normal(size=(len(v), 2)) + 1j * rng.normal(size=(len(v), 2))
        ) / np.sqrt(2)
        beam = exact_field(x, sky[None])[0].conj()[:, None] * active
        z = v + (np.sqrt(level * p0) * s[:, None, :] * beam).astype("c8")
        raw = gpu(z).permute(2, 0, 1)
        cov = (raw.transpose(1, 2) @ raw.conj() / len(z)).cpu().numpy()
        cr, _, _, solar = prepare(x, None, cov, t)
        ref = (
            ((f @ (gpu(cr) * g)) * f.conj()).sum(-1).real.T.cpu().numpy() * scale
        ).mean(1)
        first = bank(acc(z) - acc(solar[None]))
        second = first + bank.correction(moments(acc, z, solar, x))
        a, b = [(z[0, :, :2].cpu().numpy() * scale).mean(1) for z in [first, second]]
        off = separation(lm, sky)
        row = dict(
            trial=i, l=sky[0], m=sky[1], level=level, rel0=rel(a, ref), rel1=rel(b, ref)
        )
        for key, z in [("ref", ref), ("lag", a), ("height", b)]:
            row[key + "_hit"] = int(off[z.argmax()] < 3)
            row[key + "_pixel"] = z.argmax()
            row[key + "_margin"] = z[off < 3].max() - z[off >= 3].max()
        truth.append(row)
        if (i + 1) % 64 == 0:
            print(i + 1, flush=True)
    save_csv(out / "height_trials.csv", truth)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.root, a.out, a.device)
