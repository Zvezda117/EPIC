"""First variation of the height phase inside the post-integration smoothing integral."""

from pathlib import Path
import argparse
import torch
import numpy as np
from reweight import (
    GaussianBank,
    Reader,
    Accumulator,
    configure,
    spectrum,
    frames,
    prepare,
    targets,
    off_plane,
    positions,
    reference,
    transferred,
    CAP,
    highpass,
    directions,
    exact_field,
    SIGMAS,
    save_csv,
    rel,
)
from lag_power import _lag_grid


class HeightBank(GaussianBank):
    def __init__(self, acc, read, lm, sigmas):
        super().__init__(acc, read, sigmas)
        uv = acc.lags / (128 * acc.ap.spacing)
        self.d = torch.sqrt((1 - uv[:, None] ** 2 - uv**2).clamp_min(0)) - 1
        self.out_d = torch.as_tensor(
            (np.sqrt(1 - (lm**2).sum(1)) - 1)[:, None],
            dtype=torch.float32,
            device=acc.device,
        )

    def correction(self, moment):
        dz = _lag_grid(moment, 128) / self.taper
        p = torch.fft.fft2(dz, norm="forward")
        q = torch.fft.fft2(self.d * dz, norm="forward")
        return torch.stack(
            [
                self.gain * (self.reader(q * g) - self.out_d * self.reader(p * g))
                for g in self.filters
            ]
        )


def moments(acc, voltage, solar, x):
    """Incidence-angle derivative using the imaginary cross power of ordinary and height-weighted feeds."""
    out = []
    for hand in range(2):
        basis = np.stack([np.ones(len(x)), x[:, 2]], axis=-1).astype("f4")

        def apply(v):
            return acc(v[..., hand, None] * basis)[3]

        # Im(A H*) = -Im(H A*). Derivative is -4 pi Im(H A*).
        out.append(4 * np.pi * (apply(voltage) - apply(solar[None])))
    return torch.stack(out + [torch.zeros_like(out[0])] * 2)


def full(root, out, device):
    configure(device)
    stats = []
    prev = None
    for name, ch, t, x, v, c in frames(root):
        ap = transferred(x, 55, budget=CAP)
        lm, idx = directions(256, ap.spacing, 55)
        if t != prev:
            eligible = off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])
            prev = t
        acc = Accumulator(ap, device)
        bank = HeightBank(acc, Reader(ap, lm, 256, idx, device), lm, SIGMAS)
        r, active, sun, model = prepare(x, v, c, t)
        n = active.sum(0)
        m = n * (n - 1)
        lag = spectrum(ap, r, device) if v is None else acc(v) - acc(model[None])
        dz = 2j * np.pi * (x[:, None, 2] - x[None, :, 2])
        if v is None:
            h = spectrum(ap, r * dz, device)
        else:
            h = moments(acc, v, model, x)
        audit = ""
        if name == "AAVS2":
            h0 = spectrum(ap, r * dz, device)
            audit = rel(h.cpu().numpy(), h0.cpu().numpy())
            if audit > 1e-4:
                raise ArithmeticError(audit)
        first = bank(lag)
        second = first + bank.correction(h)
        a, b = [w[:, :, :2].cpu().numpy() for w in (first, second)]
        f = ap.response(lm)
        ef = exact_field(x, lm)
        for i, s in enumerate(SIGMAS):
            w = highpass(x, s)
            goal = reference(f, r * w)
            exact = reference(ef, r * w)
            norm = m / (active * (w @ active)).sum(0)
            for j, hand in enumerate(["XX", "YY", "mean"]):

                def plane(z):
                    return z[:, j] if j < 2 else (z * norm).mean(1)

                z, ref, p, q = map(plane, [goal, exact, a[i], b[i]])
                stats.append(
                    dict(
                        station=name,
                        ch=ch,
                        sigma=s,
                        hand=hand,
                        moment_check=audit,
                        before=rel(p, z),
                        after=rel(q, z),
                        search0=rel(p[eligible], z[eligible]),
                        search1=rel(q[eligible], z[eligible]),
                        exact0=rel(p, ref),
                        exact1=rel(q, ref),
                        same_peak=int(
                            np.argmax(q[eligible]) == np.argmax(ref[eligible])
                        ),
                    )
                )
        print(
            name,
            ch,
            stats[-1]["before"],
            stats[-1]["after"],
            stats[-1]["search1"],
            flush=True,
        )
        save_csv(out / "height.csv", stats)
        del f, ef


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    full(a.root, a.out, a.device)
