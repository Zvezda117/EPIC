"""Resolve the peak flip by replaying its recorded trial and splitting the operators."""

from pathlib import Path
import argparse, csv
import numpy as np
from reweight import (
    spectrum,
    transferred,
    CAP,
    prepare,
    Reader,
    Accumulator,
    GaussianBank,
    separation,
    highpass,
    reference,
    exact_field,
    configure,
    save_csv,
    rel,
)
from transfer import aav_input
from height import HeightBank, moments


def analyze(root, out, device):
    configure(device)
    with (out / "replay.csv").open() as f:
        flips = [r for r in csv.DictReader(f) if r["ref_hit"] != r["lag_hit"]]
    x, _, t, v, _ = aav_input(root / "sky")
    with np.load(out / "AAVS2-22-sources.npz") as d:
        ok = d["ok"]
        lm, idx = d["lm"][ok], d["idx"][ok]
        take = np.flatnonzero(d["keep"])
        q = d["q"]
    _, active, sun, _ = prepare(x, v, None, t)
    n = active.sum(0)
    m = n * (n - 1)
    p0 = (sun / m).mean()
    norm = p0 * m.mean()
    audit = []
    for flip in flips:
        trial = int(flip["trial"])
        sky = q[trial]
        rng = np.random.default_rng(34791)
        for _ in range(np.where(take == trial)[0][0] + 1):
            s = (
                rng.normal(size=(len(v), 2)) + 1j * rng.normal(size=(len(v), 2))
            ) / np.sqrt(2)
        beam = exact_field(x, sky[None])[0].conj()[:, None] * active
        wave = (s[:, None, :] * beam * np.sqrt(p0)).astype("c8")
        z = v + wave * np.float32(np.sqrt(float(flip["level"])))
        r, _, _, model = prepare(x, z, None, t)
        distance = separation(lm, sky)
        maps = {}
        for height in [1, 0.5, 0]:
            y = x * [1, 1, height]
            ap = transferred(y, 55, budget=CAP)
            w = highpass(y, 5)
            factor = m / (active * (w @ active)).sum(0) / norm

            def mean(a):
                return (a * factor).mean(1)

            acc = Accumulator(ap, device)
            reader = Reader(ap, lm, 256, idx, device)

            def image(lag, correct=True):
                bank = GaussianBank(acc, reader, [5], compensate=correct)
                return mean(bank(lag)[0, :, :2].cpu().numpy())

            lag = spectrum(ap, r, device)
            direct = mean(reference(exact_field(y, lm), r * w))
            kernel = mean(reference(ap.response(lm), r * w))
            cases = dict(
                exact=direct, physical=kernel, plain=image(lag, False), comp=image(lag)
            )
            if height == 1:
                cases["voltage"] = image(acc(z) - acc(model[None]))
                bank = HeightBank(acc, reader, lm, [5])
                extra = bank.correction(moments(acc, z, model, x))
                cases["height"] = cases["voltage"] + mean(extra[0, :, :2].cpu().numpy())
                maps = cases
            for k, a in cases.items():
                peak = np.argmax(a)
                target = a[distance < 3].max()
                other = a[distance >= 3].max()
                audit.append(
                    dict(
                        trial=trial,
                        height=height,
                        mode=k,
                        offset=distance[peak],
                        peak_l=lm[peak, 0],
                        peak_m=lm[peak, 1],
                        target=target,
                        rival=other,
                        margin=target - other,
                        frac_gap=(target - other) / other,
                        rel_field=rel(a, kernel),
                    )
                )
        np.savez_compressed(out / f"flip-{trial}.npz", lm=lm, idx=idx, sky=sky, **maps)
    if audit:
        save_csv(out / "flip.csv", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    analyze(a.root, a.out, a.device)
