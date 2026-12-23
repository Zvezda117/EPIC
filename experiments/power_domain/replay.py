"""Add noise-like point sources directly to AAVS2 voltages and run both CUDA imagers."""

from pathlib import Path
import argparse
import numpy as np
import torch
from transfer import (
    aav_input,
    targets,
    exact_field,
    prepare,
    configure,
    transferred,
    CAP,
    separation,
    save_csv,
)
from reweight import reference, rel
from physical_weights import highpass
from lag_power import Accumulator, Reader, GaussianBank

LEVELS = np.array([0, 0.003, 0.004, 0.005, 0.006, 0.0075, 0.01, 0.0125])


def run(root, out, device, count=256):
    configure(device)
    x, _, t, v, _ = aav_input(root / "sky")
    with np.load(out / "AAVS2-22-sources.npz") as data:
        ok = data["ok"]
        lm, idx = data["lm"][ok], data["idx"][ok]
        take = np.flatnonzero(data["keep"])[:count]
        q = data["q"][take]
    if len(q) != count:
        raise ValueError("not enough eligible directions")

    def gpu(z):
        return torch.as_tensor(
            np.ascontiguousarray(z), device=device, dtype=torch.complex64
        )

    r, active, sun, _ = prepare(x, v, None, t)
    n = active.sum(0)
    m = n * (n - 1)
    p0 = (sun / m).mean()
    norm = p0 * m.mean()
    b = exact_field(x, targets(t)[0][None])[0].conj()
    solar = b[:, None] * active
    ws = np.stack([1 - np.eye(len(x)), highpass(x, 5)])
    factor = np.stack([m / (active * (w @ active)).sum(0) / norm for w in ws])
    weights = gpu(ws)
    scale = torch.as_tensor(factor, device=device, dtype=torch.float32)
    template = gpu(solar.T[:, :, None] * solar.T[:, None, :].conj())
    pairs = torch.as_tensor(m, device=device, dtype=torch.float32)
    field = exact_field(x, lm)
    f = gpu(field)
    ap = transferred(x, 55, budget=CAP)
    acc = Accumulator(ap, device)
    bank = GaussianBank(acc, Reader(ap, lm, 256, idx, device), [5])
    sun_lag = acc(solar[None])[:2]
    rng = np.random.default_rng(34791)
    rows = []
    for i, sky in enumerate(q):
        beam = exact_field(x, sky[None])[0].conj()[:, None] * active
        s = (
            rng.normal(size=(len(v), 2)) + 1j * rng.normal(size=(len(v), 2))
        ) / np.sqrt(2)
        wave = (s[:, None, :] * beam * np.sqrt(p0)).astype("c8")
        distance = separation(lm, sky)
        for a in LEVELS if i == 0 else LEVELS[1:]:
            z = v + wave * np.float32(np.sqrt(a))
            # Use the same solar strength fitted to the on-source data for both paths.
            zv = gpu(z).permute(2, 0, 1)
            cv = zv.transpose(1, 2) @ zv.conj() / len(z)
            alpha = (
                (cv * template.conj()).sum((1, 2)).real
                - cv.diagonal(dim1=-2, dim2=-1).sum(1).real
            ) / pairs
            r = cv - alpha[:, None, None] * template
            lag = acc(z)
            lag[:2] -= sun_lag * alpha[:, None, None]
            maps = bank(lag, include_uniform=True)[:, :, :2]
            fast = (maps * scale[:, None, :]).mean(-1).cpu().numpy()

            # Reference keeps physical 3-D positions and uses the full per-pair matrix.
            def project_weight(w):
                return ((f @ (r * w)) * f.conj()).sum(-1).real.T

            physical = (
                (torch.stack([project_weight(w) for w in weights]) * scale[:, None, :])
                .mean(-1)
                .cpu()
                .numpy()
            )
            check = ""
            if i == 0 or (i % 64 == 0 and a == 0.005):
                exact_r = prepare(x, z, None, t)[0]
                selected = np.arange(0, len(lm), 31)
                exact = np.stack(
                    [
                        (reference(field[selected], exact_r * w) * g).mean(1)
                        for w, g in zip(ws, factor)
                    ]
                )
                check = rel(physical[:, selected], exact)
                if check > 1e-4:
                    raise ArithmeticError(check)
            for j, name in enumerate(["uniform", "gauss5"]):
                pa, pb = physical[j].argmax(), fast[j].argmax()
                if a == 0 and (distance[pa] < 3 or distance[pb] < 3):
                    raise ValueError("null")
                rows.append(
                    dict(
                        trial=take[i],
                        l=sky[0],
                        m=sky[1],
                        mode=name,
                        level=a,
                        ref_offset=distance[pa],
                        lag_offset=distance[pb],
                        ref_hit=int(distance[pa] < 3),
                        lag_hit=int(distance[pb] < 3),
                        pixel_match=int(pa == pb),
                        rel_l2=rel(fast[j], physical[j]),
                        fp64_check=check,
                    )
                )
        if (i + 1) % 32 == 0 or i + 1 == len(q):
            save_csv(out / "replay.csv", rows)
            print(i + 1, len(rows), flush=True)
    stats = []
    for k in ["uniform", "gauss5"]:
        for a in LEVELS[1:]:
            values = [v for v in rows if v["level"] == a and v["mode"] == k]
            stats.append(
                dict(
                    mode=k,
                    level=a,
                    n=len(values),
                    ref=sum(v["ref_hit"] for v in values),
                    lag=sum(v["lag_hit"] for v in values),
                    different=sum(v["ref_hit"] != v["lag_hit"] for v in values),
                    same_pixel=sum(v["pixel_match"] for v in values),
                    median=np.median([v["rel_l2"] for v in values]),
                    worst=max(v["rel_l2"] for v in values),
                )
            )
    save_csv(out / "replay_summary.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--count", type=int, default=256)
    a = p.parse_args()
    run(a.root, a.out, a.device, a.count)
