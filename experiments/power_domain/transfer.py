"""Conditional-mean point source injection on three southern snapshots."""

from pathlib import Path
import argparse
import numpy as np
import torch
from physical_study import (
    eda_input,
    aav_input,
    prepare,
    geometry_weights,
    targets,
    project,
    exact_field,
    separation,
    off_plane,
    positions,
    save_csv,
    transferred,
    CAP,
)
from field_kernel import directions
from injection import sources
from imaging import configure

LEVELS = np.array(
    [0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12]
)
NAMES = ("raw", "uniform", "quadrants", "gauss2.5", "gauss5", "gauss5_z4", "gauss5_z8")


def snapshots(root):
    for name, func in [("EDA2-19", eda_input), ("AAVS2-22", aav_input)]:
        xyz, cov, t = func(root / "sky")[:3]
        yield name, xyz, cov[:2], t
    with np.load(root / "independent-search/eda23.npz") as d:
        yield "EDA2-23", d["xyz"], d["cov"], d["utc"].item()


def weights(xyz):
    select = {k: w for k, _, _, w, _ in geometry_weights(xyz) if k in NAMES}
    select["raw"] = select["uniform"]
    return [select[k] for k in NAMES]


def masks(lm, t, maps):
    eligible = off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])
    clean = eligible.copy()
    peaks = lm[eligible][maps[:, eligible].argmax(1)]
    for p in peaks:
        clean &= separation(lm, p) >= 3
    return eligible, clean, peaks


def data_maps(f, cov, r, w, scale, norm):
    return np.array(
        [
            sum(
                project(f, (mat * weight)[None])[:, 0] * s
                for mat, s in zip(cov if i == 0 else r, scale[i])
            )
            / (2 * norm)
            for i, weight in enumerate(w)
        ]
    )


def response(xyz, t, field, q, active, ws, scale, device):
    """Return normalized image gain by source, incorporating the solar amplitude refit.

    Dense pair multiplication is an independent reference even for low-rank weights.
    Combine both polarisations before evaluating the injected point response.
    """
    n = active.sum(0)
    m = n * (n - 1)
    b = exact_field(xyz, q).conj()
    solar = exact_field(xyz, targets(t)[0][None])[0]
    leak = (np.abs(b @ (solar[:, None] * active)) ** 2 - n) / m
    pair = np.array([np.outer(a, a) for a in active.T])
    solar_gram = solar.conj()[:, None] * solar
    psf = np.array(
        [
            [
                project(field, (w * mask * solar_gram)[None])[:, 0] * s
                for s, mask in zip(factor, pair)
            ]
            for w, factor in zip(ws, scale)
        ]
    )
    psf[0] = 0

    def gpu(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.complex64, device=device
        )

    weights = gpu(
        [
            w * np.einsum("h,hij->ij", factor, pair.astype(float)) / (2 * m.mean())
            for w, factor in zip(ws, scale)
        ]
    )
    sun = torch.as_tensor(psf / (2 * m.mean()), device=device, dtype=torch.float32)
    f = gpu(field)
    for i in range(0, len(q), 16):
        sl = slice(i, i + 16)
        v = f[None] * gpu(b[sl])[:, None, :]
        leak_gpu = torch.as_tensor(leak[sl], device=device, dtype=torch.float32)

        def gain(w, s):
            y = v @ w
            return (y.real * v.real + y.imag * v.imag).sum(-1) - leak_gpu @ s

        yield sl, torch.stack([gain(w, s) for w, s in zip(weights, sun)])


def verify(xyz, cov, t, q, lm, fields, maps, ws, scale, norm, p0, gain):
    # Different path. Add a source covariance, repeat the full fit and map it in double precision.
    alpha = LEVELS[-1]
    vector = exact_field(xyz, q[:1])[0].conj()
    active = np.diagonal(cov, axis1=1, axis2=2).real > 0
    extra = active * vector
    cr = cov + alpha * p0 * extra[:, :, None] * extra[:, None, :].conj()
    r = prepare(xyz, None, cr, t)[0]
    idx = np.linspace(0, len(lm) - 1, 91).astype(int)
    ref = data_maps(fields[idx], cr, r, ws, scale, norm)
    error = np.max(
        np.abs(ref - (maps[:, idx] + alpha * gain[:, 0].cpu().numpy()[:, idx]))
    )
    if error > 2e-6:
        raise ArithmeticError(error)
    return error


def study(root, out, device, count, *, fine=False):
    levels = np.r_[0.0, np.geomspace(1e-4, 0.12, 81)] if fine else LEVELS
    if fine:
        out = out / "fine"
    configure(device)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    summary = []
    for number, (name, x, cov, t) in enumerate(snapshots(root)):
        print(name, flush=True)
        ap = transferred(x, 55, budget=CAP)
        lm, idx = directions(256, ap.spacing, 55)
        sun, gc = targets(t)
        r, active, solar, _ = prepare(x, None, cov, t)
        n = active.sum(0)
        m = n * (n - 1)
        p0 = (solar / m).mean()
        norm = p0 * m.mean()
        ws = weights(x)
        scale = np.array([m / (active * (w @ active)).sum(0) for w in ws])
        full = exact_field(x, lm)
        maps = data_maps(full, cov, r, ws, scale, norm)
        ok, clean, peaks = masks(lm, t, maps)
        rng = np.random.default_rng(20261223 + number)
        q = sources(t, sun, count, rng)
        keep = np.logical_and.reduce([separation(q, p) >= 3 for p in peaks])
        area = 1 / np.sqrt(1 - (lm[clean] ** 2).sum(1))
        grid = lm[ok]
        base = maps[:, ok]
        f = full[ok]
        nearest = np.empty((len(NAMES), len(levels), count), int)
        tensor = torch.as_tensor(base, dtype=torch.float32, device=device)
        for sl, gain in response(x, t, f, q, active, ws, scale, device):
            if not sl.start:
                err = verify(x, cov, t, q, grid, f, base, ws, scale, norm, p0, gain)
            top = torch.stack(
                [(tensor[:, None, :] + z * gain).argmax(-1) for z in levels], dim=1
            )
            nearest[:, :, sl] = top.cpu().numpy()
        rec = np.stack(
            [[separation(grid[loc], q) < 3 for loc in case] for case in nearest]
        )
        if rec[:, :, keep][:, 0].any():
            raise AssertionError("nonzero null")
        np.savez_compressed(
            out / (name + "-sources.npz"),
            lm=lm,
            idx=idx,
            ok=ok,
            clean=clean,
            keep=keep,
            q=q,
            levels=levels,
            names=NAMES,
            nearest=nearest,
            recovered=rec,
            maps=maps,
            utc=t,
            gc=gc,
            sun=sun,
        )

        for i, k in enumerate(NAMES):
            gaps = base[i].max() - maps[i, clean]
            predicted = np.average(gaps[:, None] < levels, axis=0, weights=area)

            hits = rec[i][:, keep].sum(1)
            rates = hits / keep.sum()
            for z, h, v, p in zip(levels, hits, rates, predicted):
                rows.append(
                    dict(
                        station=name,
                        mode=k,
                        level=z,
                        valid=keep.sum(),
                        hits=h,
                        rate=v,
                        pred=p,
                    )
                )
            delta = rec[i, 1:, keep].mean(1) - rec[1, 1:, keep].mean(1)
            draws = rng.choice(delta, (4000, len(delta)), replace=True).mean(1)
            lo, high = np.percentile(draws, [2.5, 97.5])
            summary.append(
                dict(
                    station=name,
                    mode=k,
                    valid=keep.sum(),
                    mean=rates[1:].mean(),
                    pred=predicted[1:].mean(),
                    mae=np.abs(rates[1:] - predicted[1:]).mean(),
                    delta_uniform=delta.mean(),
                    lo=lo,
                    hi=high,
                    audit_error=err,
                    peak=base[i].max(),
                    p0=p0,
                    nx=n[0],
                    ny=n[1],
                )
            )
            print(
                k,
                keep.sum(),
                np.round(rates[1:].mean(), 4),
                np.round(predicted[1:].mean(), 4),
                np.round(rates, 3),
                flush=True,
            )
        save_csv(out / "transfer.csv", rows)
        save_csv(out / "transfer_summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--fine", action="store_true")
    a = p.parse_args()
    study(a.root, a.out, a.device, a.count, fine=a.fine)
