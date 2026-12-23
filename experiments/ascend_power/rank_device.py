"""AAVS2 XX replay: signed 16-field power on the NPU, two exact voltage re-evaluations."""

from pathlib import Path
import argparse
import sys
import json
import numpy as np
import torch
from device import configure, load
from field_kernel import directions, exact_field
from field_compute import _map

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / s) for s in ["ascend_rank", "power_domain", "sky_validation"]
]


def prepare_coeff(data):
    from fit import fit
    from physical_weights import eigenfields, highpass
    from survey import positions
    from wide import off_plane
    from sky import targets

    factors = []
    for i in range(32):
        path = data / f"tail{i:02}.npz"
        with np.load(path) as a:
            w = highpass(a["xyz"], 5)
            c, _ = eigenfields(w, 16)
            factors.append(fit(w, c[1:])[0])
            t = a["t"].item()
            spacing = a["spacing"].item()
    lm = directions(256, spacing, 55)[0]
    mask = off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])
    assert mask.sum() == 16599
    np.savez(data / "rank.npz", lm=lm[mask], mask=mask, c=factors)


def project(a, x, op):
    # a: [K,N] real; x: [T,N,2]; op: real-block projection [2N,2P].
    total = None
    for block in x.split(64):
        z = (block[:, None] * a[:, :, None]).flatten(2)
        b = (z.flatten(0, 1) @ op).view(len(block), len(a), 2, -1)
        r = b.square().sum((0, 2))
        total = r if total is None else total + r
    return total / len(x)


def revisit(beams, raw, weight):
    ar, ai = beams.unbind(-1)
    r, i = raw.unbind(-1)
    q = torch.stack(
        (ar[:, None] * r - ai[:, None] * i, ar[:, None] * i + ai[:, None] * r), 1
    )
    return (q * (q.flatten(0, 2) @ weight).view_as(q)).sum((1, 2, 3)) / len(raw)


def trial(data, out, device):
    from rescore import top_two

    out.mkdir(exist_ok=True, parents=True)
    info = configure(device)
    with np.load(data / "rank.npz") as a:
        lm, cs = a["lm"], a["c"]

    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=device)

    def pair(z):
        return tensor(np.stack((z.real, z.imag), axis=-1))

    def signed(q):
        return q[0] - q[1:].sum(0)

    weight_signs = np.r_[1, -np.ones(15)]
    for ch, c in enumerate(cs):
        _, x, v, m = load(data, f"tail{ch:02}")
        a = exact_field(x, lm)
        op = tensor(_map(a.T, False))
        u = pair(v[:, :, 0])
        b = pair(m[None, :, 0])
        h = np.any(v[:, :, 0] != 0, axis=0)
        count = h.sum() * (h.sum() - 1)
        norm = count / (weight_signs @ (c @ h) ** 2)
        coeff = tensor(c)
        image = (
            (signed(project(coeff, u, op) - project(coeff, b, op)) * norm).cpu().numpy()
        )
        if not np.isfinite(image).all():
            raise ArithmeticError("invalid power")
        ids = top_two(image, lm)
        beams = pair(a[ids])
        w = -np.expm1(-np.sum((x[:, None] - x) ** 2, axis=2) / 50)
        W = tensor(w)
        score = (
            ((revisit(beams, u, W) - revisit(beams, b, W)) * (count / (h @ w @ h)))
            .cpu()
            .numpy()
        )
        if not np.isfinite(score).all():
            raise ArithmeticError("invalid scores")
        np.savez(out / f"tail{ch:02}.npz", image=image, ids=ids, score=score)
        print(ch, ids, score, flush=True)
        del a, op
    (out / "device.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--device", default="npu:0")
    a = p.parse_args()
    if a.out is None:
        prepare_coeff(a.data)
    else:
        trial(a.data, a.out, a.device)
