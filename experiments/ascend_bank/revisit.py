"""Measure exact rescoring of retained XX voltages and weighted visibilities."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from trial import configure, load, exact_field, measure
from rank_device import revisit


def bench(root, out, device, seed):
    out.mkdir(parents=True, exist_ok=True)
    info = configure(device)
    (out / "run.json").write_text(json.dumps(dict(info, seed=seed), indent=2) + "\n")
    rng = np.random.default_rng(seed)

    def put(a):
        return torch.as_tensor(np.ascontiguousarray(a, dtype="f4"), device=device)

    def pair(z):
        return np.stack((z.real, z.imag), axis=-1).astype("f4")

    with (out / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="dataset pixels method rep position ms peak_error".split(),
            lineterminator="\n",
        )
        writer.writeheader()
        for name in ("tail12", "tail16"):
            _, x, v, b = load(root, name)
            with (
                np.load(root / "rank.npz") as data,
                np.load(root / ("peaks-" + name + ".npz")) as peaks,
            ):
                top = peaks["ids"]
                lm = data["lm"]
                others = np.setdiff1d(np.arange(len(lm)), top)
                ids = np.r_[
                    top,
                    np.random.default_rng(431).permutation(others)[: 4096 - len(top)],
                ]
                score = peaks["score"]
            h = np.any(v[:, :, 0] != 0, axis=0)
            w = -np.expm1(-np.sum((x[:, None] - x) ** 2, axis=2) / 50)
            gain = h.sum() * (h.sum() - 1) / (h @ (w @ h))
            U = pair(v[:, :, 0])
            u = put(U)
            weight = put(w)
            response = exact_field(x, lm)
            B = put(pair(response))
            # R_ij = <v_i v_j*>. Real block acts on interleaved complex beams.
            model = b[:, 0]
            solar = put(pair(np.outer(model, model.conj())))
            raw = v[:, :, 0].astype(complex)
            truth = (raw.T @ raw.conj() / len(raw) - np.outer(model, model.conj())) * w
            ref = (
                np.sum((response[ids] @ truth) * response[ids].conj(), axis=1).real
                * gain
            )
            np.testing.assert_allclose(ref[:2], score, rtol=2e-5, atol=5e-4)

            def covariance(voltage):
                g = voltage.flatten(1)
                q = (g.T @ g).view(len(x), 2, len(x), 2)
                real = q[:, 0, :, 0] + q[:, 1, :, 1]
                imag = q[:, 1, :, 0] - q[:, 0, :, 1]
                r = (torch.stack((real, imag), -1) / len(voltage) - solar) * weight[
                    :, :, None
                ]
                a, c = r.unbind(2)
                return (
                    torch.stack((a, c, -c, a), 2)
                    .view(len(x), len(x), 2, 2)
                    .transpose(1, 2)
                    .reshape(2 * len(x), -1)
                )

            cached = covariance(u)
            z = put(pair(model[None]))
            results = dict(ids=ids, reference=ref)
            for k in [2, 10, 64, 512, 4096]:

                def run(method):
                    idx = torch.as_tensor(ids[:k], device=device, dtype=torch.long)
                    beams = B.index_select(0, idx)
                    if method == "direct":
                        y = revisit(beams, u, weight) - revisit(beams, z, weight)
                    else:
                        mat = (
                            cached
                            if method == "cache"
                            else covariance(u if method == "resident" else put(U))
                        )
                        a = beams.flatten(1)
                        y = ((a @ mat) * a).sum(1)
                    return (y * gain).cpu().numpy()

                methods = ["cache", "resident", "host"] + (
                    ["direct"] if k <= 10 else []
                )
                for _ in range(2):
                    for mode in methods:
                        results[f"{mode}_{k}"] = run(mode)
                times = {m: [] for m in methods}
                for rep in range(9):
                    for pos, mode in enumerate(rng.permutation(methods)):
                        a, t = measure(lambda: run(mode))
                        diff = abs(a - ref[:k]).max() / abs(ref[:k]).max()
                        if not diff < 1e-4 or a[:2].argmax() != ref[:2].argmax():
                            raise ArithmeticError((name, mode, diff, a[:2], ref[:2]))
                        writer.writerow(
                            dict(
                                dataset=name,
                                pixels=k,
                                method=mode,
                                rep=rep,
                                position=pos,
                                ms=t,
                                peak_error=diff,
                            )
                        )
                        times[mode].append(t)
                print(
                    name,
                    k,
                    {m: round(float(np.median(q)), 4) for m, q in times.items()},
                    flush=True,
                )
            np.savez(out / (name + ".npz"), **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    bench(a.root, a.out, a.device, a.seed)
