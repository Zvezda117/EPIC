"""Independent complex128 covariance reference. No torch or timed paths."""

import argparse
from pathlib import Path
import numpy as np
from workloads import inputs, cases, responses, key, digest


def project(v, matrices):
    x, y = v.astype(np.complex128).transpose(2, 0, 1)
    columns = [[] for _ in matrices]
    for left, right in ((x, x), (y, y), (x, y)):
        cov = left.T @ right.conj() / len(v)
        np.fill_diagonal(cov, 0)
        for a, out in zip(matrices, columns):
            power = np.einsum("pi,pi->p", a @ cov, a.conj())
            out.append(power.real)
            if left is x and right is y:
                out.append(power.imag)
    return np.stack([np.stack(out, -1) for out in columns])


def generate(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    current = None
    for name, length, w in cases():
        if current != name:
            v, enu, hz = inputs(folder, name)
            _, _, joint, exact = responses(enu, hz, name.startswith("sim"))
            current = name
        tag = key(name, length, w)
        if name == "aavs2" and length == 512:
            # Linearity of covariance projection permits combining adjacent
            # equal-length FP64 integrations without recomputing every pair.
            if w == 1:
                base = np.stack(
                    [project(q, (joint, exact)) for q in np.split(v[:length], 128)], 1
                )
            images = base.reshape(2, w, 128 // w, len(exact), 4).mean(2)
        else:
            images = project(v[:length], (joint, exact))[:, None]
        np.savez(
            out / (tag + ".npz"),
            joint=images[0],
            exact=images[1],
            voltage=digest(v[:length]),
            enu=digest(enu),
        )
        print(tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    generate(a.inputs, a.out)
