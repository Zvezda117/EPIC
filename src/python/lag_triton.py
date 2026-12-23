"""Nonuniform power readout. Coordinates of all four planes are identical."""

import torch, triton
import triton.language as tl


@triton.jit
def _sample(
    Power,
    Origin,
    Weights,
    Correction,
    Out,
    N,
    P: tl.constexpr,
    J: tl.constexpr,
    B: tl.constexpr,
):
    pol = tl.program_id(1)
    ix = tl.program_id(0) * B + tl.arange(0, B)
    valid = ix < N
    x = tl.load(Origin + ix, valid, 0)
    y = tl.load(Origin + ix + N, valid, 0)
    total = tl.full((B,), 0.0, tl.float32)
    for j in range(J):
        off = pol * P * P + ((y + j) % P) * P
        row = tl.full((B,), 0.0, tl.float32)
        for k in tl.static_range(J):
            w = tl.load(Weights + ix + N * k, valid, 0.0)
            v = tl.load(Power + off + (x + k) % P, valid, 0.0)
            row += v * w
        total += row * tl.load(Weights + ix + N * (J + j), valid, 0.0)
    tl.store(Out + 4 * ix + pol, total * tl.load(Correction + ix, valid, 0.0), valid)


def interpolate(power, origin, table, corr):
    n = len(corr)
    out = torch.empty((n, 4), device=power.device, dtype=power.dtype)
    _sample[(triton.cdiv(n, 128), 4)](
        power.contiguous(),
        origin,
        table,
        corr,
        out,
        n,
        power.shape[-1],
        table.shape[1],
        128,
    )
    return out
