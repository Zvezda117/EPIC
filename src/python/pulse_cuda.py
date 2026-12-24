"""Causal boxcar searches on fine-channel, zero-diagonal electric images."""

import torch
import triton
import triton.language as tl

WIDTHS = (4, 8, 16, 32, 64)
HISTORY = 192


@triton.jit
def _peaks(S, Q, Out, P: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    i = tl.program_id(1)
    ch = tl.program_id(2)
    S += ch * (193 + T) * P
    Q += ch * P
    Out += ch * 10 * T
    length = 4 << i
    p = tl.arange(0, B)
    end = (t + 193) * P + p
    start = end - length * P
    left = start - 128 * P
    a = tl.load(S + end, p < P, 0.0)
    b = tl.load(S + start, p < P, 0.0)
    c = tl.load(S + left, p < P, 0.0)
    scale = tl.load(Q + p, p < P, 0.0)
    z = (
        ((a - b) / length - (b - c) / 128.0)
        * scale
        * tl.rsqrt(1.0 / length + 1.0 / 128.0)
    )
    peak, pix = tl.max(
        tl.where(scale > 0, z, -float("inf")), axis=0, return_indices=True
    )
    tl.store(Out + 2 * (i * T + t), peak)
    tl.store(Out + 2 * (i * T + t) + 1, pix.to(tl.float32))


def trace(power, inverse_std):
    """Per width and ending sample, get the highest score and its sky pixel.

    Power starts with 192 real history samples. A zero inverse std masks a direction.
    """
    t = len(power) - HISTORY
    if (
        t < 1
        or power.ndim != 2
        or inverse_std.shape != power.shape[1:]
        or power.dtype != torch.float32
        or inverse_std.dtype != power.dtype
        or not power.is_cuda
        or inverse_std.device != power.device
        or not inverse_std.is_contiguous()
    ):
        raise ValueError("expected CUDA float32 [192+T,P], scale [P]")
    p = power.shape[1]
    if not 0 < p <= 16384 or (len(power) + 1) * p >= 2**31:
        raise ValueError("unsupported image size")
    out = power.new_empty((len(WIDTHS), t, 2))
    s = torch.cat((power.new_zeros((1, p)), power.cumsum(0)), 0)
    _peaks[(t, len(WIDTHS))](s, inverse_std, out, p, t, triton.next_power_of_2(p))
    return out


def intensity(v, steering):
    """Mean of XX, YY after removing their same-antenna terms (unit gain)."""
    t, n, _ = v.shape
    xy = v.transpose(1, 2).contiguous().view(2 * t, n) @ steering
    z = torch.view_as_real(xy).view(t, 2, -1, 2).square().sum((1, 3))
    auto = torch.view_as_real(v).square().sum((1, 2, 3))
    return (z - auto[:, None]) * 0.5


class StreamSearch:
    """Single-channel, single-stream detector with real power history across calls."""

    def __init__(self, steering, scale, weights, past):
        if past.shape != (HISTORY, steering.shape[1]) or weights.shape != (
            len(WIDTHS),
        ):
            raise ValueError("need 192 history images and one weight per width")
        self.steering = steering
        self.scale = scale
        self.weights = weights
        self.history = past.clone()

    def __call__(self, v):
        power = torch.cat((self.history, intensity(v, self.steering)))
        self.history.copy_(power[-HISTORY:])
        z = trace(power, self.scale)
        score = z[:, :, 0] * self.weights[:, None]
        peak, idx = score.flatten().max(0)
        pix = torch.gather(z[:, :, 1].flatten(), 0, idx.view(1))[0]
        # Width index, 0-based end sample in the new chunk, and original direction.
        return torch.stack((peak, idx // len(v), idx % len(v), pix))


@triton.jit
def _power(X, Auto, Out, P: tl.constexpr, B: tl.constexpr):
    k = tl.program_id(0)
    p = tl.program_id(1) * B + tl.arange(0, B)
    q = 2 * (2 * k * P + p)
    x = tl.load(X + q, p < P, 0.0)
    y = tl.load(X + q + 1, p < P, 0.0)
    u = tl.load(X + q + 2 * P, p < P, 0.0)
    v = tl.load(X + q + 2 * P + 1, p < P, 0.0)
    diag = tl.load(Auto + k)
    tl.store(Out + k * P + p, (x * x + y * y + u * u + v * v - diag) * 0.5, p < P)


def multichannel(v, steering):
    """Time-major calibrated voltages [T,C,N,2] -> [C,T,P] independent sky series."""
    t, c, n, _ = v.shape
    p = steering.shape[-1]
    field = torch.bmm(v.permute(1, 0, 3, 2).contiguous().view(c, 2 * t, n), steering)
    diag = torch.view_as_real(v).square().sum((2, 3, 4)).T.contiguous()
    out = diag.new_empty((c, t, p))
    _power[(c * t, triton.cdiv(p, 256))](torch.view_as_real(field), diag, out, p, 256)
    return out


class Bank:
    """Per-frequency chronological detector. The input history is never zero padded."""

    def __init__(self, steering, scales, weights, past):
        c, n, p = steering.shape
        if (
            past.shape != (c, HISTORY, p)
            or weights.shape != (5,)
            or scales.shape != (c, p)
            or not scales.is_contiguous()
            or not 0 < p <= 16384
            or steering.dtype != torch.complex64
            or any(
                x.dtype != torch.float32 or x.device != steering.device
                for x in (past, weights, scales)
            )
        ):
            raise ValueError("inconsistent channel geometry or precision")
        self.steering = steering
        self.scales = scales
        self.weights = weights
        self.history = past.clone()
        self.zero = past.new_zeros((c, 1, p))

    def __call__(self, v):
        c, n, p = self.steering.shape
        t = len(v)
        if (
            v.shape != (t, c, n, 2)
            or v.dtype != torch.complex64
            or v.device != self.steering.device
            or not t
            or c * max(4 * t, HISTORY + 1 + t) * p >= 2**31
        ):
            raise ValueError("expected complex64 [T,C,N,2] within device index range")
        power = torch.cat((self.history, multichannel(v, self.steering)), 1)
        self.history.copy_(power[:, -HISTORY:])
        s = torch.cat((self.zero, power.cumsum(1)), 1)
        z = power.new_empty((c, len(WIDTHS), t, 2))
        _peaks[(t, len(WIDTHS), c)](s, self.scales, z, p, t, triton.next_power_of_2(p))
        score = z[:, :, :, 0] * self.weights[None, :, None]
        peak, idx = score.flatten(1).max(1)
        pix = torch.gather(z[:, :, :, 1].flatten(1), 1, idx[:, None])[:, 0]
        return torch.stack((peak, idx // t, idx % t, pix), 1)


@triton.jit
def _prefix(
    X,
    Auto,
    Out,
    P: tl.constexpr,
    K: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
):
    ch = tl.program_id(0)
    p = tl.program_id(1) * D + tl.arange(0, D)
    t = tl.arange(0, B)
    ok = (p[None, :] < P) & (t[:, None] < T)
    row = ch * T + t
    q = 2 * (2 * row[:, None] * K + p[None, :])
    x = tl.load(X + q, ok, 0.0)
    y = tl.load(X + q + 1, ok, 0.0)
    u = tl.load(X + q + 2 * K, ok, 0.0)
    v = tl.load(X + q + 2 * K + 1, ok, 0.0)
    diag = tl.load(Auto + row, t < T, 0.0)
    power = (x * x + y * y + u * u + v * v - diag[:, None]) * 0.5
    addr = ((T + 193) * ch + 193 + t[:, None]) * P + p[None, :]
    tl.store(Out + addr, tl.cumsum(power, 0), ok)


class RollingBank(Bank):
    """Rebase prefix sums at every chunk boundary, scanning only new samples."""

    def __init__(self, steering, scales, weights, past):
        super().__init__(steering, scales, weights, past)
        c, n, p = steering.shape
        self.p = p
        self.steering = torch.nn.functional.pad(steering, (0, (-p) % 32)).contiguous()
        self.reset(past)

    def reset(self, past):
        a = torch.cat((self.zero, past.cumsum(1)), 1)
        self.history = a - a[:, -1:]

    def __call__(self, v):
        c, n, k = self.steering.shape
        p = self.p
        t = len(v)
        if (
            v.shape != (t, c, n, 2)
            or v.device != self.steering.device
            or v.dtype != torch.complex64
            or not 1 <= t <= 512
            or c * max(4 * t, 193 + t) * k >= 2**31
        ):
            raise ValueError("invalid chunk")
        field = torch.bmm(
            v.permute(1, 0, 3, 2).contiguous().view(c, 2 * t, n), self.steering
        )
        diag = torch.view_as_real(v).square().sum((2, 3, 4)).T.contiguous()
        s = diag.new_empty((c, 193 + t, p))
        s[:, :193].copy_(self.history)
        b = triton.next_power_of_2(t)
        _prefix[(c, triton.cdiv(p, 32))](
            torch.view_as_real(field), diag, s, p, k, t, b, 32
        )
        torch.sub(s[:, -193:], s[:, -1:], out=self.history)
        z = s.new_empty((c, len(WIDTHS), t, 2))
        _peaks[(t, len(WIDTHS), c)](s, self.scales, z, p, t, triton.next_power_of_2(p))
        score = z[:, :, :, 0] * self.weights[None, :, None]
        peak, idx = score.flatten(1).max(1)
        pix = torch.gather(z[:, :, :, 1].flatten(1), 1, idx[:, None])[:, 0]
        return torch.stack((peak, idx // t, idx % t, pix), 1)
