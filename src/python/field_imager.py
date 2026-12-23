"""One FFT per time/polarization and complex finite-field EPIC weights."""

from pathlib import Path
import sys
import numpy as np
import torch

from field_kernel import directions


def configure(device):
    dev = device.split(":")[0]
    if dev == "cpu":
        return {"fft": "torch.fft-cpu"}
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        return {
            "fft": "cuFFT",
            "gpu": torch.cuda.get_device_name(device),
            "cuda": torch.version.cuda,
        }
    if dev == "npu":
        import acl
        import torch_npu

        torch_npu.npu.set_device(device)
        torch_npu.npu.matmul.allow_hf32 = False
        return {
            "fft": "ASDSIP",
            "soc": acl.get_soc_name(),
            "torch_npu": torch_npu.__version__,
            "hf32": bool(torch_npu.npu.matmul.allow_hf32),
        }
    raise ValueError("expected cpu, cuda:N or npu:N")


def _products(r, i):
    x, y = r.unbind(-1)
    u, v = i.unbind(-1)
    return torch.stack(
        (x * x + u * u, y * y + v * v, x * y + u * v, u * y - x * v), dim=-1
    )


def _packed(ap):
    """Group contributors to each cell. Keep collisions in antenna order."""
    cells = ap.cells().ravel()
    order = np.argsort(cells, kind="stable")
    rows, first, counts = np.unique(cells[order], return_index=True, return_counts=True)
    slots = np.arange(len(order)) - np.repeat(first, counts)
    idx = np.zeros((len(rows), max(counts)), dtype=np.int64)
    weights = np.zeros_like(idx, dtype=complex)
    pick = np.repeat(np.arange(len(rows)), counts), slots
    idx[pick] = order // ap.weights.shape[1]
    weights[pick] = ap.weights.ravel()[order]
    return rows, idx, weights


class FieldImager:
    """Voltage blocks in [time, physical antenna, feed], outputs [pixel, 4]."""

    def __init__(self, ap, device):
        self.device = device
        self.size = ap.size
        self.nstand = len(ap.weights)
        self.lm, pixels = directions(ap.size, ap.spacing, ap.radius_deg)
        rows, antenna, weight = _packed(ap)

        def tensor(a, dtype=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

        self.rows = tensor(rows, torch.long)
        self.antenna = tensor(antenna.ravel(), torch.long)
        self.wr = tensor(weight.real[..., None])
        self.wi = tensor(weight.imag[..., None])
        # Read unshifted Fourier output directly and skip out-of-field pixels.
        x, y = (
            (i + ap.size // 2) % ap.size for i in (pixels % ap.size, pixels // ap.size)
        )
        self.pixels = tensor(y * ap.size + x, torch.long)
        self.correction = tensor(ap.inverse(self.lm)[:, None] ** 2)
        self.auto = tensor(abs(ap.response(self.lm)) ** 2)
        self.sip = None
        if device.startswith("npu"):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ascend"))
            from asdsip_fft import positive_fft2

            self.sip = positive_fft2

    def field(self, re, im):
        t = len(re)

        def gather(v):
            return v.index_select(1, self.antenna).reshape(t, *self.wr.shape[:2], 2)

        def fill(w):
            out = w.new_zeros((t, self.size**2, 2))
            out.index_copy_(1, self.rows, w.sum(2))
            return out.reshape(t, self.size, self.size, 2).permute(0, 3, 1, 2)

        a, b = gather(re), gather(im)
        r = fill(a * self.wr - b * self.wi)
        i = fill(a * self.wi + b * self.wr)
        if self.sip is not None:
            r, i = self.sip(r, i)
        else:
            z = torch.fft.ifft2(torch.complex(r, i), norm="forward")
            r, i = z.real, z.imag

        def pick(v):
            return v.flatten(2).index_select(2, self.pixels).transpose(1, 2)

        return pick(r), pick(i)

    def image(self, voltage, block=64, remove_auto=True):
        v = np.asarray(voltage, dtype=np.complex64)
        if (
            v.ndim != 3
            or v.shape[1:] != (self.nstand, 2)
            or not len(v)
            or not np.isfinite(v).all()
            or not isinstance(block, int)
            or block < 1
        ):
            raise ValueError("need nonempty finite voltage[T,N,2] and positive block")
        r, i = (
            torch.as_tensor(np.ascontiguousarray(a), device=self.device)
            for a in (v.real, v.imag)
        )
        power = autos = None
        for j in range(0, len(v), block):
            x, y = r[j : j + block], i[j : j + block]
            p = _products(*self.field(x, y)).sum(0)
            power = p if power is None else power + p
            if remove_auto:
                a = _products(x, y).sum(0)
                autos = a if autos is None else autos + a
        out = power * self.correction
        if remove_auto:
            out = out - self.auto @ autos
        result = (out / len(v)).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("nonfinite image")
        return result
