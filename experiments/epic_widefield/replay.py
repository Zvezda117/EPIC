"""Replay calibrated EPIC inputs on CPU, CUDA+native CUDA FX, or Ascend."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/python"))
from field_kernel import C, design, exact_field
from field_imager import FieldImager, configure


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(device):
    paths = [
        Path(__file__),
        ROOT / "src/python/field_kernel.py",
        ROOT / "src/python/field_imager.py",
    ]
    if device.startswith("npu"):
        paths.append(ROOT / "src/ascend/asdsip_fft.py")
    if device.startswith("cuda"):
        paths.extend([ROOT / "src/python/lband_fx.py", ROOT / "src/fx/lband_fx.cu"])
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def check_native(v, enu, hz, lm, device):
    from lband_fx import FXImager

    dirs = np.column_stack((lm, np.sqrt(1 - (lm**2).sum(1))))
    with FXImager(
        enu,
        [hz],
        dirs,
        [0.0, 0.0, 1.0],
        ntime=len(v),
        device=torch.device(device).index,
        remove_autocorr=True,
    ) as fx:
        got = fx.image(v[:, None])[0]
    x, y = v.astype(complex).transpose(2, 0, 1)
    a = exact_field(enu * (hz / C), lm)

    def plane(l, r):
        cov = l.T @ r.conj() / len(v)
        np.fill_diagonal(cov, 0)
        return ((a @ cov) * a.conj()).sum(1)

    xy = plane(x, y)
    expected = np.column_stack((plane(x, x).real, plane(y, y).real, xy.real, xy.imag))
    ratio = np.linalg.norm(got - expected, axis=0) / np.maximum(
        np.linalg.norm(expected, axis=0), 1e-24
    )
    if not np.all(np.isfinite(ratio)) or np.max(ratio) > 1e-4:
        raise ValueError(f"native CUDA FX failed: {ratio}")
    return got, ratio.tolist()


def run(path, out, device, block):
    meta = configure(device)
    meta.update(
        sha256=sha(path),
        device=device,
        block=block,
        numpy=np.__version__,
        torch=torch.__version__,
        python=sys.version.split()[0],
        source_sha256=sources(device),
    )
    if device.startswith("cuda"):
        import os

        meta["cuda_library_sha256"] = sha(
            Path(
                os.getenv("EPIC_FX_LIBRARY", ROOT / "src/fx/libepic_fx.so")
            ).expanduser()
        )
    with np.load(path) as z:
        v, enu, freq = z["voltage"], z["enu_m"], z["freq_hz"]
        size, spacing, radius = z["grid"].tolist() if "grid" in z else (64, 0.5, 45.0)
        origin = z["origin"] if "origin" in z else enu.mean(0)
    if (
        v.dtype != np.complex64
        or v.shape[1:] != (len(freq), len(enu), 2)
        or not np.all(np.isfinite(freq) & (freq > 0))
        or not len(freq)
    ):
        raise ValueError("expected finite RF and complex64 inputs")
    out.mkdir(parents=True, exist_ok=False)
    meta.update(shape=v.shape, grid=[size, spacing, radius], cases=[])
    for ch, hz in enumerate(freq):
        xyz = (enu - origin) * (hz / C)
        ap = design(xyz, int(size), spacing, radius)
        im = FieldImager(ap, device)
        voltage = v[:, ch]
        product = dict(lm=im.lm, hz=hz, ch=ch, image=im.image(voltage, block))
        case = dict(ch=ch)
        if device.startswith("cuda"):
            product["cuda_fx"], case["cuda_fx_l2"] = check_native(
                voltage, enu, hz, im.lm, device
            )
        name = out / f"ch{ch:03d}.npz"
        np.savez_compressed(name, **product)
        meta["cases"].append(dict(**case, file=name.name, sha256=sha(name)))
        if ch % 32 == 0:
            print(name, flush=True)
    (out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--block", type=int, default=64)
    args = parser.parse_args()
    run(args.input, args.output, args.device, args.block)
