"""Accumulate a same-window station covariance without inventing an image geometry.

NPZ voltage[T,C,N,2] must already share clocks and the declared tracking model.
Output R[c,pair,ant,ant] with pairs (00,11,01) in the input feed basis.
"""

import argparse
from pathlib import Path
import numpy as np
import torch

from dual_imager import covariance_sums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--time-block", type=int, default=8192)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    if args.time_block < 1:
        parser.error("positive time block required")
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
        torch_npu.npu.matmul.allow_hf32 = False
    with np.load(args.input, allow_pickle=False) as data:
        voltage = data["voltage"]
        freq = data["freq_hz"]
        basis = str(data["pol_basis"]) if "pol_basis" in data else "as supplied"
    if (
        voltage.ndim != 4
        or voltage.shape[-1] != 2
        or min(voltage.shape) == 0
        or not np.iscomplexobj(voltage)
        or not np.isfinite(voltage).all()
        or freq.shape != (voltage.shape[1],)
        or not np.all(np.isfinite(freq) & (freq > 0))
    ):
        raise ValueError("invalid voltage or sky frequency")
    results = []
    for c in range(len(freq)):
        total = None
        for start in range(0, len(voltage), args.time_block):
            x = voltage[start : start + args.time_block, c]
            real, imag = [
                torch.tensor(
                    np.ascontiguousarray(y), device=args.device, dtype=torch.float32
                )
                for y in (x.real, x.imag)
            ]
            cov = covariance_sums(real, imag)
            total = cov if total is None else total + cov
        host = (total / len(voltage)).cpu().numpy()
        results.append(host[::2] + 1j * host[1::2])
    with args.output.open("xb") as out:
        np.savez(
            out,
            R_pre_mask_XX_YY_XY=results,
            pairs=["00", "11", "01"],
            pol_basis=basis,
            freq_hz=freq,
            samples=len(voltage),
        )
    print(f"{args.device} {len(voltage)} samples, {len(freq)} frequencies, {basis}")


if __name__ == "__main__":
    main()
