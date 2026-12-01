"""Stream all six RDV70 stations into Ascend FP32 matrix multiplies with pairwise support."""

import argparse
import ctypes
from hashlib import file_digest
from itertools import combinations_with_replacement
import json
from pathlib import Path
import platform

import numpy as np

PAIRS = list(combinations_with_replacement(range(6), 2))
FRAME_COUNT = 500000


def decoder(library):
    fn = ctypes.CDLL(str(library.resolve())).rdv_decode_block
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ptr,
        ptr,
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
    ]
    fn.restype = ctypes.c_int
    return fn


def verify_members(metadata, manifest):
    rows = metadata.read_text().splitlines()[1:]
    checks = {}
    for (name, expected), row in zip(
        json.loads(manifest.read_text())["station_members"].items(), rows, strict=True
    ):
        path = Path(row.split()[0])
        with path.open("rb") as f:
            actual = file_digest(f, "sha256").hexdigest()
        if path.name != expected["member"] or actual != expected["sha256"]:
            raise ValueError(f"Station input changed: {name}")
        checks[name] = actual
    return checks


def main():
    import torch
    import torch_npu

    p = argparse.ArgumentParser(description=__doc__)
    for s in ("metadata", "manifest", "library", "cpu_archive", "output"):
        p.add_argument(s, type=Path)
    p.add_argument("--device", default="npu:1")
    p.add_argument("--block", type=int, default=5000)
    p.add_argument("--centers", nargs="+", type=int)
    args = p.parse_args()
    if args.block <= 0 or args.block > FRAME_COUNT:
        raise ValueError("Invalid block size")
    torch.npu.set_device(args.device)
    torch.npu.matmul.allow_hf32 = False
    index = torch.npu.current_device()
    if torch.device(args.device).index != index:
        raise RuntimeError("Wrong NPU")
    inputs = verify_members(args.metadata, args.manifest)
    baseline = np.load(args.cpu_archive)
    times = baseline["cpu_centers_sod"]
    known = {int(t): i for i, t in enumerate(times)}
    centers = args.centers or times.tolist()
    if len(set(centers)) != len(centers) or not set(centers) <= known.keys():
        raise ValueError("Centers outside SWIN")
    args.output.mkdir(exist_ok=True, parents=True)
    fn = decoder(args.library)
    metadata = str(args.metadata.resolve()).encode()
    device_info = {
        "device": args.device,
        "device_index": index,
        "device_name": torch.npu.get_device_name(index),
        "torch_version": str(torch.__version__),
        "torch_npu_version": str(torch_npu.__version__),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "hf32": bool(torch.npu.matmul.allow_hf32),
        "block": args.block,
        "member_sha256": inputs,
        "frames_per_window": FRAME_COUNT,
        "device_operations": "four FP32 batched Gram matrix multiplications plus FP32 mask Gram, addition and subtraction",
        "host_operations": "source-verified CPU unpack, delay, FFT, float32 cast, FP64 sum of device blocks, normalization",
    }
    results = []
    completed_blocks = 0
    for center in centers:
        total = np.zeros((256, 6, 6), dtype=np.complex128)
        counts = np.zeros((6, 6), dtype=np.uint32)
        masks = np.zeros(FRAME_COUNT, dtype=np.uint8)
        for start in range(0, FRAME_COUNT, args.block):
            size = min(args.block, FRAME_COUNT - start)
            xr = np.empty((256, size, 6), dtype=np.float32)
            yi = np.empty_like(xr)
            mask = np.empty((size, 6), dtype=np.uint8)
            err = fn(metadata, center, start, size, xr, yi, mask)
            if err:
                raise RuntimeError(f"Decoder returned {err} at {center}:{start}")
            x = torch.from_numpy(xr).to(args.device)
            y = torch.from_numpy(yi).to(args.device)
            m = torch.from_numpy(mask.astype(np.float32)).to(args.device)
            xt = x.transpose(1, 2)
            yt = y.transpose(1, 2)
            real = torch.bmm(xt, x) + torch.bmm(yt, y)
            imag = torch.bmm(yt, x) - torch.bmm(xt, y)
            support = m.T @ m
            if any(
                t.device.type != "npu" or t.device.index != index
                for t in (real, imag, support)
            ):
                raise RuntimeError("Unexpected device for Gram products")
            total.real += real.cpu().numpy()
            total.imag += imag.cpu().numpy()
            block_counts = support.cpu().numpy()
            # Counts are exact integers <= block length. Verify all 36 with independent host Boolean sums.
            check = mask.astype(np.int32)
            expected = check.T @ check
            if not np.array_equal(block_counts, expected):
                raise ValueError(f"Mask mismatch at {center}:{start}")
            counts += block_counts.astype(np.uint32)
            completed_blocks += 1
            masks[start : start + size] = mask @ (1 << np.arange(6, dtype=np.uint8))
        want = baseline["cpu_valid_ffts"][known[center]]
        if not np.array_equal([counts[i, j] for i, j in PAIRS], want):
            raise ValueError("Frozen counts mismatch")
        torch.npu.synchronize()
        path = args.output / f"npu_{center}.npz"
        np.savez_compressed(
            path,
            center_sod=center,
            rf_hz=baseline["rf_hz"],
            station=baseline["stations"],
            raw_sum=total.reshape(8, 32, 6, 6),
            valid_fft_count=counts,
            station_active_bitset=masks,
        )
        results.append(path.name)
        print(
            f"Complete MJD 54656 {center} s: {args.device}; {counts.min()}..{counts.max()} FFTs",
            flush=True,
        )
    device_info["centers_sod"] = centers
    device_info["outputs"] = results
    device_info["completed_blocks"] = completed_blocks
    device_info["spectral_bmm_count"] = 4 * completed_blocks
    device_info["pair_mask_matmul_count"] = completed_blocks
    (args.output / "device_run.json").write_text(
        json.dumps(device_info, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
