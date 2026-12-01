"""Stream every AAVS2 fine channel through the repository kernels on NPU:0."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "ascend"))
from compact_grid import CompactGrid
from dual_imager import covariance_sums, exact_response, fx_image, grid_response, moff
from epic_aperture import epic_grid_response, epic_texture_dim


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device="npu:0")


def run(channel, v, enu, feeds, gains, hz, uv_hz, output, block):
    size, spacing = 64, 0.5
    axis = np.fft.fftshift(np.fft.fftfreq(size, d=spacing))
    east, north = np.meshgrid(axis, axis)
    exact = exact_response(enu, hz, east, north)
    exact = (tensor(exact.real), tensor(exact.imag))
    footprints = {}
    results = {}
    for name in ("bilinear", "epic"):
        if name == "bilinear":
            ix, w, a = grid_response(enu, hz, size, spacing, east, north)
            corr = np.ones((size, size))
        else:
            ix, w, a, corr = epic_grid_response(
                enu, hz, size, spacing, texture_dim=epic_texture_dim(hz)
            )
        footprints[name] = (
            torch.as_tensor(ix, device="npu:0"),
            tensor(w),
            (tensor(a.real), tensor(a.imag)),
            CompactGrid.from_footprint(ix, w, size, "npu:0"),
            tensor(corr.reshape(-1, 1)),
        )
        results[name + "_response_correction"] = corr
    height = np.exp(2j * np.pi * (hz / 299792458.0) * (enu[:, 2] - enu[:, 2].mean()))
    for variant in ("raw", "flagged", "solar"):
        sums, beams = None, {}
        for start in range(0, len(v), block):
            data = np.asarray(v[start : start + block])
            if variant == "flagged":
                data = data * feeds
            elif variant == "solar":
                data = (data.conj() * feeds * gains * height[:, None]).astype(
                    np.complex64
                )
            re, im = tensor(data.real), tensor(data.imag)
            c = covariance_sums(re, im)
            sums = c if sums is None else sums + c
            # All-band dense and compact, for both geometrical-response models.
            if variant == "raw":
                continue
            for name, (ix, w, a, compact, corr) in footprints.items():
                for kind, grid in (("dense", None), ("compact", compact)):
                    key = name + "_" + kind
                    b = moff(re, im, ix, w, a, size, True, None, "asdsip", grid) * len(
                        data
                    )
                    beams[key] = b if key not in beams else beams[key] + b
        covariance = sums / len(v)
        host = covariance.cpu().numpy()
        results[variant + "_R"] = host[::2] + 1j * host[1::2]
        results[variant + "_fx"] = (
            fx_image(covariance, exact, True).reshape(size, size, 4).cpu().numpy()
        )
        if variant != "raw":
            for name, (ix, w, a, compact, corr) in footprints.items():
                results[f"{variant}_{name}_matched_fx"] = (
                    (fx_image(covariance, a, True) * corr)
                    .reshape(size, size, 4)
                    .cpu()
                    .numpy()
                )
                for kind in ("dense", "compact"):
                    results[f"{variant}_{name}_{kind}"] = (
                        (beams[name + "_" + kind] / len(v) * corr)
                        .reshape(size, size, 4)
                        .cpu()
                        .numpy()
                    )
    if not all(np.isfinite(x).all() for x in results.values()):
        raise ValueError("non-finite device output")
    results.update(
        channel=channel,
        freq_hz=hz,
        archive_freq_hz=uv_hz,
        axis=axis,
        valid_sky=east * east + north * north <= 1,
        feed_mask=feeds,
        frames=len(v),
        enu_m=enu,
    )
    temp = output.with_suffix(".partial.npz")
    np.savez_compressed(temp, **results)
    os.replace(temp, output)
    print("complete", channel, output.stat().st_size, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--block", type=int, default=32)
    args = p.parse_args()
    if args.block < 1:
        p.error("positive --block required")
    args.out.mkdir(parents=True, exist_ok=True)
    torch_npu.npu.set_device("npu:0")
    torch_npu.npu.matmul.allow_hf32 = False
    with (
        np.load(args.input, allow_pickle=False) as obj,
        tempfile.TemporaryDirectory(dir=args.out) as work,
    ):
        raw = obj["raw"]
        enu = obj["enu_m"]
        feeds = obj["feeds"]
        gains = obj["gains"]
        hz = obj["freq_hz"]
        uv_hz = obj["uv_hz"]
        n = raw.shape[0] // 32
        if raw.shape != (131200, 256, 2, 2):
            raise ValueError("unexpected raw capture dimensions")
        z = np.lib.format.open_memmap(
            Path(work) / "channels.npy",
            mode="w+",
            dtype=np.complex64,
            shape=(32, n, 256, 2),
        )
        for t in range(0, n, 64):
            q = raw[t * 32 : min(t + 64, n) * 32].reshape(-1, 32, 256, 2, 2)
            spectrum = np.fft.fftshift(
                np.fft.fft(q[..., 0] + 1j * q[..., 1], axis=1, norm="ortho"), axes=1
            )
            z[:, t : min(t + 64, n)] = spectrum.transpose(1, 0, 2, 3)
        del raw
        for channel in range(32):
            out = args.out / f"channel-{channel:02d}.npz"
            if out.exists():
                with np.load(out, allow_pickle=False) as prior:
                    if "solar_epic_compact" not in prior or prior["channel"] != channel:
                        raise ValueError(f"unexpected existing {out}")
                continue
            run(
                channel,
                z[channel],
                enu,
                feeds,
                gains,
                hz[channel],
                uv_hz[channel],
                out,
                args.block,
            )


if __name__ == "__main__":
    main()
