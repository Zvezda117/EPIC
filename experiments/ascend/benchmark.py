"""Measure the two resident-device pipelines, one channel and one integrated image per call.

Run in three fresh processes with --replicate 0, 1, 2. JSON records individual
synchronized wall times. The field/oracle diagnostics are outside this timing.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "ascend"))
from dual_imager import (
    butterfly_plan,
    covariance_sums,
    exact_response,
    fx_image,
    grid_response,
    moff,
)


def timed(call, sync):
    sync()
    start = time.perf_counter_ns()
    value = call()
    sync()
    return value, (time.perf_counter_ns() - start) * 1e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--replicate", type=int, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--spacing", type=float, default=0.5)
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument(
        "--native-epic",
        action="store_true",
        help="EPIC spheroidal GCF and native SiP FFT vs butterfly and 3D FX",
    )
    args = parser.parse_args()
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
        torch_npu.npu.matmul.allow_hf32 = False
        sync = torch_npu.npu.synchronize
    else:
        sync = lambda: None

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), dtype=torch.float32, device=args.device
        )

    tick = time.perf_counter()
    with np.load(args.input, allow_pickle=False) as data:
        v, enu, hz = data["voltage"][:, 0], data["enu_m"], float(data["freq_hz"][0])
    load_ms = (time.perf_counter() - tick) * 1000
    axis = np.fft.fftshift(np.fft.fftfreq(args.size, d=args.spacing))
    l, m = np.meshgrid(axis, axis)
    plan, setup_fft = timed(
        lambda: butterfly_plan(args.size, args.device, torch.float32), sync
    )
    rng = np.random.default_rng(394)
    # Same subarrays across lengths and process replicates. Every antenna
    # selection stays paired between MOFF and FX.
    permutation = rng.permutation(len(enu))
    records = []
    for count in sorted({min(8, len(enu)), len(enu)}):
        take = permutation[:count]
        pos = enu[take]
        if args.native_epic:
            from epic_aperture import epic_grid_response, epic_texture_dim

            (ix, w, b, corr), setup_grid = timed(
                lambda: epic_grid_response(
                    pos, hz, args.size, args.spacing, texture_dim=epic_texture_dim(hz)
                ),
                sync,
            )
            correction = tensor(corr.reshape(-1, 1))
        else:
            (ix, w, b), setup_grid = timed(
                lambda: grid_response(pos, hz, args.size, args.spacing, l, m), sync
            )
        a, setup_direction = timed(lambda: exact_response(pos, hz, l, m), sync)
        (idx, weight, mb, fa), transfer_geometry = timed(
            lambda: (
                torch.tensor(ix, device=args.device),
                tensor(w),
                (tensor(b.real), tensor(b.imag)),
                (tensor(a.real), tensor(a.imag)),
            ),
            sync,
        )
        geometry_mask = l * l + m * m <= 1
        for length in sorted({min(8, len(v)), min(64, len(v))}):
            x = v[:length, take]
            (re, im), transfer_input = timed(
                lambda: (tensor(x.real), tensor(x.imag)), sync
            )

            def run_moff(cache=True, fft="butterfly"):
                output = moff(
                    re,
                    im,
                    idx,
                    weight,
                    mb,
                    args.size,
                    True,
                    plan if cache else None,
                    fft,
                )
                return output * correction if args.native_epic else output

            def run_fx():
                return fx_image(covariance_sums(re, im) / length, fa, True)

            def matched():
                output = fx_image(covariance_sums(re, im) / length, mb, True)
                return output * correction if args.native_epic else output

            runs = {
                "moff_cached": run_moff,
                "fx_3d": run_fx,
                "moff_uncached": lambda: run_moff(False),
            }
            if args.native_epic:
                runs["moff_asdsip"] = lambda: run_moff(fft="asdsip")
            samples = {k: [] for k in runs}
            for step in range(args.warm + args.repeat):
                for key in np.random.default_rng(
                    step + 1000 * args.replicate
                ).permutation(list(runs)):
                    _, ms = timed(runs[key], sync)
                    if step >= args.warm:
                        samples[key].append(ms)
            cov, corr_ms = timed(lambda: covariance_sums(re, im) / length, sync)
            val, imaging_ms = timed(lambda: fx_image(cov, fa, True), sync)
            exact, transfer_out = timed(lambda: val.cpu().numpy(), sync)
            grid = (
                run_moff(fft="asdsip" if args.native_epic else "butterfly")
                .cpu()
                .numpy()
            )
            same = matched().cpu().numpy()
            scale = float(np.max(abs(same)))
            paired = float(np.max(abs(grid - same)) / max(scale, 1e-15))
            if paired > 4e-5:
                raise RuntimeError(f"matched-response arithmetic {paired} exceeds 4e-5")
            quality = {}
            for radius in (10, 90):
                mask = geometry_mask & (
                    l * l + m * m <= np.sin(np.deg2rad(radius)) ** 2
                )
                subset = mask.ravel()
                # Gate XX/first measured feed. Absolute all-product arithmetic is
                # recorded separately. Angular selection never changes FFT size.
                ref = exact[subset, 0].astype(float)
                quality[str(radius)] = float(
                    np.linalg.norm(grid[subset, 0] - ref)
                    / max(np.linalg.norm(ref), 1e-15)
                )
            records.append(
                dict(
                    n=count,
                    t=length,
                    antenna_indices=take.tolist(),
                    resident_ms=samples,
                    matched_scaled_max=paired,
                    model_relative_l2_xx=quality,
                    setup_grid_ms=setup_grid,
                    setup_direction_ms=setup_direction,
                    geometry_h2d_ms=transfer_geometry,
                    input_h2d_ms=transfer_input,
                    output_d2h_ms=transfer_out,
                    covariance_ms=corr_ms,
                    fx_imaging_ms=imaging_ms,
                )
            )
    with args.output.open("x") as out:
        json.dump(
            dict(
                input=args.input.name,
                rf_hz=hz,
                device=args.device,
                torch=torch.__version__,
                replicate=args.replicate,
                grid=args.size,
                spacing=args.spacing,
                warmup=args.warm,
                aperture="epic" if args.native_epic else "bilinear",
                repeats=args.repeat,
                load_ms=load_ms,
                fft_plan_ms=setup_fft,
                boundary="synchronized resident host wall time, no diagnostic D2H or disk",
                cases=records,
            ),
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
