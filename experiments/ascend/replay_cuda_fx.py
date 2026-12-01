"""Replay the upstream CUDA benchmark's exact two-channel/16-pixel oracle sample on Ascend."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/ascend"))
from dual_imager import covariance_sums, fx_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
        torch_npu.npu.matmul.allow_hf32 = False
    benchmark = ROOT / "src/fx/benchmark_api.py"
    text = benchmark.read_text()
    # Execute only the unchanged deterministic NumPy fixture, before any native
    # library is constructed. Generating only two channels would alter the RNG.
    fixture = text[
        text.index("rng = np.random.default_rng(") : text.index(
            "start = time.perf_counter()"
        )
    ]
    env = {"np": np}
    exec(compile(fixture, str(benchmark), "exec"), env)
    v, pos, freq, dirs, center, gain = (
        env[k] for k in ("v", "pos", "freq", "dirs", "center", "gain")
    )
    channels, pixels = np.array([0, 127]), np.arange(16) * 257
    spec = importlib.util.spec_from_file_location(
        "cuda_test_oracle", ROOT / "tests/test_lband_fx.py"
    )
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    expected = oracle.direct_oracle(
        v[:, channels], pos, freq[channels], dirs[pixels], center, gain[channels]
    )
    actual = []

    def tensor(x):
        return torch.tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=args.device
        )

    for ch in channels:
        calibrated = v[:, ch] * gain[ch]
        cov = covariance_sums(tensor(calibrated.real), tensor(calibrated.imag)) / len(v)
        phase = np.exp(
            2j * np.pi * freq[ch] / 299792458.0 * ((dirs[pixels] - center) @ pos.T)
        )
        actual.append(
            fx_image(cov, (tensor(phase.real), tensor(phase.imag)), False).cpu().numpy()
        )
    actual = np.array(actual)
    delta = abs(actual - expected)
    np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=4e-5)
    historical = json.loads((ROOT / "src/fx/API_BENCHMARK.json").read_text())
    print(
        json.dumps(
            dict(
                kind="same synthetic CUDA fixture; NPU sample correctness only",
                device=args.device,
                full_fixture_shape=list(v.shape),
                full_image_pixels=len(dirs),
                seed=20261002,
                channels=channels.tolist(),
                pixel_ids=pixels.tolist(),
                outputs=list(expected.shape),
                cuda_benchmark_script_sha256=hashlib.sha256(
                    benchmark.read_bytes()
                ).hexdigest(),
                volts_full_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
                numpy_version=np.__version__,
                h_slots=np.flatnonzero(gain[0, :, 0]).tolist(),
                v_slots=np.flatnonzero(gain[0, :, 1]).tolist(),
                npu_peak_scaled=float(delta.max() / abs(expected).max()),
                npu_max_abs=float(delta.max()),
                npu_max_abs_xx_yy_rexy_imxy=delta.max(axis=(0, 1)).tolist(),
                sampled_npu=actual.tolist(),
                cuda_reference_file="src/fx/API_BENCHMARK.json",
                historical_cuda_full_shape_median_ms=historical["image_wall_median_ms"],
                historical_cuda_sample_max_abs=historical["oracle_max_abs"],
                cuda_pixel_arrays_available=False,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
