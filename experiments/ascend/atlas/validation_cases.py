"""Regenerate the full upstream fixed FX fixture and its independent CPU array references."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/ascend"))
from dual_imager import covariance_sums, fx_image

PRODUCTS = np.array(["XX", "YY", "ReXY", "ImXY"])


def save_case(folder, name, device, reference, axis, mask, **extra):
    path = folder / (name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    measured, reference = np.asarray(device), np.asarray(reference)
    if measured.shape != reference.shape or measured.shape != (len(axis), len(axis), 4):
        raise ValueError(f"image or axis mismatch for {name}")
    np.savez_compressed(
        path,
        device=measured,
        reference=reference,
        difference=measured.astype(np.float64) - reference.astype(np.float64),
        axis_l=axis,
        axis_m=axis,
        valid=np.asarray(mask, bool),
        products=PRODUCTS,
        **extra,
    )


def cpu_cov(v, a, dtype):
    v, a = v.astype(dtype), a.astype(dtype)
    covariances, output = [], []
    for left, right in ((0, 0), (1, 1), (0, 1)):
        cov = (v[:, :, left].T @ v[:, :, right].conj()) / len(v)
        covariances.append(cov)
        val = np.einsum("pi,pi->p", a @ cov, a.conj())
        output.append(val.real)
        if left != right:
            output.append(val.imag)
    return np.asarray(covariances), np.stack(output, axis=-1)


def fixed_cuda(output, device):
    source = (ROOT / "src/fx/benchmark_api.py").read_text()
    env = {"np": np}
    exec(
        compile(
            source[
                source.index("rng = np.random.default_rng(") : source.index(
                    "start = time.perf_counter()"
                )
            ],
            "upstream_numpy_fixture",
            "exec",
        ),
        env,
    )
    v, pos, gain, dirs, center, freq = (
        env[k] for k in ("v", "pos", "gain", "dirs", "center", "freq")
    )
    spec = importlib.util.spec_from_file_location(
        "fixed_dft", ROOT / "tests/test_lband_fx.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        inputs / "upstream-fixed-fixture.npz",
        voltage=v,
        enu_m=pos,
        freq_hz=freq,
        unit_directions=dirs,
        phase_center=center,
        gain=gain,
    )
    pixels = np.arange(16) * 257
    original = module.direct_oracle(
        v[:, [0, 127]], pos, freq[[0, 127]], dirs[pixels], center, gain[[0, 127]]
    )
    axis = dirs[:64, 0]
    mask = ((dirs[:, 0] ** 2 + dirs[:, 1] ** 2) <= 1).reshape(64, 64)
    delay = ((dirs - center) @ pos.T) / 299792458.0
    result = []

    def tensor(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=device
        )

    for ch, hz in enumerate(freq):
        calibrated = v[:, ch] * gain[ch]
        a = np.exp(2j * np.pi * hz * delay)
        cov_npu = covariance_sums(
            tensor(calibrated.real), tensor(calibrated.imag)
        ) / len(v)
        actual = (
            fx_image(cov_npu, (tensor(a.real), tensor(a.imag)), False).cpu().numpy()
        )
        c = cov_npu.cpu().numpy()
        c64, ref = cpu_cov(calibrated, a, np.complex128)
        c32, ref32 = cpu_cov(calibrated, a, np.complex64)
        np.testing.assert_allclose(actual, ref, rtol=4e-5, atol=4e-5)
        np.testing.assert_allclose(ref32, ref, rtol=4e-5, atol=4e-5)
        extra = dict(
            cpu_float32=ref32.reshape(64, 64, 4),
            cpu_float32_minus_float64=(ref32 - ref).reshape(64, 64, 4),
            covariance_npu=c[::2] + 1j * c[1::2],
            covariance_cpu64=c64,
            covariance_cpu32=c32,
            rf_hz=hz,
            channel=ch,
            positions_m=pos,
            gain=gain[ch],
            directions_enu=dirs.reshape(64, 64, 3),
            comparison="NPU exact FX versus independent NumPy complex128 covariance projection",
        )
        if ch in (0, 127):
            gold = original[int(ch == 127)]
            np.testing.assert_allclose(actual[pixels], gold, rtol=4e-5, atol=4e-5)
            np.testing.assert_allclose(ref[pixels], gold, rtol=1e-11, atol=1e-11)
            extra.update(
                direct_pixel_ids=pixels,
                upstream_direct_oracle=gold,
                device_minus_upstream_direct=actual[pixels] - gold,
            )
        save_case(
            output / "cuda-fixed",
            f"ch-{ch:03}",
            actual.reshape(64, 64, 4),
            ref.reshape(64, 64, 4),
            axis,
            mask,
            **extra,
        )
        result.append(
            dict(
                channel=ch,
                hz=hz,
                max_abs=float(abs(actual - ref).max()),
                cpu32_vs_cpu64_max_abs=float(abs(ref32 - ref).max()),
                peak_scaled=float(abs(actual - ref).max() / abs(ref).max()),
            )
        )
    metadata = dict(
        device=device,
        ntime=len(v),
        raw_voltage_shape=list(v.shape),
        raw_voltage_hash=hashlib.sha256(v.tobytes()).hexdigest(),
        npu_shape=[len(freq), 64, 64, 4],
        records=result,
        history=json.loads((ROOT / "src/fx/API_BENCHMARK.json").read_text()),
        historical_cuda_pixel_arrays_available=False,
    )
    (output / "cuda-fixed" / "summary.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
        torch_npu.npu.matmul.allow_hf32 = False
    fixed_cuda(args.out, args.device)
