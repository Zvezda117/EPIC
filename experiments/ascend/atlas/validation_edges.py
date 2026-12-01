"""Archive full image products for RF order/block tails, analytic sources, self edges and CUDA GCF."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import importlib.util
import numpy as np
import torch

from validation_cases import ROOT, save_case
from dual_imager import exact_response, grid_response, main as image_cli, moff, oracle
from epic_aperture import epic_grid_response, epic_texture_dim


def cli(tmp, tag, v, pos, hz, n, spacing, device, block, *, epic=False, mmap=False):
    source, result = tmp / (tag + ".npz"), tmp / (tag + "-out.npz")
    extra = []
    if mmap:
        source = tmp / (tag + ".npy")
        np.save(source, v)
        geo = tmp / (tag + "-geometry.npz")
        np.savez(geo, enu_m=pos, freq_hz=hz)
        extra = ["--geometry", str(geo)]
    else:
        np.savez(source, voltage=v, enu_m=pos, freq_hz=hz)
    argv = [
        "dual_imager",
        "--input",
        str(source),
        "--output",
        str(result),
        "--save-vis",
        "--device",
        device,
        "--size",
        str(n),
        "--spacing",
        str(spacing),
        "--time-block",
        str(block),
        "--remove-auto",
        *extra,
    ]
    if epic:
        argv += ["--aperture", "epic"]
    with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        image_cli()
    return dict(np.load(result, allow_pickle=False))


def cli_group(
    tmp,
    output,
    group,
    tag,
    v,
    pos,
    hz,
    n,
    spacing,
    device,
    *,
    block=32,
    epic=False,
    reverse=False,
):
    data = cli(tmp, tag, v, pos, hz, n, spacing, device, block, epic=epic, mmap=reverse)
    alternate = (
        cli(
            tmp,
            tag + "-reversed",
            v[:, ::-1],
            pos,
            hz[::-1],
            n,
            spacing,
            device,
            len(v),
        )
        if reverse
        else None
    )
    axis = data["direction_cosine_axis"]
    l, m = np.meshgrid(axis, axis)
    for ch, freq in enumerate(hz):
        if epic:
            _, _, ap, corr = epic_grid_response(
                pos, freq, n, spacing, 2, epic_texture_dim(hz[0]), 2
            )
        else:
            _, _, ap = grid_response(pos, freq, n, spacing, l, m)
            corr = np.ones((n, n))
        for method in ("moff", "fx_matched", "fx_3d"):
            a = exact_response(pos, freq, l, m) if method == "fx_3d" else ap
            gold = oracle(v[:, ch], a, True).reshape(n, n, 4)
            if method != "fx_3d":
                gold *= corr[:, :, None]
            # Use the analytic zero where the physical test has solely one stand.
            if group == "self" and tag == "one-antenna":
                gold.fill(0)
            if group == "self" and tag == "disjoint":
                gold[:, :, :2] = 0
            if group == "point":
                # The four arms and the centre have integer aperture positions.
                # Dirichlet sum per arm for source at (l,m)=(1/4,-1/8).
                field = (
                    1 + 2 * np.cos(np.pi * (l - 0.25)) + 2 * np.cos(np.pi * (m + 0.125))
                )
                analytic = (field**2 - 5)[:, :, None] * np.array([1.0, 1.0, 0.0, -1.0])
                np.testing.assert_allclose(gold, analytic, atol=1.3e-5)
                gold = analytic
            key = f"{tag}-{ch:02}-{method}"
            covariance = data["R_pre_mask_XX_YY_XY"][ch]
            sample = v[:, ch].astype(np.complex128)
            true_cov = np.stack(
                [
                    sample[:, :, p].T @ sample[:, :, q].conj() / len(v)
                    for p, q in ((0, 0), (1, 1), (0, 1))
                ]
            )
            extra = dict(
                rf_hz=freq,
                channel=ch,
                enu_m=pos,
                voltage=v[:, ch],
                response=a.reshape(n, n, -1),
                covariance_device=covariance,
                covariance_reference=true_cov,
                covariance_difference=covariance - true_cov,
                power_correction=corr,
                comparison="NPU image versus independent host electric fields; analytic model for point and one-stand controls",
            )
            if alternate is not None:
                alt = alternate[method][-ch - 1]
                extra.update(
                    reverse_aligned=alt,
                    difference_desc_tail_minus_reverse_full=data[method][ch] - alt,
                    reverse_order_axis=alternate["freq_hz"],
                    descending_axis=hz,
                    covariance_reverse_aligned=alternate["R_pre_mask_XX_YY_XY"][
                        -ch - 1
                    ],
                )
                save_case(
                    output / group,
                    f"{key}-reverse",
                    alt,
                    gold,
                    axis,
                    data["valid_sky"],
                    **extra,
                )
            save_case(
                output / group,
                key,
                data[method][ch],
                gold,
                axis,
                data["valid_sky"],
                **extra,
            )


def edges(out, dev):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        rng = np.random.default_rng(53)
        hz = np.array(
            [
                8417525000.0,
                2232990000.0,
                2147500000.0,
                2147475000.0,
                1575420000.0,
                159375000.0,
            ]
        )
        v = (
            rng.normal(size=(19, 6, 5, 2)) + 1j * rng.normal(size=(19, 6, 5, 2))
        ).astype("F")
        pos = rng.uniform(-0.03, 0.03, (5, 3))
        cli_group(
            tmp,
            out,
            "rf-axis",
            "descending",
            v,
            pos,
            hz,
            16,
            0.5,
            dev,
            block=7,
            reverse=True,
        )
        hz = np.array([8417525000.0])
        waves = 0.5 * np.array(
            [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
        )
        ph = np.exp(-2j * np.pi * (waves[:, 0] * 0.25 - waves[:, 1] * 0.125))
        point = np.stack([ph, 1j * ph], -1)[None, None].astype("F")
        cli_group(
            tmp,
            out,
            "point",
            "analytic-five",
            point,
            waves * (299792458.0 / hz[0]),
            hz,
            16,
            0.5,
            dev,
        )
        rng = np.random.default_rng(3)
        shape = (8, 1, 1, 2)
        one = (20 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))).astype("F")
        hz = np.array([159375000.0])
        cli_group(
            tmp,
            out,
            "self",
            "one-antenna",
            one,
            np.zeros((1, 3)),
            hz,
            16,
            0.5,
            dev,
            epic=True,
        )
        mixed = np.zeros((8, 1, 3, 2), "F")
        mixed[::2, 0, 0, 0] = 12 + 16j
        mixed[::2, 0, 1, 1] = 10j
        mixed[1::2, 0, 2, :] = [16j, 20]
        cli_group(
            tmp,
            out,
            "self",
            "disjoint",
            mixed,
            np.array([[-0.5, 0.1, 0], [0.6, -0.2, 0], [0.32, 0.2, 0]]),
            hz,
            16,
            0.5,
            dev,
            epic=True,
        )
        try:
            cli(
                tmp,
                "reject",
                np.ones((2, 1, 3, 2), "F"),
                np.array([[-500, 0, 0], [0, 0, 0], [500, 0, 0]]),
                hz,
                16,
                0.5,
                dev,
                2,
                epic=True,
            )
        except ValueError as exc:
            (out / "self" / "rejected.json").write_text(
                json.dumps({"reason": str(exc), "images_produced": False})
            )
        else:
            raise ValueError("upstream out-of-grid regression expected rejection")
    spec = importlib.util.spec_from_file_location(
        "existing_cuda_regression", ROOT / "tests/test_ascend_cuda_oracle.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def capture(
        enu,
        hz,
        spacing,
        support,
        dim,
        oversample,
        x,
        y,
        remove,
        host_math,
        predicted,
        expected,
        raw_corr,
    ):
        n = len(host_math)
        t = len(x)
        voltage = np.stack([x, y], -1).astype("F")
        ix, w, a, corr = epic_grid_response(
            enu, hz, n, spacing, support, dim, oversample
        )
        axis = np.fft.fftshift(np.fft.fftfreq(n, d=spacing))
        l, m = np.meshgrid(axis, axis)

        def tensor(x):
            return torch.as_tensor(
                np.ascontiguousarray(x), device=dev, dtype=torch.float32
            )

        measured = (
            moff(
                tensor(voltage.real),
                tensor(voltage.imag),
                torch.as_tensor(ix, device=dev),
                tensor(w),
                (tensor(a.real), tensor(a.imag)),
                n,
                remove,
                None,
                "asdsip",
            )
            .cpu()
            .numpy()
            .reshape(n, n, 4)
            * corr[:, :, None]
        )
        inverse_scale = t * n / (64**2) * (n * oversample) ** 4
        ref = np.fft.fftshift(expected.transpose(1, 0, 2), axes=(0, 1)) / inverse_scale
        save_case(
            out / "gcf-cuda",
            f"autoremoval-{int(remove)}",
            measured,
            ref,
            axis,
            l * l + m * m <= 1,
            rf_hz=hz,
            enu_m=enu,
            voltage=voltage,
            cpu_host_math=host_math,
            legacy_layout_cpp=expected,
            legacy_layout_host=predicted,
            legacy_layout_diff=predicted - expected,
            legacy_to_centered_scale=inverse_scale,
            raw_correction_grid=raw_corr,
            power_correction=corr,
            comparison="NPU native MOFF versus unmodified upstream CUDA regression C++ reference executed on CPU",
        )

    mod.GcfCudaConventionTest.compare(capture)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", required=True)
    args = p.parse_args()
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
        torch_npu.npu.matmul.allow_hf32 = False
    edges(args.out, args.device)
