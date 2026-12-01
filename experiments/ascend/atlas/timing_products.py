"""Replay every timed workload and export its full images outside the timing boundary."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/ascend"))
from dual_imager import (
    butterfly_plan,
    covariance_sums,
    exact_response,
    fx_image,
    grid_response,
    moff,
    oracle,
)
from epic_aperture import epic_grid_response, epic_texture_dim
from compact_grid import CompactGrid


def replay(path, station, out, device):
    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), dtype=torch.float32, device=device
        )

    def pair(a):
        return tensor(a.real), tensor(a.imag)

    def host(x):
        return x.cpu().numpy().reshape(64, 64, 4)

    axis = np.fft.fftshift(np.fft.fftfreq(64, d=0.5))
    l, m = np.meshgrid(axis, axis)
    plan = butterfly_plan(64, device, torch.float32)
    with np.load(path) as f:
        v, pos, hz = f["voltage"][:64, 0], f["enu_m"], float(f["freq_hz"][0])
    order = np.random.default_rng(394).permutation(len(pos))
    for layout, take in [
        ("subarray8", order[:8]),
        ("full_permuted", order),
        ("full_native_order", np.arange(len(pos))),
    ]:
        enu = pos[take]
        ideal = exact_response(enu, hz, l, m)
        for aperture in ("bilinear", "epic"):
            if layout == "full_native_order" and aperture == "bilinear":
                continue
            if aperture == "epic":
                ix, w, a, corr = epic_grid_response(
                    enu, hz, 64, 0.5, texture_dim=epic_texture_dim(hz)
                )
            else:
                ix, w, a = grid_response(enu, hz, 64, 0.5, l, m)
                corr = np.ones((64, 64))
            index, weight = torch.tensor(ix, device=device), tensor(w)
            matched, steering, power = pair(a), pair(ideal), tensor(corr.reshape(-1, 1))
            compact = CompactGrid.from_footprint(ix, w, 64, device)
            for length in (8, 64):
                x = v[:length, take]
                real, imag = pair(x)
                cov = covariance_sums(real, imag) / length
                cpu_v = x.astype("c16")
                crosses = np.stack(
                    [
                        cpu_v[:, :, p].T @ cpu_v[:, :, q].conj() / length
                        for p, q in [(0, 0), (1, 1), (0, 1)]
                    ]
                )
                raw = cov.cpu().numpy()
                device_r = raw[::2] + 1j * raw[1::2]
                ref_ideal = oracle(x, ideal, True).reshape(64, 64, 4)
                ref_moff = oracle(x, a, True).reshape(64, 64, 4) * corr[..., None]
                images = {
                    "fx_3d": host(fx_image(cov, steering, True)),
                    "fx_matched": host(fx_image(cov, matched, True) * power),
                }
                for name, cached, fft, comp in [
                    ("butterfly_cached", plan, "butterfly", None),
                    ("butterfly_uncached", None, "butterfly", None),
                    ("asdsip_dense", None, "asdsip", None),
                    ("asdsip_compact", None, "asdsip", compact),
                ]:
                    if fft == "asdsip" and aperture != "epic":
                        continue
                    images[name] = host(
                        moff(
                            real,
                            imag,
                            index,
                            weight,
                            matched,
                            64,
                            True,
                            cached,
                            fft,
                            comp,
                        )
                        * power
                    )
                saved = {}
                for name, array in images.items():
                    ref = ref_ideal if name == "fx_3d" else ref_moff
                    np.testing.assert_allclose(
                        array,
                        ref,
                        atol=4e-5 * np.maximum(1.0, abs(ref).max(axis=(0, 1))).max(),
                        rtol=4e-5,
                    )
                    saved[name] = array
                    saved[name + "_minus_reference"] = array - ref
                np.testing.assert_allclose(
                    device_r, crosses, atol=4e-5 * max(1, abs(crosses).max()), rtol=4e-5
                )
                np.savez_compressed(
                    out / f"{station}-{layout}-{aperture}-t{length}.npz",
                    **saved,
                    ref_ideal=ref_ideal,
                    ref_matched=ref_moff,
                    R=device_r,
                    R_reference=crosses,
                    R_minus_reference=device_r - crosses,
                    cpu_model_difference=ref_moff - ref_ideal,
                    valid_sky=(l * l + m * m <= 1),
                    direction_cosine_axis=axis,
                    power_correction=corr,
                    antenna_ids=take,
                    enu_m=enu,
                    voltage=x,
                    freq_hz=hz,
                    products=["XX", "YY", "ReXY", "ImXY"],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tart", type=Path)
    p.add_argument("aavs2", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    args = p.parse_args()
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
        torch_npu.npu.matmul.allow_hf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    for path, name in ((args.tart, "tart"), (args.aavs2, "aavs2")):
        replay(path, name, args.out, args.device)
