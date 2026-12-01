"""Full-array NPU vs independent CPU-double response; no performance timings."""

import argparse
from pathlib import Path
import sys

import numpy as np


def hands_to_planes(xx, yy, xy):
    return np.stack((xx.real, yy.real, xy.real, xy.imag), axis=-1)


def cpu_cov(z):
    v = z.astype(np.complex128)
    # b=independent groups, t=simultaneous spectral samples, a=station/receptor index.
    return np.einsum("bta,btd->bad", v, v.conj(), optimize=True) / v.shape[1]


def device_cov(z, device):
    import torch

    def tensor(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), device=device, dtype=torch.float32
        )

    x, y = tensor(z.real), tensor(z.imag)
    xt, yt = x.transpose(1, 2), y.transpose(1, 2)
    re = torch.bmm(xt, x) + torch.bmm(yt, y)
    im = torch.bmm(yt, x) - torch.bmm(xt, y)
    return (re.cpu().numpy() + 1j * im.cpu().numpy()) / z.shape[1]


def covariance_atlas(root, dev, tag):
    run = cpu_cov if dev is None else lambda z: device_cov(z, dev)
    for key in ["voltage", "tracked"]:
        z = np.load(root / f"ata_{key}.npy", mmap_mode="r")
        t, c = z.shape[:2]
        data = np.empty((t // 16, c, 4, 4), complex if dev is None else np.complex64)
        for begin in range(0, c, 32):
            end = begin + 32
            v = (
                z[:, begin:end]
                .reshape(t // 16, 16, end - begin, 4)
                .transpose(0, 2, 1, 3)
            )
            data[:, begin:end] = run(v.reshape(-1, 16, 4)).reshape(
                t // 16, end - begin, 4, 4
            )
        np.save(root / f"ata_cov_{key}_{tag}.npy", data)
    rdv = []
    for wi in range(2):
        z = np.load(root / f"rdv_voltage_{wi}.npy", mmap_mode="r")
        # Integrate exactly 2 seconds. Host double only accumulates device block outputs.
        total = np.zeros((64, 3, 3), complex)
        for start in range(0, len(z), 5000):
            v = z[start : start + 5000].transpose(1, 0, 2)
            total += run(v) * v.shape[1]
        rdv.append(total / len(z))
    np.save(root / f"rdv_cov_{tag}.npy", np.array(rdv).reshape(2, 2, 32, 3, 3))


def responses(enu, hz, size, spacing):
    axis = np.fft.fftshift(np.fft.fftfreq(size, d=spacing))
    dir_l, dir_m = np.meshgrid(axis, axis)
    delta = np.stack([dir_l, dir_m, np.sqrt(1 - dir_l**2 - dir_m**2) - 1], axis=-1)
    dft = np.exp(2j * np.pi * hz / 299792458 * (delta @ (enu - enu.mean(0)).T))
    coords = (enu[:, :2] - enu[:, :2].mean(0)) * hz / (299792458 * spacing) + size // 2
    grid = np.zeros((*dir_l.shape, 2), complex)
    for a, (x, y) in enumerate(coords):
        ix, iy = int(np.floor(x)), int(np.floor(y))
        if not (0 <= ix < size - 1 and 0 <= iy < size - 1):
            raise ValueError("Aperture edge clips the antenna footprint")
        for px in (ix, ix + 1):
            for py in (iy, iy + 1):
                grid[:, :, a] += (
                    (1 - abs(px - x))
                    * (1 - abs(py - y))
                    * np.exp(2j * np.pi * spacing * (dir_l * px + dir_m * py))
                )
    return axis, dft.reshape(-1, 2), grid.reshape(-1, 2)


def direct_field(z, response):
    """Independent complex128 direct summation, remove the actual antenna footprints."""
    total = np.zeros((len(response), 4))
    for q in np.array_split(z.astype(np.complex128), 8):
        fields = response[None] @ q
        x, y = fields[:, :, 0], fields[:, :, 1]
        image = hands_to_planes(
            (abs(x) ** 2).sum(0), (abs(y) ** 2).sum(0), (x * y.conj()).sum(0)
        )
        auto = hands_to_planes(
            (abs(q[:, :, 0]) ** 2).sum(0),
            (abs(q[:, :, 1]) ** 2).sum(0),
            (q[:, :, 0] * q[:, :, 1].conj()).sum(0),
        )
        total += image - abs(response) ** 2 @ auto
    return total / len(z)


def ata_images(root, dev, tag):
    size, spacing = 16, 512.0
    z = np.load(root / "ata_tracked.npy", mmap_mode="r")
    with np.load(root / "ata_axes.npz") as a:
        freqs, enu = a["rf_hz"], a["signed_tangent_positions"]
    out_fx = np.empty(
        (len(freqs), size, size, 4), dtype=np.float64 if dev is None else np.float32
    )
    out_epic = np.empty_like(out_fx)
    if dev is not None:
        import torch
        from dual_imager import (
            grid_response,
            exact_response,
            moff,
            fx_image,
            butterfly_plan,
            covariance_sums,
        )

        plan = butterfly_plan(size, dev, torch.float32)

        def tensor(x):
            return torch.as_tensor(
                np.ascontiguousarray(x), device=dev, dtype=torch.float32
            )

    for i, hz in enumerate(freqs):
        axis, exact, grid = responses(enu, hz, size, spacing)
        v = z[:, i]
        if dev is None:
            out_fx[i] = direct_field(v, exact).reshape(size, size, 4)
            out_epic[i] = direct_field(v, grid).reshape(size, size, 4)
        else:
            dir_l, dir_m = np.meshgrid(axis, axis)
            ix, w, g = grid_response(enu, hz, size, spacing, dir_l, dir_m)
            r = exact_response(enu, hz, dir_l, dir_m)
            rt = (tensor(r.real), tensor(r.imag))
            gt = (tensor(g.real), tensor(g.imag))
            index = torch.tensor(ix, device=dev)
            w = tensor(w)
            re, im = tensor(v.real), tensor(v.imag)
            cov = covariance_sums(re, im) / len(v)
            fx = fx_image(cov, rt, True)
            epic = moff(re, im, index, w, gt, size, True, plan=plan)
            out_fx[i] = fx.cpu().numpy().reshape(size, size, 4)
            out_epic[i] = epic.cpu().numpy().reshape(size, size, 4)
        if i % 256 == 0:
            print(tag, "ATA image channels", i, flush=True)
    np.savez(
        root / f"ata_images_{tag}.npz",
        fx_3d=out_fx,
        epic_bilinear=out_epic,
        direction_cosine_axis=axis,
        valid_sky=np.ones((size, size), bool),
        rf_hz=freqs,
        spacing_lambda=spacing,
        remove_auto=True,
        plane=["XX", "YY", "ReXY", "ImXY"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.src))
    dev = None
    if args.device != "cpu":
        import torch_npu

        dev = args.device
        torch_npu.npu.set_device(dev)
        torch_npu.npu.matmul.allow_hf32 = False
    tag = "cpu" if dev is None else "npu"
    covariance_atlas(args.root, dev, tag)
    print(tag, "full covariance complete", flush=True)
    ata_images(args.root, dev, tag)
