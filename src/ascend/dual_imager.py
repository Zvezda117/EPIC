"""Small offline MOFF and FX reference implementations for Ascend, using real FP32 ops.

Input NPZ: voltage[T,C,N,2] complex, enu_m[N,3], freq_hz[C] in input order.
Supply finite, calibrated, zenith-tracked samples on a common valid time mask.
Grid step is in wavelengths. Images [C,y,x,4] use positive-phase steering.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch


def _axis_taps(f, aperture):
    """Interpolate a voltage at fractional cell f, with no edge renormalization."""
    if aperture == "bilinear":
        return ((0, 1 - f), (1, f))
    if aperture == "cubic":
        # Lagrange polynomials on -1, 0, 1, 2. The outer lobes are negative.
        return (
            (-1, -f * (1 - f) * (2 - f) / 6),
            (0, (1 + f) * (1 - f) * (2 - f) / 2),
            (1, (1 + f) * f * (2 - f) / 2),
            (2, -(1 + f) * f * (1 - f) / 6),
        )
    raise ValueError(f"unsupported interpolation: {aperture}")


def grid_response(enu, freq, size, spacing, l, m, *, aperture="bilinear"):
    xy = (enu[:, :2] - enu[:, :2].mean(axis=0)) * (freq / 299792458.0) / spacing
    xy += size // 2
    base = np.floor(xy).astype(np.int64)
    frac = xy - base
    cells = [[] for _ in range(size * size)]
    xtaps, ytaps = [_axis_taps(f, aperture) for f in frac.T]
    for dy, wy in ytaps:
        for dx, wx in xtaps:
            w = wx * wy
            gx, gy = base[:, 0] + dx, base[:, 1] + dy
            if np.any((w != 0) & ((gx < 0) | (gx >= size) | (gy < 0) | (gy >= size))):
                raise ValueError("array footprint exceeds the aperture grid")
            for ant in np.flatnonzero(w):
                cells[gy[ant] * size + gx[ant]].append((ant, w[ant]))

    # Separability lets us evaluate each distinct direction cosine once.
    def field(direction, origin, taps):
        values, inv = np.unique(direction.ravel(), return_inverse=True)
        phase = 2j * np.pi * spacing * values[:, None]
        result = sum(w * np.exp(phase * (origin + d)) for d, w in taps)
        return result[inv]

    response = field(l, base[:, 0], xtaps) * field(m, base[:, 1], ytaps)
    occupancy = max(map(len, cells))
    indices = np.zeros((size * size, occupancy), dtype=np.int64)
    weights = np.zeros(indices.shape, np.float32)
    for cell, entries in enumerate(cells):
        for slot, (ant, weight) in enumerate(entries):
            indices[cell, slot], weights[cell, slot] = ant, weight
    return indices, weights, response


def exact_response(enu, freq, l, m):
    direction = np.stack([l, m, np.sqrt(np.maximum(0, 1 - l * l - m * m)) - 1], axis=-1)
    delay_m = direction @ (enu - enu.mean(axis=0)).T
    exact = np.exp(2j * np.pi * (freq / 299792458.0) * delay_m)
    return exact.reshape(-1, len(enu))


def butterfly_plan(size, device, dtype):
    """Unnormalised radix-2 positive-sign transform on the last dimension."""
    order = [int(format(k, f"0{size.bit_length() - 1}b")[::-1], 2) for k in range(size)]
    index = torch.tensor(order, device=device)
    stages = []
    width = 2
    while width <= size:
        angle = 2 * np.pi * np.arange(width // 2) / width
        stages.append(
            tuple(
                torch.tensor(a, device=device, dtype=dtype)
                for a in (np.cos(angle), np.sin(angle))
            )
        )
        width *= 2
    return index, stages


def fft_positive(re, im, plan=None):
    index, stages = plan or butterfly_plan(re.shape[-1], re.device, re.dtype)
    re, im = re.index_select(-1, index), im.index_select(-1, index)
    shape = re.shape
    for c, s in stages:
        half = len(c)
        width = 2 * half
        r = re.reshape(*shape[:-1], -1, width)
        i = im.reshape(*shape[:-1], -1, width)
        er, ei = r[..., :half], i[..., :half]
        rr, ii = r[..., half:], i[..., half:]
        tr, ti = rr * c - ii * s, rr * s + ii * c
        re = torch.cat((er + tr, er - tr), -1).reshape(shape)
        im = torch.cat((ei + ti, ei - ti), -1).reshape(shape)
    return re, im


def products(xr, xi, yr, yi):
    return torch.stack(
        (xr * xr + xi * xi, yr * yr + yi * yi, xr * yr + xi * yi, xi * yr - xr * yi), -1
    )


def cross_support(samples):
    """Which products can contain a cross-antenna pair at the same instant?"""

    def possible(v):
        x, y = v[..., 0] != 0, v[..., 1] != 0
        nx, ny = x.sum(axis=1), y.sum(axis=1)
        xy = np.any(nx * ny > (x & y).sum(axis=1))
        return np.array([np.any(nx > 1), np.any(ny > 1), xy, xy])

    first = possible(samples[:1])
    return first if first.all() or len(samples) == 1 else first | possible(samples[1:])


def moff(
    re,
    im,
    index,
    weight,
    a,
    size,
    remove_auto,
    plan=None,
    fft="butterfly",
    compact=None,
):
    def dense_grid(x):
        samples = x.index_select(1, index.flatten()).reshape(len(x), *index.shape, 2)
        return (
            (samples * weight[None, :, :, None])
            .sum(2)
            .reshape(len(x), size, size, 2)
            .permute(0, 3, 1, 2)
        )

    grid = compact.grid if compact is not None else dense_grid
    if fft == "asdsip":
        from asdsip_fft import positive_fft2

        fr, fi = positive_fft2(grid(re), grid(im))
    else:
        fr, fi = fft_positive(grid(re), grid(im), plan)
        fr, fi = fft_positive(fr.transpose(-1, -2), fi.transpose(-1, -2), plan)
        fr, fi = [x.transpose(-1, -2) for x in (fr, fi)]
    img = products(fr[:, 0], fi[:, 0], fr[:, 1], fi[:, 1]).mean(0)
    img = torch.roll(img, (size // 2, size // 2), (0, 1)).reshape(-1, 4)
    if remove_auto:
        auto = products(re[..., 0], im[..., 0], re[..., 1], im[..., 1]).mean(0)
        img = img - (a[0].square() + a[1].square()) @ auto
    return img


def covariance_sums(re, im):
    matrices = []
    for left, right in [(0, 0), (1, 1), (0, 1)]:
        x, y = re[..., left], im[..., left]
        u, v = re[..., right], im[..., right]
        matrices.extend((x.T @ u + y.T @ v, y.T @ u - x.T @ v))
    return torch.stack(matrices)


def fx_image(cov, response, remove_auto):
    ar, ai = response
    if remove_auto:
        cov = cov - torch.diag_embed(torch.diagonal(cov, dim1=-2, dim2=-1))
    planes = []
    for j in (0, 2, 4):
        rr, ri = cov[j], cov[j + 1]
        zr, zi = ar @ rr - ai @ ri, ar @ ri + ai @ rr
        planes.append((zr * ar + zi * ai).sum(-1))
        if j == 4:
            planes.append((zi * ar - zr * ai).sum(-1))
    return torch.stack(planes, -1)


def oracle(voltage, response, remove_auto, block=32):
    def correlations(z):
        x, y = z[..., 0], z[..., 1]
        xy = x * y.conj()
        return np.stack([abs(x) ** 2, abs(y) ** 2, xy.real, xy.imag], -1).sum(0)

    image = np.zeros((len(response), 4))
    auto = np.zeros((voltage.shape[1], 4))
    for start in range(0, len(voltage), block):
        v = voltage[start : start + block].astype(np.complex128)
        field = np.stack([v[..., pol] @ response.T for pol in (0, 1)], -1)
        image += correlations(field)
        if remove_auto:
            auto += correlations(v)
    if remove_auto:
        image -= abs(response) ** 2 @ auto
    return image / len(voltage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--backend", choices=["both", "moff", "fx"], default="both")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--geometry",
        type=Path,
        help="for memory-mapped voltage .npy: NPZ containing enu_m and freq_hz",
    )
    parser.add_argument(
        "--skip-oracle",
        action="store_true",
        help="produce images without the CPU verification pass",
    )
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--spacing", type=float, default=0.5)
    parser.add_argument("--remove-auto", action="store_true")
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="save pre-mask RXX,RYY,RXY with FX images",
    )
    parser.add_argument(
        "--time-block",
        type=int,
        default=32,
        help="maximum time samples per device input block",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        help="save each plane absolute and peak-scaled errors vs FP64",
    )
    parser.add_argument(
        "--aperture", choices=("bilinear", "cubic", "epic"), default="bilinear"
    )
    parser.add_argument(
        "--correct-interpolation",
        action="store_true",
        help="divide by the power response averaged over uniform subcell positions",
    )
    parser.add_argument("--support", type=int, default=2)
    parser.add_argument("--oversample", type=int, default=2)
    parser.add_argument(
        "--effective-area",
        type=float,
        default=25.0,
        help="EPIC aperture area in square metres",
    )
    parser.add_argument("--fft", choices=("butterfly", "asdsip"), default="butterfly")
    parser.add_argument(
        "--compact-grid",
        action="store_true",
        help="grid only occupied aperture cells before the full MOFF FFT",
    )
    args = parser.parse_args()
    if args.correct_interpolation and (args.aperture == "epic" or args.backend == "fx"):
        parser.error("--correct-interpolation requires bilinear or cubic MOFF")
    if args.compact_grid and args.backend == "fx":
        parser.error("--compact-grid requires a MOFF backend")
    if args.metrics and args.skip_oracle:
        parser.error("--metrics requires the FP64 verification pass")
    if args.geometry and (not args.input or args.input.suffix != ".npy"):
        parser.error("--geometry accompanies a voltage .npy")
    if args.time_block < 1:
        parser.error("--time-block must be positive")
    if (
        args.size < 2
        or args.size & (args.size - 1)
        or not np.isfinite(args.spacing)
        or args.spacing <= 0
    ):
        parser.error("use a power-of-two grid and a positive finite aperture spacing")
    if args.device.startswith("npu"):
        import torch_npu

        torch_npu.npu.set_device(args.device)
        torch_npu.npu.matmul.allow_hf32 = False
    if args.input and args.input.suffix == ".npy":
        if not args.geometry:
            parser.error("voltage .npy requires --geometry")
        v = np.load(args.input, allow_pickle=False, mmap_mode="r")
        with np.load(args.geometry, allow_pickle=False) as data:
            enu, freq = data["enu_m"], data["freq_hz"]
    elif args.input:
        with np.load(args.input, allow_pickle=False) as data:
            v, enu, freq = [data[k] for k in ("voltage", "enu_m", "freq_hz")]
    else:
        rng = np.random.default_rng(20261201)
        enu = np.array(
            [
                [0, 0, 0],
                [0.031, -0.024, 0.02],
                [0.082, 0.062, -0.01],
                [-0.071, 0.095, 0.04],
            ]
        )
        freq = np.array([159375000.0, 8417525000.0])
        v = (
            rng.normal(size=(17, 2, 4, 2)) + 1j * rng.normal(size=(17, 2, 4, 2))
        ).astype(np.complex64)
        v[:, :, 3, 0] = 0
    if (
        v.ndim != 4
        or v.shape[-1] != 2
        or min(v.shape) < 1
        or not np.iscomplexobj(v)
        or enu.shape != (v.shape[2], 3)
        or freq.shape != (v.shape[1],)
        or not np.all(freq > 0)
        or not all(np.isfinite(z).all() for z in (enu, freq))
    ):
        raise ValueError("invalid or inconsistent voltage, coordinate or RF arrays")

    def tensor(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=args.device
        )

    if args.save_vis and (not args.output or args.backend == "moff"):
        parser.error("--save-vis needs FX and an output file")
    enu, freq = np.asarray(enu, np.float64), np.asarray(freq, np.float64)
    axis = np.fft.fftshift(np.fft.fftfreq(args.size, d=args.spacing))
    l, m = np.meshgrid(axis, axis)
    valid = l * l + m * m <= 1
    images, covariances, metrics = {}, [], []
    plan = (
        butterfly_plan(args.size, args.device, torch.float32)
        if args.backend != "fx" and args.fft == "butterfly"
        else None
    )
    corrections = []
    if args.aperture == "epic" and args.backend != "fx":
        from epic_aperture import epic_grid_response, epic_texture_dim

        texture_dim = epic_texture_dim(freq[0], args.effective_area)
    for ch, hz in enumerate(freq):
        responses = {}
        compact = None
        if args.backend in ("moff", "both"):
            if args.aperture == "epic":
                ix, w, a, corr = epic_grid_response(
                    enu,
                    hz,
                    args.size,
                    args.spacing,
                    args.support,
                    texture_dim,
                    args.oversample,
                )
                corrections.append(corr)
            else:
                ix, w, a = grid_response(
                    enu, hz, args.size, args.spacing, l, m, aperture=args.aperture
                )
                if args.correct_interpolation:
                    from interpolation import power_correction

                    corr = power_correction(l, m, args.spacing, args.aperture)
                    corrections.append(corr)
            if args.compact_grid:
                from compact_grid import CompactGrid

                compact = CompactGrid.from_footprint(ix, w, args.size, args.device)
                index = weight = None
            else:
                index = torch.tensor(ix, device=args.device)
                weight = tensor(w)
            responses["moff"] = a
        if args.backend in ("fx", "both"):
            responses["fx_3d"] = exact_response(enu, hz, l, m)
        pairs = {
            name: (tensor(r.real), tensor(r.imag)) for name, r in responses.items()
        }
        cov_sum = moff_sum = None
        channel_cross = np.zeros(4, dtype=bool)
        for start in range(0, len(v), args.time_block):
            samples = v[start : start + args.time_block, ch]
            if not np.isfinite(samples).all():
                raise ValueError(f"non-finite voltage in channel {ch}, block {start}")
            re, im = tensor(samples.real), tensor(samples.imag)
            if "moff" in responses:
                chunk = moff(
                    re,
                    im,
                    index,
                    weight,
                    pairs["moff"],
                    args.size,
                    args.remove_auto,
                    plan,
                    args.fft,
                    compact,
                ) * len(samples)
                if args.remove_auto:
                    # Subtraction of two independently rounded powers can leave
                    # nonzero residuals, amplified by the GCF correction.
                    support = cross_support(samples)
                    channel_cross |= support
                    if not support.all():
                        chunk = chunk * tensor(support)
                moff_sum = chunk if moff_sum is None else moff_sum + chunk
            if "fx_3d" in responses:
                cov = covariance_sums(re, im)
                cov_sum = cov if cov_sum is None else cov_sum + cov
        result = {}
        if moff_sum is not None:
            result["moff"] = moff_sum / len(v)
        if cov_sum is not None:
            cov = cov_sum / len(v)
            if args.save_vis:
                host = cov.cpu().numpy()
                covariances.append(host[::2] + 1j * host[1::2])
            result["fx_3d"] = fx_image(cov, pairs["fx_3d"], args.remove_auto)
            if args.backend == "both":
                responses["fx_matched"] = responses["moff"]
                result["fx_matched"] = fx_image(cov, pairs["moff"], args.remove_auto)
        for name, value in result.items():
            if corrections and name != "fx_3d":
                value = value * tensor(corr.reshape(-1, 1))
            measured = value.cpu().numpy()
            if not np.isfinite(measured).all():
                raise ValueError(f"non-finite {name} output")
            images.setdefault(name, []).append(
                measured.reshape(args.size, args.size, 4)
            )
            if args.skip_oracle:
                continue
            gold = oracle(v[:, ch], responses[name], args.remove_auto, args.time_block)
            if args.remove_auto and name in ("moff", "fx_matched"):
                gold[:, ~channel_cross] = 0
            if corrections and name != "fx_3d":
                gold *= corr.reshape(-1, 1)
            diff = abs(measured - gold)
            peak = np.max(abs(gold), axis=0)
            per_plane = diff.max(axis=0)
            error = float(per_plane.max() / max(peak.max(), 1e-15))
            print(
                f"{args.device} {hz:.0f} Hz {name} scaled_max={error:.3g}", flush=True
            )
            metrics.append(
                dict(
                    channel=ch,
                    freq_hz=hz,
                    backend=name,
                    reference_peak=peak.tolist(),
                    max_abs=per_plane.tolist(),
                    rms=np.sqrt(np.mean(diff**2, axis=0)).tolist(),
                    scaled_max=error,
                )
            )
            if not np.all(diff <= 4e-5 * (np.maximum(1.0, peak) + abs(gold))):
                raise ValueError(f"{name} failed per-plane FP64 reference")
    if args.metrics:
        with args.metrics.open("x") as report:
            json.dump(
                dict(
                    metrics=metrics,
                    input_shape=v.shape,
                    time_block=args.time_block,
                    remove_auto=args.remove_auto,
                    grid_size=args.size,
                    spacing_lambda=args.spacing,
                    aperture=args.aperture,
                    fft=args.fft,
                    correct_interpolation=args.correct_interpolation,
                    compact_grid=args.compact_grid,
                ),
                report,
                indent=2,
                allow_nan=False,
            )
    if args.output:
        if corrections:
            images["power_correction"] = np.asarray(corrections)
        if args.save_vis:
            images["R_pre_mask_XX_YY_XY"] = np.asarray(covariances)
        with args.output.open("xb") as out:
            np.savez(
                out,
                **images,
                direction_cosine_axis=axis,
                valid_sky=valid,
                freq_hz=freq,
                aperture=args.aperture,
                compact_grid=args.compact_grid,
                spacing_lambda=args.spacing,
                remove_auto=args.remove_auto,
                products=["XX", "YY", "ReXY", "ImXY"],
            )


if __name__ == "__main__":
    main()
