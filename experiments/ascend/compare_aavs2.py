"""Compare AAVS2 voltages or NPU products to the publisher's independent UVFITS.

Run with --input aavs2_full.npz for the host FX control, or add --npu
npu-output.npz for accelerator products. For external dirty images generate an
input with prepare_aavs2.py --reference-flags, then pass its NPU outputs here.
All product comparisons use fixed amplitude and conjugation conventions.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.time import Time

from prepare_aavs2 import (
    CENTER_HZ,
    FFT_LENGTH,
    INTEGRATION_FRAMES,
    LEFT,
    RIGHT,
    POLS,
    RAW,
    UVFITS,
    checked,
    uv_reference,
)


def metrics(got, reference):
    got, reference = (
        np.asarray(got, np.complex128),
        np.asarray(reference, np.complex128),
    )
    if not len(got):
        return None
    error = np.abs(got - reference)
    return dict(
        count=int(error.size),
        complex_relative_l2=float(np.linalg.norm(error) / np.linalg.norm(reference)),
        max_abs=float(error.max()),
        rms_abs=float(np.sqrt(np.mean(error**2))),
    )


def image_reference(i, j, vis, weight, phase, n, remove_auto):
    # Undo the archived fringe stop and build a complete, validity-masked
    # coherency. YX supplies the reverse XY orientation on cross baselines.
    values = np.where(weight > 0, vis / phase[:, None], 0)
    cov = np.zeros((3, n, n), dtype=np.complex128)
    cross = i != j
    for k in range(3):
        cov[k, i, j] = values[:, k]
        reverse = k if k < 2 else 3
        cov[k, j[cross], i[cross]] = values[cross, reverse].conj()
        if remove_auto:
            np.fill_diagonal(cov[k], 0.0)
    return cov


def sky_images(enu, axis, spacing, cov, bilinear=False):
    l, m = np.meshgrid(axis, axis)
    coords = (enu - enu.mean(axis=0)) * (CENTER_HZ / 299792458.0)
    if bilinear:
        # Tensor product of two linear interpolation response functions.
        x, y = coords[:, :2].T / spacing

        def response(direction, coord):
            low = np.floor(coord)
            frac = coord - low
            arg = 2j * np.pi * spacing * direction.ravel()[:, None]
            return np.exp(arg * low) * (1 - frac + frac * np.exp(arg))

        a = response(l, x) * response(m, y)
    else:
        z = np.sqrt(np.maximum(0, 1 - l * l - m * m)) - 1
        direction = np.column_stack((l.ravel(), m.ravel(), z.ravel()))
        a = np.exp(2j * np.pi * (direction @ coords.T))
    powers = [(a @ c * a.conj()).sum(axis=1) for c in cov]
    return np.stack(
        [powers[0].real, powers[1].real, powers[2].real, powers[2].imag], axis=-1
    ).reshape(*l.shape, 4)


def check_channel_axis(directory, i, j):
    """Test both frequency axes with real off-center bins on fixed XX baselines."""
    import h5py
    from astropy.io import fits

    antennas = np.array([0, 1, 2, 3, 29, 41, 65, 88, 112, 140, 168, 203, 229, 255])
    left, right = np.triu_indices(len(antennas), 1)
    group_by_pair = dict(zip(zip(i, j), range(len(i))))
    groups = np.array(
        [group_by_pair[a, b] for a, b in zip(antennas[left], antennas[right])]
    )
    with h5py.File(checked(directory, RAW)) as f:
        samples = f["chan_/data"][
            : INTEGRATION_FRAMES * FFT_LENGTH, (2 * antennas).tolist()
        ]
        v = samples["real"].astype(np.float64) + 1j * samples["imag"]
    spectra = np.fft.fftshift(
        np.fft.fft(v.reshape(-1, FFT_LENGTH, len(antennas)), axis=1, norm="ortho"),
        axes=1,
    )
    covariance = np.einsum("tca,tcb->cab", spectra, spectra.conj()) / len(spectra)
    with fits.open(checked(directory, UVFITS)) as f:
        g = f[0].data
        r = g.data[groups, 0, 0, :, 0].astype(np.float64).transpose(1, 0, 2)
        w = g.par("WW")[groups].astype(np.float64)
        declared = f[0].header["CDELT4"]
    ref = r[..., 0] + 1j * r[..., 1]
    valid = r[..., 2] > 0
    results = {
        "antenna_slots_zero_based": antennas.tolist(),
        "pairs": len(groups),
        "fine_channels": FFT_LENGTH,
        "product": "XX",
    }
    for name, spacing in (
        ("uvfits_header", declared),
        ("physical_fft", 1 / (1.08e-6 * FFT_LENGTH)),
    ):
        frequency = CENTER_HZ + (np.arange(FFT_LENGTH) - FFT_LENGTH // 2) * spacing
        model = covariance[:, left, right] * np.exp(
            -2j * np.pi * frequency[:, None] * w
        )
        results[name] = metrics(model[valid], ref[valid])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--npu", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check-spectrum",
        action="store_true",
        help="verify all 32 FFT bins on a fixed set of XX baselines",
    )
    args = parser.parse_args()
    i, j, vis, weight, phase, feeds, enu, info = uv_reference(args.data_dir)
    with np.load(args.input, allow_pickle=False) as d:
        if d["voltage"].shape != (INTEGRATION_FRAMES, 1, 256, 2) or not np.array_equal(
            d["freq_hz"], [CENTER_HZ]
        ):
            raise ValueError(
                "The published integration needs all 4100 center-channel frames"
            )
        np.testing.assert_array_equal(enu, d["enu_m"])
        voltage = d["voltage"][:, 0]
        flagged = bool(d["reference_flags"]) if "reference_flags" in d else False
        info["raw_first_utc"] = Time(
            float(d["sample_start_unix"]), format="unix"
        ).utc.isot
    valid_shape = (1, 3, 256, 256)
    npu = np.load(args.npu, allow_pickle=False) if args.npu else None
    if npu is None:
        v = voltage.astype(np.complex128)
        cov = np.array(
            [
                v[..., a].T @ v[..., b].conj() / len(v)
                for a, b in zip(LEFT[:3], RIGHT[:3])
            ]
        )
    else:
        np.testing.assert_array_equal(npu["freq_hz"], [CENTER_HZ])
        if npu["R_pre_mask_XX_YY_XY"].shape != valid_shape:
            raise ValueError("Expected saved raw FX coherencies for all antennas")
        cov = npu["R_pre_mask_XX_YY_XY"][0].astype(np.complex128)
    report = dict(
        source="https://zenodo.org/records/10039078",
        metadata=info,
        compared="NPU" if npu is not None else "CPU complex128",
        frames=INTEGRATION_FRAMES,
        reference_flags_in_voltage=flagged,
        positive_weights=int(np.sum(weight > 0)),
        zero_weights=int(np.sum(weight == 0)),
        negative_weights=int(np.sum(weight < 0)),
        measured_feeds=feeds.sum(axis=0).tolist(),
        products={},
    )
    auto = i == j
    for k, name in enumerate(POLS):
        raw = cov[k, i, j] if k != 3 else cov[2, j, i].conj()
        valid = weight[:, k] > 0
        cross = valid & ~auto
        acc = raw * phase
        report["products"][name] = dict(
            cross=metrics(acc[cross], vis[cross, k]),
            auto=metrics(acc[valid & auto], vis[valid & auto, k]),
            cross_without_fringe_rotation=metrics(raw[cross], vis[cross, k]),
        )
    if flagged and npu is not None:
        if np.any(voltage[:, ~feeds] != 0):
            raise ValueError(
                "Input declares flags but contains nonzero flagged-feed voltages"
            )
        ref_cov = image_reference(
            i, j, vis, weight, phase, len(enu), bool(npu["remove_auto"])
        )
        mask = npu["valid_sky"]
        axis, spacing = npu["direction_cosine_axis"], float(npu["spacing_lambda"])
        ideal = sky_images(enu, axis, spacing, ref_cov)
        l, m = np.meshgrid(axis, axis)
        inner = l * l + m * m <= np.sin(np.deg2rad(10)) ** 2
        bilinear = None
        if str(npu["aperture"]) == "bilinear":
            bilinear = sky_images(enu, axis, spacing, ref_cov, bilinear=True)
        report["dirty_images"] = {}
        for backend in ("fx_3d", "moff", "fx_matched"):
            if backend not in npu:
                continue
            got = npu[backend][0]
            entry = {
                "ideal": [metrics(a, b) for a, b in zip(got[mask].T, ideal[mask].T)],
                "ideal_zenith_10deg": [
                    metrics(a, b) for a, b in zip(got[inner].T, ideal[inner].T)
                ],
            }
            if backend != "fx_3d" and bilinear is not None:
                entry["matched_bilinear"] = [
                    metrics(a, b) for a, b in zip(got[mask].T, bilinear[mask].T)
                ]
            report["dirty_images"][backend] = entry
        report["image_convention"] = dict(
            planes=["XX", "YY", "ReXY", "ImXY"],
            units="uncalibrated dirty coherency, common valid horizon disk",
            removed_same_antenna=bool(npu["remove_auto"]),
            aperture=str(npu["aperture"]),
            pixels_in_horizon=int(mask.sum()),
            pixels_within_10deg=int(inner.sum()),
        )
    if args.check_spectrum:
        report["external_channel_axis_check"] = check_channel_axis(args.data_dir, i, j)
    if npu is not None:
        npu.close()
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
