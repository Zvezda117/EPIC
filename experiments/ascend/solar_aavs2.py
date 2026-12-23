"""Transfer the published MIRIAD channel-32 gains to AAVS2 channel 17.

The telescope notebook uses negative steering for its received electric field;
our imager uses positive steering and zenith-relative w(n-1). Accordingly
apply conjugate(raw voltage) * tabulated complex correction * exp(+i*k*up).
The correction is the published value, without fitting to an ephemeris here.
Search both parallel-hand dirty maps over the full horizon before comparing
their peaks to Astropy's unrefracted solar direction. This tests a transfer
between fine channels. The calibrator and integration are shared.

See AAVS2.md for commands and interpretation.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, get_sun
from astropy.time import Time
from astropy.utils import iers
from scipy.optimize import minimize

from prepare_aavs2 import CALIBRATION, CENTER_HZ, checked, download_inputs


def read_gains(directory):
    stem = CALIBRATION.removesuffix(".zip")
    with ZipFile(checked(directory, CALIBRATION)) as archive:
        gain = archive.read(stem + "/gains")
        history = archive.read(stem + "/history").decode()
        if "line=channel,1,32,1,1" not in history or "flux=1.0" not in history:
            raise ValueError("Unexpected MIRIAD calibration history")
    if len(gain) != 16 + 256 * 2 * 8:
        raise ValueError("Expected one two-feed gain solution per receiver")
    jd = np.frombuffer(gain, ">f8", count=1, offset=8).item()
    g = np.frombuffer(gain, ">c8", offset=16).reshape(256, 2).astype(np.complex128)
    med = np.median(abs(g), axis=0)
    valid = (abs(g) >= med / 10) & (abs(g) <= 10 * med)
    return np.where(valid, g, 0), jd


def solar_direction(t):
    """Unrefracted solar position and its ENU unit vector at AAVS2."""
    location = EarthLocation(
        lat=-26.70312 * u.deg, lon=116.670575 * u.deg, height=0 * u.m
    )
    with iers.conf.set_temp("auto_download", False):
        coord = get_sun(t).transform_to(
            AltAz(obstime=t, location=location, pressure=0 * u.hPa)
        )
    az, el = coord.az.rad, coord.alt.rad
    sun = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    return coord, sun


def direction(lm):
    return np.append(lm, np.sqrt(max(0, 1 - lm @ lm)))


def sky_position(lm, sun):
    unit = direction(lm)
    return dict(
        l=float(unit[0]),
        m=float(unit[1]),
        az_deg=float(np.rad2deg(np.arctan2(unit[0], unit[1])) % 360),
        el_deg=float(np.rad2deg(np.arcsin(unit[2]))),
        sun_offset_deg=float(
            np.rad2deg(
                np.arctan2(np.linalg.norm(np.cross(unit, sun)), np.dot(unit, sun))
            )
        ),
    )


def projection_peak(cov, q, dirs, steering, sun):
    cov = np.array(cov, dtype=np.complex128, copy=True)
    np.fill_diagonal(cov, 0)
    powers = ((steering @ cov) * steering.conj()).sum(axis=1).real
    ix = powers.argmax()
    return dict(
        grid=sky_position(dirs[ix, :2], sun), **refine_peak(cov, q, dirs[ix, :2], sun)
    )


def refine_peak(cov, q, initial_lm, sun):
    def negative_power(lm):
        if np.dot(lm, lm) >= 1:
            return 1e15
        xyz = direction(lm) - np.array([0, 0, 1])
        phasor = np.exp(1j * (xyz @ q.T))
        return -float((phasor @ cov @ phasor.conj()).real)

    fit = minimize(
        negative_power,
        initial_lm,
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-8},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return dict(
        continuous_peak=sky_position(fit.x, sun),
        ephemeris_power_over_peak=float(negative_power(sun[:2]) / fit.fun),
    )


def make_figure(npu, report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (sky, detail) = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    axis = npu["direction_cosine_axis"]
    delta = (axis[1] - axis[0]) / 2
    bounds = (axis[0] - delta, axis[-1] + delta) * 2
    data = npu["fx_3d"][0, ..., 0].astype(float)
    valid = npu["valid_sky"]
    normalized = np.where(valid, data / data[valid].max(), np.nan)
    image = sky.imshow(
        normalized,
        origin="lower",
        extent=bounds,
        cmap="inferno",
        vmin=-0.05,
        vmax=1.0,
        interpolation="nearest",
    )
    az, el = np.deg2rad([report["ephemeris"]["az_deg"], report["ephemeris"]["el_deg"]])
    sun = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    sky.scatter(
        *sun[:2],
        s=125,
        marker="o",
        facecolors="none",
        edgecolors="#43e9df",
        linewidths=1.4,
        label="Solar ephemeris",
    )
    sky.set(
        xlabel="East direction cosine",
        ylabel="North direction cosine",
        title="NPU FX dirty image · XX",
    )
    sky.legend(loc="lower right", fontsize=9)
    fig.colorbar(image, ax=sky, shrink=0.78, label="Fraction of peak")
    az_basis = np.array([np.cos(az), -np.sin(az), 0])
    el_basis = np.array(
        [-np.sin(el) * np.sin(az), -np.sin(el) * np.cos(az), np.cos(el)]
    )

    def local_offset(pos):
        xyz = direction(np.array([pos["l"], pos["m"]]))
        return np.rad2deg(np.arctan2([xyz @ az_basis, xyz @ el_basis], xyz @ sun)) * 60

    detail.axvline(0, color="0.75", lw=0.6)
    detail.axhline(0, color="0.75", lw=0.6)
    for pol, color in (("XX", "#007b83"), ("YY", "#b44918")):
        initial = local_offset(report["uncalibrated_gain_mask"][pol]["continuous_peak"])
        final = local_offset(
            report["npu_visibility_projection"][pol]["continuous_peak"]
        )
        detail.plot(*np.stack([initial, final], axis=1), lw=1.3, color=color)
        detail.scatter(*initial, marker="o", s=55, facecolors="white", edgecolors=color)
        detail.scatter(*final, marker="o", s=44, color=color, label=pol)
    detail.scatter(0, 0, marker="+", color="black", s=105, linewidths=1.3)
    handles, _ = detail.get_legend_handles_labels()
    handles += [
        Line2D(
            [], [], ls="none", marker="o", mfc="white", mec="0.35", label="Before gains"
        ),
        Line2D([], [], ls="none", marker="o", color="0.35", label="Published gains"),
        Line2D([], [], ls="none", marker="+", color="black", label="Ephemeris"),
    ]
    detail.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.94)
    detail.margins(0.2)
    detail.set(
        aspect="equal",
        xlabel="Increasing azimuth (arcmin on sky)",
        ylabel="Increasing elevation (arcmin)",
        title="Continuous FX peak offsets",
    )
    fig.suptitle("AAVS2 Sun · 159.375 MHz · 2022-11-30 04:47:39 UTC", fontsize=13)
    fig.savefig(path, dpi=185, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="publisher-flagged center-channel replay",
    )
    parser.add_argument("--frames", type=int)
    parser.add_argument("--voltage-output", type=Path)
    parser.add_argument("--npu", type=Path, help="matching NPU results with --save-vis")
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--figure", type=Path, help="plot native NPU map and continuous peak offsets"
    )
    parser.add_argument(
        "--download", action="store_true", help="fetch the published MIRIAD ZIP"
    )
    args = parser.parse_args()
    if args.figure and not (args.npu and args.report):
        parser.error("--figure requires --npu and --report")
    if args.download:
        download_inputs(args.data_dir, (CALIBRATION,))
    g, jd = read_gains(args.data_dir)
    with np.load(args.input, allow_pickle=False) as inp:
        if not bool(inp["reference_flags"]) or not np.array_equal(
            inp["freq_hz"], [CENTER_HZ]
        ):
            raise ValueError("Expected the publisher-flagged center-channel input")
        frames = args.frames if args.frames is not None else len(inp["voltage"])
        if not 1 <= frames <= len(inp["voltage"]):
            parser.error("Invalid frame count")
        raw = inp["voltage"][:frames, 0]
        enu = inp["enu_m"]
        start = float(inp["sample_start_unix"])
    q = (2 * np.pi * CENTER_HZ / 299792458.0) * (enu - enu.mean(axis=0))
    # Compute in this order to preserve the documented complex64 replay bytes.
    height = np.exp(
        1j * (2 * np.pi * CENTER_HZ / 299792458.0) * (enu[:, 2] - enu[:, 2].mean())
    )
    voltage = (raw.conj() * g[None] * height[None, :, None]).astype(np.complex64)
    if args.voltage_output:
        np.savez(
            args.voltage_output,
            voltage=voltage[:, None],
            enu_m=enu,
            freq_hz=np.array([CENTER_HZ]),
            frame_count=frames,
            fft_length=32,
            sample_start=0,
            sample_start_unix=start,
            sample_interval_s=1.08e-6,
            solar_calibration=True,
        )
    if not args.report:
        return
    t = Time(start + frames * 32 * 1.08e-6 / 2, format="unix")
    coord, sun = solar_direction(t)
    axis = np.fft.fftshift(np.fft.fftfreq(64, 0.5))
    l, m = np.meshgrid(axis, axis)
    mask = l * l + m * m <= 1
    dirs = np.column_stack(
        (l[mask], m[mask], np.sqrt(np.maximum(0, 1 - l[mask] ** 2 - m[mask] ** 2)) - 1)
    )
    steering = np.exp(1j * (dirs @ q.T))
    report = dict(
        frames=frames,
        rf_hz=CENTER_HZ,
        gain_jd=jd,
        midpoint_utc=t.utc.isot,
        ephemeris=dict(az_deg=float(coord.az.deg), el_deg=float(coord.alt.deg)),
        gain_valid_feeds=np.count_nonzero(g, axis=0).tolist(),
        emitting_feeds=np.count_nonzero(np.any(voltage != 0, axis=0), axis=0).tolist(),
        peak_search="global horizon grid, followed by local maximization",
        calibration_channel_one_based=32,
        test_channel_one_based=17,
        validity="same Sun and integration, fixed published channel-32 gains, arbitrary amplitude units",
    )
    raw_phased = raw.conj() * height[None, :, None]
    for label, data in [
        ("uncalibrated", raw_phased),
        ("uncalibrated_gain_mask", raw_phased * (g != 0)[None]),
        ("published_gain", voltage),
    ]:
        report[label] = {}
        for k, pol in enumerate(("XX", "YY")):
            v = np.asarray(data[:, :, k], dtype=np.complex128)
            cov = v.T @ v.conj() / len(v)
            report[label][pol] = projection_peak(cov, q, dirs, steering, sun)
    if frames >= 8:
        report["split_time_stability"] = {}
        for k, pol in enumerate(("XX", "YY")):
            full = report["published_gain"][pol]["continuous_peak"]
            lm = np.array([full["l"], full["m"]])
            center = direction(lm)
            offsets = []
            lengths = []
            for block in np.array_split(voltage[:, :, k], 8):
                v = block.astype(np.complex128)
                cov = v.T @ v.conj() / len(v)
                np.fill_diagonal(cov, 0)
                sub = refine_peak(cov, q, lm, center)
                offsets.append(sub["continuous_peak"]["sun_offset_deg"])
                lengths.append(len(v))
            report["split_time_stability"][pol] = dict(
                block_lengths=lengths,
                offsets_from_full_peak_deg=offsets,
                rms_separation_from_full_peak_deg=float(
                    np.sqrt(np.mean(np.square(offsets)))
                ),
            )
    if args.npu:
        with np.load(args.npu, allow_pickle=False) as npu:
            if not bool(npu["remove_auto"]) or not np.array_equal(
                npu["freq_hz"], [CENTER_HZ]
            ):
                raise ValueError(
                    "Expected center channel with autocorrelations removed"
                )
            report["npu_visibility_projection"] = {}
            for k, pol in enumerate(("XX", "YY")):
                cov = npu["R_pre_mask_XX_YY_XY"][0, k]
                report["npu_visibility_projection"][pol] = projection_peak(
                    cov, q, dirs, steering, sun
                )
            axis = npu["direction_cosine_axis"]
            valid = npu["valid_sky"]
            report["npu_image_pixels"] = {}
            for backend in ("moff", "fx_3d", "fx_matched"):
                if backend not in npu:
                    continue
                report["npu_image_pixels"][backend] = {}
                for k, pol in enumerate(("XX", "YY")):
                    a = npu[backend][0, ..., k]
                    iy, ix = np.unravel_index(
                        np.argmax(np.where(valid, a, -np.inf)), a.shape
                    )
                    report["npu_image_pixels"][backend][pol] = sky_position(
                        np.array([axis[ix], axis[iy]]), sun
                    )
            if args.figure:
                make_figure(npu, report, args.figure)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
