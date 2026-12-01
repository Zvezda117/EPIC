"""Assemble independently referenced 32-channel device arrays, metrics and residuals."""

import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np
from astropy.io import fits
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, get_sun
from astropy.time import Time
from astropy.utils import iers

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3] / "src/ascend")]
from prepare_aavs2 import RAW, UVFITS, checked, uv_reference, POLS  # noqa: E402
from compare_aavs2 import image_reference  # noqa: E402
from solar_aavs2 import read_gains, refine_peak, sky_position  # noqa: E402
from epic_aperture import epic_grid_response, epic_texture_dim  # noqa: E402

PLANES = ("XX", "YY", "ReXY", "ImXY")
PAIR = ((0, 0), (1, 1), (0, 1), (1, 0))
C_LIGHT = 299792458.0


def put(h, name, ch, values):
    values = np.asarray(values)
    if ch == 0:
        h.create_dataset(
            name,
            shape=(32, *values.shape),
            dtype=values.dtype,
            chunks=(1, *values.shape),
            compression="lzf",
            shuffle=True,
        )
    h[name][ch] = values


def response(enu, hz, axis):
    east, north = np.meshgrid(axis, axis)
    coords = (enu - enu.mean(axis=0)) * hz / C_LIGHT
    dirs = np.stack(
        [east, north, np.sqrt(np.maximum(0, 1 - east * east - north * north)) - 1],
        axis=-1,
    ).reshape(-1, 3)
    exact = np.exp(2j * np.pi * (dirs @ coords.T))

    def axis_response(direction, xy):
        cell = xy / 0.5
        lo = np.floor(cell)
        frac = cell - lo
        arg = 1j * np.pi * direction.ravel()[:, None]
        return np.exp(arg * lo) * (1 - frac + frac * np.exp(arg))

    linear = axis_response(east, coords[:, 0]) * axis_response(north, coords[:, 1])
    _, _, epic, corr = epic_grid_response(
        enu, hz, 64, 0.5, texture_dim=epic_texture_dim(hz)
    )
    return {
        "ideal": (exact, 1.0),
        "bilinear": (linear, 1.0),
        "epic": (epic, corr.reshape(-1, 1)),
    }


def project(ref, a, correction):
    p = [((a @ c) * a.conj()).sum(-1) for c in ref]
    return (
        np.stack([p[0].real, p[1].real, p[2].real, p[2].imag], axis=-1) * correction
    ).reshape(64, 64, 4)


def row_metrics(got, ref):
    err = np.abs(got - ref)
    if not err.size:
        return dict(count=0, l2=None, peak_scaled=None, rms=None, max_abs=None)
    return dict(
        count=err.size,
        l2=np.linalg.norm(err) / np.linalg.norm(ref),
        peak_scaled=err.max() / np.abs(ref).max(),
        rms=np.sqrt(np.mean(err**2)),
        max_abs=err.max(),
    )


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tables", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)
    i, j, _, _, _, feeds, enu, info = uv_reference(args.source)
    gains, gain_jd = read_gains(args.source)
    axis = np.fft.fftshift(np.fft.fftfreq(64, 0.5))
    east, north = np.meshgrid(axis, axis)
    disk = east * east + north * north <= 1
    inner = east * east + north * north <= np.sin(np.deg2rad(10)) ** 2
    hz = 159375000 + np.arange(-16, 16) / (1.08e-6 * 32)
    uvhz = 159375000 + np.arange(-16, 16) * 24414.06
    autoc = i == j
    imrows = []
    visrows = []
    solarrows = []
    tmp = args.out.with_suffix(".partial.h5")
    with (
        tempfile.TemporaryDirectory(dir=args.out.parent) as scratch,
        h5py.File(checked(args.source, RAW)) as source,
        fits.open(checked(args.source, UVFITS)) as fit,
        h5py.File(tmp, "w") as h,
    ):
        t = source["sample_timestamps/data"][0].item() + 0.141696 / 2
        iers.conf.auto_download = False
        now = Time(t, format="unix")
        loc = EarthLocation(
            lat=-26.70312 * u.deg, lon=116.670575 * u.deg, height=0 * u.north
        )
        suncoord = get_sun(now).transform_to(
            AltAz(obstime=now, location=loc, pressure=0 * u.hPa)
        )
        az, el = suncoord.az.rad, suncoord.alt.rad
        sun = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
        rows = fit[0].data
        for name, value in dict(
            physical_hz=hz,
            archive_hz=uvhz,
            i=i,
            j=j,
            uu_s=rows.par("UU"),
            vv_s=rows.par("VV"),
            ww_s=rows.par("WW"),
            center_axis=axis,
            valid_sky=disk,
            zenith_10deg=inner,
            enu_m=enu,
            feed_mask=feeds,
            gains=gains,
            gain_valid=gains != 0,
            sun_enu=sun,
            receiver_name=np.array(fit[1].data["ANNAME"], dtype="S8"),
            timestamp_unix=t,
            interval_s=0.141696,
            frames=4100,
            frame_length=32,
            utc_start_unix=t - 0.141696 / 2,
            polarization_codes=np.array(POLS, dtype="S2"),
            plane_names=np.array(PLANES, dtype="S4"),
        ).items():
            h["axes/" + name] = value
        h.attrs["difference"] = "device minus reference; masks and axes are explicit"
        h.attrs["observing_record"] = "https://zenodo.org/records/10039078"
        h.attrs["same_antenna_in_images"] = False
        h.attrs["solar_gain_jd"] = gain_jd
        # CPU checker retains native double FFT arithmetic and all receivers.
        z = np.lib.format.open_memmap(
            Path(scratch) / "cpu.npy",
            mode="w+",
            dtype=np.complex128,
            shape=(32, 4100, 256, 2),
        )
        for a in range(0, 4100, 64):
            b = min(4100, a + 64)
            q = source["chan_/data"][a * 32 : b * 32].reshape(-1, 32, 256, 2)
            z[:, a:b] = np.fft.fftshift(
                np.fft.fft(
                    q["real"].astype(float) + 1j * q["imag"], axis=1, norm="ortho"
                ),
                axes=1,
            ).transpose(1, 0, 2, 3)
        for ch in range(32):
            with np.load(
                args.device_dir / f"channel-{ch:02d}.npz", allow_pickle=False
            ) as dev:
                if dev["freq_hz"] != hz[ch] or dev["frames"] != 4100:
                    raise ValueError("wrong run")
                np.testing.assert_array_equal(dev["feed_mask"], feeds)
                for k in dev.files:
                    if k.endswith(("_R", "_fx", "_dense", "_compact", "_correction")):
                        put(h, "device/" + k, ch, dev[k])
                a = rows.data[:, 0, 0, ch].astype(float)
                vis = a[..., 0] + 1j * a[..., 1]
                w = a[..., 2]
                phase = np.exp(-2j * np.pi * uvhz[ch] * rows.par("WW").astype(float))
                physical = np.exp(-2j * np.pi * hz[ch] * rows.par("WW").astype(float))
                for k, (left, right) in enumerate(PAIR):
                    expected = feeds[i, left] & feeds[j, right]
                    if k == 3:
                        expected &= ~autoc
                    np.testing.assert_array_equal(w[:, k] > 0, expected)
                for name, values in (
                    ("published", vis),
                    ("weight", w.astype(np.float32)),
                    ("fringe_phasor", phase),
                ):
                    put(h, "visibility/" + name, ch, values)
                raw = dev["raw_R"].astype(np.complex128)
                measured = np.stack(
                    [raw[0, i, j], raw[1, i, j], raw[2, i, j], raw[2, j, i].conj()],
                    axis=1,
                )
                aligned = measured * phase[:, None]
                valid = w > 0
                put(h, "visibility/device_uvfits", ch, aligned)
                put(
                    h,
                    "visibility/difference",
                    ch,
                    np.where(valid, aligned - vis, complex(np.nan, np.nan)),
                )
                put(
                    h,
                    "visibility/amplitude_difference",
                    ch,
                    np.where(valid, abs(aligned) - abs(vis), np.nan),
                )
                angles = np.angle(aligned * vis.conj())
                put(
                    h,
                    "visibility/phase_difference_rad",
                    ch,
                    np.where(
                        valid & (abs(vis) > 0) & (abs(aligned) > 0), angles, np.nan
                    ),
                )
                for control, out in (
                    ("matched", aligned),
                    ("no_fringe_stop", measured),
                    ("physical_frequency_fringe", measured * physical[:, None]),
                    ("wrong_conjugate", measured.conj() * phase[:, None]),
                ):
                    for k, pol in enumerate(POLS):
                        for domain, subset in (("cross", ~autoc), ("auto", autoc)):
                            mask = valid[:, k] & subset
                            visrows.append(
                                dict(
                                    ch=ch,
                                    hand=pol,
                                    domain=domain,
                                    control=control,
                                    **row_metrics(out[mask, k], vis[mask, k]),
                                )
                            )
                v = z[ch]
                cpu = np.asarray(
                    [v[..., a].T @ v[..., b].conj() / len(v) for a, b in PAIR[:3]]
                )
                put(h, "cpu/raw_R", ch, cpu)
                put(h, "covariance_difference/raw_npu_minus_cpu", ch, raw - cpu)
                cov = image_reference(i, j, vis, w, phase, len(enu), False)
                put(h, "reference/flagged_R", ch, cov)
                cal = (
                    gains
                    * np.exp(
                        2j * np.pi * hz[ch] / C_LIGHT * (enu[:, 2] - enu[:, 2].mean())
                    )[:, None]
                )
                scov = np.asarray(
                    [
                        cal[:, a, None] * cov[k].conj() * cal[None, :, b].conj()
                        for k, (a, b) in enumerate(PAIR[:3])
                    ]
                )
                put(h, "reference/solar_R", ch, scov)
                responses = response(enu, hz[ch], axis)
                for variant, ref in (("raw", cpu), ("flagged", cov), ("solar", scov)):
                    if variant != "raw":
                        put(
                            h,
                            "covariance_difference/" + variant,
                            ch,
                            dev[variant + "_R"] - ref,
                        )
                    cref = ref.copy()
                    for c in cref:
                        np.fill_diagonal(c, 0)
                    ims = {}
                    for model, (field, correct) in responses.items():
                        if variant == "raw" and model != "ideal":
                            continue
                        ims[model] = project(cref, field, correct)
                        put(h, "reference/" + variant + "_" + model, ch, ims[model])
                    modes = [("fx", "ideal")]
                    if variant != "raw":
                        for model in ("bilinear", "epic"):
                            modes.extend(
                                (model + "_" + kind, model)
                                for kind in ("dense", "compact", "matched_fx")
                            )
                            put(
                                h,
                                "implementation_difference/" + variant + "_" + model,
                                ch,
                                dev[f"{variant}_{model}_dense"].astype(float)
                                - dev[f"{variant}_{model}_compact"],
                            )
                    for key, model in modes:
                        got = dev[variant + "_" + key].astype(float)
                        for target in dict.fromkeys((model, "ideal")):
                            delta = got - ims[target]
                            put(
                                h,
                                "image_difference/"
                                + variant
                                + "_"
                                + key
                                + "_minus_"
                                + target,
                                ch,
                                delta,
                            )
                            for window, mask in (
                                ("horizon", disk),
                                ("zenith10", inner),
                            ):
                                for k, plane in enumerate(PLANES):
                                    imrows.append(
                                        dict(
                                            ch=ch,
                                            variant=variant,
                                            device=key,
                                            target=target,
                                            window=window,
                                            plane=plane,
                                            **row_metrics(
                                                got[..., k][mask],
                                                ims[target][..., k][mask],
                                            ),
                                        )
                                    )
                    if variant == "solar":
                        q = (2 * np.pi * hz[ch] / C_LIGHT) * (enu - enu.mean(axis=0))
                        for k, pol in enumerate(("XX", "YY")):
                            for name, im, rc in (
                                ("public_uvfits", ims["ideal"], ref[k]),
                                ("device", dev["solar_fx"], dev["solar_R"][k]),
                            ):
                                idx = np.unravel_index(
                                    np.where(disk, im[..., k], -np.inf).argmax(),
                                    disk.shape,
                                )
                                lm = np.array([axis[idx[1]], axis[idx[0]]])
                                c = rc.astype(np.complex128, copy=True)
                                np.fill_diagonal(c, 0)
                                pk = refine_peak(c, q, lm, sun)["continuous_peak"]
                                solarrows.append(
                                    dict(
                                        ch=ch,
                                        hand=pol,
                                        input=name,
                                        pixel_error_deg=sky_position(lm, sun)[
                                            "sun_offset_deg"
                                        ],
                                        **pk,
                                    )
                                )
            h.flush()
            print("validated", ch, flush=True)
    os.replace(tmp, args.out)
    for name, data in (
        ("visibility_metrics", visrows),
        ("image_metrics", imrows),
        ("solar_peaks", solarrows),
    ):
        table(args.tables / (name + ".csv"), data)


if __name__ == "__main__":
    main()
