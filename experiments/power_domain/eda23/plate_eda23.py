"""Render the 2023 EDA2 visibility snapshot, its survey overlays and 64-grid rotation test."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs import WCS
from astropy_healpix import HEALPix

from eda23 import MAPS, after_sun, annuli, compare, sha

HERE = Path(__file__).resolve().parent
SIZE = 256
RADIUS = np.sin(np.deg2rad(55.0))
STEP = RADIUS / (SIZE * np.sqrt(0.125))
INK, MUTED, TEAL, RUST = "#102f43", "#47667c", "#00796e", "#c64924"
SKY = LinearSegmentedColormap.from_list(
    "sky",
    [
        "#102142",
        "#072242",
        "#10375f",
        "#167595",
        "#43c4c1",
        "#ffe697",
        "#ff9b48",
        "#fd493c",
        "#fffcdf",
    ],
    512,
)
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "pdf.fonttype": 3,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#b5cbd5",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)


def positions(lm, frame):
    return SkyCoord(
        az=np.arctan2(*lm.T) * u.rad,
        alt=np.arccos(np.linalg.norm(lm, axis=1)) * u.rad,
        frame=frame,
    ).icrs


def projection(frame):
    ref, north = positions(np.array([[0.0, 0.0], [0.0, 1.0e-5]]), frame)
    angle = ref.position_angle(north).rad
    c, s = np.cos(angle), np.sin(angle)
    w = WCS(naxis=2)
    w.wcs.crpix = [SIZE // 2 + 1] * 2
    w.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w.wcs.crval = [ref.ra.deg, ref.dec.deg]
    w.wcs.radesys = "ICRS"
    w.wcs.cd = np.array([[-c, s], [s, c]]) * np.rad2deg(STEP)
    return w


def dirty(data, dirs):
    """Exact 3-D projection with all same-stand terms removed."""
    out = np.empty((2, len(dirs)))
    matrices = data["cov"].copy()
    for a in matrices:
        np.fill_diagonal(a, 0)
    for start in range(0, len(dirs), 2048):
        part = slice(start, start + 2048)
        field = np.exp(2j * np.pi * (dirs[part] @ data["xyz"].T))
        for hand, a in enumerate(matrices):
            out[hand, part] = ((field @ a) * field.conj()).sum(1).real
    return out


def sky_arrays(d, maps):
    time = Time(float(d["jd"]), format="jd", scale="utc", precision=6)
    frame = AltAz(
        obstime=time,
        location=EarthLocation.from_geodetic(*d["site"]),
        pressure=0 * u.hPa,
    )
    gc = SkyCoord(l=0 * u.deg, b=0 * u.deg, frame="galactic").transform_to(frame)
    gc_lm = np.cos(gc.alt.rad) * np.array([np.sin(gc.az.rad), np.cos(gc.az.rad)])
    axis = np.arange(-128, 128) * STEP
    l, m = np.meshgrid(axis, axis)
    y, col = np.nonzero(l * l + m * m <= RADIUS**2)
    x = SIZE - col
    lm = np.column_stack((l[y, col], m[y, col]))
    n = np.sqrt(1 - np.sum(lm * lm, axis=1))
    dirs = np.column_stack((lm, n - 1))
    coords = positions(lm, frame)
    w = projection(frame)
    err = float(w.pixel_to_world(x, y).separation(coords).deg.max())
    if err > 0.02:
        raise ValueError("Inconsistent ICRS WCS")
    reduced, alpha = after_sun(d)
    raw = dirty(d, dirs).mean(0)
    xx, yy = dirty(reduced, dirs)
    sub = (xx + yy) / 2
    sun = d["sun"]
    good = lm @ sun + n * np.sqrt(1 - sun @ sun) < np.cos(np.deg2rad(10))
    native = (x % 4 == 0) & (y % 4 == 0)
    use = good & native
    # Retain the native sample positions in the full-resolution image.
    assert native.sum() == 1605 and len(lm) == 25741
    images = {
        "SUBTRACT": sub,
        "OBSERVED": raw,
        "SUNMODEL": raw - sub,
        "XX_SUB": xx,
        "YY_SUB": yy,
        "RA_ICRS": coords.ra.deg,
        "DEC_ICRS": coords.dec.deg,
        "SAMPLE64": use.astype(float),
    }
    ref = json.loads((HERE / "eda23.json").read_text())
    rows = {"ANGLE": np.arange(36) * 10.0}
    for tag, name in MAPS.items():
        if sha(maps / name) != ref["map_sha256"][tag]:
            raise ValueError(name)
        with fits.open(maps / name) as f:
            h = f[1].header
            hp = HEALPix(nside=h["NSIDE"], order=h["ORDERING"].lower())
            pos = coords.galactic if tag == "150" else coords
            tpl = hp.interpolate_bilinear_lonlat(
                pos.spherical.lon,
                pos.spherical.lat,
                f[1].data.field(0).ravel().astype(float),
            )
        images["SURV" + tag] = tpl
    for prefix, data, record in [("PRE", d, ref), ("R", reduced, ref["subtracted"])]:
        metrics = compare(data, frame, maps)["comparison"]
        for tag, row in metrics.items():
            values = np.array(row["rotations"])
            np.testing.assert_allclose(
                values, record["comparison"][tag]["rotations"], rtol=0, atol=2e-8
            )
            rows[prefix + tag] = values
    # Recompute the 0-degree statistics independently using the sample mask
    # embedded in the dense FITS product.
    rings = np.floor(np.rad2deg(np.arccos(n)) / 5).astype(int)
    for prefix, values in [("PRE", raw), ("R", sub)]:
        measured = annuli(values, rings, use)
        for tag in MAPS:
            template = annuli(images["SURV" + tag], rings, use)
            np.testing.assert_allclose(
                measured @ template, rows[prefix + tag][0], rtol=0, atol=1e-10
            )
    np.testing.assert_allclose(alpha, ref["solar_coherence"], atol=1e-10)
    h = w.to_header()
    h["TELESCOP"] = "EDA2"
    h["DATE-OBS"] = (time.isot, "Recorded MIRIAD timestamp")
    h["MJD-OBS"] = time.mjd
    h["TIMESYS"] = "UTC"
    h["EXPTIME"] = (float(d["inttime"]), "MIRIAD inttime, s")
    h["FREQ"] = (float(d["hz"]), "Channel 204, Hz")
    h["SITELONG"] = (float(d["site"][0]), "Longitude east, deg")
    h["SITELAT"] = (float(d["site"][1]), "Latitude, deg")
    h["SITEELEV"] = (float(d["site"][2]), "Station height, m")
    h["WCSERR"] = (err, "Maximum SIN approximation error, deg")
    h["ZAMAX"] = (55.0, "Zenith angle cutoff, deg")
    h["SOLARXX"] = (alpha[0], "Long-baseline solar coherence, XX")
    h["SOLARYY"] = (alpha[1], "Long-baseline solar coherence, YY")
    h["NTEST"] = (int(use.sum()), "Unmasked samples on the 64 by 64 grid")
    h.add_history("BLINK EDA2 template chan_204_20230205T034618.uv")
    h.add_history("ICRS planes from vacuum AltAz conversion. North up, east left.")

    planes = {}
    for key, v in images.items():
        img = np.full((SIZE, SIZE), np.nan)
        img[y, x] = v
        planes[key] = img
    print(time.isot, "native samples", int(use.sum()), "WCS error (deg)", err)
    print(
        "Peak separation from Galactic origin (deg)",
        coords[sub.argmax()].separation(gc.icrs).deg,
    )
    return h, planes, rows, gc_lm, sun


def export_fits(dest, h, planes, rows):
    hdus = fits.HDUList()
    notes = {
        "SUBTRACT": "Mean of XX_SUB and YY_SUB, same-stand terms removed.",
        "OBSERVED": "Calibrated XX and YY mean before solar subtraction.",
        "SUNMODEL": "OBSERVED minus SUBTRACT.",
        "SAMPLE64": "One at native samples used in ROT64. Solar exclusion 10 deg.",
        "SURV159": "Kriele et al. 159 MHz EDA2 survey, no prior. NASA LAMBDA.",
        "SURV150": "Landecker and Wielebinski 150 MHz survey. NASA LAMBDA.",
    }
    for key, values in planes.items():
        hdr = h.copy()
        hdr["EXTNAME"] = key
        hdr["BUNIT"] = "deg" if key.endswith("_ICRS") else "1"
        if key.startswith("SURV"):
            hdr["BUNIT"] = "K"
            hdr["FREQ"] = (float(key[-3:]) * 1e6, "Survey frequency, Hz")
            for field in ("TELESCOP", "EXPTIME", "SOLARXX", "SOLARYY"):
                del hdr[field]
            hdr.add_history("DATE-OBS refers to the projection epoch only.")
        elif key in ("SUBTRACT", "OBSERVED", "SUNMODEL", "XX_SUB", "YY_SUB"):
            hdr.add_history("Solar self-calibration on baselines >=5 wavelengths.")
            hdr.add_history(
                "Power from coherences. No absolute flux or primary beam correction."
            )
        if key in notes:
            hdr.add_history(notes[key])
        cls = fits.ImageHDU if len(hdus) else fits.PrimaryHDU
        hdus.append(cls(values, header=hdr))
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name=k, array=a, format="D", unit="deg" if k == "ANGLE" else None
            )
            for k, a in rows.items()
        ],
        name="ROT64",
    )
    table.header.add_history(
        "Survey azimuth = local azimuth - ANGLE. Fixed local mask."
    )
    table.header.add_history(
        "R columns after subtraction, PRE before. 5 deg ring means removed."
    )
    hdus.append(table)
    for hdu in hdus:
        hdu.add_datasum(when="Data unit checksum")
        hdu.add_checksum(when="Header and data checksum", override_datasum=True)
    hdus.writeto(dest, overwrite=True)
    with fits.open(dest, checksum=True) as f:
        f.verify("exception")
        for hdu in f:
            if hdu.verify_checksum() != 1 or hdu.verify_datasum() != 1:
                raise ValueError(hdu.name)
        for k, v in planes.items():
            np.testing.assert_array_equal(f[k].data, v)
        for k, v in rows.items():
            np.testing.assert_array_equal(f["ROT64"].data[k], v)
        np.testing.assert_allclose(
            f["SUBTRACT"].data, f["OBSERVED"].data - f["SUNMODEL"].data, atol=1e-10
        )


def figure(out, pdf, planes, rows, gc, sun):
    fig = plt.figure(figsize=(12.9, 5.75))
    fig.text(
        0.04,
        0.958,
        "EDA2 独立快照中的银心与银河平面",
        fontsize=18,
        weight="bold",
        va="top",
    )
    fig.text(
        0.04,
        0.881,
        "2023-02-05  03:46:18.991 UTC     ·     159.375 MHz     ·     天顶距 ≤ 55°     ·     北向上，东向左     ·     白圈标出银心，虚线圈为太阳周围 10°",
        fontsize=10.4,
        color=MUTED,
        va="top",
    )
    u0 = np.r_[sun, np.sqrt(1 - sun @ sun)]
    east = np.cross(u0, [0, 0, 1.0])
    east = east / np.linalg.norm(east)
    north = np.cross(east, u0)
    a = np.linspace(0, 2 * np.pi, 181)
    r = np.deg2rad(10)
    circle = u0[:, None] * np.cos(r) + (
        east[:, None] * np.cos(a) + north[:, None] * np.sin(a)
    ) * np.sin(r)
    for j, (label, k, unit, ticks, scale, norm) in enumerate(
        [
            (
                "扣除太阳后的双手均图",
                "SUBTRACT",
                "相对功率  /  本图峰值",
                [-0.1, 0, 0.1, 0.3, 1],
                np.nanmax(planes["SUBTRACT"]),
                AsinhNorm(0.065, vmin=-0.15, vmax=1),
            ),
            (
                "159 MHz 巡天图",
                "SURV159",
                "亮温  /  10³ K",
                [0.2, 0.5, 1, 2, 4, 8],
                1000.0,
                AsinhNorm(0.6, vmin=0.14, vmax=8.4),
            ),
        ]
    ):
        left = 0.025 + 0.304 * j
        ax = fig.add_axes([left, 0.273, 0.277, 0.516])
        ext = np.array([-128.5, 127.5, -128.5, 127.5]) * STEP
        im = ax.imshow(
            planes[k] / scale,
            origin="lower",
            extent=ext,
            cmap=SKY,
            norm=norm,
            interpolation="nearest",
        )
        ax.set(
            xlim=(-RADIUS * 1.02, RADIUS * 1.02), ylim=(-RADIUS * 1.02, RADIUS * 1.02)
        )
        ax.add_patch(
            plt.Circle((0, 0), RADIUS, edgecolor="#63778a", lw=0.6, fill=False)
        )
        ax.axis("off")
        ax.plot(0, 0, "+", color="#d6e3ee", ms=5)
        ax.plot(-circle[0], circle[1], color="#ffe695", lw=1.0, ls=(0, (3, 2)))
        ax.plot(-gc[0], gc[1], "o", mec="white", mfc="none", mew=1.2, ms=16)
        ax.annotate(
            "银心",
            (-gc[0], gc[1]),
            xytext=(-30, -25),
            textcoords="offset points",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            arrowprops=dict(arrowstyle="-", color="white", shrinkB=9, lw=0.9),
            bbox=dict(fc="#09233a", alpha=0.87, ec="none", pad=2.5),
        )
        ax.set_title(label, fontsize=11.4, pad=4)
        c = fig.colorbar(
            im,
            cax=fig.add_axes([left + 0.036, 0.225, 0.205, 0.016]),
            orientation="horizontal",
            ticks=ticks,
        )
        c.outline.set_visible(False)
        c.set_label(unit, fontsize=9.4, labelpad=2.5)
        c.ax.tick_params(labelsize=9)
        c.set_ticklabels([f"{v:g}" for v in ticks])
    ax = fig.add_axes([0.665, 0.271, 0.296, 0.497])
    ax.axvline(0, color="#a5b7c1", lw=0.8, ls=":")
    ax.axhline(0, color="#a5b7c1", lw=0.8)
    order = np.argsort((rows["ANGLE"] + 180) % 360 - 180)
    theta = ((rows["ANGLE"] + 180) % 360 - 180)[order]
    for tag, color, style in [("159", TEAL, "-"), ("150", RUST, "--")]:
        series = rows["R" + tag]
        ax.plot(
            np.r_[theta, 180.0],
            np.r_[series[order], series[order[0]]],
            lw=1.65,
            ls=style,
            color=color,
            label=f"{tag} MHz  {series[0]:.3f}",
        )
        ax.plot(0, series[0], "o", ms=4.5, mec="white", mew=0.6, color=color)
    ax.set(
        xlim=(-180, 180),
        ylim=(-0.3, 1),
        xticks=np.arange(-180, 181, 60),
        yticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1],
        xlabel="巡天图旋转角  /  °",
        ylabel="环内去均值后的相关系数",
    )
    ax.grid(axis="y", alpha=0.21)
    ax.set_title("两个频率的相关峰均在 0°", fontsize=11.4, pad=11)
    ax.legend(
        loc="upper left",
        fontsize=9,
        title="0° 相关系数",
        title_fontsize=9.2,
        alignment="left",
        handlelength=1.9,
    )
    fig.text(
        0.04,
        0.045,
        "左、中图按 256² 网格显示，色阶分别采用反双曲正弦变换。右图沿用 64² 网格内遮挡太阳后的 1 536 点，按天顶距每 5° 去均值，每 10° 旋转一次。",
        fontsize=9.4,
        color=MUTED,
    )
    for file in (out / "eda23.png", pdf / "eda23.pdf"):
        meta = {"Creator": "EPIC research"}
        if file.suffix == ".pdf":
            meta["CreationDate"] = None
        fig.savefig(file, dpi=165, facecolor="white", metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pdf", type=Path, default=HERE.parent / "results")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.pdf.mkdir(exist_ok=True, parents=True)
    with iers.conf.set_temp("auto_download", False), np.load(args.npz) as data:
        hdr, planes, rows, gc, sun = sky_arrays(dict(data), args.maps)
    export_fits(args.out / "eda23.fits", hdr, planes, rows)
    figure(args.out, args.pdf, planes, rows, gc, sun)
