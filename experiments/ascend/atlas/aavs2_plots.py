"""Render the 32-channel AAVS2 field atlas and spectral diagnostics from signed products."""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PLANES = ("XX", "YY", "Re XY", "Im XY")
HANDS = ("XX", "YY", "XY", "YX")
STATES = {
    "flagged": "UVFITS positive-weight feed mask",
    "solar": "published solar gains + feed mask",
}
INK = "#172b3b"
COLORS = ["#0a7987", "#d36b26", "#784a94", "#376bb0"]
PALETTE = (
    (matplotlib.colormaps["RdBu_r"](np.arange(256) / 255)[:, :3] * 255)
    .round()
    .astype("uint8")
)


def font(px, bold=False):
    path = font_manager.findfont(
        font_manager.FontProperties(
            family="DejaVu Sans", weight="bold" if bold else "normal"
        )
    )
    return ImageFont.truetype(path, px)


def signed_tile(a, mask, scale):
    rgb = PALETTE[
        np.clip(np.rint(127.5 + 127.5 * a / max(scale, 1e-30)), 0, 255).astype(np.uint8)
    ]
    rgb[~mask] = [232, 238, 240]
    return Image.fromarray(rgb[::-1]).resize((128, 128), Image.Resampling.NEAREST)


def page(h, ch, state, model):
    if state == "raw":
        fields = [
            ("CPU exact", "reference/raw_ideal"),
            ("NPU FX", "device/raw_fx"),
            ("FX − CPU", "image_difference/raw_fx_minus_ideal"),
        ]
        residuals = {2}
        msg = "All recorded feeds. Reference is a double-precision CPU FFT, covariance and exact projection."
    else:
        prefix = state + "_" + model
        fields = [
            ("Public ideal", "reference/" + state + "_ideal"),
            ("NPU FX", "device/" + state + "_fx"),
            ("FX − ideal", "image_difference/" + state + "_fx_minus_ideal"),
            ("Public aperture", "reference/" + prefix),
            ("NPU matched FX", "device/" + prefix + "_matched_fx"),
            ("NPU dense", "device/" + prefix + "_dense"),
            ("NPU compact", "device/" + prefix + "_compact"),
            (
                "Dense − aperture",
                "image_difference/" + prefix + "_dense_minus_" + model,
            ),
            ("Dense − ideal", "image_difference/" + prefix + "_dense_minus_ideal"),
            ("Dense − compact", "implementation_difference/" + prefix),
        ]
        residuals = {2, 7, 8, 9}
        msg = (
            "Reference is independently archived UVFITS, projected with the indicated response. "
            + STATES[state]
            + "."
        )
    arrays = [h[k][ch] for _, k in fields]
    mask = h["axes/valid_sky"][:]
    pitch = 148
    left = 62
    width = max(881, left + pitch * len(fields) + 16)
    height = 864
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text(
        (17, 13),
        f"AAVS2  •  channel {ch + 1:02d} / 32  •  {state}  •  {model}",
        font=font(26, True),
        fill=INK,
    )
    physical = h["axes/physical_hz"][ch] / 1e6
    archive = h["axes/archive_hz"][ch] / 1e6
    draw.text(
        (18, 51),
        f"Physical RF {physical:.6f} MHz   |   UVFITS RF {archive:.6f} MHz   |   4,100 spectra   |   256 receivers   |   same-antenna products removed",
        font=font(14),
        fill=INK,
    )
    draw.text((18, 74), msg, font=font(14), fill=INK)
    for c, (label, _) in enumerate(fields):
        draw.text((left + c * pitch, 105), label, font=font(14, True), fill=INK)
    for plane in range(4):
        y = 135 + plane * 166
        draw.text((7, y + 52), PLANES[plane], font=font(13, True), fill=INK)
        # Common absolute scale for all physical maps in this row. Delta maps use their own peak.
        shared = max(
            float(abs(a[:, :, plane][mask]).max())
            for c, a in enumerate(arrays)
            if c not in residuals
        )
        for c, a in enumerate(arrays):
            s = float(abs(a[:, :, plane][mask]).max()) if c in residuals else shared
            x = left + c * pitch
            img.paste(signed_tile(a[:, :, plane], mask, s), (x, y))
            draw.text((x, y + 131), "± " + f"{s:.3g}", font=font(13), fill=INK)
    gradient = np.tile(PALETTE[None, :, :], (12, 1, 1))
    img.paste(Image.fromarray(gradient).resize((160, 12)), (19, 810))
    draw.text(
        (185, 805),
        "Blue = negative  |  white = zero  |  red = positive. Each ± label gives its panel limit in native power units.",
        font=font(13),
        fill=INK,
    )
    draw.text(
        (19, 836),
        "64 × 64 direction-cosine grid. East (l) increases right, north (m) increases up. Grey marks the geometric horizon cut.",
        font=font(13),
        fill=INK,
    )
    return img


def atlas(h, large, small):
    with PdfPages(
        large / "all_channels.pdf",
        metadata={"Title": "AAVS2 / 32 channels / NPU and independent references"},
    ) as pdf:
        for ch in range(32):
            for state, model in [("raw", "ideal")] + [
                (s, m) for s in STATES for m in ("bilinear", "epic")
            ]:
                p = page(h, ch, state, model)
                w, height = p.size
                if (ch, state, model) in [
                    (0, "flagged", "epic"),
                    (16, "flagged", "bilinear"),
                    (16, "solar", "epic"),
                ]:
                    p.save(small / f"ch{ch + 1:02d}_{state}_{model}.png", optimize=True)
                fig = plt.figure(
                    figsize=(w / 120, height / 120), dpi=120, frameon=False
                )
                ax = fig.add_axes((0, 0, 1, 1))
                ax.imshow(p, interpolation="none", aspect="auto")
                ax.set_axis_off()
                pdf.savefig(fig, dpi=120)
                plt.close(fig)
            print("rendered channel", ch + 1, flush=True)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def line(ax, y, label, idx, **kwargs):
    ax.plot(np.arange(1, 33), y, label=label, color=COLORS[idx], lw=1.6, **kwargs)


def diagnostics(h, large, small):
    v = rows(large / "visibility_metrics.csv")
    p = rows(large / "solar_peaks.csv")
    im = rows(large / "image_metrics.csv")
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.labelcolor": INK,
            "text.color": INK,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    a, b, c, d = axes.flat
    for k, hand in enumerate(HANDS):
        rr = [
            float(r["l2"])
            for r in v
            if r["domain"] == "cross"
            and r["control"] == "matched"
            and r["hand"] == hand
        ]
        line(a, rr, hand, k)
    for k, control in enumerate(
        ("matched", "no_fringe_stop", "wrong_conjugate", "physical_frequency_fringe")
    ):
        rr = [
            float(r["l2"])
            for r in v
            if r["domain"] == "cross" and r["control"] == control and r["hand"] == "XX"
        ]
        line(
            b,
            rr,
            [
                "Archive frequency",
                "No fringe stop",
                "Conjugated receiver",
                "Physical RF fringe",
            ][k],
            k,
        )
    for ax, title in [
        (a, "A   All positive-weight cross pairs"),
        (b, "B   XX phase-convention controls"),
    ]:
        ax.set(
            yscale="log",
            xlabel="Fine channel (1–32)",
            ylabel="Complex relative L2",
            title=title,
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    ch = 16
    vis = h["visibility/published"][ch]
    dev = h["visibility/device_uvfits"][ch]
    weight = h["visibility/weight"][ch]
    cross = h["axes/i"][:] != h["axes/j"][:]
    for j, hand in enumerate(HANDS):
        valid = (weight[:, j] > 0) & cross
        ph = h["visibility/phase_difference_rad"][ch, :, j][valid]
        ad = abs(dev[:, j][valid]) - abs(vis[:, j][valid])
        for ax, delta in ((c, ad), (d, np.rad2deg(ph))):
            norm = np.sort(np.abs(delta[np.isfinite(delta)]))
            ax.plot(
                norm,
                (np.arange(len(norm)) + 1) / len(norm),
                color=COLORS[j],
                label=hand,
                lw=1.4,
            )
    for ax, title, xlabel in [
        (
            c,
            "C   Channel 17 amplitude differences",
            "Absolute amplitude difference, native units",
        ),
        (
            d,
            "D   Channel 17 wrapped phase differences",
            "Absolute phase difference (degrees)",
        ),
    ]:
        ax.set(
            xscale="log",
            xlabel=xlabel,
            ylabel="Cumulative fraction of cross pairs",
            title=title,
        )
        ax.grid(alpha=0.2)
    fig.suptitle(
        "AAVS2   |   Visibility closure against the public correlator",
        fontsize=15,
        weight="bold",
    )
    fig.savefig(small / "visibility.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    a, b, c, d = axes.flat
    for k, hand in enumerate(("XX", "YY")):
        for src, ls in [("device", "-"), ("public_uvfits", "--")]:
            s = [r for r in p if r["input"] == src and r["hand"] == hand]
            line(
                a,
                [float(r["sun_offset_deg"]) * 60 for r in s],
                hand + " " + src,
                k,
                ls=ls,
            )
        n = [r for r in p if r["input"] == "device" and r["hand"] == hand]
        u = [r for r in p if r["input"] == "public_uvfits" and r["hand"] == hand]
        nl = np.asarray([[float(r[q]) for q in ("l", "m")] for r in n])
        ul = np.asarray([[float(r[q]) for q in ("l", "m")] for r in u])
        nv = np.column_stack([nl, np.sqrt(1 - (nl**2).sum(axis=1))])
        uv = np.column_stack([ul, np.sqrt(1 - (ul**2).sum(axis=1))])
        diff = (
            np.rad2deg(
                np.arctan2(
                    np.linalg.norm(np.cross(nv, uv), axis=1), (nv * uv).sum(axis=1)
                )
            )
            * 3600
        )
        line(b, diff, hand, k)
    for ax, title, ylabel in [
        (a, "A   Sun vs continuous beam maximum", "Offset (arcmin)"),
        (b, "B   Public vs NPU continuous peaks", "Separation (arcsec)"),
    ]:
        ax.axvline(32, color="#647480", lw=1, ls=":", label="Gain-solution channel")
        ax.set(xlabel="Fine channel (1–32)", ylabel=ylabel, title=title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    for ax, variant, title in [
        (c, "flagged", "C   Flagged, uncalibrated"),
        (d, "solar", "D   Published solar gains"),
    ]:
        for k, (model, target, win) in enumerate(
            [
                ("epic", "epic", "horizon"),
                ("bilinear", "bilinear", "horizon"),
                ("epic", "ideal", "horizon"),
                ("epic", "ideal", "zenith10"),
            ]
        ):
            r = [
                float(t["l2"])
                for t in im
                if all(
                    t[key] == value
                    for key, value in dict(
                        variant=variant,
                        device=model + "_dense",
                        target=target,
                        window=win,
                        plane="XX",
                    ).items()
                )
            ]
            line(ax, r, f"{model} / {target} / {win}", k)
        ax.set(
            xlabel="Fine channel (1–32)",
            yscale="log",
            ylabel="XX image relative L2",
            title=title,
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.suptitle(
        "AAVS2   |   Solar direction and aperture response across the band",
        fontsize=15,
        weight="bold",
    )
    fig.savefig(small / "solar_models.png", dpi=145)
    plt.close(fig)


def main():
    pars = argparse.ArgumentParser(description=__doc__)
    pars.add_argument("--data", type=Path, required=True)
    pars.add_argument("--figures", type=Path, required=True)
    args = pars.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.data / "full_comparison.h5") as h:
        diagnostics(h, args.data, args.figures)
        atlas(h, args.data, args.figures)


if __name__ == "__main__":
    main()
