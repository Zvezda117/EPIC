"""Plot every positive-weight published AAVS2 visibility and the station gain table."""

import argparse
from pathlib import Path
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image, ImageDraw
from aavs2_plots import HANDS, INK, font


def as_tile(i, j, z, valid, low, high, cmap):
    rgb = np.empty((256, 256, 3), dtype="uint8")
    rgb[:] = [237, 240, 242]
    norm = np.clip((z[valid] - low) / max(high - low, 1e-30), 0, 1)
    rgb[i[valid], j[valid]] = (colormaps[cmap](norm)[:, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb)


def vis_page(h, ch):
    ref = h["visibility/published"][ch]
    dev = h["visibility/device_uvfits"][ch]
    w = h["visibility/weight"][ch]
    i = h["axes/i"][:]
    j = h["axes/j"][:]
    amp = h["visibility/amplitude_difference"][ch]
    phase = np.rad2deg(h["visibility/phase_difference_rad"][ch])
    width, height = 2010, 1322
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    d.text(
        (22, 16),
        f"AAVS2   |   Visibility matrices   |   channel {ch + 1:02d} / 32",
        font=font(30, True),
        fill=INK,
    )
    d.text(
        (22, 60),
        f"Physical RF {h['axes/physical_hz'][ch] / 1e6:.6f} MHz   •   all 32,896 published baseline groups   •   receiver i downward, receiver j rightward   •   grey = unavailable / masked",
        font=font(19),
        fill=INK,
    )
    cols = [
        "Public |V|, log10",
        "Device |V|, log10",
        "Device − public |V|",
        "Public phase, deg",
        "Device phase, deg",
        "Wrapped Δphase, deg",
        "Published weight",
    ]
    for c, title in enumerate(cols):
        d.text((56 + c * 278, 102), title, font=font(18, True), fill=INK)
    for k, hand in enumerate(HANDS):
        y = 137 + 286 * k
        d.text((7, y + 114), hand, font=font(18, True), fill=INK)
        valid = w[:, k] > 0
        positive = valid & (np.abs(ref[:, k]) > 0) & (np.abs(dev[:, k]) > 0)
        ld = np.log10(np.maximum(np.abs(dev[:, k]), 1e-300))
        lr = np.log10(np.maximum(np.abs(ref[:, k]), 1e-300))
        lo = min(lr[positive].min(), ld[positive].min())
        hi = max(lr[positive].max(), ld[positive].max())
        ma = abs(amp[:, k][valid]).max()
        mp = abs(phase[:, k][positive]).max()
        weights = np.sign(w[:, k])
        panels = [
            (lr, positive, lo, hi, "viridis"),
            (ld, positive, lo, hi, "viridis"),
            (amp[:, k], valid, -ma, ma, "RdBu_r"),
            (np.angle(ref[:, k], deg=True), positive, -180, 180, "twilight"),
            (np.angle(dev[:, k], deg=True), positive, -180, 180, "twilight"),
            (phase[:, k], positive, -mp, mp, "RdBu_r"),
            (weights, np.ones(len(w), bool), -1, 1, "RdBu_r"),
        ]
        for c, (z, mask, vmin, vmax, cmap) in enumerate(panels):
            x = 56 + 278 * c
            img.paste(as_tile(i, j, z, mask, vmin, vmax, cmap), (x, y))
            d.text(
                (x, y + 258),
                f"{vmin:.3g} to {vmax:.3g}" if c < 6 else "blue − / white 0 / red +",
                font=font(15),
                fill=INK,
            )
    d.text(
        (23, 1291),
        "Each matrix uses all 256 × 256 receiver slots. UVFITS supplies the upper triangle. The phase residual is angle(Vdevice × conjugate(Vpublic)).",
        font=font(17),
        fill=INK,
    )
    return img


def gains(h, out):
    enu = h["axes/enu_m"][:]
    g = h["axes/gains"][:]
    used = h["axes/feed_mask"][:] & h["axes/gain_valid"][:]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for k, hand in enumerate("XY"):
        good = used[:, k]
        for j, (label, values, cmap, lo, hi) in enumerate(
            [
                (
                    "Gain amplitude",
                    np.abs(g[:, k]),
                    "viridis",
                    0,
                    max(abs(g[used]).max(), 1),
                ),
                (
                    "Gain angle (deg)",
                    np.angle(g[:, k], deg=True),
                    "twilight",
                    -180,
                    180,
                ),
            ]
        ):
            a = axes[k, j]
            a.scatter(
                enu[~good, 0],
                enu[~good, 1],
                marker="x",
                s=30,
                color="#839099",
                label="Excluded",
            )
            sc = a.scatter(
                enu[good, 0],
                enu[good, 1],
                c=values[good],
                s=24,
                cmap=cmap,
                vmin=lo,
                vmax=hi,
            )
            fig.colorbar(sc, ax=a, shrink=0.84, label=label)
            a.set(
                aspect="equal",
                xlabel="East (m)",
                ylabel="North (m)",
                title=f"{hand}   |   {good.sum()} retained feeds",
            )
            a.legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "AAVS2   |   Released channel-32 solar corrections", fontsize=15, weight="bold"
    )
    fig.savefig(out / "published_gains.png", dpi=145)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    a = p.parse_args()
    a.figures.mkdir(parents=True, exist_ok=True)
    with (
        h5py.File(a.data / "full_comparison.h5") as h,
        PdfPages(
            a.data / "all_visibilities.pdf",
            metadata={"Title": "AAVS2 / all 32 published visibility matrices"},
        ) as pdf,
    ):
        gains(h, a.figures)
        for ch in range(32):
            img = vis_page(h, ch)
            w, hh = img.size
            if ch == 16:
                img.quantize(colors=256, dither=Image.Dither.NONE).save(
                    a.figures / "ch17_visibility.png", optimize=True
                )
            fig = plt.figure(figsize=(w / 120, hh / 120), dpi=120, frameon=False)
            ax = fig.add_axes((0, 0, 1, 1))
            ax.imshow(img, interpolation="none", aspect="auto")
            ax.set_axis_off()
            pdf.savefig(fig, dpi=120)
            plt.close(fig)


if __name__ == "__main__":
    main()
