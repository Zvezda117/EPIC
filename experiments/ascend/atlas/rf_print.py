"""Print the existing RF atlas without changing its 16 x 16 source pixels."""

import argparse
import csv
import json
from pathlib import Path
import re
import tempfile
import hashlib

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image


PLANES = ("XX", "YY", "ReXY", "ImXY")
PANELS = (
    ("fx_3d", "cpu", "FX ref"),
    ("fx_3d", "npu", "FX 910C"),
    ("fx_3d", "diff", "FX error"),
    ("epic_bilinear", "cpu", "MOFF ref"),
    ("epic_bilinear", "npu", "MOFF 910C"),
    ("epic_bilinear", "diff", "MOFF error"),
    ("epic_vs_fx", "diff", "MOFF - FX"),
)
CHARTS = (
    ("ata_waterfall_voltage.png", "ATA coherence |rho|, untracked"),
    ("ata_waterfall_tracked.png", "ATA coherence |rho|, phase tracked"),
    ("ata_spectrum_voltage.png", "ATA integrated complex spectrum, untracked"),
    ("ata_spectrum_tracked.png", "ATA integrated complex spectrum, phase tracked"),
    ("voltage", "ATA integrated 4 x 4 covariance, untracked"),
    ("tracked", "ATA integrated 4 x 4 covariance, phase tracked"),
    ("ata_carrier_fx_3d.png", "ATA 8417.541 MHz: 3D FX vs CPU field sum"),
    (
        "ata_carrier_epic_bilinear.png",
        "ATA 8417.541 MHz: EPIC/MOFF vs CPU footprint field sum",
    ),
    ("ata_carrier_epic_vs_fx.png", "ATA 8417.541 MHz: NPU MOFF vs NPU FX"),
    ("ata_image_error_frequency.png", "ATA image discrepancy across 1024 channels"),
    ("ata_model_components.png", "ATA error decomposition: w term and aperture"),
    ("rdv_X_w0.png", "RDV70 X: 20:50:16-18 UTC"),
    ("rdv_S_w0.png", "RDV70 S: 20:50:16-18 UTC"),
    ("rdv_X_w1.png", "RDV70 X: 20:50:18-20 UTC"),
    ("rdv_S_w1.png", "RDV70 S: 20:50:18-20 UTC"),
)
W, H = 842, 595
FIRST_CHANNEL_PAGE = 17
PDF_NAME = "ATA_RDV70_full_channels_144p.pdf"


def page():
    return plt.figure(figsize=(W / 72, H / 72))


def label(fig, x, y, text, size=8, **kwargs):
    return fig.text(x / W, y / H, text, fontsize=size, va="center", **kwargs)


def put_image(fig, rgb, x, y, width, height):
    ax = fig.add_axes((x / W, y / H, width / W, height / H))
    ax.imshow(rgb, interpolation="none", aspect="auto")
    ax.set_axis_off()


def cover(pdf):
    fig = page()
    label(fig, 36, 544, "ATA and RDV70 | Full-channel RF atlas", 23, weight="bold")
    label(
        fig,
        36,
        507,
        "Ascend 910C, measured radio voltages and independent references",
        15,
    )
    items = [
        (461, "02-12   ATA  /  Psyche", 13),
        (
            437,
            "Coherence waterfalls, complete spectra, 4 x 4 covariances and 8417.541 MHz fringe response.",
            10,
        ),
        (400, "13-16   RDV70  /  three-station, dual-band VLBI", 13),
        (
            376,
            "Two 2-second windows, 32 channels per S/X band. KK-NY, NY-ON, ON-KK and closure vs archived DiFX.",
            10,
        ),
        (339, "17-144   ATA  /  1024 frequency images in every plane", 13),
        (
            315,
            "XX: pp. 17-48.     YY: pp. 49-80.     Re(XY): pp. 81-112.     Im(XY): pp. 113-144.",
            11,
        ),
        (
            288,
            "Find index c in plane h (0-3): page = 17 + 32h + floor(c/32). RF = 8417.461000 MHz + c x 0.000125 MHz.",
            10,
        ),
        (247, "Reading the channel sheets", 13),
        (
            223,
            "Each sheet contains 32 channels. The four parallel/cross-hand image planes preserve the 16 x 16 native pixels.",
            10,
        ),
        (
            199,
            "Seven panels per channel: CPU FX, 910C FX, FX error, CPU MOFF, 910C MOFF, MOFF error, 910C MOFF minus FX.",
            10,
        ),
        (
            175,
            "CPU and NPU panels of each method share a color range. The number under a map is its symmetric limit in ADU squared.",
            10,
        ),
        (
            151,
            "Blue is negative, white is zero and red is positive. Each difference has its own scale. Coordinates l and m increase right/up.",
            10,
        ),
        (
            127,
            "The final column uses the model-comparison viewer's difference texture. The two NPU source images are printed once.",
            10,
        ),
        (
            84,
            "A two-station image measures fringes. Absolute sky brightness and independently calibrated source position remain open.",
            9,
        ),
        (
            63,
            "Waterfalls show all recorded bins. RDV70 retains low-coherence channels with positive DiFX weights.",
            9,
        ),
    ]
    for y, t, s in items:
        label(fig, 36, y, t, s)
    pdf.savefig(fig)
    plt.close(fig)


def chart_sheet(pdf, directory, data, chart, title, number):
    if chart in ("voltage", "tracked"):
        fig, axes = plt.subplots(2, 3, figsize=(W / 72, H / 72), layout="constrained")
        ref = np.load(data / f"ata_cov_{chart}_cpu.npy", mmap_mode="r").mean(
            axis=(0, 1), dtype=np.complex128
        )
        npu = np.load(data / f"ata_cov_{chart}_npu.npy", mmap_mode="r").mean(
            axis=(0, 1), dtype=np.complex128
        )
        for row, component in enumerate(("real", "imag")):
            values = [getattr(v, component) for v in (ref, npu, npu - ref)]
            lim = max(np.abs(v).max() for v in values[:2])
            for col, (a, name) in enumerate(zip(values, ("CPU", "910C", "910C - CPU"))):
                ax = axes[row, col]
                scale = lim if col < 2 else np.max(np.abs(a))
                im = ax.imshow(
                    a, cmap="RdBu_r", vmin=-scale, vmax=scale, interpolation="none"
                )
                labs = ["1aX", "1aY", "5cX", "5cY"]
                ax.set_xticks(range(4), labs)
                ax.set_yticks(range(4), labs)
                ax.set_title(f"{name} | {component}")
                fig.colorbar(im, ax=ax, shrink=0.75)
        fig.suptitle(
            f"{number:03d} | {title}\nEqual weights across 128 integrations and 1024 RF bins; ADU squared"
        )
    else:
        fig = page()
        with Image.open(directory / chart) as src:
            rgb = src.convert("RGB")
        scale = min((W - 38) / rgb.width, (H - 42) / rgb.height)
        w, h = rgb.width * scale, rgb.height * scale
        put_image(fig, rgb, (W - w) / 2, (H - 24 - h) / 2, w, h)
        label(fig, 20, H - 14, f"{number:03d}  |  {title}", 10, weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def sheet(pdf, directory, scales, plane, start, sprites):
    number = FIRST_CHANNEL_PAGE + 32 * plane + start // 32
    fig = page()
    label(
        fig,
        18,
        573,
        f"{number:03d}  |  ATA / Psyche  |  {PLANES[plane]}  |  channels {start:04d}-{start + 31:04d}",
        14,
        weight="bold",
    )
    low = 8417.461 + start * 0.000125
    label(
        fig,
        18,
        552,
        f"{low:.6f} to {low + 31 * 0.000125:.6f} MHz | each bin 125 Hz | normalized colours: blue = -scale, white = 0, red = +scale",
        9,
    )
    # Join the live PNG sprite crops in an RGB quilt. Each unique panel is
    # embedded losslessly at its original pixel resolution. Values remain text.
    cellw, cellh, pxscale = 34, 23, 1.36
    for block in range(2):
        x0 = 41 + block * 419
        top = 519
        rgb = Image.new("RGB", (cellw * 7, cellh * 16), "white")
        for col, (kind, which, heading) in enumerate(PANELS):
            tx = x0 + (col * cellw + cellw / 2) * pxscale
            label(fig, tx, 534, heading, 6.7, ha="center", weight="bold")
            scale_row = scales[f"{kind}_{plane}"][int(which == "diff")]
            source = sprites[plane, kind, which]
            for row in range(16):
                ch = start + 16 * block + row
                sx, sy = (ch % 32) * 16, (ch // 32) * 16
                patch = source.crop((sx, sy, sx + 16, sy + 16))
                rgb.paste(patch, (col * cellw + 9, row * cellh))
                cy = top - (row * cellh + 19.3) * pxscale
                label(
                    fig,
                    tx,
                    cy,
                    format(scale_row[ch], ".4g"),
                    5.6,
                    ha="center",
                    zorder=4,
                )
                if col == 0:
                    label(
                        fig,
                        x0 - 7,
                        top - (row * cellh + 8) * pxscale,
                        str(ch),
                        6.3,
                        ha="right",
                    )
        put_image(
            fig,
            rgb,
            x0,
            top - rgb.height * pxscale,
            rgb.width * pxscale,
            rgb.height * pxscale,
        )
    label(
        fig,
        18,
        8,
        "Each limit is in ADU squared. Errors are signed 910C minus CPU. Grid: 16 x 16, spacing in l,m = 1/8192. File-coordinate origin lower left.",
        7,
    )
    pdf.savefig(fig)
    plt.close(fig)


def write_page_directory(atlas):
    with (atlas / "print_pages.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "pdf_page",
                "content",
                "source",
                "plane",
                "first_channel",
                "last_channel",
                "first_mhz",
                "last_mhz",
            ]
        )
        writer.writerow([1, "Guide", "index.md", "", "", "", "", ""])
        for page_no, (src, title) in enumerate(CHARTS, 2):
            if src in ("voltage", "tracked"):
                src = f"ata_cov_{src}_{{cpu,npu}}.npy"
            writer.writerow([page_no, title, src, "", "", "", "", ""])
        for h, name in enumerate(PLANES):
            for start in range(0, 1024, 32):
                page_no = FIRST_CHANNEL_PAGE + 32 * h + start // 32
                writer.writerow(
                    [
                        page_no,
                        "Seven maps per channel",
                        "ata_channels.html",
                        name,
                        start,
                        start + 31,
                        f"{8417.461 + start * 0.000125:.6f}",
                        f"{8417.461 + (start + 31) * 0.000125:.6f}",
                    ]
                )


def main(directory, data, output):
    write_page_directory(directory)
    html = (directory / "ata_channels.html").read_text()
    scales = json.loads(re.search(r"const scales=(\{.+?\});", html).group(1))
    sprites = {}
    for plane in range(4):
        for kind, which, _ in PANELS:
            with Image.open(directory / f"ata_{kind}_{plane}_{which}.png") as im:
                sprites[plane, kind, which] = im.convert("RGB")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        draft = Path(work) / "atlas.pdf"
        with PdfPages(
            draft, metadata={"Title": "ATA and RDV70 full-channel RF atlas"}
        ) as pdf:
            cover(pdf)
            for i, (chart, title) in enumerate(CHARTS, 2):
                chart_sheet(pdf, directory, data, chart, title, i)
            for plane in range(4):
                for start in range(0, 1024, 32):
                    sheet(pdf, directory, scales, plane, start, sprites)
                print("printed", PLANES[plane], flush=True)
            if pdf.get_pagecount() != 144:
                raise ValueError("Expected 144 pages")
        draft.replace(output)
    with output.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    (directory / "print.sha256").write_text(f"{digest}  {output.name}\n")
    print("144 pages", output, digest, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    main(args.atlas, args.root, args.out or args.root / PDF_NAME)
