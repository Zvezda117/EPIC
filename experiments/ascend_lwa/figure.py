"""Render the CPU sky replay and 2-D power-lag collision maps."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, ListedColormap
import numpy as np


def plot(root, out):
    with np.load(root / "maps.npz") as z:
        lm, idx, targets = z["lm"], z["idx"], z["catalog"]
        dx, dy, residues, side = z["lag_x"], z["lag_y"], z["residues"], z["side"].item()
        sky = {
            m: z[m][:, :, :2].mean((0, 2)) for m in ("exact", "horizontal", "cyclic")
        }
    with (out / "errors.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["channel"] == "24"]
    scale = np.max(sky["exact"])
    half = (lm[1, 0] - lm[0, 0]) / 2
    bound = np.max(abs(lm)) + half
    grids = {}
    for key, values in sky.items():
        g = np.full((256, 256), np.nan)
        g.ravel()[idx] = values
        y, x = np.divmod(idx, 256)
        grids[key] = g[y.min() : y.max() + 1, x.min() : x.max() + 1]
    ink, muted, paper, accent = "#152e47", "#52677c", "#ffffff", "#00877e"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(12.3, 8.9), facecolor=paper)
    fig.text(
        0.055,
        0.954,
        "LWA1   /   Reconstructing a 70° field from one second of voltage",
        weight="bold",
        size=18,
    )
    fig.text(
        0.055,
        0.921,
        "14 Apr 2014   ·   11:30:00 UTC   ·   55.225 and 55.275 MHz   ·   25,741 directions   ·   CPU, double precision",
        size=11,
        color=muted,
    )
    panels = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.055, right=0.953, bottom=0.107, top=0.854, hspace=0.56, wspace=0.22
    )
    titles = (
        "Exact 3D dirty power",
        "Horizontal fit − exact",
        "Rotated 1D FFT − exact",
    )
    for ax, key, title in zip(panels[0], sky, titles):
        ax.set_title(title, pad=11)
        delta = (grids[key] - grids["exact"]) * 100 / scale
        if key == "exact":
            image = grids[key] / scale
            norm = AsinhNorm(linear_width=0.023, vmin=np.nanmin(image), vmax=1)
            cmap = "magma"
            label = "Power / peak     ·     asinh"
        else:
            image = delta
            vmax = np.nanmax(abs(image))
            norm = plt.Normalize(-vmax, vmax)
            cmap = "RdBu_r"
            label = "Residual / peak (%)"
        artist = ax.imshow(
            image,
            cmap=cmap,
            norm=norm,
            origin="lower",
            extent=(-bound, bound, -bound, bound),
            interpolation="nearest",
        )
        ax.set_xlim(bound, -bound)
        ax.set_axis_off()
        if key == "exact":
            for (east, north), name, shift in zip(
                targets, ["Cyg A", "Cas A"], [(12, -9), (13, 1)]
            ):
                ax.scatter(
                    east, north, s=100, facecolor="none", edgecolor="white", lw=1.1
                )
                ax.annotate(
                    name,
                    (east, north),
                    xytext=shift,
                    textcoords="offset points",
                    color="white",
                    size=9,
                    weight="bold",
                    va="center",
                )
            ax.text(0.02, 0.92, "N ↑\nE ←", transform=ax.transAxes, color=muted, size=9)
        cb = fig.colorbar(
            artist,
            cax=ax.inset_axes([0.05, -0.085, 0.90, 0.045]),
            orientation="horizontal",
        )
        cb.outline.set_visible(False)
        if key == "exact":
            cb.set_ticks([0, 0.1, 0.3, 1], labels=["0", ".1", ".3", "1"])
        else:
            cb.set_ticks([-vmax, 0, vmax], labels=[f"{-vmax:.3g}", "0", f"{vmax:.3g}"])
        cb.ax.tick_params(length=2, labelsize=9)
        cb.ax.set_xlabel(label, fontsize=9)
    counts = []
    for ax, j, title in zip(
        panels[1, :2],
        [(dy % side) * side + dx % side, residues],
        ["Square sampling", "Sheared sampling"],
    ):
        vals = np.bincount(j, minlength=side**2).reshape(side, side)
        counts.append(np.count_nonzero(vals))
        ax.imshow(
            np.fft.fftshift(np.minimum(vals, 2)),
            origin="lower",
            interpolation="nearest",
            cmap=ListedColormap(["#eaf1f6", "#266789", "#f19727"]),
            vmin=0,
            vmax=2,
        )
        ax.set_axis_off()
        ax.set_title(f"{title}    {side} × {side}", pad=10)
        ax.text(
            0.5,
            -0.074,
            f"{counts[-1]:,} unique bins for {len(dx):,} lags",
            ha="center",
            transform=ax.transAxes,
            size=10,
        )
    ax = panels[1, 2]
    ax.set_title("FFT samples per field", pad=10)
    modes = ["tilt", "adaptive", "shear", "cyclic"]
    labels = ["Square", "Rectangle", "Sheared", "Cyclic 1D"]
    sizes = {r["method"]: int(r["width"]) * int(r["height"]) for r in rows}
    for i, (m, name) in enumerate(zip(modes, labels)):
        ax.barh(i, sizes[m], height=0.50, color=[ink, "#407596", "#338b92", accent][i])
        ax.text(420, i, name, va="center", color="white", weight="bold", fontsize=10)
        ax.text(sizes[m] + 300, i, f"{sizes[m]:,}", va="center", fontsize=10)
    ax.set_xlim(0, max(sizes.values()) * 1.25)
    ax.set_ylim(3.6, -0.6)
    ax.set_axis_off()
    saved = 100 * (1 - sizes["cyclic"] / sizes["tilt"])
    ax.text(
        0.5,
        -0.074,
        f"{saved:.1f}% fewer samples on the 1D grid",
        ha="center",
        transform=ax.transAxes,
        weight="bold",
        color=accent,
    )
    fig.text(
        0.055,
        0.026,
        "Sky maps average both bands and parallel hands. Residuals use separate scales. Lower panels show channel 24. Orange marks overlaps.",
        color=muted,
        fontsize=9,
    )
    fig.savefig(out / "lwa1.png", dpi=180)
    fig.savefig(out / "lwa1.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    plot(a.out, a.report)
