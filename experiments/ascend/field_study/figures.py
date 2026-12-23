"""Publication figures from archived device images, timings, and simulated point gains."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import DIRECTIONS, FIELDS

COLORS = {
    "fx": "#253957",
    "linear128": "#93724a",
    "cubic64": "#ab3f58",
    "cubic64_corrected": "#007971",
}
LABELS = {
    "fx": "3D FX",
    "linear128": "128² linear",
    "cubic64": "64² cubic",
    "cubic64_corrected": "64² cubic + correction",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a4adb4",
        "text.color": "#192f40",
        "axes.labelcolor": "#192f40",
        "xtick.color": "#364954",
        "ytick.color": "#364954",
        "pdf.fonttype": 42,
    }
)


def save(fig, root, name):
    fig.savefig(
        root / (name + ".pdf"),
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(root / (name + ".png"), dpi=168, bbox_inches="tight")
    plt.close(fig)


def traces(root):
    data = pd.read_csv(root / "device_channels.csv")
    points = pd.read_csv(root / "point_azimuth.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), layout="constrained")
    for col, station in enumerate(("TART", "AAVS2")):
        a, b = axes[:, col]
        s = data[(data.station == station) & (data.radius == 25)]
        for k in ("linear128", "cubic64", "cubic64_corrected"):
            values = s[s.grid == k].groupby("ch").total_l2.max()
            a.plot(
                values.index,
                100 * values.values,
                label=LABELS[k],
                color=COLORS[k],
                lw=1.2 if col == 0 else 1.7,
                marker="o" if col else None,
                ms=3.2,
            )
            p = points[
                (points.station == ("TART64" if col == 0 else station))
                & (points.radius == 25)
                & (points.grid == ("cubic64" if k == "cubic64_corrected" else k))
            ]
            bias = p.corrected_bias if k == "cubic64_corrected" else p.bias
            b.plot(p.azimuth_deg, bias * 100, color=COLORS[k], lw=1.7)
        a.axhline(5, ls="--", color="#42556a", lw=1)
        a.set(
            xlim=(0, 512 if col == 0 else 31),
            ylim=(0, 6.05),
            ylabel="Image relative L2 (%)",
            xlabel="Frequency bin (zero-based)",
        )
        a.set_title(
            (
                "a   TART   /   513 bins, XX"
                if col == 0
                else "b   AAVS2   /   32 channels, worst of four planes"
            ),
            loc="left",
            weight="bold",
            fontsize=11,
        )
        b.axhline(-5, ls="--", color="#42556a", lw=1)
        b.set(
            xlim=(0, 360),
            xticks=np.arange(0, 361, 60),
            ylim=(-9.3, 1.5),
            ylabel="Power bias (%)",
            xlabel="Azimuth east of north (degrees)",
        )
        b.set_title(
            ("c   TART" if col == 0 else "d   AAVS2")
            + "   /   simulated point sources at 25°",
            loc="left",
            weight="bold",
            fontsize=11,
        )
        for ax in (a, b):
            ax.grid(axis="y", alpha=0.18)
    axes[0, 0].legend(
        ncol=3, loc="lower center", frameon=False, fontsize=8.5, columnspacing=1
    )
    fig.suptitle(
        "25° field   |   Measured voltage images and off-axis response",
        fontsize=14,
        weight="bold",
    )
    save(fig, root, "field_accuracy")


def maps(root, device):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3), layout="constrained")
    take = FIELDS[25]
    coord = np.rint(DIRECTIONS[take] * 32).astype(int) + 14
    for row, (name, ch, t, plane, label) in enumerate(
        (
            ("tart", 512, 1024, 0, "TART   /   k = 512, XX"),
            ("aavs2", 21, 4100, 3, "AAVS2   /   k = 21, Im XY"),
        )
    ):
        path = device / (name + "-full") / f"ch{ch:03d}-t{t}.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["lm"], DIRECTIONS)
            ref = z["fx"][take, plane].astype(float)
            images = [ref] + [z[k][take, plane] - ref for k in list(COLORS)[1:]]
        scale = abs(ref).max()
        limit = max(abs(a).max() for a in images[1:]) / scale
        for col, values in enumerate(images):
            ax = axes[row, col]
            img = np.full((29, 29), np.nan)
            img[coord[:, 1], coord[:, 0]] = values / scale
            bound = 1 if col == 0 else limit
            im = ax.imshow(
                img,
                origin="lower",
                extent=np.array([-14.5, 14.5] * 2) / 32,
                cmap="RdBu_r",
                vmin=-bound,
                vmax=bound,
                interpolation="nearest",
            )
            ax.set(xticks=[-0.3, 0, 0.3], yticks=[-0.3, 0, 0.3], xlabel="East (l)")
            if col == 0:
                ax.set_ylabel(label + "\nNorth (m)", weight="bold")
            if row == 0:
                ax.set_title(
                    [
                        "3D FX",
                        "128² linear − FX",
                        "64² cubic − FX",
                        "Corrected cubic − FX",
                    ][col],
                    weight="bold",
                    fontsize=11,
                )
            if col:
                ax.text(
                    0.96,
                    0.94,
                    f"{np.linalg.norm(values) / np.linalg.norm(ref):.2%}",
                    fontsize=9,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                )
            for side in ax.spines.values():
                side.set_visible(False)
            if col in (0, 3):
                fig.colorbar(
                    im, ax=ax, shrink=0.65, ticks=[-bound, 0, bound], format="%.3g"
                )
    fig.suptitle(
        "Signed image residuals   |   25° field, scaled by each row’s absolute FX peak",
        weight="bold",
        fontsize=14,
    )
    save(fig, root, "device_residuals")


def timing(root):
    a = pd.read_csv(root / "timings.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.3), layout="constrained")
    for ax, station in zip(axes, ["tart", "aavs2"]):
        sub = a[a.station == station]
        frames = sorted(sub.frames.unique())
        for j, (key, c) in enumerate(COLORS.items()):
            b = sub[sub.grid == key].groupby("frames")
            y = b.p50_ms.median()
            x = np.arange(len(y)) + (j - 1.5) * 0.19
            ax.bar(x, y - 0.5, width=0.155, bottom=0.5, color=c, label=LABELS[key])
            ax.scatter(x, b.p95_ms.median(), s=16, marker="_", c="#152330", zorder=3)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(frames)), [str(f) for f in frames])
        ax.set(
            xlabel="Frames in one integration", ylabel="Resident time (ms, log scale)"
        )
        ax.set_title(station.upper(), loc="left", weight="bold")
        ax.set_ylim(0.5, 12 if station == "tart" else 840)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(ncol=2, fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle(
        "Ascend 910C   |   577 directions, medians of three process P50 and P95 (ticks)",
        weight="bold",
        fontsize=12,
    )
    save(fig, root, "runtime")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("device", type=Path)
    args = p.parse_args()
    traces(args.results)
    maps(args.results, args.device)
    timing(args.results)
