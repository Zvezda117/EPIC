"""Render the observed AAVS2 scene and the five background recovery tables."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np

INK = "#102f43"
MUTED = "#47667c"
TEAL = "#00796e"
GOLD = "#ffdf64"
SKY = LinearSegmentedColormap.from_list(
    "sky",
    [
        "#0c1937",
        "#0e3152",
        "#0f5275",
        "#1b8091",
        "#47bbaf",
        "#f4df8c",
        "#f1954f",
        "#ed503c",
        "#fffbd8",
    ],
    512,
)
RATE = LinearSegmentedColormap.from_list(
    "recovery", ["#f0f6f8", "#cae7e7", "#78c3bf", "#248d8b", "#055963"], 256
)
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "pdf.fonttype": 3,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "legend.frameon": False,
    }
)


def vectors(lm):
    return np.column_stack([lm, np.sqrt(1 - (lm**2).sum(1))])


def sky_panel(ax, z, w, s, label):
    """Use the actual image in all three panels. Only the rankings change."""
    idx = z["idx"]
    lm = z["lm"]
    p = np.full(256**2, np.nan)
    p[idx] = z["image"][w] / z["scale"]
    step = np.sin(np.deg2rad(55.0)) / (256 * np.sqrt(0.125))
    r = np.sin(np.deg2rad(55.0))
    extent = step * np.array([-128.5, 127.5, -128.5, 127.5])
    im = ax.imshow(
        p.reshape(256, 256),
        origin="lower",
        interpolation="nearest",
        extent=extent,
        cmap=SKY,
        norm=AsinhNorm(2.0, vmin=-6, vmax=55),
    )
    ax.add_patch(plt.Circle((0, 0), r, edgecolor="#537487", facecolor="none", lw=0.65))
    ax.set(xlim=(1.045 * r, -1.045 * r), ylim=(-1.045 * r, 1.045 * r))
    ax.axis("off")
    truth = z["source"]
    top = lm[z["peak_ix"][w, s, :5]]
    hits = (vectors(top) @ vectors(truth).T).max(1) > np.cos(np.deg2rad(1.5))
    if hits.sum() != z["counts"][w, s]:
        raise ValueError("scene count disagrees with the coordinates")
    outline = [pe.Stroke(linewidth=2.6, foreground="#0e2842"), pe.Normal()]
    ax.plot(
        *truth.T, "o", ms=9.2, mec="white", mfc="none", mew=1.25, path_effects=outline
    )
    ax.plot(
        *top[~hits].T,
        "x",
        ms=6.3,
        mec=INK,
        mew=1.45,
        path_effects=[pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()],
    )
    ax.plot(*top[hits].T, "o", ms=5.5, mfc=GOLD, mec=INK, mew=0.75)
    offsets = {1.0: (9, 2), 2.0: (9, 2), 3.0: (-9, 2), 4.0: (-12, 1), 6.0: (9, 3)}
    for pt, level in zip(truth, z["levels"]):
        offset = offsets[level]
        ax.annotate(
            f"{level:g}S",
            pt,
            xytext=offset,
            textcoords="offset points",
            fontsize=9.3,
            color="white",
            weight="bold",
            va="center",
            ha="right" if offset[0] < 0 else "left",
            path_effects=[pe.withStroke(linewidth=2.5, foreground=INK)],
        )
    ax.set_title(f"{label}   ·   找回 {hits.sum()} 个", fontsize=10.9, pad=4)
    return im


def rates(fig, rows):
    snapshots = ["EDA2", "AAVS2", "LWA1-120", "LWA1-1800", "LWA1-3540"]
    labels = ["EDA2", "AAVS2", "LWA1   11:02", "LWA1   11:30", "LWA1   11:59"]
    keys = ["height", "contrast", "local"]
    lookup = {
        (r["snapshot"], r["weight"], r["score"]): float(r["rate"]) * 100
        for r in rows
        if int(r["k"]) == 5
    }
    for j, (weight, name) in enumerate(
        [("full", "全基线"), ("quadrant", "跨象限基线")]
    ):
        left = 0.184 + 0.393 * j
        width = 0.377
        ax = fig.add_axes([left, 0.072, width, 0.211])
        ax.set(xlim=(0, 3), ylim=(5, 0))
        ax.axis("off")
        for i, (snapshot, label) in enumerate(zip(snapshots, labels)):
            if j == 0:
                ax.text(
                    -0.11,
                    i + 0.5,
                    label,
                    ha="right",
                    va="center",
                    fontsize=10.5,
                    color=INK,
                )
            for c, key in enumerate(keys):
                value = lookup[snapshot, weight, key]
                ax.add_patch(
                    plt.Rectangle(
                        (c + 0.008, i + 0.026),
                        0.984,
                        0.948,
                        facecolor=RATE(value / 70.0),
                        lw=0,
                    )
                )
                ax.text(
                    c + 0.5,
                    i + 0.5,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color="white" if value >= 46 else INK,
                    fontsize=11,
                    weight="bold" if c == 2 else "normal",
                )
        ax.text(
            1.5,
            -1.0,
            name,
            ha="center",
            va="center",
            weight="bold",
            color=TEAL,
            fontsize=11,
        )
        for c, text in enumerate(["峰值", "减去中位数", "局部标准化"]):
            ax.text(
                c + 0.5,
                -0.39,
                text,
                ha="center",
                va="center",
                fontsize=9.8,
                color=MUTED,
            )


def render(root, png_dir):
    with (root / "catalog_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig = plt.figure(figsize=(12, 8.8))
    fig.text(
        0.043,
        0.956,
        "五个候选名额，局部标准化找回更多注入源",
        fontsize=18,
        weight="bold",
        va="top",
    )
    fig.text(
        0.043,
        0.902,
        "AAVS2   /   159.375 MHz     ·     同时注入五个点源     ·     天顶距 ≤ 55°，北向上，东向左     ·     白色缺口遮去太阳附近 10°",
        fontsize=10.5,
        color=MUTED,
        va="top",
    )
    with np.load(root / "catalog_example.npz") as z:
        for j, (w, s, label) in enumerate(
            [
                (0, 0, "全基线，按峰值"),
                (0, 2, "全基线，局部标准化"),
                (1, 2, "跨象限，局部标准化"),
            ]
        ):
            ax = fig.add_axes([0.034 + j * 0.316, 0.45, 0.299, 0.392])
            im = sky_panel(ax, z, w, s, label)
    handles = [
        Line2D(
            [], [], marker="o", color=INK, mfc="white", ls="", ms=8, label="注入位置"
        ),
        Line2D([], [], marker="o", color=INK, mfc=GOLD, ls="", ms=7, label="找回的源"),
        Line2D([], [], marker="x", color=INK, ls="", ms=7, label="其余候选"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.046, 0.425),
        fontsize=10,
        ncol=3,
        columnspacing=1.15,
        handletextpad=0.3,
    )
    c = fig.colorbar(
        im,
        cax=fig.add_axes([0.569, 0.433, 0.37, 0.011]),
        orientation="horizontal",
        ticks=[-6, -2, 0, 2, 6, 15, 55],
    )
    c.set_ticklabels(["−6", "−2", "0", "2", "6", "15", "55"])
    c.minorticks_off()
    c.ax.tick_params(labelsize=8.6, length=2, pad=2.5)
    c.outline.set_visible(False)
    fig.text(
        0.55, 0.438, "功率 / S", ha="right", va="center", fontsize=9.8, color=MUTED
    )
    fig.add_artist(Line2D([0.043, 0.955], [0.383, 0.383], color="#cbdce2", lw=0.8))
    fig.text(0.043, 0.344, "新源恢复率", fontsize=12.5, weight="bold", va="center")
    fig.text(0.043, 0.308, "单位  %", fontsize=10, color=MUTED, va="center")
    rates(fig, rows)
    fig.text(
        0.043,
        0.029,
        "每图取前五名，匹配半径 1.5°。每个背景重复 64 次，单列原峰重合方向。S 为未注入全基线图的典型局部离散度。LWA1 时刻为 UTC。",
        color=MUTED,
        fontsize=9.4,
    )
    png_dir.mkdir(parents=True, exist_ok=True)
    for file in [root / "catalog.pdf", png_dir / "catalog.png"]:
        fig.savefig(
            file, dpi=175, facecolor="white", metadata={"Creator": "EPIC research"}
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="catalog_study result directory")
    p.add_argument("png_dir", type=Path, help="PNG output directory")
    args = p.parse_args()
    render(args.root, args.png_dir)
