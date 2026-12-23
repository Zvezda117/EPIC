"""Thesis plate. Overlay positions only after the blind ranking is fixed."""

from pathlib import Path
import argparse
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import AsinhNorm
import numpy as np
from metrics import near

INK = "#142e46"
MUTED = "#506b80"
BLUE = "#39608c"
GREEN = "#007e70"
LIGHT = "#dbe6ed"
EMBER = "#be5626"
VOLT = ("A16", "A12", "A31", "LWA1")


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def example(root, folder):
    """Take the first A16 scene without overlap closest to both median hit counts."""
    rows = [x for x in records(folder / "truth.csv") if x["background"] == "A16"]
    keys = ["eligible", "static_fit8_raw_5", "diff_fit8_raw_5"]
    vals = np.array([[int(r[k]) for k in keys] for r in rows]).reshape(-1, 5, 3)
    counts = (vals[:, :, 1:] > 0).sum(1)
    allow = vals[:, :, 0].all(1)
    idx = int(
        np.argmin(
            np.where(allow, abs(counts - np.median(counts, axis=0)).sum(1), np.inf)
        )
    )
    with np.load(root / "candidates/A16.npz") as z:
        maps = z["images"][2]
        lm = z["lm"]
        target = maps[idx + 2]
        scale = z["scale"].item()
        images = np.array([target, target - maps[1]]) / scale
        cell = (
            np.rint(
                lm * 256 * (np.sin(np.pi / 4) / np.sin(np.deg2rad(55)) * 0.5)
            ).astype(int)
            + 128
        )
        out = np.full((2, 256, 256), np.nan, "f4")
        out[:, cell[:, 1], cell[:, 0]] = images
    np.savez_compressed(folder / "example.npz", image=out, scene=idx)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=0.7)
    ax.spines[["right", "top"]].set_visible(False)


def plate(folder, font):
    if font:
        font_manager.fontManager.addfont(font)
    family = (
        font_manager.FontProperties(fname=font).get_name()
        if font
        else "Noto Sans CJK JP"
    )
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", family],
            "font.size": 10,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#a1b4c0",
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    with np.load(folder / "example.npz") as z:
        images, scene = z["image"], z["scene"].item()
    with np.load(folder / "A16.npz") as z:
        truth = z["src"][scene]
        positions = [z[m + "_lm"][2, scene + 1, :5] for m in ("static", "diff")]
    summary = records(folder / "summary.csv")
    sparse = records(folder / "sparse.csv")
    levels = records(folder / "levels.csv")
    fig = plt.figure(figsize=(13.4, 8.8))
    fig.text(0.044, 0.95, "前窗差分让更多新源进入候选名单", size=19, weight="bold")
    fig.text(
        0.044,
        0.907,
        "AAVS2 三个频点与 LWA1 双频均图   /   每组 64 个五源场景   /   1,251 个可评价注入源   /   每图保留五名",
        color=MUTED,
        size=11.5,
    )
    fig.text(
        0.045,
        0.85,
        f"a    AAVS2 第 16 道 · 场景 {scene} · 八场高通",
        size=12.5,
        weight="bold",
    )
    dx = 1 / (256 * 0.5 * np.sin(np.pi / 4) / np.sin(np.deg2rad(55)))
    edges = [-128.5 * dx, 127.5 * dx] * 2
    for j, (im, peaks) in enumerate(zip(images, positions)):
        ax = fig.add_axes([0.04 + 0.226 * j, 0.525, 0.22, 0.292])
        pic = ax.imshow(
            im,
            origin="lower",
            extent=edges,
            norm=AsinhNorm(0.6, vmin=-3, vmax=6),
            cmap="magma",
            interpolation="nearest",
        )
        ax.set_xlim(0.86, -0.86)
        ax.set_ylim(-0.86, 0.86)
        ax.set_axis_off()
        matched = near(peaks, truth).any(1)
        ax.scatter(*truth.T, facecolors="none", edgecolors="white", s=115, lw=1.2)
        ax.scatter(*peaks[matched].T, s=46, edgecolors=INK, color="#50f5de", lw=0.8)
        ax.scatter(*peaks[~matched].T, s=48, c="#ffdc48", marker="x", lw=1.8)
        title = ("本窗", "前后窗差分")[j]
        ax.text(
            0.5,
            -0.044,
            f"{title}   {matched.sum()} / 5",
            ha="center",
            transform=ax.transAxes,
            fontsize=10,
        )
    cax = fig.add_axes([0.462, 0.585, 0.008, 0.18])
    fig.colorbar(pic, cax=cax, ticks=[-3, 0, 1, 3, 6], format="{x:g}")
    cax.set_title("S", fontsize=10)
    fig.text(
        0.054, 0.469, "北上东左。白圈为注入位置，青点命中，黄叉未匹配。", color=MUTED
    )
    fig.text(0.549, 0.85, "b    各组八场高通的召回率", size=12.5, weight="bold")
    ax = fig.add_axes([0.575, 0.532, 0.383, 0.25])
    style(ax)
    x = np.arange(4)

    def select(mode, review="raw", weight="fit8"):
        return [
            r
            for r in summary
            if r["mode"] == mode
            and r["method"] == weight
            and r["review"] == review
            and r["k"] == "5"
            and r["background"] in VOLT
        ]

    for i, (mode, color, label) in enumerate(
        [("static", BLUE, "本窗"), ("diff", GREEN, "差分")]
    ):
        rows = select(mode)
        values = [float(r["recall"]) * 100 for r in rows]
        cols = ax.bar(x + (i - 0.5) * 0.34, values, 0.33, color=color, label=label)
        ax.bar_label(cols, fmt="%.1f", padding=2, fontsize=9.5)
    ax.set_ylim(0, 91)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("新源召回率 (%)")
    ax.set_xticks(x, ["AAVS2 · 16", "AAVS2 · 12", "AAVS2 · 31", "LWA1"])
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.23))
    fig.text(
        0.55,
        0.469,
        "三道 AAVS2 共用同一段天空，LWA1 使用不重叠的前后半秒。",
        color=MUTED,
    )
    fig.text(0.045, 0.404, "c    2S 至 4S 的注入源收益最大", size=12.5, weight="bold")
    ax = fig.add_axes([0.086, 0.116, 0.37, 0.227])
    style(ax)
    x = np.arange(5)
    for mode, method, color, marker, label in [
        ("static", "fit8", BLUE, "o", "八场本窗"),
        ("diff", "fit8", GREEN, "o", "八场差分"),
        ("diff", "uniform", EMBER, "s", "等权差分"),
    ]:
        rows = [
            r
            for r in levels
            if r["mode"] == mode
            and r["method"] == method
            and r["review"] == "raw"
            and r["background"] in VOLT
        ]

        def total(level, key):
            return sum(int(r[key]) for r in rows if int(r["level"]) == level)

        value = [100 * total(v, "hits") / total(v, "eligible") for v in [1, 2, 3, 4, 6]]
        ax.plot(
            x,
            value,
            color=color,
            marker=marker,
            label=label,
            ms=6,
            lw=1.8,
            markerfacecolor="white" if method == "uniform" else color,
        )
    ax.set_xticks(x, ["S", "2S", "3S", "4S", "6S"])
    ax.set_ylim(-4, 108)
    ax.set_ylabel("新源召回率 (%)")
    ax.legend(
        frameon=False,
        ncol=3,
        fontsize=9.2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.26),
    )
    fig.text(0.55, 0.404, "d    更精确的复核提高名单一致性", size=12.5, weight="bold")
    ax = fig.add_axes([0.575, 0.116, 0.383, 0.227])
    style(ax)
    for i, (method, color, name) in enumerate(
        [("fit8", BLUE, "八场"), ("fit16", GREEN, "十六场")]
    ):
        cases = [select("static", rev, method) for rev in ("raw", "center", "ring")]
        cases.insert(
            2,
            [
                r
                for r in sparse
                if r["mode"] == "static"
                and r["step"] == "8"
                and r["method"] == method
                and r["background"] in VOLT
            ],
        )
        values = [sum(int(r["exact_set"]) for r in rows) for rows in cases]
        cols = ax.bar(
            np.arange(4) + (i - 0.5) * 0.34, values, 0.33, color=color, label=name
        )
        ax.bar_label(cols, padding=2, fontsize=9.5)
    ax.set_ylim(0, 285)
    ax.set_yticks([0, 64, 128, 192, 256])
    ax.set_xticks(np.arange(4), ["初选", "只校正中心", "稀疏环校正", "完整环校正"])
    ax.set_ylabel("同五个像素的图数")
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.25))
    fig.text(
        0.053,
        0.045,
        "S 为本窗等权背景的典型局部离散度。图 d 比较 256 幅本窗图与 5λ 全秩前五名单，忽略顺序。稀疏环以 8 像素为步长。",
        color=MUTED,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            folder / ("candidates." + ext),
            dpi=155,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.root:
        example(args.root, args.folder)
    plate(args.folder, args.font)
