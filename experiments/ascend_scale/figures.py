"""Publication plates from the checked-in tables and off-plane image samples."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from audit_scale import records, SCALES, TAIL

INK = "#173346"
MUTED = "#4c667a"
SEA = "#068777"
FIRE = "#bb521a"
BLUE = "#3d5da5"
GOLD = "#d5952b"
GRID = "#d6e1e6"


def save(fig, out, name):
    for ext in ("png", "pdf"):
        meta = {"Creator": "EPIC"}
        if ext == "pdf":
            meta["CreationDate"] = None
        fig.savefig(out / f"{name}.{ext}", dpi=155, metadata=meta, facecolor="white")
    plt.close(fig)


def header(title, sub):
    fig = plt.figure(figsize=(12.8, 8.15))
    fig.text(0.045, 0.96, title, size=18, weight="bold", va="top")
    fig.text(0.046, 0.908, sub, size=10.6, color=MUTED, va="top")
    return fig


def chart(fig, area, title, ylabel):
    ax = fig.add_axes(area)
    ax.grid(axis="y", lw=0.8)
    ax.set_title(title, pad=10, loc="left", size=11.5, weight="bold")
    ax.set_ylabel(ylabel, labelpad=6)
    return ax


def errors(data, out):
    a = {
        (r["dataset"], r["sigma"], r["method"]): r
        for r in records(data / "accuracy.csv")
        if r["hand"] == "mean"
    }
    methods = [
        ("first", "一阶", FIRE, "o"),
        ("vertical", "一阶 + 垂直衰减", BLUE, "s"),
        ("second", "完整二阶", SEA, "D"),
    ]
    step = np.arange(4)
    fig = header(
        "同一批高度矩，怎样选择各尺度的校正项",
        "双手均图   /   55° 视场   /   CPU 双精度   /   上排线段为 AAVS2 后窗 32 道的最小至最大值，符号为中位数",
    )
    handles = [
        Line2D([], [], marker=m, c=c, label=label, lw=1.5, ms=5)
        for k, label, c, m in methods
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.844),
        ncol=3,
        frameon=False,
        columnspacing=3,
    )
    for j, (metric, label) in enumerate(
        [
            ("same_kernel", "A   同核参考，分离积分后加权误差"),
            ("exact", "B   三维参考，计入孔径拟合误差"),
        ]
    ):
        ax = chart(fig, [0.086 + 0.485 * j, 0.528, 0.39, 0.233], label, "相对 L2  /  %")
        for i, (k, _, c, m) in enumerate(methods):
            y = np.array(
                [[100 * float(a[n, str(s), k][metric]) for n in TAIL] for s in SCALES]
            )
            pos = step + (i - 1) * 0.132
            ax.vlines(pos, y.min(1), y.max(1), lw=1.8, color=c)
            ax.plot(pos, np.median(y, 1), m, color=c, ms=5)
        ax.set(
            ylim=(0, 0.077),
            yticks=[0, 0.02, 0.04, 0.06],
            xlim=(-0.43, 3.43),
            xticks=step,
            xticklabels=[f"{s}λ" for s in SCALES],
        )
    ax = chart(
        fig,
        [0.086, 0.135, 0.39, 0.264],
        "C   AAVS2 后窗，1.25λ 只补垂直项时图差最小",
        "三维参考相对 L2  /  %",
    )
    for k, _, c, m in methods:
        y = [100 * float(a[n, "1.25", k]["exact"]) for n in TAIL]
        ax.plot(range(32), y, marker=m, c=c, lw=1.3, ms=3.5)
    ax.set(
        ylim=(0.048, 0.074),
        xticks=[0, 4, 8, 12, 16, 20, 24, 28, 31],
        xlim=(-0.4, 31.4),
        xlabel="频道编号",
    )
    ax = chart(
        fig,
        [0.571, 0.135, 0.39, 0.264],
        "D   EDA2 2023，二阶相对一阶的误差变化",
        "相对 L2 变化  /  百万分之一",
    )
    for j, (metric, c, label) in enumerate(
        [("same_kernel", BLUE, "同核参考"), ("exact", FIRE, "三维参考")]
    ):
        values = [
            1e6
            * (
                float(a["eda23", str(s), "second"][metric])
                - float(a["eda23", str(s), "first"][metric])
            )
            for s in SCALES
        ]
        bars = ax.bar(step + (j - 0.5) * 0.32, values, color=c, width=0.31, label=label)
        ax.bar_label(bars, fmt="%+.2f", padding=2, fontsize=8.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(
        xticks=step,
        xticklabels=[f"{s}λ" for s in SCALES],
        ylim=(-3, 9),
        yticks=[-2, 0, 2, 4, 6, 8],
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(
        0.045,
        0.028,
        "图 D 中正值表示二阶误差更大。两个参考衡量不同误差，5λ 和 10λ 的改进方向因参考而异。",
        size=9.8,
        color=MUTED,
    )
    save(fig, out, "orders")


def peaks(data, out):
    table = records(data / "pair.csv")

    def values(key):
        return np.array([float(r[key]) for r in table])

    roots = values("sigma")[values("crossing") == 1]
    anchors = values("anchor") == 1
    fig = header(
        "四个基线尺度，两次峰位翻转",
        "AAVS2   /   2022-11-30   /   后窗第 12 道 XX   /   三维精确逐对加权   /   仅显示离带区，北在上、东在左",
    )
    with np.load(data / "tail12.npz") as arc:
        sky = arc["east_north"]
        positions = arc["points"]
        step = np.sqrt(0.125) / np.sin(np.deg2rad(55)) * 256
        tx, ty = (positions * step).T
        x, y = np.rint(sky * step).astype(int).T
        for j, (s, vals) in enumerate(zip(SCALES, arc["exact"], strict=True)):
            delta = values("difference")[anchors][j]
            ax = fig.add_axes([0.042 + 0.215 * j, 0.55, 0.21, 0.295])
            img = np.full((201, 201), np.nan)
            img[100 + y, 100 - x] = vals
            ax.add_artist(
                plt.Circle((100, 100), np.sqrt(0.125) * 256, color="#edf2f5", zorder=-1)
            )
            im = ax.imshow(
                img,
                origin="lower",
                interpolation="none",
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vmin=-900, vcenter=0, vmax=600),
            )
            ax.plot(100 - tx, 100 + ty, "o", ms=17, mfc="none", mec=INK, mew=1)
            ax.plot(
                100 - tx[int(delta < 0)],
                100 + ty[int(delta < 0)],
                "o",
                ms=19,
                mfc="none",
                mec=GOLD,
                mew=2,
            )
            ax.axis("off")
            ax.set_title(f"{s}λ", pad=0, weight="bold", size=12)
            ax.text(
                0.5,
                -0.045,
                f"峰差   {delta:+.3f}",
                ha="center",
                transform=ax.transAxes,
                size=10,
                color=SEA if delta > 0 else FIRE,
            )
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.913, 0.59, 0.011, 0.2]), ticks=[-900, -450, 0, 300, 600]
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9)
    fig.text(
        0.5,
        0.482,
        "右下圈为 Cen A 邻域峰，上圈为竞争峰。金色外圈标示更强一方。四图采用同一相对功率色阶。",
        ha="center",
        size=9.9,
        color=MUTED,
    )
    ax = chart(
        fig,
        [0.083, 0.131, 0.39, 0.259],
        "A   固定两个像素重新计算峰差",
        "Cen A 邻域峰 − 竞争峰",
    )
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.axvspan(roots[0], roots[1], color="#d7eee7", alpha=0.8, zorder=-1)
    ax.plot(values("sigma"), values("difference"), color=INK, lw=1.8)
    ax.scatter(
        values("sigma")[anchors],
        values("difference")[anchors],
        s=35,
        c=[FIRE, SEA, SEA, FIRE],
        zorder=3,
    )
    for root in roots:
        ax.axvline(root, color=SEA, ls=":", lw=1.1)
        ax.text(
            root,
            -87,
            f"{root:.3f}λ",
            color=SEA,
            ha="center",
            va="center",
            fontsize=9.3,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
    ax.set(
        xlim=(1.19, 10.6),
        ylim=(-100, 23),
        xticks=SCALES,
        xticklabels=[f"{s}λ" for s in SCALES],
        xlabel="高通尺度",
    )
    ax.minorticks_off()
    ax = chart(
        fig, [0.571, 0.131, 0.392, 0.259], "B   峰差随基线长度分解", "对峰差的贡献"
    )
    keys = ("under2p5", "to5", "to10", "long")
    labels = ("< 2.5λ", "2.5–5λ", "5–10λ", "≥ 10λ")
    for j, (key, label, c) in enumerate(zip(keys, labels, [FIRE, GOLD, SEA, BLUE])):
        ax.bar(
            np.arange(4) + (j - 1.5) * 0.19,
            values(key)[anchors],
            width=0.183,
            label=label,
            color=c,
        )
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(
        xticks=np.arange(4),
        xticklabels=[f"{s}λ" for s in SCALES],
        ylim=(-370, 225),
        yticks=[-300, -200, -100, 0, 100, 200],
        xlabel="高通尺度",
    )
    ax.legend(ncol=2, loc="lower right", frameon=False, fontsize=9.1, columnspacing=1)
    fig.text(
        0.045,
        0.022,
        "四个实心点经过全场离带搜索。曲线仅跟踪同一对像素。色条和纵轴均为相对功率，已按有效基线对数配平增益。",
        size=9.6,
        color=MUTED,
    )
    save(fig, out, "peaks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.font:
        fm.fontManager.addfont(args.font)
    font = (
        fm.FontProperties(fname=args.font).get_name()
        if args.font
        else "Noto Sans CJK JP"
    )
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", font],
            "font.size": 10.4,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#a6b9c7",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "pdf.fonttype": 42,
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    errors(args.data, args.out)
    peaks(args.data, args.out)
