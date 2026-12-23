"""Plot real hardware medians with fixed measurement boundaries."""

from pathlib import Path
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from summary import read

INK, SEA, ORANGE, BLUE, MUTED = "#172f46", "#008273", "#c45923", "#395cb2", "#526a7a"


def plot(out):
    data = read(out / "times.csv")
    m = {
        (
            r["dataset"],
            int(r["size"]),
            int(r["scales"]),
            int(r["n"]),
            r["method"],
        ): float(r["ms"])
        for r in data
    }
    fig = plt.figure(figsize=(12.9, 8.4))
    fig.text(
        0.052, 0.925, "共享积分改变了四尺度加权成图的速度交点", weight="bold", size=18
    )
    fig.text(
        0.052,
        0.874,
        "AAVS2  ·  昇腾 910C  ·  512 × 512 输出  ·  每个点独立运行三次，每次九轮随机交错  ·  每次返回所有尺度的四个实平面",
        color=MUTED,
        size=10.5,
    )
    for i, c in enumerate([1, 4]):
        ax = fig.add_axes([0.081 + i * 0.47, 0.545, 0.39, 0.245])
        times = [128, 512, 2048] + ([4100] if c == 4 else [])
        modes = [
            ("fx", "精确 FX", INK, "s"),
            ("cycle1", "一阶", SEA, "o"),
            ("cycle2", "完整二阶", BLUE, "D"),
        ]
        if c == 4:
            modes.append(("repeat", "二阶逐尺度重算", ORANGE, "^"))
        for key, desc, color, sh in modes:
            y = [
                min(
                    m["first", 512, c, t, op]
                    for op in (["fx", "split"] if key == "fx" else [key])
                )
                for t in times
            ]
            ax.plot(range(len(y)), y, lw=2, ms=5, marker=sh, color=color, label=desc)
        ax.set_yscale("log")
        ticks = [5, 10, 20, 40] if c == 1 else [10, 20, 40, 80, 160]
        ax.set(
            xticks=range(len(times)),
            xticklabels=times,
            ylabel="整组耗时  /  ms",
            yticks=ticks,
            yticklabels=ticks,
        )
        ax.set_ylim((4, 43) if c == 1 else (8, 230))
        ax.set_title("单尺度    5λ" if c == 1 else "四尺度    1.25、2.5、5、10λ", pad=9)
        ax.grid(axis="y")
        ax.minorticks_off()
        ax.legend(
            ncol=1 if c == 1 else 2,
            frameon=False,
            fontsize=9,
            loc="upper left",
            columnspacing=1.0,
            handlelength=1.4,
        )
    fig.text(
        0.5,
        0.482,
        "横轴为积分帧数。上图从主机电压计到主机收到图像，未扣太阳。FX 取两种共享相关实现中较快者。电场法均使用 9 000 点循环采样。",
        ha="center",
        color=MUTED,
        fontsize=9.6,
    )
    acc = read(out / "accuracy.csv")
    ax = fig.add_axes([0.081, 0.127, 0.39, 0.245])
    series = [
        r
        for r in acc
        if r["dataset"] == "tail12" and r["stage"] == "subtract" and r["hand"] == "mean"
    ]
    for i, (k, title, color) in enumerate(
        [("cycle_late", "解码后扣除", ORANGE), ("cycle_early", "解码前扣除", SEA)]
    ):
        q = [r for r in series if r["method"] == k]
        bars = ax.bar(
            np.arange(4) + (i - 0.5) * 0.35,
            [1e6 * float(r["matched"]) for r in q],
            width=0.35,
            label=title,
            color=color,
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, size=9)
    ax.set(
        xticks=np.arange(4),
        xticklabels=["1.25λ", "2.5λ", "5λ", "10λ"],
        ylim=(0, 36),
        ylabel="相对 L2  ×  10⁶",
    )
    ax.legend(frameon=False, fontsize=9.1)
    ax.grid(axis="y")
    ax.set_title("第 12 道  ·  扣太阳顺序与 FP32 误差", pad=9)
    ax = fig.add_axes([0.551, 0.127, 0.39, 0.245])
    items = read(out / "revisit.csv")
    for key, title, color, sh in [
        ("cache", "驻留加权相关矩阵", SEA, "s"),
        ("resident", "驻留电压重算", BLUE, "D"),
        ("host", "主机回读电压", ORANGE, "o"),
    ]:
        q = [r for r in items if r["dataset"] == "tail16" and r["method"] == key]
        y = [float(r["ms"]) for r in q]
        ax.plot(range(len(y)), y, marker=sh, color=color, label=title, lw=1.8)
    ax.set(
        xticks=range(5),
        xticklabels=[2, 10, 64, 512, 4096],
        ylabel="总耗时  /  ms",
        ylim=(0, 7),
    )
    ax.set_title("第 16 道  ·  复核方向数与数据位置", pad=9)
    ax.grid(axis="y")
    ax.legend(frameon=False, fontsize=9.1, loc="center")
    fig.text(
        0.5,
        0.04,
        "左下为 256² 双手均图对同一算法双精度实现的图差。右下为 4 092 帧 XX 的精确重评分，含索引和得分回传，已预建方向与模型。",
        ha="center",
        color=MUTED,
        fontsize=9.6,
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            out / ("bank." + ext),
            dpi=160,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--font", type=Path)
    args = p.parse_args()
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
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": "#b5c2ca",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titleweight": "bold",
            "axes.titlesize": 11.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": "#dce5ec",
            "pdf.fonttype": 42,
        }
    )
    plot(args.out)
