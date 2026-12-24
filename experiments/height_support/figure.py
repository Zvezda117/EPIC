"""Recreate the support and window comparison from the local CSVs only."""

from pathlib import Path
import argparse
import csv

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parent / "results"
INK = "#102f43"
SOFT = "#47667c"
TEAL = "#00796e"
RUST = "#bf4b26"
GRID = "#d2dfe4"
LABEL = "#21557b"
BASE = [1.25, 2.5, 5.0, 10.0]
STATIONS = ("first", "eda23")
CHANS = 32


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def arrays(root):
    """All errors are fractions on disk. Convert to percentages exactly once."""
    rows = load(root / "band.csv")
    band = {
        (float(r["sigma"]), int(r["name"].removeprefix("tail")), r["mode"]): r
        for r in rows
    }
    if len(band) != len(rows) or len(band) != 3 * CHANS * len(BASE):
        raise ValueError("Incomplete or duplicate band.csv")

    def get(key, m="second"):
        return 100 * np.array(
            [[float(band[s, ch, m][key]) for ch in range(CHANS)] for s in BASE]
        )

    # Old baseline values are repeated across the three 9x9 orders for each channel.
    for k in ("old_second", "old_off_second", "old_vertical"):
        for m in ("first", "vertical"):
            np.testing.assert_array_equal(get(k), get(k, m))
    pairs = [
        np.array([get(a), get(b)])
        for a, b in (("old_second", "exact"), ("old_off_second", "off_exact"))
    ]
    delta = 1000 * np.stack(
        [
            get("old_second")[0] - get("old_vertical")[0],
            get("exact")[0] - get("exact", "vertical")[0],
        ]
    )
    test = [
        r
        for r in load(root / "support.csv")
        if r["mode"] == "second" and float(r["sigma"]) == 5.0
    ]
    kernels = {
        (r["name"], r["window"], int(r["size"])): float(r["exact"]) for r in test
    }
    if len(kernels) != len(test) or len(kernels) != 12:
        raise ValueError("Missing support and window comparisons")
    support = 100 * np.array(
        [
            [[kernels[s, w, k] for k in (5, 7, 9)] for w in ("legacy", "true")]
            for s in STATIONS
        ]
    )
    if (
        not all(np.isfinite(v).all() and np.min(v) > 0 for v in [*pairs, support])
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expect positive discrepancy values")
    return pairs, support, delta


def style():
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "font.size": 10,
            "pdf.fonttype": 3,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#a5bdc9",
            "axes.linewidth": 0.7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "legend.frameon": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.axisbelow": True,
        }
    )


def heading(fig, x, y, letter, label):
    fig.text(x, y, letter, fontsize=13, weight="bold", va="center", color=LABEL)
    fig.text(x + 0.027, y, label, fontsize=12.5, weight="bold", va="center")


def axes(fig, rect, bounds, ticks, log=True):
    ax = fig.add_axes(rect)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(*bounds)
    ax.set_yticks(ticks, labels=[f"{q:g}" for q in ticks])
    ax.tick_params(axis="both", length=0, labelsize=9.4, pad=5)
    ax.grid(axis="y", lw=0.57, color=GRID)
    return ax


def channel_pairs(ax, values):
    ax.set_xlim(-0.52, 3.52)
    ax.set_xticks(range(4), [f"{s:g}λ" for s in BASE])
    ax.tick_params(axis="x", labelsize=10.8, labelcolor=INK, pad=9)
    offsets = np.linspace(-0.35, 0.35, CHANS)
    for j in range(4):
        if j:
            ax.axvline(j - 0.5, color=GRID, lw=0.62, ls=(0, (2.5, 3.5)))
        old, new = np.median(values[:, j, :], axis=1)
        for i, (color, val, mark) in enumerate([(RUST, old, "s"), (TEAL, new, "o")]):
            sub = values[i, j]
            ax.plot(
                j + offsets,
                sub,
                color=color,
                lw=1.1,
                marker=mark,
                markersize=2.1,
                markeredgewidth=0,
                solid_capstyle="round",
                zorder=3,
            )
            pos = "top" if i else "bottom"
            ax.annotate(
                f"{val:.5f}",
                (j, min(sub) if i else max(sub)),
                xytext=(0, -4 if i else 4),
                textcoords="offset points",
                color=color,
                ha="center",
                va=pos,
                fontsize=9.7,
                weight="bold",
            )
        ax.text(
            j,
            (old * new) ** 0.5,
            f"{old/new:.2f}×",
            va="center",
            ha="center",
            weight="bold",
            fontsize=11.0,
            bbox=dict(pad=1, edgecolor="none", facecolor="white", alpha=0.93),
        )


def compare_fit(ax, values):
    ax.set_xlim(-0.5, 6.0)
    ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5], ["5×5", "7×7", "9×9"] * 2)
    ax.axvline(2.75, color=GRID, lw=0.9)
    ax.tick_params(axis="x", labelcolor=INK, pad=7)
    for j, station in enumerate(["AAVS2 首窗", "EDA2 2023"]):
        x = np.arange(3) + 3.5 * j
        ax.text(
            x[1], 0.070, station, ha="center", va="center", fontsize=10.2, weight="bold"
        )
        for i, (color, mark, ls) in enumerate([(RUST, "s", "--"), (TEAL, "o", "-")]):
            vals = values[j, i]
            pos = x + (-0.055 if i == 0 else 0.055)
            ax.plot(
                pos,
                vals,
                lw=1.7,
                color=color,
                marker=mark,
                ms=5.2,
                ls=ls,
                markeredgecolor="white",
                markeredgewidth=0.7,
                zorder=3,
            )
            for k, v in enumerate(vals):
                above = i == 0 if k else i == 1
                ax.annotate(
                    f"{v:.4f}",
                    (pos[k], v),
                    xytext=(0, 7 if above else -7),
                    textcoords="offset points",
                    color=color,
                    ha="center",
                    va="bottom" if above else "top",
                    fontsize=9.1,
                    bbox=dict(pad=0.55, edgecolor="none", facecolor="white", alpha=0.9),
                )


def reversal(ax, delta):
    ax.set_xlim(-0.6, 31.6)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
    ax.tick_params(axis="x", labelcolor=INK, pad=7)
    ax.axhline(0, color=SOFT, lw=1)
    x = np.arange(CHANS)
    for i, (color, mark) in enumerate([(RUST, "s"), (TEAL, "o")]):
        sub = delta[i]
        ax.plot(x, sub, color=color, lw=1.0, zorder=2)
        ax.scatter(
            x,
            sub,
            color=color,
            marker=mark,
            s=14,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )
        win = np.count_nonzero(sub < 0)
        count = max(win, CHANS - win)
        rule = "完整二阶误差更小" if win > CHANS / 2 else "仅补垂直项误差更小"
        note = f"{5+i*4}×{5+i*4}    {count}/{CHANS} 道{rule}"
        ax.text(
            15.5,
            -11.10 if i else 11.10,
            note,
            ha="center",
            va="center",
            color=color,
            weight="bold",
            fontsize=9.9,
        )


def make(root, pdf, png):
    pairs, support, delta = arrays(root)
    style()
    fig = plt.figure(figsize=(12.4, 9.25))
    fig.text(
        0.037,
        0.951,
        "孔径支撑与公共窗对三场高通成像误差的影响",
        fontsize=19,
        weight="bold",
        va="center",
    )
    fig.text(
        0.037,
        0.909,
        "55° 视场    ·    128² 周期积分    ·    256² 输出    ·    扣太阳后双手均图相对三维逐对参考的 L₂ 误差",
        fontsize=10.5,
        color=SOFT,
        va="center",
    )
    fig.legend(
        handles=[
            Line2D(
                [0], [0], marker="s", lw=1.6, color=RUST, ms=5, label="沿用 45° 公共窗"
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                lw=1.6,
                color=TEAL,
                ms=5,
                label="按 55° 重拟合公共窗",
            ),
        ],
        loc="center right",
        bbox_to_anchor=(0.975, 0.931),
        handlelength=1.9,
        fontsize=10.2,
        labelspacing=0.7,
    )
    heading(fig, 0.037, 0.848, "A", "全场误差（%）")
    heading(fig, 0.524, 0.848, "B", "离带搜索区误差（%）")
    for x, label in [
        (0.037, "AAVS2 后窗，每条线从左到右为第 0 至 31 道"),
        (0.524, "绝对银纬 ≥ 12°，距太阳 ≥ 10°"),
    ]:
        fig.text(x, 0.811, label, fontsize=9.9, color=SOFT, va="center")
    a = axes(
        fig,
        [0.093, 0.526, 0.378, 0.243],
        (0.00082, 0.125),
        [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
    )
    b = axes(
        fig,
        [0.578, 0.526, 0.378, 0.243],
        (0.0033, 0.5),
        [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4],
    )
    for ax, vals in zip([a, b], pairs):
        channel_pairs(ax, vals)
    fig.text(
        0.498,
        0.448,
        "A、B 均用完整二阶校正。彩色数字为 32 道误差的中位数，倍数为 5×5 原窗与 9×9 新窗的中位数之比。",
        fontsize=10,
        color=SOFT,
        ha="center",
        va="center",
    )
    fig.add_artist(
        Line2D(
            [0.037, 0.962],
            [0.416, 0.416],
            transform=fig.transFigure,
            color="#c0d2da",
            lw=0.75,
        )
    )
    heading(fig, 0.037, 0.370, "C", "固定 5λ，分别改变支撑与公共窗")
    heading(fig, 0.524, 0.370, "D", "固定 1.25λ，加入相位曲率后的误差变化")
    fig.text(
        0.037, 0.330, "完整二阶的全场误差（%）", color=SOFT, fontsize=9.9, va="center"
    )
    fig.text(
        0.524,
        0.330,
        "AAVS2 后窗全场误差差值（完整二阶 − 仅补垂直项，10⁻³ 个百分点）",
        color=SOFT,
        fontsize=9.8,
        va="center",
    )
    c = axes(
        fig,
        [0.093, 0.098, 0.378, 0.202],
        (0.00066, 0.095),
        [0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
    )
    d = axes(fig, [0.578, 0.098, 0.378, 0.202], (-13, 13), [-8, -4, 0, 4, 8], False)
    compare_fit(c, support)
    reversal(d, delta)
    c.set_xlabel("单阵元孔径支撑", labelpad=8, fontsize=10.1)
    d.set_xlabel("通道号", labelpad=8, fontsize=10.1)
    for path in (pdf, png):
        path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(
            path, dpi=180, facecolor="white", metadata={"Creator": "EPIC research"}
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--png", type=Path)
    args = p.parse_args()
    make(
        args.results,
        args.results / "support.pdf",
        args.png or args.results / "support.png",
    )
