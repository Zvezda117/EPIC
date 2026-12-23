"""Display the original failed peak and the prospective recovery predictions."""

import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lwa_sky"))
from plates import (
    title,
    table,
    finish,
    panel,
    mark,
    bar,
    ink,
    muted,
    teal,
    rust,
    blue,
    plt,
    Normalize,
)

modes = ["raw", "subtract", "null", "quadrant"]
labels = ["原图", "扣太阳功率", "电压零陷", "跨象限并扣太阳"]
colors = [muted, blue, rust, teal]


def short(root, out):
    a = np.load(root / "AAVS2-tail.npz")
    fig = plt.figure(figsize=(12, 6.2))
    title(
        fig,
        "短基线改变了搜索区里最亮的方向",
        "AAVS2 后窗第 23 道    ·    XX    ·    扣除同一束太阳的预期响应    ·    白圈为半人马座 A，金色十字为全场第一峰",
    )
    for j, (name, mode) in enumerate(
        zip(["全基线   /   精确参考", "跨象限   /   CUDA"], ["broad", "gpu"])
    ):
        ax = fig.add_axes([0.025 + j * 0.292, 0.212, 0.283, 0.56])
        p = a[mode][:, 0] / a["sun"][0] * 100
        use = a["use"]
        pick = np.argmax(np.where(use, p, -np.inf))
        ax.add_patch(
            plt.Circle(
                (0, 0),
                np.sin(np.deg2rad(55)),
                facecolor="#e7eff2",
                edgecolor="none",
                zorder=-2,
            )
        )
        im = panel(
            ax, np.where(use, p, np.nan), a["idx"], 55, Normalize(-0.53, 0.53), "RdBu_r"
        )
        for col, width in [(ink, 4.5), ("#ffce20", 2.2)]:
            ax.plot(
                -a["lm"][pick, 0], a["lm"][pick, 1], "+", ms=12, color=col, mew=width
            )
        mark(ax, a["source"], size=17)
        ax.set_title(name, fontsize=11, pad=6)
    bar(
        fig,
        im,
        [-0.5, -0.25, 0, 0.25, 0.5],
        "相对太阳的有符号功率  /  %",
        (0.113, 0.142, 0.416, 0.018),
    )
    d = table(out / "weights.csv")
    ax = fig.add_axes([0.662, 0.216, 0.306, 0.499])
    for name, label, col in [
        ("uniform", "全基线", rust),
        ("quadrants", "跨象限", teal),
    ]:
        r = [
            z
            for z in d
            if z["hand"] == "XX" and z["station"] == "AAVS2-tail" and z["mode"] == name
        ]
        v = 100 * np.array([float(z["margin"]) for z in r])
        ax.plot(
            np.arange(32),
            v,
            ".-",
            label=f"{label}   {(v>0).sum()}/32",
            color=col,
            lw=1.2,
            ms=5,
        )
    ax.axhline(0, lw=1, c=ink)
    ax.set(
        xlim=(-1, 32),
        xticks=[0, 8, 16, 23, 31],
        xlabel="频道编号",
        ylabel="内外峰值差  /  太阳功率的百分比",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("以星表位置为中心，3° 内峰值减外峰值", loc="left", fontsize=10, pad=40)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.0),
        ncol=2,
        columnspacing=0.8,
        fontsize=8.5,
    )
    fig.text(
        0.646,
        0.067,
        "正值表示第一峰落在目标附近。两图使用同一掩膜。",
        color=muted,
        fontsize=9,
    )
    finish(fig, out, "centrala")


def prediction(root, out):
    a = table(out / "injection_summary.csv")
    b = table(out / "forecast.csv")
    fig = plt.figure(figsize=(12, 5.9))
    title(
        fig,
        "注入源需要多亮，才能成为搜索区第一峰",
        "单个离带点源    ·    每组 256 个方向    ·    命中半径 3°    ·    纵轴为排除原有峰重合后的恢复率",
    )
    for i, name in enumerate(["EDA2", "AAVS2", "预测"]):
        ax = fig.add_axes([0.072 + 0.314 * i, 0.207, 0.258, 0.505])
        for m, label, c in zip(modes, labels, colors):
            if i < 2:
                d = [x for x in a if x["method"] == m and x["station"] == name]
                f = np.array([float(x["fraction"]) for x in d]) * 100
                r = np.array([float(x["rate"]) for x in d]) * 100
                ax.plot(f, r, "o-", label=label, color=c, ms=4, lw=1.6, mfc="white")
            else:
                d = [x for x in b if x["method"] == m and float(x["fraction"])]
                x, y = (
                    np.array(
                        [[float(row[k]) for row in d] for k in ["forecast", "actual"]]
                    )
                    * 100
                )
                ax.scatter(x, y, s=9, c=c, alpha=0.47, edgecolors="none")
        if i == 2:
            ax.plot([0, 100], [0, 100], "--", c=ink, lw=1)
            ax.set(xlim=(-3, 103), xlabel="由 CUDA 背景图预测的比例  /  %")
        else:
            ax.set(
                xlim=(-0.15, 8.2 if i == 0 else 3.25),
                xlabel="注入功率占太阳标尺的比例  /  %",
            )
        if i == 0:
            ax.set_ylabel("实测恢复率  /  %")
            fig.legend(
                *ax.get_legend_handles_labels(),
                ncol=4,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.007),
                fontsize=10,
                columnspacing=3,
            )
        ax.set(ylim=(-3, 103))
        ax.grid(alpha=0.22)
        ax.set_title(
            ["EDA2   /   全长", "AAVS2   /   首窗中心道", "AAVS2   /   后窗 32 道"][i],
            fontsize=11,
            loc="left",
            pad=10,
        )
    finish(fig, out, "recovery")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    short(args.root, args.out)
    prediction(args.root, args.out)
