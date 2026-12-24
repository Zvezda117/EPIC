"""Publication panels from the compact tables and the three LH011 images."""

from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl

HERE = Path(__file__).resolve().parent
R = HERE / "results"
sys.path[:0] = [str(HERE.parent / "lwa_sky"), str(HERE.parents[1] / "src/python")]
from plates import (
    title,
    finish,
    ink,
    teal,
    blue,
    rust,
    muted,
    sky,
    plt,
    Normalize,
    table,
)
from field_kernel import directions

mpl.rcParams.update({"font.size": 11, "axes.titlepad": 11, "legend.fontsize": 9.5})
COLOURS = [rust, blue, teal]


def pick(data, **kw):
    return [r for r in data if all(r[k] == str(v) for k, v in kw.items())]


def label(ax, name, ylabel, xlabel=""):
    ax.set_title(name, loc="left", fontsize=12.5)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color="#dae5ea", linewidth=0.7)
    ax.set_axisbelow(True)


def delivery():
    data = table(R / "cuda.csv")
    cuda = pick(data, segment="all-32")
    npu = pick(table(HERE / "ascend/cadence.csv"), window="main")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.7))
    fig.subplots_adjust(
        left=0.092, right=0.965, bottom=0.105, top=0.794, wspace=0.255, hspace=0.61
    )
    title(
        fig,
        "缩短曝光后，计算和等待分别需要多久？",
        "AAVS2  ·  单道四平面  ·  256 站  ·  1,605 个方向      /      下排为 32 道同时处理，每道返回一个时空候选",
    )
    for ax, d, keys, name in zip(
        axes[0],
        (npu, cuda),
        [
            ["fx_ms", "fft_dense_ms", "fft_sparse_ms", "project_3d_ms"],
            ["fx_ms", "dense_ms", "sparse_ms", "exact_ms"],
        ],
        ("a    910C   /   归档复算", "b    RTX 3080   /   本次实测"),
    ):
        d = sorted(d, key=lambda r: int(r["frames"]))
        f = [int(r["frames"]) for r in d]
        for key, c, txt, m in zip(
            keys,
            [rust, blue, "#8263a2", teal],
            ["显式 FX", "稠密 FFT", "稀疏 FFT", "三维电场"],
            ["o", "s", "^", "D"],
        ):
            ax.plot(
                f,
                [float(r[key]) for r in d],
                color=c,
                marker=m,
                label=txt,
                lw=1.9,
                ms=4,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(f, [str(x) for x in f])
        ticks = [0.5, 1, 2, 4, 8, 16, 32]
        ax.set_yticks(ticks, [str(x) for x in ticks])
        ax.set_ylim(0.46, 35)
        ax.legend(ncol=2, loc="upper right", columnspacing=1, handlelength=1.6)
        label(ax, name, "512 帧整批耗时  /  ms", "每张图的积分帧数")
    ax = axes[1, 0]
    b = table(R / "pace.csv")
    x = np.arange(3)
    for k, c, txt in [(0, rust, "串行"), (1, teal, "上传与搜索重叠")]:
        vals = [float(r["first95_ms"]) for r in pick(b, overlap=k)]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=c, label=txt)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(x, [32, 64, 128])
    ax.set_ylim(0, 34)
    ax.legend()
    label(
        ax, "c    候选交付   /   每进程 256 批", "首帧结束到返回 P95  /  ms", "每批帧数"
    )
    ax = axes[1, 1]
    long = table(R / "sustain.csv")
    for row, c in zip(long, COLOURS):
        ax.plot(
            [0, 1],
            [float(row[k]) for k in ("early50_ms", "late50_ms")],
            color=c,
            marker="o",
            lw=2,
        )
        ax.text(
            1.05,
            float(row["late50_ms"]),
            f'{row["frames"]} 帧    {float(row["late50_ms"]):.2f} ms',
            va="center",
            color=c,
            fontsize=10,
        )
    ax.set_yscale("log")
    ax.set_xlim(-0.14, 1.55)
    ax.set_ylim(0.6, 157)
    ax.set_xticks([0, 1], ["起始 32 批", "末尾 32 批"])
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], [1, 2, 5, 10, 20, 50, 100])
    label(
        ax,
        "d    队列变化   /   每进程 4,096 批",
        "批末到返回中位数  /  ms",
        "上传与搜索重叠",
    )
    finish(fig, R, "delivery")


def recovery():
    d = table(R / "pulse.csv")
    fig = plt.figure(figsize=(12, 7.8))
    title(
        fig,
        "脉冲宽度决定了滑动窗口的收益",
        "AAVS2  ·  32 道实测背景  ·  每种脉宽 672 次随机起点、离格电压注入  ·  匹配半径 3°，时间交并比至少 0.5",
    )
    g = fig.add_gridspec(
        2,
        2,
        left=0.093,
        right=0.965,
        top=0.785,
        bottom=0.116,
        width_ratios=[1.33, 1],
        hspace=0.61,
        wspace=0.26,
    )
    ax = fig.add_subplot(g[:, 0])
    xx = np.arange(5)
    for h, s, c, txt, m in [
        ("raw", "whole", muted, "整窗，方差标准化", "o"),
        ("raw", "slide", rust, "逐帧，方差标准化", "o"),
        ("scaled", "whole", blue, "整窗，加宽度校准", "^"),
        ("scaled", "half", "#835a9e", "半窗，加宽度校准", "s"),
        ("scaled", "slide", teal, "逐帧，加宽度校准", "D"),
    ]:
        v = pick(d, method=h, stride=s, strength=0)
        y = [100 * int(r["detected"]) / int(r["n"]) for r in v]
        ax.plot(
            xx,
            y[1:],
            color=c,
            marker=m,
            label=f"{txt}    {y[0]:.1f}%",
            lw=2.5 if c == teal else 1.8,
            ls="--" if h == "raw" else "-",
        )
    ax.set_xticks(xx, ["4\n0.14", "7\n0.24", "13\n0.45", "24\n0.83", "45\n1.56"])
    ax.set_ylim(15, 92)
    ax.legend(loc="lower left")
    label(
        ax,
        "a    独立背景定门限，图例给出总命中率",
        "定位、时间匹配且过门限  /  %",
        "注入帧数及持续时间  /  ms",
    )
    ax = fig.add_subplot(g[0, 1])
    for j, r in enumerate(pick(table(R / "background_widths.csv"), stride="slide")):
        y = [int(r["L" + str(4 << i)]) for i in range(5)]
        b = ax.bar(
            xx + (j - 0.5) * 0.39,
            y,
            0.365,
            color=[rust, teal][j],
            label=["方差标准化", "加宽度校准"][j],
        )
        ax.bar_label(b, fontsize=9, padding=2)
    ax.set_xticks(xx, ["4", "8", "16", "32", "64"])
    ax.set_ylim(0, 260)
    ax.legend(loc="upper right")
    label(ax, "b    224 段未注入数据的逐帧搜索", "获胜段数", "最强候选窗宽  /  帧")
    ax = fig.add_subplot(g[1, 1])
    for j, txt in enumerate(("方差标准化", "加宽度校准")):
        rows = pick(
            table(R / "equal_counts.csv"), stride="slide", method=["raw", "scaled"][j]
        )
        ax.plot(
            [int(r["quiet"]) for r in rows],
            [100 * int(r["detected"]) / 3360 for r in rows],
            marker="o",
            color=[rust, teal][j],
            label=txt,
        )
    ax.set_xticks([0, 5, 11, 22, 44])
    ax.set_ylim(22, 88)
    ax.legend(loc="lower right")
    label(
        ax,
        "c    同等触发数下的事后比较",
        "有效命中  /  %",
        "224 段未注入数据中过门限的段数",
    )
    finish(fig, R, "recovery")


def event():
    lm, idx = directions(64, 0.5, 45.0)
    with np.load(R / "event.npz") as z:
        times, series, maps = z["times"], z["traces"], z["maps"]
    rows = pick(table(R / "event.csv"), best=1)
    fig = plt.figure(figsize=(12, 8.25))
    title(
        fig,
        "相邻频道的强峰来自天空中的两个方向",
        "LWA1   /   2014-04-14 11:02 UTC   ·   55.25 MHz 附近   ·   双手平均去自项   ·   各道独立搜索 4 至 64 帧",
    )
    g = fig.add_gridspec(
        2,
        3,
        height_ratios=[0.92, 1.28],
        left=0.085,
        right=0.965,
        top=0.804,
        bottom=0.126,
        hspace=0.48,
        wspace=0.19,
    )
    ax = fig.add_subplot(g[0, :])
    for i, (r, c) in enumerate(zip(rows, [blue, rust, teal])):
        ax.plot(times[i], series[i], lw=1, color=c, label=f'第 {r["channel"]} 道')
    ax.set_yscale("log")
    ax.set_xlim(11, 12)
    ax.set_ylim(1.6, 29000)
    ax.set_yticks([3, 10, 100, 1000, 10000], [3, 10, 100, 1000, 10000])
    ax.legend(loc="upper center", ncol=3)
    ax.text(11.18, 360, "11.176 s", color=teal, fontsize=10)
    ax.text(11.838, 9400, "11.862 s", color=rust, ha="right", fontsize=10)
    label(
        ax, "a    每个结束时刻的最强方向与窗宽", "标准化均值差", "11:02 起的时间  /  s"
    )
    for i, (r, img) in enumerate(zip(rows, maps)):
        ax = fig.add_subplot(g[1, i])
        canvas = np.full(64**2, np.nan)
        canvas[idx] = img / img.max()
        im = ax.imshow(
            canvas.reshape(64, 64),
            origin="lower",
            extent=[-1.015625, 0.984375, -1.015625, 0.984375],
            cmap=sky,
            norm=mpl.colors.AsinhNorm(linear_width=0.01, vmin=-0.035, vmax=1),
            interpolation="nearest",
        )
        ax.set_xlim(-0.74, 0.74)
        ax.set_ylim(-0.74, 0.74)
        ax.set_xticks([-0.5, 0, 0.5])
        ax.set_yticks([-0.5, 0, 0.5])
        if i == 0:
            ax.set_ylabel("北向方向余弦")
        ax.set_xlabel("东向方向余弦")
        l, m = map(float, (r["l"], r["m"]))
        ax.scatter(l, m, s=510, edgecolors="white", facecolors="none", lw=1.1)
        ax.set_title(
            f'{chr(98+i)}    第 {r["channel"]} 道    /    {float(r["end"]):.3f} s',
            fontsize=11.5,
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(
            0.5,
            0.81,
            f'方位 {float(r["az"]):.1f}°    仰角 {float(r["alt"]):.1f}°',
            color="white",
            bbox=dict(facecolor="#102f43", alpha=0.82, edgecolor="none", pad=2),
            transform=ax.transAxes,
            fontsize=9,
            ha="center",
        )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.29, 0.035, 0.38, 0.013]),
        orientation="horizontal",
        ticks=[-0.03, 0, 0.01, 0.03, 0.1, 0.3, 1],
        format="%.2g",
    )
    fig.text(
        0.687,
        0.038,
        "各道按自身峰值归一化，非线性色标",
        va="center",
        color=muted,
        fontsize=9,
    )
    finish(fig, R, "event")


if __name__ == "__main__":
    delivery()
    recovery()
    event()
