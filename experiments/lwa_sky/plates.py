"""Research figures on common colour scales. Inputs are measured CUDA and DFT arrays."""

import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize, LinearSegmentedColormap
from north import TIMES, BANDS, targets, EPOCH
from products import plane

ink = "#102f43"
muted = "#47667c"
teal = "#00796e"
rust = "#c64924"
blue = "#3466b4"
gold = "#fdca5b"
sky = LinearSegmentedColormap.from_list(
    "sky",
    [
        "#102142",
        "#072242",
        "#10375f",
        "#167595",
        "#43c4c1",
        "#ffe697",
        "#ff9b48",
        "#fd493c",
        "#fffcdf",
    ],
    512,
)
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "pdf.fonttype": 3,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#b5cbd5",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
    }
)


def title(fig, a, b):
    fig.text(0.044, 0.955, a, fontsize=18, weight="bold", va="top")
    fig.text(0.044, 0.884, b, fontsize=10.5, color=muted, va="top")


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def finish(fig, out, name):
    for ext in ["pdf", "png"]:
        fig.savefig(
            out / (name + "." + ext),
            dpi=165,
            facecolor="white",
            metadata={"Creator": "EPIC research"},
        )
    plt.close(fig)


def panel(ax, p, idx, radius, norm, cmap=sky):
    radius = np.sin(np.deg2rad(radius))
    step = radius / (256 * np.sqrt(0.125))
    r = radius * 1.022
    v = plane(p, idx, 256)
    im = ax.imshow(
        v,
        origin="lower",
        extent=np.array([-128.5, 127.5, -128.5, 127.5]) * step,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )
    ax.add_patch(plt.Circle((0, 0), radius, edgecolor="#63778a", lw=0.6, fill=False))
    ax.set(xlim=(-r, r), ylim=(-r, r))
    ax.axis("off")
    return im


def mark(ax, lm, name="", dx=0.11, dy=0.06, color="white", size=15):
    x, y = -lm[0], lm[1]
    ax.plot(x, y, "o", mec=color, mew=1.05, mfc="none", ms=size)
    if name:
        ax.text(
            x + dx,
            y + dy,
            name,
            color=color,
            va="center",
            fontsize=9,
            bbox=dict(fc="#09233a", alpha=0.87, ec="none", pad=2.5),
        )


def bar(fig, im, ticks, label, rect=(0.23, 0.132, 0.54, 0.023)):
    c = fig.colorbar(im, cax=fig.add_axes(rect), orientation="horizontal", ticks=ticks)
    c.set_ticklabels([f"{x:g}" for x in ticks])
    c.set_label(label, fontsize=9.5, labelpad=5)
    c.outline.set_visible(False)
    c.ax.tick_params(labelsize=9)


def drift(root, out):
    z = np.load(root / "drift.npz")
    fig = plt.figure(figsize=(12, 5.85))
    title(
        fig,
        "57 分钟里的北天双源",
        "LWA1   /   2014-04-14 UTC     ·     55.25 MHz 附近双道均图     ·     北向上，东向左     ·     白圈为星表位置",
    )
    for j, (sec, stamp) in enumerate(zip(TIMES, ["11:02", "11:30", "11:59"])):
        ax = fig.add_axes([0.03 + 0.321 * j, 0.203, 0.298, 0.565])
        x = z["bounded21_" + str(sec)].mean(0)
        im = panel(ax, x / 1e5, z["idx"], 70, AsinhNorm(0.09, vmin=-0.33, vmax=3.5))
        a, b = targets(EPOCH + sec + 0.499995)
        mark(ax, a, "Cyg A", 0.086, -0.06)
        mark(ax, b, "Cas A", 0.085, -0.052)
        ax.text(
            0.5,
            0.99,
            stamp,
            weight="bold",
            fontsize=11,
            ha="center",
            va="bottom",
            transform=ax.transAxes,
        )
        ax.plot(0, 0, "+", color="#d6e3ee", ms=5)
    bar(
        fig,
        im,
        [-0.3, -0.1, 0, 0.1, 0.3, 1, 3.5],
        "去同站项的平均功率  /  10⁵ 计数单位    ·    反双曲正弦色阶    ·    天顶距 ≤ 70°",
    )
    finish(fig, out, "north")


def pulse(root, out):
    d = np.load(root / "follow.npz")
    sig = np.load(root / "signature.npz")
    fig = plt.figure(figsize=(12, 8.2))
    title(
        fig,
        "一次窄带回波的出现与衰减",
        "LWA1   /   2014-04-14  11:02 UTC     ·     中心道带宽 3.125 kHz     ·     每帧 5.12 ms     ·     白圈为候选方向",
    )
    k = int(d["k"])
    times = d["time"]
    norm = AsinhNorm(0.005, vmin=-0.006, vmax=1)
    stamps = {
        r["label"]: float(r["time"])
        for r in table(root / "split.csv")
        if r["group"] == "array"
    }
    for j, (label, text) in enumerate(
        zip(["pre", "peak", "late"], ["峰前", "峰值", "衰减段"])
    ):
        ax = fig.add_axes([0.06 + 0.315 * j, 0.5, 0.25, 0.31])
        p = d[label + "_array"] / d["peak_array"].max()
        im = panel(ax, p, sig["idx"], 70, norm)
        mark(ax, d["candidate"], size=16)
        ax.set_title(f"{text}   {stamps[label]:.3f} s", fontsize=11, pad=3)
    bar(
        fig,
        im,
        [0, 0.01, 0.05, 0.2, 1],
        "三帧共用峰值归一化功率色阶",
        (0.337, 0.462, 0.326, 0.012),
    )
    ax = fig.add_axes([0.074, 0.116, 0.39, 0.235])
    for j, name, color in [
        (0, "−3.125 kHz", blue),
        (2, "+3.125 kHz", rust),
        (1, "中心道", teal),
    ]:
        p = d["power"][j]
        ax.plot(
            times,
            10 * np.log10(p / np.median(p[times < 11])),
            color=color,
            label=name,
            lw=1.35 if j == 1 else 0.85,
        )
    ax.axvline(times[k], ls=":", lw=1, color=ink)
    ax.set(
        xlim=(11.54, 12.91),
        ylim=(-6, 36),
        xlabel="距 11:02:00 的时间  /  s",
        ylabel="定向波束相对功率  /  dB",
    )
    ax.legend(loc="upper right", fontsize=8.7)
    ax.grid(axis="y", alpha=0.24)
    ax.set_title("同一来向，三道独立波束", loc="left", fontsize=11, pad=9)
    ax = fig.add_axes([0.559, 0.116, 0.368, 0.235])
    st, df, s = d["st"], d["df"], d["spec"]
    dt = np.diff(st)[0] / 2
    dw = np.diff(df)[0] / 2
    im = ax.imshow(
        10 * np.log10(s.T / np.median(s[st < 11])),
        origin="lower",
        aspect="auto",
        extent=(st[0] - dt, st[-1] + dt, df[0] - dw, df[-1] + dw),
        vmin=0,
        vmax=53,
        cmap="magma",
        interpolation="nearest",
    )
    ax.set(
        xlim=(11.54, 12.91),
        ylim=(-122, 122),
        xlabel="距 11:02:00 的时间  /  s",
        ylabel="相对调谐中心  /  Hz",
    )
    ax.set_title("中心道动态谱   ·   6.10 Hz 频率间隔", loc="left", fontsize=11, pad=9)
    c = fig.colorbar(im, cax=fig.add_axes([0.94, 0.116, 0.011, 0.235]))
    c.ax.tick_params(labelsize=8)
    c.ax.set_title("dB", fontsize=8)
    fig.text(
        0.074,
        0.034,
        "左图和右图分别以 10 至 11 秒内的波束功率中位数和时频谱中位数为基准。右图采用 163.84 ms Hann 窗，步进 40.96 ms。",
        fontsize=9,
        color=muted,
    )
    finish(fig, out, "pulse")


def lines(root, out):
    d = np.load(root / "signature.npz")
    fig = plt.figure(figsize=(12, 7.1))
    title(
        fig,
        "九条谱线指向同一片天空",
        "11:02:11.86 至 11:02:12.36 UTC    ·    100 kS/s 原始电压    ·    图中频率均相对实测主载波    ·    每条谱线单独归一化",
    )
    for j, i in enumerate([7, 5, 3, 1, 0, 2, 4, 6, 8]):
        x = 0.029 + 0.105 * j
        ax = fig.add_axes([x, 0.605, 0.102, 0.164])
        p = d["maps"][i]
        panel(ax, p / p.max(), d["idx"], 70, AsinhNorm(0.012, vmin=-0.02, vmax=1))
        mark(ax, d["lm"][d["maps"][0].argmax()], size=10)
        f = d["freq"][i] - d["freq"][0]
        ax.set_title(
            ("载波" if i == 0 else f"{f:+.2f} Hz" if i < 3 else f"{f/1000:+.3f} kHz"),
            fontsize=8.6,
            pad=6,
        )
    for j, group in enumerate([[0], [3, 4], [5, 6], [7, 8]]):
        ax = fig.add_axes([0.067 + j * 0.237, 0.193, 0.194, 0.305])
        for k, i in enumerate(group):
            f, p = d["spec"][i]
            if not j:
                base = 0
            else:
                base = [0, 1, 2, 3][j] * 15734.264 * (-1 if k == 0 else 1)
            u = f - d["freq"][0] - base
            ax.plot(
                u,
                10 * np.log10(p / np.median(p)),
                color=[teal, rust][k],
                lw=1.12,
                alpha=0.93,
                label=["低频侧", "高频侧"][k],
            )
        ax.axvline(0, color=ink, alpha=0.47, lw=0.8, ls="--")
        ax.set(ylim=(-5, 59), xlim=(-85, 85), xticks=[-60, 0, 60])
        ax.grid(axis="y", alpha=0.24)
        ax.set_title(
            ["视频载波及场频", "一次行频", "二次行频", "三次行频"][j],
            fontsize=11,
            pad=10,
        )
        if j == 0:
            ax.set_ylabel("相对局部谱中值  /  dB")
            for f in [-59.94, 59.94]:
                ax.axvline(f, color=blue, ls=":", lw=1.1)
        if j == 3:
            ax.legend(loc="upper right", fontsize=8)
    fig.text(0.51, 0.102, "相对各自预期频率的偏移  /  Hz", ha="center")
    fig.text(
        0.055,
        0.036,
        "按 NTSC 彩色电视标准，场频为 59.94 Hz，行频约 15 734.264 Hz。虚线标出预期位置。0.5 秒窗的傅里叶间隔为 2 Hz。",
        fontsize=9,
        color=muted,
    )
    finish(fig, out, "lines")


def geometry(root, out):
    d = np.load(root / "drift.npz")
    a = np.load(root / "tilt.npz")
    t = 120
    fig = plt.figure(figsize=(12, 5.8))
    title(
        fig,
        "同一片北天，三种高度处理的误差",
        "11:02 UTC    ·    双手、双频道均图减去三维电压 DFT 参考    ·    共用对称色阶，单位为参考峰值的百分比",
    )
    ref = d["exact_120"].mean(0)
    series = [d["bounded21_120"].mean(0)] + [
        np.mean([a[f"{t}_{ch}_{method}"][:, :2] for ch in BANDS], axis=(0, 2))
        for method in ["flat", "tilt"]
    ]
    for j, (image, name) in enumerate(
        zip(series, ["原水平坐标拟合高度", "旋转后忽略剩余高度", "旋转后拟合剩余高度"])
    ):
        ax = fig.add_axes([0.035 + 0.319 * j, 0.208, 0.29, 0.54])
        delta = image - ref
        err = np.linalg.norm(delta) / np.linalg.norm(ref)
        im = panel(
            ax,
            100 * delta / ref.max(),
            d["idx"],
            70,
            AsinhNorm(0.003, vmin=-0.18, vmax=0.18),
            "RdBu_r",
        )
        ax.set_title(f"{name}   {100*err:.3f}%", fontsize=11, pad=5)
    bar(
        fig,
        im,
        [-0.18, -0.05, -0.01, 0, 0.01, 0.05, 0.18],
        "带符号的像素残差  /  %     ·     上方数值为整张均图的相对 L2 误差",
    )
    finish(fig, out, "tilt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for op in (drift, pulse, lines, geometry):
        op(args.root, args.out)
