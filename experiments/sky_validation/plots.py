"""Print figures and raster previews from the measured sky arrays."""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, LogNorm, SymLogNorm

ink = "#142e45"
teal = "#007669"
rust = "#be4720"
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#bdd0de",
        "pdf.fonttype": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.unicode_minus": False,
    }
)


def export(fig, out, stem):
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / (stem + "." + ext),
            dpi=185,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.12,
        )
    plt.close(fig)


def read(root, file):
    with (root / file).open() as f:
        return list(csv.DictReader(f))


def paint(ax, ar, v, norm, cmap):
    # Frame centre is pixel 128, not the midpoint between pixels 127 and 128.
    arr = np.full(256**2, np.nan)
    arr[ar["idx"]] = v
    im = ax.imshow(
        arr.reshape(256, 256),
        origin="lower",
        extent=(-128.5 / 128, 127.5 / 128) * 2,
        norm=norm,
        cmap=cmap,
        interpolation="nearest",
    )
    ax.set(xlim=(0.724, -0.724), ylim=(-0.724, 0.724))
    ax.set_axis_off()
    ax.add_patch(
        plt.Circle((0, 0), np.sqrt(0.5), fill=False, color="#304862", linewidth=0.6)
    )
    return im


def note(ax, xy, label, offset):
    ax.plot(*xy, marker="o", mfc="none", mec="#f9f9fa", mew=0.9, ms=16)
    ax.annotate(
        label,
        xy=xy,
        xytext=offset,
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=9.0,
        color="white",
        bbox=dict(boxstyle="round,pad=.25", fc="#071b2d", alpha=0.86, ec="none"),
        arrowprops=dict(arrowstyle="-", color="white", lw=0.8, shrinkA=0, shrinkB=8),
    )


def bar(fig, box, im, ticks, labels, title):
    cb = fig.colorbar(im, cax=fig.add_axes(box), orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels(labels)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=2, labelsize=9)
    cb.outline.set_visible(False)
    cb.set_label(title, fontsize=10, labelpad=5)


def skies(root, out):
    fig = plt.figure(figsize=(9.4, 10.25))
    fig.text(0.048, 0.962, "两次观测中的太阳与银河平面", fontsize=19, weight="bold")
    fig.text(
        0.048,
        0.929,
        "天顶距 45° 以内    /    上北、左东    /    两列使用相同的天空坐标",
        fontsize=10.5,
        color="#41637c",
    )
    for x, title in zip(
        [0.32, 0.766], ["由阵元电压成像  ·  EPIC", "159 MHz 巡天图  ·  无先验"]
    ):
        fig.text(x, 0.879, title, fontsize=12, weight="bold", ha="center")
    for i, name in enumerate(["EDA2", "AAVS2"]):
        ar = np.load(root / (name + "-256.npz"))
        sky = np.load(root / (name + "-templates.npz"))
        y = 0.515 - i * 0.376
        fig.text(
            0.032,
            y + 0.176,
            name
            + "  /  "
            + ["149.219 MHz  /  2019-11-23", "159.375 MHz  /  2022-11-30"][i],
            rotation=90,
            ha="center",
            va="center",
            fontsize=11.5,
            weight="bold",
            color=teal,
        )
        a, b = [fig.add_axes([x - 0.19, y, 0.38, 0.3485]) for x in (0.32, 0.766)]
        obs = ar["bounded21"][:, :2].astype(float).mean(1)
        left = paint(
            a, ar, obs / obs.max(), AsinhNorm(0.009, vmin=-0.05, vmax=1), "magma"
        )
        right = paint(b, ar, sky["EDA159"], LogNorm(180, 9000), "magma")
        note(a, sky["sun"], "太阳", (23, 34))
        note(a, sky["gc"], "银心区", (-18, -34))
        note(b, sky["gc"], "银心区", (-18, -34))
        if name == "EDA2":
            with np.load(root / "EDA2-55-256.npz") as wd:
                for ax in [a, b]:
                    note(ax, wd["cen"], "半人马座 A", (-30, 36))
        ar.close()
        sky.close()
    bar(
        fig,
        [0.148, 0.102, 0.344, 0.014],
        left,
        [-0.05, 0, 0.02, 0.10, 1],
        ["-5", "0", "2", "10", "100"],
        "双手平均脏图  /  各图峰值的百分比",
    )
    bar(
        fig,
        [0.594, 0.102, 0.344, 0.014],
        right,
        [200, 500, 1000, 3000, 8000],
        ["200", "500", "1000", "3000", "8000"],
        "巡天亮温  /  K",
    )
    fig.text(
        0.5,
        0.013,
        "电压来自 Curtin EDA2 与 Zenodo AAVS2 公开档案。右列为 Kriele 等发布的巡天图，按左列的观测时刻投影。",
        color="#50687a",
        fontsize=8.5,
        ha="center",
    )
    export(fig, out, "sky")


def residuals(root, out):
    fig = plt.figure(figsize=(11.5, 7.95))
    fig.text(0.037, 0.955, "同一电压输入下的成像残差", fontsize=18, weight="bold")
    fig.text(
        0.037,
        0.908,
        "45° 视场    /    颜色表示脏图与精确三维参考之差，三列共用同一色标    /    数字为双手均图相对 L2",
        fontsize=10,
        color="#415b74",
    )
    for x, title in zip(
        [0.208, 0.515, 0.822], ["高斯窗", "有界窗  ·  6 倍", "有界窗  ·  21.71 倍"]
    ):
        fig.text(x, 0.846, title, fontsize=12, weight="bold", ha="center")
    for i, name in enumerate(["EDA2", "AAVS2"]):
        ar = np.load(root / f"{name}-256.npz")
        y = 0.502 - i * 0.368
        fig.text(
            0.023,
            y + 0.165,
            name,
            rotation=90,
            va="center",
            ha="center",
            color=teal,
            weight="bold",
            fontsize=13,
        )
        exact = ar["exact"][:, :2].mean(1)
        for x, k in zip([0.208, 0.515, 0.822], ["gaussian", "bounded6", "bounded21"]):
            ax = fig.add_axes([x - 0.112, y, 0.224, 0.324])
            diff = ar[k][:, :2].astype(float).mean(1) - exact
            im = paint(
                ax,
                ar,
                1e6 * diff / exact.max(),
                AsinhNorm(10, vmin=-1300, vmax=1300),
                "RdBu_r",
            )
            fig.text(
                x,
                y - 0.017,
                f"{100*np.linalg.norm(diff)/np.linalg.norm(exact):.4f}%",
                fontsize=10.5,
                weight="bold",
                ha="center",
            )
        ar.close()
    bar(
        fig,
        [0.2, 0.064, 0.63, 0.016],
        im,
        [-1000, -100, -10, 0, 10, 100, 1000],
        ["-1000", "-100", "-10", "0", "10", "100", "1000"],
        "残差 / 精确图峰值的百万分之一（反双曲正弦色标）",
    )
    export(fig, out, "residuals")


def cen_a(root, out):
    from wide import off_plane
    from sky import separation
    from matplotlib.colors import Normalize

    d = np.load(root / "AAVS2-55-256.npz")
    raw = d["bounded21"][:, :2].astype(float).mean(1)
    with np.load(root / "AAVS2-solar-model.npz") as a:
        solar = a["bounded21"].astype(float).mean(1)
    use = off_plane(d["lm"], d["gal_b"], d["sun"])
    fig = plt.figure(figsize=(12, 7.2))
    fig.text(0.045, 0.956, "太阳旁瓣如何影响离带最亮点", weight="bold", fontsize=18)
    fig.text(
        0.045,
        0.902,
        "AAVS2    /    55° 视场，北向上、东向左    /    灰色为排除区，白圈为半人马座 A 目录位置，青色十字为搜索区最高峰",
        fontsize=10,
        color="#415b74",
    )
    g = np.sqrt(0.5) / np.sin(np.deg2rad(55))
    for i, (title, v) in enumerate(
        [("原始脏图", raw), ("拟合的太阳响应", solar), ("扣除太阳响应后", raw - solar)]
    ):
        x = 0.182 + 0.316 * i
        a = fig.add_axes([x - 0.138, 0.372, 0.276, 0.46])
        a.add_patch(plt.Circle((0, 0), np.sqrt(0.5), color="#e4ebef", zorder=-1))
        im = paint(
            a,
            d,
            np.where(use, 100 * v / raw.max(), np.nan),
            Normalize(-1.5, 2.5),
            "inferno",
        )
        a.plot(*(d["cen"] * g), marker="o", ms=18, mfc="none", mec="white", mew=1.3)
        if i != 1:
            xy = d["lm"][np.argmax(np.where(use, v, -np.inf))]
            a.plot(*(xy * g), "+", mew=2, ms=11, color="#31ffe7")
            title += f"   {separation(xy,d['cen']):.2f}°"
        a.set_title(title, weight="bold", fontsize=12, pad=7)
    bar(
        fig,
        [0.25, 0.329, 0.50, 0.016],
        im,
        [-1.5, -0.5, 0, 0.5, 1.5, 2.5],
        ["-1.5", "-0.5", "0", "0.5", "1.5", "2.5"],
        "相对原始主峰的百分比  /  三图色标相同",
    )
    sub = read(root, "subtraction.csv")
    a = fig.add_axes([0.083, 0.071, 0.83, 0.136])
    for scale, c, marker, label in [
        ("0.0", rust, "s", "扣除前"),
        ("1.0", teal, "o", "扣除后"),
    ]:
        vals = [
            float(r["offset"])
            for r in sub
            if r["station"] == "AAVS2-tail"
            and r["hand"] == "mean"
            and r["scale"] == scale
        ]
        a.scatter(range(32), vals, s=21, marker=marker, color=c, label=label)
    a.axhline(3, color="#8094a8", ls="--", lw=1)
    a.text(31, 3.7, "3° 门槛", fontsize=8, color="#45566a", ha="right")
    a.set_yscale("log")
    a.set_ylim(0.09, 160)
    a.set_xlim(-0.75, 31.75)
    a.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    a.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
    a.set_ylabel("角距（度）")
    a.set_xlabel("AAVS2 后窗细频道索引")
    a.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    export(fig, out, "cen_a")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    skies(args.root, args.out)
    residuals(args.root, args.out)
    cen_a(args.root, args.out)
