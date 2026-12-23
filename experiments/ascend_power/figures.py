"""Render the 910C measurements, optionally exporting the numerical map cutout."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, Normalize
import numpy as np

INK, STEEL, SEA, FIRE, BLUE = "#172f46", "#546a80", "#008273", "#c45923", "#365ba0"


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def page(title, deck, height):
    fig = plt.figure(figsize=(12.9, height))
    fig.text(0.042, 1 - 0.30 / height, title, fontsize=18, weight="bold", va="top")
    fig.text(0.042, 1 - 0.75 / height, deck, fontsize=10.6, color=STEEL, va="top")
    return fig


def save(fig, out, name):
    for kind in ("png", "pdf"):
        meta = {"Creator": "EPIC 910C"}
        if kind == "pdf":
            meta.update(CreationDate=None)
        fig.savefig(out / f"{name}.{kind}", dpi=160, facecolor="white", metadata=meta)
    plt.close(fig)


def export(root, out):
    from field_kernel import directions

    with (
        np.load(root / "kit/data/tail12.npz") as a,
        np.load(root / "oracle/tail12.npz") as b,
        np.load(root / "matrix/tail12.npz") as m,
    ):
        lm, idx = directions(256, float(a["spacing"]), 55)
        maps = {
            k: (z[k + "_5"] * b["gain_5"]).mean(1)
            for k, z in (("goal", b), ("exact", b), ("first", m), ("second", m))
        }
        np.savez_compressed(out / "tail12.npz", idx=idx, lm=lm, **maps)


def quality(out):
    fig = page(
        "二阶高度校正减小了 AAVS2 的积分后加权误差",
        "2022-11-30   /   后窗 4 092 帧   /   5λ 高通   /   昇腾 910C，矩阵投影   /   双手均图   /   天顶距 ≤ 55°，北向上，东向左",
        8.0,
    )
    rows = [
        r
        for r in records(out / "accuracy.csv")
        if r["sigma"] == "5"
        and r["backend"] == "matrix"
        and r["hand"] == "mean"
        and r["dataset"].startswith("tail")
    ]
    with np.load(out / "tail12.npz") as d:
        y, x = np.divmod(d["idx"], 256)
        ref = d["goal"]
        for j, (k, title) in enumerate(
            [
                ("goal", "第 12 道  ·  同核逐对参考"),
                ("first", "一阶图 − 同核逐对参考"),
                ("second", "二阶图 − 同核逐对参考"),
            ]
        ):
            ax = fig.add_axes([0.058 + 0.311 * j, 0.518, 0.255, 0.323])
            im = np.full((256, 256), np.nan)
            im[y, 256 - x] = (ref if not j else (d[k] - ref) * 1e6) / ref.max()
            q = ax.imshow(
                im,
                origin="lower",
                interpolation="none",
                cmap="magma" if not j else "RdBu_r",
                norm=AsinhNorm(0.05, vmin=-0.23, vmax=1)
                if not j
                else Normalize(-85, 85),
            )
            ax.set(xlim=(36, 220), ylim=(36, 220))
            ax.axis("off")
            ax.set_title(title, pad=7)
            bar = fig.colorbar(
                q,
                ax=ax,
                shrink=0.81,
                pad=0.03,
                aspect=20,
                ticks=[-0.2, 0, 0.1, 0.3, 1] if not j else [-80, -40, 0, 40, 80],
            )
            if not j:
                bar.set_ticklabels(["−0.2", "0", "0.1", "0.3", "1"])
            bar.outline.set_visible(False)
            bar.ax.tick_params(labelsize=9)
    fig.text(
        0.5,
        0.475,
        "参考图按本图峰值归一，采用反双曲正弦色阶。两张残差图共用线性色阶，单位为参考峰值的百万分之一。",
        ha="center",
        color=STEEL,
        fontsize=9.5,
    )
    for i, (metric, label) in enumerate(
        [
            ("same_kernel", "同核逐对参考  ·  隔离加权误差"),
            ("exact", "三维逐对参考  ·  含孔径拟合误差"),
        ]
    ):
        ax = fig.add_axes([0.085 + i * 0.47, 0.113, 0.388, 0.252])
        for k, tag, c in [("first", "一阶", FIRE), ("second", "二阶", SEA)]:
            a = sorted(
                [r for r in rows if r["method"] == k], key=lambda r: r["dataset"]
            )
            assert [r["dataset"] for r in a] == [f"tail{j:02}" for j in range(32)]
            y = 100 * np.array([float(r[metric]) for r in a])
            ax.plot(
                range(32),
                y,
                "o-",
                ms=3.7,
                lw=1.3,
                color=c,
                label=f"{tag}   {np.median(y):.4f}%",
            )
        ax.set(
            xlim=(-0.5, 31.5),
            xticks=[0, 4, 8, 12, 16, 20, 24, 28, 31],
            xlabel="频道编号",
            ylabel="相对 L2  /  %",
        )
        ax.set_title(label, pad=10)
        ax.grid(axis="y")
        ax.legend(
            loc="center",
            ncol=2,
            fontsize=9.5,
            handlelength=1.5,
            facecolor="white",
            framealpha=0.94,
            edgecolor="none",
        )
    fig.text(
        0.5,
        0.018,
        "图例列出 32 道中位数。各道取自同一时间窗，共用天空和校准。",
        ha="center",
        color=STEEL,
        fontsize=9.5,
    )
    save(fig, out, "quality")


def cost(out):
    data = records(out / "timing.csv")
    fig = page(
        "积分长度与输出网格共同决定 910C 上的路径选择",
        "AAVS2   /   首窗第 16 道   /   从主机已校准电压至主机四个实平面   /   每种配置 3 个进程，各随机交错 9 轮   /   毫秒",
        8.2,
    )
    ns = [32, 128, 256, 512, 1024, 2048]
    for i, size in enumerate([256, 512]):
        ax = fig.add_axes([0.08 + 0.47 * i, 0.552, 0.397, 0.259])
        q = {(int(r["n"]), r["method"]): r for r in data if int(r["size"]) == size}
        for mode, tag, c, shape in [
            ("direct", "直接求和", FIRE, "o"),
            ("fx", "FX", INK, "s"),
            ("fft", "ASDSIP", BLUE, "^"),
            ("matrix", "矩阵投影", SEA, "D"),
        ]:
            values = []
            for n in ns:
                r = q[n, mode + "/uniform"]
                if mode == "fx":
                    r = min(r, q[n, "split/uniform"], key=lambda v: float(v["ms"]))
                values.append([float(r[z]) for z in ("ms", "run0", "run1", "run2")])
            y = np.array(values)
            x = np.arange(len(y))
            ax.vlines(x, y.min(1), y.max(1), color=c, lw=3, alpha=0.38)
            ax.plot(x, y[:, 0], marker=shape, color=c, lw=1.75, ms=5, label=tag)
        ax.set_yscale("log")
        ticks = [1, 2, 5, 10, 20] if not i else [2, 5, 10, 20, 50, 100, 200]
        ax.set(
            xticks=x,
            xticklabels=ns,
            yticks=ticks,
            yticklabels=ticks,
            xlim=(-0.16, len(x) - 0.84),
            ylabel="单图耗时  /  ms",
        )
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.set_title(f"等权   /   {size} × {size} 输出", pad=10)
        if not i:
            ax.legend(
                ncol=2, loc="upper left", fontsize=9.4, frameon=False, columnspacing=1
            )
    fig.text(
        0.51,
        0.474,
        "横轴为积分帧数。纵轴采用对数刻度，竖线给出各进程中位数的范围。FX 取两种相关实现中较快者。",
        ha="center",
        fontsize=9.6,
        color=STEEL,
    )
    ax = fig.add_axes([0.082, 0.13, 0.858, 0.24])
    rows = [r for r in records(out / "decoder.csv") if r["order"] == "2"]
    x = np.arange(len(rows))
    for j, (k, tag, c) in enumerate(
        [
            ("full", "完整矩阵", INK),
            ("compact", "循环采样 + CPU 解码", BLUE),
            ("device", "循环采样 + 910C 解码", SEA),
        ]
    ):
        y = [min(float(r[k]), float(r[k + "512"])) for r in rows]
        bars = ax.bar(x + 0.238 * (j - 1), y, width=0.22, color=c, label=tag)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set(
        xticks=x,
        xticklabels=[
            ("首窗" if r["dataset"] == "first" else "后窗第 12 道")
            + "   "
            + r["n"]
            + " 帧"
            for r in rows
        ],
        ylim=(0, 85),
        ylabel="单图耗时  /  ms",
    )
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    ax.set_title(
        "5λ 二阶校正   /   512 × 512 输出   /   每帧每手的电场采样从 16 384 点减至 9 000 点",
        pad=10,
    )
    fig.text(
        0.5,
        0.041,
        "下图取各方法在分块 160、512 中的较快结果。三组均采用相同的加权算法，未包含定相、太阳建模与建表。",
        ha="center",
        fontsize=9.6,
        color=STEEL,
    )
    save(fig, out, "timing")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--font", type=Path)
    a = p.parse_args()
    if a.font:
        fm.fontManager.addfont(a.font)
    font = fm.FontProperties(fname=a.font).get_name() if a.font else "Noto Sans CJK JP"
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", font],
            "text.color": INK,
            "axes.labelcolor": STEEL,
            "axes.edgecolor": "#b5c2ca",
            "xtick.color": STEEL,
            "ytick.color": STEEL,
            "axes.titleweight": "bold",
            "axes.titlesize": 11.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": "#dce5ec",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    if a.root:
        export(a.root, a.out)
    quality(a.out)
    cost(a.out)
