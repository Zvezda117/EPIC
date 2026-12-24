"""Render the four-panel transient comparison and paired LWA1 intervals."""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

INK = "#122f46"
MUTED = "#496578"
TEAL = "#00786f"
RED = "#c74f2b"
BLUE = "#385592"
PALE = "#d7e4e9"
STYLE = {
    "diff_uniform": (TEAL, "o", "-", "等权差分"),
    "diff_fit8": (RED, "s", "--", "八场高通差分"),
    "static_fit8": (BLUE, "D", "-", "八场高通本窗"),
}
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
        "font.size": 10,
        "axes.labelcolor": MUTED,
        "axes.titleweight": "bold",
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "pdf.fonttype": 3,
        "legend.frameon": False,
    }
)


def rows(out, name):
    with (out / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def lag_intervals(out):
    scenarios = rows(out, "lag_scenes")
    comparisons = []
    for sec, refs, number in [(1800, (1800, 120), 3), (3540, (3540, 1800, 120), 4)]:
        draws = np.random.default_rng([9150731, number, 2]).integers(0, 64, (4000, 64))

        def subset(ref, w):
            items = [
                r
                for r in scenarios
                if int(r["second"]) == sec
                and int(r["reference"]) == ref
                and r["weight"] == w
            ]
            assert [int(r["scene"]) for r in items] == list(range(64))
            return np.array(
                [[int(r[k]) for k in ("eligible", "hits", "flag_hits")] for r in items]
            )

        for ref in refs:
            uniform = subset(ref, "uniform")
            fit = subset(ref, "fit8")
            static = subset(0, "fit8")
            for label, a, b in [
                ("uniform-fit8", uniform, fit),
                ("fit8-static_fit8", fit, static),
                ("uniform-static_fit8", uniform, static),
            ]:
                np.testing.assert_array_equal(a[:, 0], b[:, 0])
                for field, ix in [("hits", 1), ("flag_hits", 2)]:
                    delta = a[:, ix] - b[:, ix]
                    scale = a[:, 0]
                    boot = delta[draws].sum(1) / scale[draws].sum(1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    comparisons.append(
                        dict(
                            second=sec,
                            reference=ref,
                            lag_s=sec - ref + 0.5,
                            contrast=label,
                            field=field,
                            eligible=scale.sum(),
                            gain_net=delta.sum(),
                            delta=delta.sum() / scale.sum(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    with (out / "lag_paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparisons)
    return comparisons


def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=12, pad=12)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def curves(ax, summary, gates, key, title, label):
    panel(ax, title)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=PALE, lw=0.8)
    ax.set(
        ylim=(-2, 85), yticks=np.arange(0, 81, 20), xlabel=label, ylabel="匹配率（%）"
    )
    if key == "ref":
        ax.axvspan(50, 75, color="#f9eed9", zorder=-1)
        ax.text(
            62.5,
            78,
            "先后次序改变",
            ha="center",
            va="center",
            fontsize=9,
            color="#785323",
        )
    for method, (color, marker, ls, _) in STYLE.items():
        group = [summary[g, method] for g in gates]
        x = [float(r[key]) * 100 for r in group]
        y = [float(r["recall"]) * 100 for r in group]
        ax.plot(
            x, y, color=color, marker=marker, ms=6, mec="white", mew=0.7, lw=2, ls=ls
        )
        if method == "diff_uniform":
            for xx, yy, row in zip(x, y, group):
                if yy < 2:
                    continue
                ax.annotate(
                    row["hits"],
                    (xx, yy),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    color=TEAL,
                    fontsize=9,
                    weight="bold",
                )
        if method == "static_fit8" and key == "ref":
            ax.annotate(
                "501",
                (100, y[-1]),
                xytext=(-3, 7),
                textcoords="offset points",
                color=BLUE,
                ha="right",
                fontsize=9,
                weight="bold",
            )
        ax.set_xticks(x)


def levels(ax, data):
    panel(ax, "c   差分时等权比八场高通多找回多少个源")
    gates = (1, 2, 3, 0)
    power = (1, 2, 3, 4, 6)
    numbers = np.array(
        [
            [data[g, p, "diff_uniform"] - data[g, p, "diff_fit8"] for p in power]
            for g in gates
        ]
    )
    cmap = LinearSegmentedColormap.from_list(
        "gain", ["#f4f8f9", "#c3e8e4", "#5abbb0", "#087e77", "#01544f"]
    )
    cmap.set_under("#f9d2c7")
    ax.imshow(numbers, vmin=0, vmax=max(1, numbers.max()), cmap=cmap, aspect="auto")
    for (j, k), n in np.ndenumerate(numbers):
        ax.text(
            k,
            j,
            f"{n:+}" if n else "0",
            ha="center",
            va="center",
            weight="bold",
            fontsize=12,
            color="white" if n >= 20 else INK,
        )
    ax.set_xticks(range(5), [f"{p}S" for p in power])
    ax.set_yticks(range(4), ["25%", "50%", "75%", "100%"])
    ax.set_ylabel("前窗无源，本窗已亮比例")
    ax.set_xlabel("源开启时的功率")
    for x in np.arange(0.5, 4):
        ax.axvline(x, color="white", lw=1)
    for y in np.arange(0.5, 3):
        ax.axhline(y, color="white", lw=1)


def reference(ax, paired):
    panel(ax, "d   LWA1 参考图变旧后，高通重新领先")
    pts = sorted(
        [r for r in paired if r["contrast"] == "uniform-fit8" and r["field"] == "hits"],
        key=lambda x: x["lag_s"],
    )
    ax.axvline(0, color="#7e96ab", lw=1.2)
    ax.axhspan(-0.5, 1.5, color="#eef6f8", zorder=-2)
    for j, row in enumerate(pts):
        x, lo, hi = [row[k] * 100 for k in ("delta", "lo", "hi")]
        color = RED if hi < 0 else INK
        ax.errorbar(
            x,
            j,
            xerr=[[x - lo], [hi - x]],
            fmt="o",
            color=color,
            ms=6,
            capsize=3,
            lw=1.6,
        )
        ax.text(
            6,
            j,
            f"{x:+.1f}",
            color=color,
            va="center",
            ha="right",
            fontsize=10,
            weight="bold",
        )
    ax.set(ylim=(4.5, -0.5), xlim=(-19, 7), xticks=[-15, -10, -5, 0, 5])
    ax.set_yticks(
        np.arange(5),
        [
            "11:30  ·  0.5 s",
            "11:59  ·  0.5 s",
            "11:30  ·  28 分",
            "11:59  ·  29 分",
            "11:59  ·  57 分",
        ],
    )
    ax.set_xlabel("等权差分减八场高通差分的匹配率（百分点）")


def run(out):
    data = {
        (int(r["gate"]), r["method"]): r
        for r in rows(out, "summary")
        if r["background"] == "all"
    }
    by_level = {
        (int(r["gate"]), int(r["level"]), r["method"]): int(r["hits"])
        for r in rows(out, "levels")
        if r["background"] == "all"
    }
    paired = lag_intervals(out)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(
        left=0.085, right=0.97, bottom=0.113, top=0.83, wspace=0.32, hspace=0.52
    )
    fig.text(
        0.055, 0.947, "前窗已经亮起时，差分还能找回多少源？", size=19, weight="bold"
    )
    fig.text(
        0.055,
        0.897,
        "每图复核五名。a–c 合计四个实测背景的 1251 个有效注入方向。曲线旁数字为匹配数。",
        fontsize=10,
        color=MUTED,
    )
    handles = [
        Line2D([], [], label=label, color=c, marker=m, ls=ls, lw=2, ms=6)
        for c, m, ls, label in STYLE.values()
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.983),
        columnspacing=1.3,
        handletextpad=0.5,
    )
    curves(
        axes[0, 0],
        data,
        [1, 2, 3, 0],
        "test",
        "a   前窗无源，本窗中途起亮",
        "本窗已亮比例（%）",
    )
    curves(
        axes[0, 1],
        data,
        [0, 4, 5, 6, 7],
        "ref",
        "b   本窗全亮，起亮时间逐渐提前",
        "前窗已亮比例（%）",
    )
    levels(axes[1, 0], by_level)
    reference(axes[1, 1], paired)
    fig.text(
        0.055,
        0.025,
        "b 的最右点为两窗均全亮的无增量对照。d 标出测试窗 UTC 和参考间隔，横线为按场景配对重采样的 95% 分位区间。",
        fontsize=9,
        color=MUTED,
    )
    fig.savefig(
        out / "transients.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(out / "transients.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
