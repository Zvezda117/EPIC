"""Select a cached density path from two measurements. CPU analysis only."""

from pathlib import Path
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
STATIONS = ("AAVS2", "EDA2", "LWA1")
SIZES = (64, 128, 256, 512)
CAL = (32, 1024)
TEST = (64, 128, 192, 256, 384, 512, 768, 1536, 2048)
ACC = (*CAL, 2048)
METHODS = ("dft", "fft", "dense", "lag")
NAMES = dict(dft="直接 DFT", fft="逐帧 FFT", dense="全长插值", lag="差值谱")
# Previous experiment, experiments/lwa_sky/schedule.py, defined this mean-image cut.
LIMIT = 0.001
POLICIES = dict(time=np.inf, accuracy=LIMIT)
INK = "#102f43"
MUTED = "#47667c"
TEAL = "#00796e"
RUST = "#c64924"
BLUE = "#3466b4"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["station"], int(r["size"]), int(r["n"]), r["method"]


def indexed(path, expected):
    rows = read(path)
    bykey = {key(r): r for r in rows}
    if set(bykey) != expected or len(rows) != len(expected):
        raise ValueError(f"{path.name} incomplete or duplicate timings")
    return bykey


def repeats(path, keys, reps, make_key):
    samples = defaultdict(dict)
    for r in read(path):
        k = make_key(r)
        i = int(r["repeat"])
        v = float(r["ms"])
        if i in samples[k] or not (0 < v < np.inf):
            raise ValueError(f"invalid timing {k} repeat {i}")
        samples[k][i] = v
    if set(samples) != keys or any(
        set(vals) != set(range(reps)) for vals in samples.values()
    ):
        raise ValueError(f"unexpected repetition count in {path}")
    return {
        k: np.percentile(list(v.values()), [10, 50, 90]) for k, v in samples.items()
    }


def load(folder):
    meta = json.loads((folder / "device.json").read_text())
    timings = {
        (s, w, n, m)
        for s in STATIONS
        for w in SIZES
        for n in CAL + TEST
        for m in METHODS
    }
    available = {int(r["n"]) for r in read(folder / "accuracy.csv")}
    if not set(CAL) <= available <= set(CAL + TEST):
        raise ValueError("missing calibration accuracy or unknown frame count")
    errors = {k for k in timings if k[2] in available}
    d = indexed(folder / "density.csv", timings)
    a = indexed(folder / "accuracy.csv", errors)
    actual = repeats(folder / "repetitions.csv", timings, meta["repeats"], key)
    for k, r in d.items():
        np.testing.assert_allclose(
            [float(r[j]) for j in ("p10", "ms", "p90")], actual[k], rtol=1e-10
        )
    for k, r in a.items():
        if not all(
            0 <= float(r[f]) < np.inf
            for f in ("mean_error", "worst", "vs_dense", "same_kernel")
            if f in r
        ):
            raise ValueError(f"invalid accuracy metrics at {k}")
    raw = read(folder / "reuse.csv")
    u = {(r["station"], int(r["n"])): r for r in raw}
    if len(u) != len(raw) or set(u) != {(s, n) for s in STATIONS for n in ACC}:
        raise ValueError("incomplete reuse.csv")
    for (s, n), r in u.items():
        if (
            not 0 < float(r["combined_ms"]) < np.inf
            or not 0 <= float(r.get("combined_error", 0)) < np.inf
        ):
            raise ValueError("invalid combined readout")
        for m in ("lag", "dense"):
            total = sum(float(d[s, w, n, m]["ms"]) for w in SIZES)
            np.testing.assert_allclose(float(r[f"sum_{m}_ms"]), total, rtol=1e-10)
    extra = folder / "reuse_samples.csv"
    if extra.exists():
        runs = repeats(
            extra, set(u), meta["repeats"], lambda r: (r["station"], int(r["n"]))
        )
        for k, r in u.items():
            np.testing.assert_allclose(float(r["combined_ms"]), runs[k][1], rtol=1e-10)
    return meta, d, a, u


def ms(d, s, w, n, m):
    return float(d[s, w, n, m]["ms"])


def fit(d, s, w, m):
    x, y = CAL
    lo, hi = ms(d, s, w, x, m), ms(d, s, w, y, m)
    slope = (hi - lo) / (y - x)
    return lo - x * slope, slope


def cross(d, s, w):
    a, b = fit(d, s, w, "dft")
    c, e = fit(d, s, w, "lag")
    return (c - a) / (b - e) if b != e else np.nan


def error_bound(a, s, w, m):
    return max(float(a[s, w, n, m]["mean_error"]) for n in CAL)


def allowed(a, s, w, policy):
    return [m for m in METHODS if error_bound(a, s, w, m) <= POLICIES[policy]]


def decide(d, a):
    rows = []
    for s in STATIONS:
        for w in SIZES:
            fits = {m: fit(d, s, w, m) for m in METHODS}
            for n in TEST:
                pred = {m: base + rate * n for m, (base, rate) in fits.items()}
                for policy, limit in POLICIES.items():
                    pool = allowed(a, s, w, policy)
                    selected = min(pool, key=pred.get)
                    audited = (s, w, n, METHODS[0]) in a
                    actual_pool = (
                        [
                            m
                            for m in METHODS
                            if float(a[s, w, n, m]["mean_error"]) <= limit
                        ]
                        if audited
                        else pool
                    )
                    oracle = min(actual_pool, key=lambda m: ms(d, s, w, n, m))
                    chosen = ms(d, s, w, n, selected)
                    best = ms(d, s, w, n, oracle)
                    measured = a.get((s, w, n, selected))
                    rows.append(
                        dict(
                            station=s,
                            size=w,
                            n=n,
                            policy=policy,
                            limit=limit if np.isfinite(limit) else "",
                            eligible="|".join(pool),
                            oracle_scope=(
                                "unrestricted"
                                if policy == "time"
                                else "observed" if audited else "calibration"
                            ),
                            choice=selected,
                            fastest=oracle,
                            hit=int(selected == oracle),
                            predicted_ms=pred[selected],
                            ms=chosen,
                            best_ms=best,
                            ratio=chosen / best,
                            cal_max_mean_error=error_bound(a, s, w, selected),
                            observed_mean_error=(
                                measured["mean_error"] if measured else ""
                            ),
                            observed_worst=measured["worst"] if measured else "",
                            meets_0p1pct=(
                                int(float(measured["mean_error"]) <= LIMIT)
                                if measured
                                else ""
                            ),
                            dft_lag_cross_frames=(
                                cross(d, s, w) if cross(d, s, w) > 0 else ""
                            ),
                            **{m + "_pred_ms": pred[m] for m in METHODS},
                            **{m + "_ms": ms(d, s, w, n, m) for m in METHODS},
                        )
                    )
    return rows


def reuse_gain(d, a, u, s, n):
    """A strict reference: choose the fastest allowed method for every size."""
    total = sum(
        min(
            ms(d, s, w, n, m)
            for m in METHODS
            if (
                float(a[s, w, n, m]["mean_error"]) <= LIMIT
                if (s, w, n, m) in a
                else m in allowed(a, s, w, "accuracy")
            )
        )
        for w in SIZES
    )
    return total / float(u[s, n]["combined_ms"])


def figure(meta, d, a, u, rows, pdf, png):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import NullLocator

    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "font.size": 10,
            "pdf.fonttype": 3,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#bed0d9",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    fig = plt.figure(figsize=(13.4, 8.1), facecolor="white")
    fig.text(
        0.045, 0.944, "输出网格与积分长度如何影响成像时延", fontsize=19, weight="bold"
    )
    fig.text(
        0.046,
        0.898,
        f"{meta['gpu'].replace('NVIDIA GeForce ','')}    /    每点 {meta['repeats']} 次主机往返计时取中位数    ·    纵轴大于 1 时，积分后从差值谱出图更快",
        color=MUTED,
        fontsize=10.7,
    )
    pick = [x for x in rows if x["policy"] == "accuracy"]
    fig.text(
        0.955,
        0.942,
        f"{sum(x['hit'] for x in pick)} / {len(pick)}",
        ha="right",
        color=TEAL,
        fontsize=19,
        weight="bold",
    )
    fig.text(0.955, 0.899, "受精度约束时选中最快方法", ha="right", color=MUTED)
    ns = sorted(CAL + TEST)
    ticks = [32, 64, 128, 256, 512, 1024, 2048]
    colors = [RUST, "#8667af", BLUE, TEAL]
    for i, s in enumerate(STATIONS):
        ax = fig.add_axes([0.073 + i * 0.308, 0.479, 0.267, 0.306])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set(xlim=(27, 2470), ylim=(0.245, 11))
        ax.axhspan(1, 12, color="#f0f8f7")
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.55, color="#cfdee4")
        ax.axhline(1, color=MUTED, lw=0.9)
        for n in CAL:
            ax.axvline(n, color="#a3b6c0", lw=0.75, ls=":")
        for j, w in enumerate(SIZES):
            speed = [ms(d, s, w, n, "dft") / ms(d, s, w, n, "lag") for n in ns]
            ax.plot(
                ns,
                speed,
                color=colors[j],
                lw=1.7,
                marker="o",
                markersize=3.6,
                label=f"{w}²",
            )
            ax.scatter(
                CAL,
                [speed[ns.index(n)] for n in CAL],
                marker="s",
                edgecolors=colors[j],
                facecolors="white",
                s=26,
                zorder=3,
                linewidths=1.3,
            )
        ax.set_xticks(ticks, labels=[str(n) for n in ticks])
        ax.set_yticks(
            [0.25, 0.5, 1, 2, 4, 8],
            labels=["0.25", "0.5", "1", "2", "4", "8"] if not i else [""] * 6,
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=0, pad=6, labelsize=9.0)
        ax.set_title(
            s + ("   /   70°" if s == "LWA1" else "   /   55°"),
            loc="left",
            fontsize=12,
            pad=10,
        )
        if i == 0:
            ax.set_ylabel("直接 DFT 时延  /  差值谱时延", labelpad=7)
        if i == 1:
            ax.set_xlabel("积分帧数", labelpad=6)
        if i == 2:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.441, 0.851),
        columnspacing=2,
        handlelength=2,
        fontsize=10,
    )
    fig.text(
        0.95, 0.846, "□  标定点      ●  验证点", ha="right", fontsize=9.8, color=MUTED
    )

    def table(rect, label, headers, cells, accent, kind):
        ax = fig.add_axes(rect)
        ax.set_axis_off()
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.text(0, 0.955, label, fontsize=12, weight="bold", va="center")
        left = 0.17
        width = (1 - left) / len(headers)
        for i, h in enumerate(headers):
            ax.text(
                left + width * (i + 0.5),
                0.747,
                h,
                ha="center",
                color=MUTED,
                va="center",
            )
        for j, s in enumerate(STATIONS):
            top = 0.658 - 0.205 * j
            ax.text(0, top - 0.094, s, va="center", fontsize=10.4, weight="bold")
            for i, value in enumerate(cells[j]):
                start = left + width * i
                color = accent if kind == "reuse" or i == 3 else BLUE
                if kind == "time" and s == "LWA1" and i == 1:
                    color = RUST
                maximum = 3.2 if kind == "reuse" else 80
                ax.add_patch(
                    Rectangle(
                        (start, top - 0.188),
                        width * 0.96,
                        0.184,
                        fc="#f3f6f8",
                        ec="none",
                    )
                )
                ax.add_patch(
                    Rectangle(
                        (start, top - 0.188),
                        width * 0.96 * min(value / maximum, 1),
                        0.184,
                        fc=color,
                        alpha=0.14,
                        ec="none",
                    )
                )
                text = f"{value:.2f}" + ("×" if kind == "reuse" else "")
                if kind == "time" and s == "LWA1" and i == 1:
                    text += "*"
                ax.text(
                    start + 0.48 * width,
                    top - 0.094,
                    text,
                    ha="center",
                    va="center",
                    fontsize=10.7,
                    weight="bold" if color != BLUE else "normal",
                    color=color if color != BLUE else INK,
                )

    times = [[ms(d, s, 512, 2048, m) for m in METHODS] for s in STATIONS]
    gains = [[reuse_gain(d, a, u, s, n) for n in ACC] for s in STATIONS]
    table(
        [0.046, 0.092, 0.486, 0.267],
        "单张 512² 图，2048 帧时延  /  ms",
        ["直接 DFT", "逐帧 FFT", "全长插值", "差值谱"],
        times,
        TEAL,
        "time",
    )
    table(
        [0.577, 0.092, 0.379, 0.267],
        "复用一次积分生成四张图的加速比",
        [f"{n} 帧" for n in ACC],
        gains,
        TEAL,
        "reuse",
    )
    fig.text(
        0.046,
        0.048,
        "* LWA1 逐帧 FFT 采用水平坐标，均图误差超过 0.1%。",
        fontsize=9.4,
        color=MUTED,
    )
    fig.text(
        0.577,
        0.048,
        "基准为各尺寸按精度筛选后实测最快时延之和。",
        fontsize=9.4,
        color=MUTED,
    )
    for path in (pdf, png):
        fig.savefig(
            path, dpi=165, facecolor="white", metadata={"Creator": "EPIC research"}
        )
    plt.close(fig)


def span(values, precision=2):
    vals = list(values)
    lo, hi = min(vals), max(vals)
    return f"{lo:.{precision}f}–{hi:.{precision}f}"


def report(meta, d, a, u, rows, folder):
    lines = []
    put = lines.append
    eligible = [x for x in rows if x["policy"] == "accuracy"]
    wins = sum(x["hit"] for x in eligible)
    maxcost = max(x["ratio"] for x in eligible)
    extent = span(
        ms(d, s, 512, 2048, "dft") / ms(d, s, 512, 2048, "lag") for s in STATIONS
    )
    put("# 单次积分的出图密度与路径选择")
    loss = f"，最大时延损失为 {(maxcost-1)*100:.2f}%" if wins < len(eligible) else ""
    put(
        f"**每站、每个输出尺寸只用 32 和 1024 帧两次标定。按 0.1% 均图误差筛选后，{len(eligible)} 个留出组合有 {wins} 个选到最快方法{loss}。** 在 512²、2048 帧下，从差值谱出图相对直接 DFT 的加速比为 {extent} 倍。增加输出采样点只改变图像采样密度，阵列的物理分辨率保持不变。"
    )
    put(
        "[中文图 PDF](results/density.pdf) · [试验方案](PROTOCOL.md) · [全部决策](results/selector.csv) · [复算脚本](selector.py)"
    )
    put("## 计时和精度口径")
    put(
        f"采用 {meta['gpu']}，CUDA {meta['cuda']}，PyTorch {meta['torch']}，禁用 TF32。AAVS2 与 EDA2 的天顶距上限为 55°，LWA1 为 70°。输入是主机上已经定相的电压。单次时延从输入检查、传输、设备计算到图像返回主机，包含同步。每个组合先热身两次，再随机交错测量 {meta['repeats']} 轮，取中位数。读盘、通道化、定相与算子构建不计入单次时延。"
    )
    put(
        """| 路径 | 电场和积分 | 输出 |
|---|---|---|
| @dft@ 直接 DFT | 逐帧按三维坐标对目标方向求和 | 直接在输出像素积分 |
| @fft@ 逐帧 FFT | 每帧在所需尺寸上做空间 FFT | 三站都使用水平坐标，LWA1 保留高度项但未旋转阵面 |
| @dense@ 全长插值 | 逐帧在 128² 网格积分 | 对每个方向做两轴全长插值，再消去自项 |
| @lag@ 差值谱 | 逐帧在 128² 网格积分，功率谱上一次性扣除 9×9 自项系数 | 规则方向用谱折叠或补零，LWA1 用 384² 中间网格和每轴 12 点插值 |"""
    )
    put(
        "@dense@ 和 @lag@ 为 LWA1 旋转到阵面坐标并拟合剩余高度。误差均对同一电压得到的 FP64 三维波束计算。均图取 (XX+YY)/2 的相对 L2，四平面列为 XX、YY、ReXY、ImXY 各自相对 L2 的最大值。"
    )
    sizes = sorted({k[2] for k in a})
    update = all("same_kernel" in row for row in a.values())
    if update:
        put(
            "另以每种方法各自的定相、方向和孔径核计算 FP64 结果来衡量实现误差，@dft@ 用精确场。@vs_dense@ 单列与旧版全长插值结果相比的四平面最大相对差。所有路径在计时内检查输出有限性。"
        )
    else:
        put(
            "本版 @vs_dense@ 的参考是旧版 CUDA 全长插值，不能据此单独估计相对同核 FP64 的实现误差。@dft@ 与 @fft@ 在计时内多做一次输出有限性检查，@lag@ 与 @dense@ 仅在计时后检查。"
        )
    put(
        "精度测量的积分帧数为 "
        + "、".join(map(str, sizes))
        + "。下表跨这些帧长和全部输出尺寸汇总。"
    )
    tab = [
        "| 站点 | 方法 | 均图误差范围 | 四平面最大误差 | 同核 FP64 最大差 |",
        "|---|---|---:|---:|---:|",
    ]
    for s in STATIONS:
        for m in METHODS:
            rr = [
                r for (name, _, _, method), r in a.items() if s == name and method == m
            ]
            column = lambda k: [float(r[k]) for r in rr]
            mn = column("mean_error")
            same = f"{max(column('same_kernel')):.2e}" if update else "未测"
            tab.append(
                f"| {s} | {NAMES[m]} | {min(mn):.3%}–{max(mn):.3%} | {max(column('worst')):.3%} | {same} |"
                if m != "dft"
                else f"| {s} | {NAMES[m]} | {min(mn):.2e}–{max(mn):.2e} | {max(column('worst')):.2e} | {same} |"
            )
    put("\n".join(tab))
    diff = max(float(r["vs_dense"]) for k, r in a.items() if k[3] == "lag")
    put(
        f"相对旧版全长插值，差值谱的四平面最大相对差为 {diff:.3g}。LWA1 水平 FFT 的主要偏差来自当前近似核在未旋转阵面上拟合三维相位的误差。[阵面旋转对照](../lwa_sky/README.md)给出了几何解释。[精度明细](results/accuracy.csv)"
    )
    put("## 两点选路")
    put(
        "每个站点、输出尺寸和方法独立拟合 $t(n)=t_{32}+(t_{1024}-t_{32})(n-32)/992$，$t$ 为实测中位时延。64、128、192、256、384、512、768 帧属于插值，1536、2048 帧属于外推。无限制策略从全部四法中选预测时延最小者。精度策略要求两个标定点的均图误差均不超过 0.1%，沿用[上轮阈值](../lwa_sky/schedule.py)，仅在合格方法中比较预测时延。四平面误差单列，不参与筛选。"
    )
    drop = [
        (s, w, m)
        for s in STATIONS
        for w in SIZES
        for m in METHODS
        if error_bound(a, s, w, m) > LIMIT
    ]
    groups = defaultdict(list)
    for s, w, m in drop:
        groups[s, m].append(w)
    exclusions = "、".join(
        f"{s} {NAMES[m]}（{'、'.join(str(x)+'²' for x in ws)}）"
        for (s, m), ws in groups.items()
    )
    put(
        "两个标定点排除的路径为 "
        + (exclusions or "无")
        + "。对照最优值取各留出点满足相应条件的最短实测中位时延。精度策略在选择时只看标定误差，对照时使用该点实测误差。"
        + (
            "没有实测精度的帧长，比较范围限定为标定时合格的路径。"
            if len(sizes) < len(CAL + TEST)
            else ""
        )
    )
    # The efficiency loss compares the selected time with the allowed oracle, not with the global minimum.
    tab = [
        "| 策略 | 范围 | 选中最快 | 额外总时延 | 最大单点多耗时 | 实测满足 0.1% 的点 / 已测点 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for limit, policy in [("time", "无限制"), ("accuracy", "限制均图误差")]:
        for name in (*STATIONS, "合计"):
            sub = [
                r
                for r in rows
                if r["policy"] == limit and (name == "合计" or r["station"] == name)
            ]
            known = [r["meets_0p1pct"] for r in sub if r["meets_0p1pct"] != ""]
            cost = sum(x["ms"] for x in sub) / sum(x["best_ms"] for x in sub) - 1
            tab.append(
                f"| {policy} | {name} | {sum(x['hit'] for x in sub)}/{len(sub)} | {cost:.3%} | {max(x['ratio'] for x in sub)-1:.3%} | {sum(known)}/{len(known)} |"
            )
    put("\n".join(tab))
    alone = [r for r in rows if r["policy"] == "time"]
    changed = sum(
        x["choice"] != y["choice"] for x, y in zip(alone, eligible, strict=True)
    )
    observed = sum(x["observed_mean_error"] != "" for x in eligible)
    difference = (
        f"两种策略在 {changed} 个组合上选择了不同路径。"
        if changed
        else "两种策略在全部留出点选择了相同路径。"
    )
    coverage = (
        f"{observed}/{len(eligible)} 个留出组合有对应的精度实测值。选择表中的空白误差表示该帧长没有测量。"
        if observed < len(eligible)
        else "全部留出点均另测了精度。"
    )
    put(
        difference
        + "“额外总时延”为所选路径时延之和除以对照最优时延之和再减一。"
        + coverage
    )
    tab = [
        "| 输出 | 有效像素 | 三站各 9 个留出点的选择次数，按精度筛选 | 实测最快吻合数 |",
        "|---|---:|---|---:|",
    ]
    for w in SIZES:
        part = [r for r in eligible if r["size"] == w]
        counts = {m: sum(r["choice"] == m for r in part) for m in METHODS}
        text = "、".join(f"{NAMES[m]} {k}" for m, k in counts.items() if k)
        pixels = d[STATIONS[0], w, CAL[0], "dft"]["pixels"]
        tab.append(
            f"| {w}² | {pixels} | {text} | {sum(r['hit'] for r in part)}/{len(part)} |"
        )
    put("\n".join(tab))
    crossings = [f"{s} {cross(d,s,256):.1f}" for s in STATIONS]
    prefix = (
        "256² 时，直接 DFT 与差值谱的两条拟合线相交于 "
        + "、".join(crossings)
        + " 帧。交点取自两点线性近似，实际决策会同时比较其余两种方法。"
    )
    if all(
        ms(d, s, 256, 32, "dft") < ms(d, s, 256, 32, "lag")
        and ms(d, s, 256, 64, "dft") > ms(d, s, 256, 64, "lag")
        for s in STATIONS
    ):
        prefix += "三站实测均在 32 帧时直接 DFT 更快，在 64 帧时差值谱更快。"
    put(prefix)
    miss = max(eligible, key=lambda r: r["ratio"])
    if not miss["hit"]:
        s, w, n = miss["station"], miss["size"], miss["n"]

        def point(k):
            m = miss[k]
            t = d[s, w, n, m]
            return f"{NAMES[m]} {float(t['ms']):.3f} ms（P10–P90 为 {float(t['p10']):.3f}–{float(t['p90']):.3f} ms）"

        put(
            f"精度策略多耗时最大的组合是 {s}、{w}²、{n} 帧。模型选择{point('choice')}，实测最快为{point('fastest')}。分位数来自同一批计时重复。"
        )
    put("## 四图复用与存储")
    put(
        "从同一次差值谱积分依次读出 64²、128²、256² 和 512²。三个加速比分别用四个尺寸独立运行的最快合格路径、四次独立差值谱和四次全长插值的中位时延之和除以合并计时中位数。"
    )
    tab = [
        "| 站点 | 帧数 | 合并时延 ms | 对各尺寸最快 | 对独立差值谱 | 对全长插值 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in STATIONS:
        for n in ACC:
            r = u[s, n]
            t = float(r["combined_ms"])
            tab.append(
                f"| {s} | {n} | {t:.3f} | {reuse_gain(d,a,u,s,n):.2f}× | {float(r['sum_lag_ms'])/t:.2f}× | {float(r['sum_dense_ms'])/t:.2f}× |"
            )
    put("\n".join(tab))
    if all("combined_error" in r for r in u.values()):
        e = max(float(r["combined_error"]) for r in u.values())
        put(
            f"合并出图与同一差值谱算子分别积分四次相比，四平面和四个尺寸中的最大相对 L2 差为 {e:.3g}。[复用重复时延](results/reuse_samples.csv)"
        )
    else:
        put("本版合并计时只有中位数，未另记合并与独立出图的数值差。")
    tab = [
        "| 512²、2048 帧，跨三站 | 构建 ms | 常驻 MiB | 临时峰值 MiB | 主机往返 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in METHODS:
        vals = [
            span(float(d[s, 512, 2048, m][k]) for s in STATIONS)
            for k in ("build_ms", "persistent_mib", "scratch_mib", "ms")
        ]
        tab.append("| " + NAMES[m] + " | " + " | ".join(vals) + " |")
    put("\n".join(tab))
    put(
        "构建时间为本轮算子初始化的单次观测，未计入先前完成的定相、阵面旋转和孔径核求解。显存列为 PyTorch 已分配张量的增量，临时峰值取两次热身期间的额外分配。合并时延是独立测量，不能将显存列简单相加当成合并峰值。"
    )
    put(
        "[设备](results/device.json) · [重复计时](results/repetitions.csv) · [各尺寸时延和存储](results/density.csv) · [四图复用](results/reuse.csv)"
    )
    put(
        "从仓库根执行 @python experiments/power_domain/selector.py@，读取已有 CSV，重算两种策略、本文和图件，无需 GPU。"
    )
    (folder.parent / "DENSITY.md").write_text(
        ("\n\n".join(lines) + "\n").replace("@", chr(96)), encoding="utf-8"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--png",
        type=Path,
        default=HERE.parents[2] / "epic-data/power-domain/density.png",
    )
    args = ap.parse_args()
    folder = HERE / "results"
    meta, d, a, u = load(folder)
    rows = decide(d, a)
    with (folder / "selector.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report(meta, d, a, u, rows, folder)
    args.png.parent.mkdir(parents=True, exist_ok=True)
    figure(meta, d, a, u, rows, folder / "density.pdf", args.png)
    for policy in POLICIES:
        group = [x for x in rows if x["policy"] == policy]
        print(
            policy,
            sum(x["hit"] for x in group),
            "/",
            len(group),
            "max ratio",
            max(x["ratio"] for x in group),
        )


if __name__ == "__main__":
    main()
