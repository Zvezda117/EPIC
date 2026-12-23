"""Make the paper figures directly from the recorded sky and paired tables."""

from pathlib import Path
import argparse, sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lwa_sky"))
from plates import (
    plt,
    ink,
    muted,
    teal,
    blue,
    rust,
    gold,
    title,
    finish,
    panel,
    bar,
    mark,
    table,
    Normalize,
    AsinhNorm,
)
from north import save_csv
from matplotlib.colors import ListedColormap


def axis(ax):
    ax.grid(axis="y", lw=0.6, alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def window(out):
    d = np.load(out / "tail-12.npz")
    fig = plt.figure(figsize=(12.8, 8.4))
    title(
        fig,
        "同一份功率积分，怎样保住半人马座 A",
        "AAVS2 后窗第 12 道（从 0 编号）  ·  XX  ·  太阳已扣除  ·  北向上，东向左  ·  圈为星表位置，黄色叉号为最高峰，数字为偏离角",
    )
    for i, (k, label) in enumerate(
        zip(
            ["uniform", "physical", "plain", "comp"],
            ["等权", "5λ 物理基线参考", "直接在网格上加权", "校正公共窗后加权"],
        )
    ):
        p = d[k][:, 0] * 100
        ax = fig.add_axes([0.026 + 0.244 * i, 0.522, 0.226, 0.316])
        im = panel(ax, p, d["idx"], 55, AsinhNorm(0.12, vmin=-0.65, vmax=2))
        a = d["eligible"]
        b = d["lm"][a][p[a].argmax()]
        mark(ax, d["cen"], size=14)
        ax.plot(-b[0], b[1], "x", c=ink, ms=8, mew=3)
        ax.plot(-b[0], b[1], "x", c=gold, ms=7, mew=1.7)
        from sky import separation

        off = separation(b, d["cen"])
        ax.text(
            0.04,
            0.05,
            f"{off:.1f}°",
            transform=ax.transAxes,
            fontsize=10,
            c=teal if off < 3 else rust,
            weight="bold",
        )
        ax.set_title(label, pad=3, fontsize=11)
    bar(
        fig,
        im,
        [-0.6, -0.2, 0, 0.2, 0.5, 1, 2],
        "相对功率  /  %　（按全阵太阳交叉功率标度）",
        (0.275, 0.491, 0.45, 0.015),
    )
    ax = fig.add_axes([0.085, 0.109, 0.387, 0.247])
    axis(ax)
    names = ["EDA2", "AAVS2", "AAVS2-tail", "EDA2-23"]
    labels = ["EDA2 · 19", "AAVS2 · 首", "AAVS2 · 后", "EDA2 · 23"]
    r = table(out / "reweight.csv")
    h = table(out / "height.csv")
    for i, (key, metric, color, label) in enumerate(
        [
            ("plain", "all", rust, "直接"),
            ("comp", "all", blue, "窗校正"),
            ("height", "after", teal, "窗与高度校正"),
        ]
    ):
        y = [
            100
            * np.median(
                [
                    float(t[metric])
                    for t in (h if key == "height" else r)
                    if t["station"] == st
                    and t.get("mode", key) == key
                    and t["hand"] == "mean"
                    and float(t["sigma"]) == 5
                ]
            )
            for st in names
        ]
        ax.bar(np.arange(4) + 0.235 * (i - 1), y, 0.21, color=color, label=label)
    ax.set(
        yscale="log",
        ylim=(0.005, 100),
        ylabel="全图相对 L2  /  %",
        xticks=range(4),
        xticklabels=labels,
    )
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.set_title("相对同核物理权重的双手均图误差", fontsize=11, pad=23)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.998), ncol=3, fontsize=8.5)
    ax = fig.add_axes([0.575, 0.109, 0.378, 0.247])
    axis(ax)
    for k, c, label in [("uniform", blue, "等权"), ("gauss5", teal, "5λ 高通")]:
        rr = [t for t in table(out / "replay_summary.csv") if t["mode"] == k]
        a = np.array([float(t["level"]) for t in rr]) * 100
        ax.plot(a, [int(t["lag"]) for t in rr], c=c, label=label, lw=2)
        ax.scatter(
            a,
            [int(t["ref"]) for t in rr],
            facecolor="white",
            s=32,
            edgecolor=c,
            lw=1.3,
            zorder=4,
        )
    ax.set(ylim=(-8, 265), xlabel="注入功率占太阳的比例  /  %", ylabel="找回数  /  256")
    ax.set_xticks(
        [0.3, 0.5, 0.6, 0.75, 1, 1.25], ["0.3", "0.5", "0.6", "0.75", "1", "1.25"]
    )
    ax.set_yticks([0, 64, 128, 192, 256])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.998), fontsize=8.5, ncol=2)
    ax.set_title("AAVS2 实测电压叠加随机点源", fontsize=11, pad=23)
    fig.text(
        0.04,
        0.021,
        "左  ·  后窗取 32 道中位数，其他各一幅。    右  ·  圆点为逐基线物理参考，实线为积分后窗校正，七档中只有 0.5% 档差一个位置。",
        fontsize=9,
        color=muted,
    )
    finish(fig, out, "window")


def threshold(a, y, level):
    i = np.flatnonzero(y >= level)[0]
    if i == 0:
        raise ValueError("insufficient low end")
    return np.exp(np.interp(level, y[i - 1 : i + 1], np.log(a[i - 1 : i + 1])))


def transfer(out):
    curves = table(out / "fine/transfer.csv")
    snaps = ["EDA2-19", "AAVS2-22", "EDA2-23"]
    fig = plt.figure(figsize=(12.8, 7.85))
    title(
        fig,
        "找回一半点源需要多强的信号",
        "上排为离带单源的条件均值注入，最高峰距真位置小于 3° 即为找回　 ·　 下排为保留银道的五源电压注入，每幅图复核五个候选",
    )
    labels = ["等权", "跨象限", "5λ 全秩", "5λ 四场", "5λ 八场"]
    keys = ["uniform", "quadrants", "gauss5", "gauss5_z4", "gauss5_z8"]
    colors = [blue, "#9669a1", teal, rust, "#b47b14"]
    results = []
    for i, (st, xlim, ticks) in enumerate(
        zip(
            snaps,
            [(1.7, 10), (0.22, 2), (0.055, 1.9)],
            [
                [2, 3, 4, 5, 7, 10],
                [0.25, 0.4, 0.6, 1, 1.5, 2],
                [0.06, 0.1, 0.2, 0.4, 0.8, 1.6],
            ],
        )
    ):
        ax = fig.add_axes([0.075 + 0.311 * i, 0.551, 0.268, 0.25])
        axis(ax)
        for k in dict.fromkeys(x["mode"] for x in curves):
            rr = [
                t
                for t in curves
                if t["station"] == st and t["mode"] == k and float(t["level"]) > 0
            ]
            a, y, p = np.array(
                [[float(t[j]) for t in rr] for j in ["level", "rate", "pred"]]
            )
            results.append(
                dict(
                    station=st,
                    mode=k,
                    valid=rr[0]["valid"],
                    f50=threshold(a, y, 0.5),
                    f90=threshold(a, y, 0.9),
                    pred50=threshold(a, p, 0.5),
                    pred90=threshold(a, p, 0.9),
                    mae=np.abs(y - p).mean(),
                )
            )
            if k not in keys:
                continue
            j = keys.index(k)
            ax.semilogx(
                a * 100,
                y * 100,
                lw=2.1 if j < 3 else 1.6,
                c=colors[j],
                ls=["-", "-", "-", "--", ":"][j],
                label=labels[j],
            )
        ax.set(xlim=xlim, ylim=(-3, 103), xlabel="注入功率占太阳的比例  /  %")
        ax.tick_params(which="minor", bottom=False, labelbottom=False)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.axhline(50, c=muted, lw=0.6, ls="--")
        if i == 0:
            ax.set_ylabel("找回率  /  %")
        ax.set_title(f'{st}     ·     {rr[0]["valid"]} 个位置', fontsize=11)
    save_csv(out / "thresholds.csv", results)
    fig.legend(
        *ax.get_legend_handles_labels(),
        bbox_to_anchor=(0.5, 0.477),
        loc="upper center",
        ncol=5,
        fontsize=10,
    )
    sub = table(HERE.parent / "catalog_search/results/gaussian_summary.csv")
    sts = list(dict.fromkeys(x["snapshot"] for x in sub))
    tt = fig.add_axes([0.065, 0.082, 0.895, 0.263])
    tt.axis("off")
    names = ["EDA2", "AAVS2", "LWA1　11:02", "LWA1　11:30", "LWA1　11:59", "合计"]
    counts = []
    for st in sts:
        a = [
            x
            for x in sub
            if x["snapshot"] == st and x["score"] == "local" and x["k"] == "5"
        ]
        assert [x["weight"] for x in a] == ["full", "quadrant", *keys[2:]]
        counts.append([int(a[0]["eligible"]), *[int(x["recovered"]) for x in a]])
    counts = np.vstack([counts, np.sum(counts, 0)])
    for j, s in enumerate(["实测背景", "有效源", *labels]):
        tt.text(
            (j + 0.5) / 7,
            1.065,
            s,
            ha="center",
            fontsize=10,
            weight="bold",
            color=muted if j < 2 else colors[j - 2],
        )
    for i, (label, row) in enumerate(zip(names, counts)):
        for j, s in enumerate([label, *row]):
            x, y = j / 7, 1 - (i + 1) / 6
            best = j >= 2 and s == max(row[1:])
            tt.add_patch(
                plt.Rectangle(
                    (x + 0.002, y + 0.006),
                    1 / 7 - 0.004,
                    1 / 6 - 0.012,
                    color=teal if best else "#e1edef" if i == 5 else "#f0f5f7",
                    lw=0,
                )
            )
            tt.text(
                x + 0.5 / 7,
                y + 0.5 / 6,
                str(s),
                ha="center",
                va="center",
                fontsize=10,
                weight="bold" if best or i == 5 else "normal",
                color="white" if best else ink,
            )
    fig.text(
        0.062,
        0.026,
        "每个背景 64 个场景，以局部中位数和中位绝对偏差标准化。表内为命中数，匹配半径 1.5°。五种权重共同排除 45 个原峰重合位置。",
        color=muted,
        fontsize=9,
    )
    finish(fig, out, "recovery")


def compute(out):
    timings = table(out / "fx_trial.csv")
    samples = table(out / "fx_times.csv")
    groups = {}
    for a in samples:
        key = tuple(a[k] for k in ("station", "size", "n", "job", "method"))
        groups.setdefault(key, []).append(float(a["ms"]))
    for a in timings:
        for k in ("lag", "dft", "fx"):
            if not a[k + "_ms"]:
                continue
            v = groups[tuple(a[j] for j in ("station", "size", "n", "job")) + (k,)]
            assert len(v) == 9 and abs(np.median(v) - float(a[k + "_ms"])) < 1e-8
    data = {
        (a["station"], int(a["size"]), int(a["n"])): a
        for a in timings
        if a["job"] == "one"
    }
    methods = ["dft", "lag", "fx"]

    def cost(key, k):
        return float(data[key][k + "_ms"])

    rows = []
    for key, a in data.items():
        st, w, n = key
        ms = [cost(key, k) for k in methods]
        win = np.argmin(ms)
        guess = np.argmin(
            [
                (cost((st, w, 1024), k) - cost((st, w, 32), k)) * (n - 32) / 992
                + cost((st, w, 32), k)
                for k in methods
            ]
        )
        if n in [32, 1024]:
            continue
        rows.append(
            dict(
                station=st,
                size=w,
                n=n,
                pick=methods[guess],
                best=methods[win],
                overhead=ms[guess] / ms[win] - 1,
            )
        )
    save_csv(out / "fx_selector.csv", rows)
    print(
        "3-way selected",
        sum(a["pick"] == a["best"] for a in rows),
        "/",
        len(rows),
        max(a["overhead"] for a in rows),
    )
    fig = plt.figure(figsize=(12.8, 7.68))
    title(
        fig,
        "出图密度与积分长度共同决定最快路径",
        "RTX 3080  ·  双偏振四实平面  ·  相同主机输入与输出  ·  9 轮交错计时的中位数  ·  上图为 EDA2 单张等权图，格内为耗时（ms）",
    )
    labels = ["逐帧 DFT", "功率积分后出图", "先相关的 FX"]
    colors = [blue, teal, rust]
    ax = fig.add_axes([0.098, 0.563, 0.856, 0.226])
    lengths = sorted(n for s, w, n in data if s == "EDA2" and w == 64)
    wins = np.zeros((4, len(lengths)))
    for i, w in enumerate([64, 128, 256, 512]):
        for j, n in enumerate(lengths):
            ms = [cost(("EDA2", w, n), k) for k in methods]
            wins[i, j] = np.argmin(ms)
            ax.text(
                j, i, f"{min(ms):.2f}", ha="center", va="center", fontsize=9, c="white"
            )
    ax.imshow(wins, cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(lengths)), lengths, fontsize=9)
    ax.set_yticks(range(4), ["64²", "128²", "256²", "512²"])
    ax.set_xticks(np.arange(len(lengths) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(5) - 0.5, minor=True)
    ax.grid(which="minor", lw=2, c="white")
    ax.tick_params(which="both", length=0, pad=4)
    ax.set(xlabel="每次积分帧数")
    for i, label in enumerate(labels):
        fig.text(0.285 + i * 0.17, 0.815, "■  " + label, color=colors[i], weight="bold")
    for side in ax.spines.values():
        side.set_visible(False)
    ax = fig.add_axes([0.087, 0.108, 0.389, 0.249])
    axis(ax)
    for a in [
        t
        for t in timings
        if t["station"] == "AAVS2"
        and t["size"] == "256"
        and t["n"] == "2048"
        and t["job"] != "high"
    ]:
        i = 0 if a["job"] == "one" else 1
        for j, (k, color, l) in enumerate(
            zip(["fx", "lag"], [rust, teal], ["FX", "积分后出图"])
        ):
            y = float(a[k + "_ms"])
            x = i + (j - 0.5) * 0.326
            ax.bar(x, y, width=0.31, color=color, label=l if i == 0 else None)
            ax.text(x, y + 0.17, f"{y:.2f}", ha="center", fontsize=9)
    ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.set(
        xticks=[0, 1],
        xticklabels=["只出等权图", "等权、2.5λ、5λ 共三图"],
        ylim=(0, 14),
        ylabel="主机往返  /  ms",
    )
    ax.set_title("AAVS2　256²，2048 帧", fontsize=11)
    ax = fig.add_axes([0.570, 0.108, 0.38, 0.249])
    axis(ax)
    h = table(out / "height_cost.csv")
    for k, color, label in [
        ("fx", rust, "FX"),
        ("lag", teal, "窗校正"),
        ("height", blue, "窗与高度校正"),
    ]:
        q = [
            a
            for a in h
            if a["station"] == "AAVS2" and a["size"] == "512" and a["method"] == k
        ]
        ax.plot(
            range(3),
            [float(t["ms"]) for t in q],
            "-o",
            ms=5,
            lw=2,
            c=color,
            label=label,
        )
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax.set(
        xticks=range(3),
        xticklabels=["32 帧", "256 帧", "2048 帧"],
        ylim=(0, 24),
        ylabel="主机往返  /  ms",
    )
    ax.set_title("AAVS2　512²，单张 5λ 高通图", fontsize=11)
    fig.text(
        0.056,
        0.028,
        "左右两项为单独计时。图像由已定相电压计算，未扣太阳。高度校正用两个额外的电场组合计算四个实平面的导数。",
        fontsize=9,
        color=muted,
    )
    finish(fig, out, "compute")


def height(out):
    f = table(out / "flip.csv")
    m = np.load(out / "flip-178.npz")
    fig = plt.figure(figsize=(12.8, 6.8))
    title(
        fig,
        "两座峰只差万分之几，哪一个方向排第一",
        "AAVS2  ·  注入功率为全阵太阳相关功率的 0.5%  ·  例 178 用于定位偏差  ·  下方使用另抽的 512 个方向与波形检验校正效果",
    )
    modes = ["exact", "voltage", "height"]
    for i, (k, label) in enumerate(
        zip(modes, ["三维物理基线", "公共窗校正", "再加一阶高度校正"])
    ):
        ax = fig.add_axes([0.055 + i * 0.312, 0.416, 0.263, 0.38])
        row = next(y for y in f if y["mode"] == k and y["height"] == "1")
        p = m[k] * 100
        x, y = -m["lm"][:, 0], m["lm"][:, 1]
        select = (x > 0.48) & (x < 0.81) & (y < -0.19) & (y > -0.52)
        im = ax.scatter(
            x[select],
            y[select],
            c=p[select],
            marker="s",
            s=37,
            linewidth=0,
            cmap="magma",
            vmin=0.05,
            vmax=0.55,
        )
        ax.set(xlim=(0.48, 0.81), ylim=(-0.52, -0.19), aspect="equal")
        ax.set_facecolor("#eaf0f1")
        ax.set_xticks([0.5, 0.6, 0.7, 0.8])
        ax.set_yticks([-0.5, -0.4, -0.3, -0.2])
        ax.tick_params(labelsize=8)
        ax.set_title(label, fontsize=11, pad=9)
        ax.plot(-m["sky"][0], m["sky"][1], "o", mfc="none", ms=16, mec="white", mew=1.3)
        j = np.argmax(p)
        ax.plot(x[j], y[j], "+", c=ink, ms=10, mew=2)
        dx = float(row["frac_gap"]) * 100
        ax.set_xlabel(
            f"注入峰相对竞争峰  {dx:+.3f}%",
            color=teal if dx > 0 else rust,
            fontsize=10,
            weight="bold",
        )
    fig.text(
        0.06,
        0.284,
        "白圈为注入位置，十字为全搜索区最高像素。横轴为 −l，纵轴为 m，灰色区域在搜索范围外。三图共用色阶（太阳相关功率的 0.05% 至 0.55%）。",
        fontsize=9,
        color=muted,
    )
    trials = table(out / "height_trials.csv")
    for i, key in enumerate(["rel0", "rel1"]):
        data = np.array([float(a[key]) for a in trials])
        text = f"{np.median(data)*100:.3f}%"
        fig.text(
            0.067 + 0.3 * i,
            0.161,
            text,
            color=[blue, teal][i],
            fontsize=20,
            weight="bold",
        )
        fig.text(
            0.067 + 0.3 * i,
            0.101,
            ["公共窗校正后的误差中位数", "增加高度项后的误差中位数"][i],
            fontsize=10,
        )
    n = sum(r["ref_hit"] == r["height_hit"] for r in trials)
    fig.text(
        0.679, 0.161, f"{n} / {len(trials)}", fontsize=20, color=teal, weight="bold"
    )
    fig.text(0.679, 0.101, "与三维参考相符的命中判断", fontsize=10)
    fig.text(
        0.06,
        0.035,
        "新样本各有 256 个源强为 0.55% 和 0.60% 的单源场景。相对 L2 在离带搜索区域计算。",
        fontsize=9,
        color=muted,
    )
    finish(fig, out, "height")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    for func in (window, transfer, height, compute):
        func(out)
