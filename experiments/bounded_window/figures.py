"""Regenerate the thesis figures directly from the committed CSV tables."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from audit import RESULTS, read

mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#20344b",
        "text.color": "#142c41",
        "axes.edgecolor": "#bdc8d2",
        "xtick.color": "#354b60",
        "ytick.color": "#354b60",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
    }
)
blue, orange, teal, grey = "#315aa2", "#bd5320", "#08786e", "#7d8495"


def panel(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#d9e2e8", lw=0.65)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(
            RESULTS / (name + "." + ext), dpi=180, bbox_inches="tight", pad_inches=0.18
        )
    plt.close(fig)


def accuracy():
    fig, (ax, b) = plt.subplots(1, 2, figsize=(11.5, 3.85), layout="constrained")
    labels = [
        "Ghana\nAug",
        "Ghana\nMay",
        "Bangladesh",
        "Mauritius",
        "AAVS2\nfirst",
        "AAVS2\ntail",
    ]
    names = ["Ghana-Aug", "Ghana-May", "Bangladesh", "Mauritius", "AAVS2", "AAVS2-tail"]
    rows = read(RESULTS / "summary.csv")
    panel(ax, "a   Worst channel and image plane", "Relative image error (%)")
    x = np.arange(6)
    for i, (key, label, col) in enumerate(
        [
            ("gaussian_cuda", "Gaussian", grey),
            ("kb6_ls", "KB + LS", orange),
            ("square_cuda", "Bounded", teal),
        ]
    ):
        vals = {
            r["dataset"]: float(r["worst"]) * 100 for r in rows if r["method"] == key
        }
        ax.bar(
            x + (i - 1) * 0.244, [vals[q] for q in names], 0.217, color=col, label=label
        )
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 1.18)
    ax.legend(ncol=3, loc="upper center", fontsize=9)
    panel(b, "b   AAVS2 at 45° from zenith", "Worst XX point response error (%)")
    p = read(RESULTS / "rings.csv")
    for key, label, c, m in [
        ("square", "Disk fit", teal, "o"),
        ("edge", "Disk + boundary", blue, "s"),
    ]:
        s = [
            r
            for r in p
            if r["dataset"] == "AAVS2"
            and r["budget"]
            and r["method"] == key
            and r["hand"] == "XX"
            and r["deg"] == "45"
            and float(r["budget"]) <= 24
        ]
        b.plot(
            [float(r["budget"]) for r in s],
            [100 * float(r["point"]) for r in s],
            marker=m,
            ms=4,
            lw=1.7,
            color=c,
            label=label,
        )
    for key, label, c, m in [
        ("kb_ls", "KB + LS", orange, "D"),
        ("gaussian", "Gaussian", grey, "^"),
    ]:
        r = next(
            r
            for r in p
            if r["dataset"] == "AAVS2"
            and r["method"] == key
            and r["hand"] == "XX"
            and r["deg"] == "45"
        )
        b.scatter(
            21.708 if key == "kb_ls" else np.exp(1.75),
            100 * float(r["point"]),
            s=47,
            color=c,
            marker=m,
            label=label,
            zorder=3,
        )
    b.set_yscale("log")
    b.set_xticks([3, 6, 9, 12, 15, 18, 21, 24])
    b.set_yticks(
        [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2],
        ["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"],
    )
    b.set_ylim(0.015, 3)
    b.set_xlabel("Maximum permitted power correction")
    b.legend(fontsize=9, loc="upper right")
    save(fig, "quality")


def timing():
    fig, (ax, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), layout="constrained")
    panel(ax, "a   AAVS2, device-resident data", "Time per image (µs)")
    rows = read(RESULTS / "resident.csv")
    for k, c, m in [("FX", grey, "^"), ("DFT", orange, "s"), ("FFT", teal, "o")]:
        s = [r for r in rows if r["method"] == k and r["dataset"] == "AAVS2"]
        ax.plot(
            [int(r["frames"]) for r in s],
            [float(r["median_ms"]) * 1000 for r in s],
            marker=m,
            ms=5,
            lw=1.8,
            color=c,
            label=k,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(
        [8, 32, 64, 128, 256, 512, 1024, 4100],
        [8, 32, 64, 128, 256, 512, 1024, 4100],
        fontsize=9,
    )
    ax.set_yticks([30, 60, 120, 250, 500, 1000, 2000])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("Voltage samples per integration")
    ax.legend(ncol=3, loc="upper left", fontsize=9)
    panel(b, "b   Simulated arrays, fixed 64 × 64 grid", "DFT time / FFT time")
    d = read(RESULTS / "density.csv")
    b.axhline(1, color=grey, lw=1.25, ls="--")
    n = [128, 256, 512, 768, 1024]
    for t, col, m in [(64, blue, "o"), (256, teal, "s")]:
        values = []
        for size in n:

            def med(seed, k):
                return np.median(
                    [
                        float(r["ms"])
                        for r in d
                        if int(r["frames"]) == t
                        and int(r["n"]) == size
                        and int(r["seed"]) == seed
                        and r["method"] == k
                    ]
                )

            values.append(
                [med(j, "DFT") / med(j, "FFT") for j in range(20261223, 20261226)]
            )
        v = np.array(values)
        b.fill_between(n, v.min(1), v.max(1), color=col, alpha=0.15)
        b.plot(
            n, np.median(v, 1), lw=1.8, marker=m, ms=5, color=col, label=f"{t} samples"
        )
    b.set_xticks(n, n)
    b.set_ylim(0.5, 1.42)
    b.set_xlabel("Dual-feed antennas")
    b.text(145, 1.045, "FFT faster", color=grey, fontsize=9)
    b.text(145, 0.915, "DFT faster", color=grey, fontsize=9)
    b.legend(fontsize=9, ncol=2, loc="upper left")
    save(fig, "latency")


def precision():
    """Envelope over both AAVS2 windows, 32 channels and four real planes."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.85), layout="constrained")
    rows = read(RESULTS / "mixed_summary.csv")
    x = [6, 10, 14, 21.70808587054281]
    methods = ["square6", "square10", "square14", "squareKB"]

    def envelope(mode, key):
        return [
            max(float(r[key]) * 100 for r in rows if r["method"] == w + "_" + mode)
            for w in methods
        ]

    panel(a, "a   Numerical error at fixed response", "Worst relative error (%)")
    panel(b, "b   Total error against exact imaging", "Worst relative error (%)")
    for mode, label, col, marker in [
        ("fp32", "FP32", blue, "s"),
        ("grid16", "FP16 grid only", teal, "o"),
        ("fft16", "FP16 FFT", orange, "D"),
    ]:
        for ax, key in ((a, "matched"), (b, "worst")):
            ax.plot(
                x,
                envelope(mode, key),
                marker=marker,
                markerfacecolor="white" if mode == "grid16" else col,
                color=col,
                label=label,
                ms=5,
                lw=1.7,
                linestyle="--" if mode == "grid16" else "-",
            )
            ax.set_xticks(x, ["6", "10", "14", "21.71"])
            ax.set_xlabel("Maximum permitted power correction")
    a.set_yscale("log")
    a.set_ylim(1.5e-5, 0.38)
    a.set_yticks(
        [0.00003, 0.0001, 0.001, 0.01, 0.1],
        ["0.00003", "0.0001", "0.001", "0.01", "0.1"],
    )
    a.axhline(0.01, linestyle=":", color=grey)
    a.text(6.15, 0.005, "FP32 validation target", color=grey, fontsize=9)
    a.legend(ncol=3, loc="center", bbox_to_anchor=(0.5, 0.29), fontsize=9)
    b.set_ylim(0.025, 0.35)
    b.set_yticks(np.arange(0.05, 0.35, 0.05))
    b.legend(loc="upper right", fontsize=9)
    save(fig, "mixed")


if __name__ == "__main__":
    accuracy()
    timing()
    precision()
