"""Build a publication plot from validated tables, without online resources."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def figure(folder):
    rows = read(folder / "summary.csv")
    tail = read(folder / "tail_summary.csv")
    single = [r for r in rows if r["mode"] == "api" and r["fft_old"]]
    cadence = [
        r for r in rows if r["mode"] == "api" and r["case"].startswith("aavs2-512-")
    ]
    blue, teal, red, gray = "#193a60", "#007d70", "#bd552b", "#7b8fa3"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": blue,
            "axes.labelcolor": blue,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a0b2c0",
            "xtick.color": blue,
            "ytick.color": blue,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(which="major", axis="y", color="#d7e2ea", lw=0.75)
    left.set_title("A   One integrated image", loc="left", weight="bold", pad=13)
    x = np.arange(len(single))
    for k, (field, label, c) in enumerate(
        (
            ("fft_old", "Previous FFT", gray),
            ("fft_dense", "Revised FFT", teal),
            ("fx_ms", "Fastest FX", blue),
        )
    ):
        y = np.array([float(r[field]) for r in single])
        left.bar(
            x + (k - 1) * 0.25, y - 0.6, bottom=0.6, width=0.23, label=label, color=c
        )
        for xx, yy in zip(x + (k - 1) * 0.25, y):
            left.text(xx, yy * 1.11, f"{yy:.3g}", ha="center", fontsize=8)
    left.set_xticks(x, ["TART\n64", "TART\n1024", "AAVS2\n64", "AAVS2\n4100"])
    left.set_xlabel("Array and input samples per image")
    left.set_yscale("log")
    left.set_ylim(0.6, 1700)
    left.set_ylabel("Host-to-host time (ms, log scale)")
    left.legend(loc="upper left", frameon=False, fontsize=9)
    right.set_title(
        "B   AAVS2, same 512 samples in every batch", loc="left", weight="bold", pad=13
    )
    right.set_xlabel("Images returned per call")
    right.set_ylabel("Speedup over fastest FX (log scale)")
    right.axhline(1, color=gray, linestyle="--", lw=1.4)
    x = np.arange(len(cadence))
    for field, label, c, s in [
        ("fft_dense", "Revised FFT", teal, "o"),
        ("project_3d", "Exact electric projection", red, "D"),
    ]:
        key = field + "_vs_fx"
        y = [float(r[key]) for r in cadence]
        right.plot(x, y, color=c, lw=2, marker=s, ms=5, label=label)
        for w in (1, 8, 32, 128):
            vals = [float(r[key]) for r in tail if int(r["images"]) == w]
            right.scatter(
                np.log2(w) + np.linspace(-0.11, 0.11, 3),
                vals,
                marker=s,
                s=29,
                facecolor="white",
                edgecolor=c,
                linewidth=1.4,
                zorder=4,
            )
    right.set_xticks(x, [r["images"] for r in cadence])
    right.set_ylim(0.32, 8.3)
    right.set_yscale("log")
    right.set_yticks([0.5, 1, 2, 4, 8], ["0.5×", "1×", "2×", "4×", "8×"])
    right.minorticks_off()
    right.plot(
        [],
        [],
        marker="o",
        mfc="white",
        mec=blue,
        ls="none",
        label="Later data, three channels",
    )
    right.legend(loc="upper left", frameon=False, fontsize=9)
    right.text(7.05, 0.43, "FX faster below 1×", ha="right", color=blue, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(folder / ("cadence." + ext), dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    figure(p.parse_args().results)
