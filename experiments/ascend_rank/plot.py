"""Plot paired geometry and image diagnostics using only the channel table."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
import numpy as np


def plot(directory):
    with (directory / "channels.csv").open() as f:
        data = list(csv.DictReader(f))

    def values(count, method, key):
        rows = [r for r in data if r["method"] == method and int(r["fields"]) == count]
        if [int(row["channel"]) for row in rows] != list(range(32)):
            raise ValueError("need one row for each AAVS2 tail channel")
        return np.array([float(row[key]) for row in rows]) * 100

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9eabb3",
            "axes.labelcolor": "#1f3648",
            "xtick.color": "#374e5e",
            "ytick.color": "#374e5e",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    fig.subplots_adjust(top=0.76, bottom=0.19, left=0.065, right=0.99, wspace=0.27)
    methods = [
        ("original", "Zero-diagonal start", "#44566e", "o"),
        ("absolute", "Absolute loss", "#bc632c", "s"),
        ("relative", "Relative loss", "#00786d", "D"),
    ]
    counts = (4, 8, 16)
    cols = [
        ("normalized_weight_l2", "a    Pair weight error (%)"),
        ("short_x", r"b    XX weight below 2.5$\lambda$ (%)"),
        ("mean_l2", "c    Mean image error (%)"),
    ]
    for ax, (key, title) in zip(axes, cols):
        ax.set_title(
            title, loc="left", color="#203648", fontsize=11, fontweight="bold", pad=9
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e9", lw=0.7)
        ax.set_xticks(np.arange(3), labels=counts)
        ax.set_xlim(-0.4, 2.4)
        ax.axvspan(0.5, 1.5, color="#f3f6f8", zorder=-2)
        ax.set_xlabel("Electric fields")
        if key == "short_x":
            ax.set_ylim(0.12, 0.48)
            ax.axhline(
                np.median(values(0, "full", key)), color="#364550", ls=(0, (4, 3)), lw=1
            )
            ax.text(
                0.01,
                0.91,
                "Full rank",
                transform=ax.transAxes,
                fontsize=8,
                color="#364550",
            )
        else:
            ax.set_yscale("log")
            ax.set_ylim(0.42, 55)
            ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        for j, (method, label, color, marker) in enumerate(methods):
            low, mid, high = np.percentile(
                [values(k, method, key) for k in counts], (0, 50, 100), axis=1
            )
            x = np.arange(3) + (j - 1) * 0.16
            ax.vlines(x, low, high, color=color, lw=1.4)
            ax.plot(x, mid, marker=marker, color=color, ms=6, ls="none", label=label)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=2.2,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(directory / ("rank." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
