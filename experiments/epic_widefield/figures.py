"""Regenerate figures from per-channel tables and hardware traces."""

from pathlib import Path
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#213f65"
TEAL = "#007b70"
RED = "#ba4a43"
OCHRE = "#a56918"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b0bdc8",
        "text.color": "#19334b",
        "axes.labelcolor": "#19334b",
        "xtick.color": "#3c5267",
        "ytick.color": "#3c5267",
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)


def save(f, out, name):
    f.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    f.savefig(out / (name + ".png"), dpi=155, bbox_inches="tight")
    plt.close(f)


def traces(out, old):
    cur = pd.read_csv(out / "channels.csv")
    prev = pd.read_csv(old / "device_channels.csv")
    f, axs = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
    for k, (name, title) in enumerate(
        [
            ("TART", "TART  ·  XX"),
            ("AAVS2", "AAVS2  ·  first integration"),
            ("AAVS2-tail", "AAVS2  ·  adjacent integration"),
        ]
    ):
        ax = axs.flat[k]
        for df, grid, c, txt in (
            (prev, "cubic64_corrected", RED, "64² corrected cubic"),
            (prev, "cubic128", BLUE, "128² cubic"),
            (cur, "npu", TEAL, "64² joint 5×5"),
        ):
            line = (
                df.loc[(df.station == name) & (df.grid == grid) & (df.radius == 45)]
                .groupby("ch")
                .total_l2.max()
                * 100
            )
            ax.plot(line.index, line, color=c, lw=1.25, label=txt)
        ax.set(
            title=title,
            ylim=(0, 11.7),
            xlabel="Channel index",
            ylabel="Worst-plane relative L2 (%)",
        )
        ax.axhline(5, ls="--", color="#697c8d", lw=1.0)
        ax.margins(x=0.02)
        if k == 0:
            ax.legend(
                frameon=False,
                loc="center",
                fontsize=8.2,
                bbox_to_anchor=(0.5, 0.31),
                ncol=3,
                columnspacing=1.0,
            )
    ax = axs.flat[-1]
    p = pd.read_csv(out / "point.csv")
    for name, c in (("tart-all-513", BLUE), ("aavs2-all-32", TEAL)):
        sel = p[p.name == name]
        ax.plot(
            sel.radius,
            100 * abs(sel.worst_bias),
            c=c,
            lw=1.8,
            label=name.split("-")[0].upper(),
        )
    ax.set(
        title="Off-grid unit source  ·  360 azimuths per ring",
        xlabel="Zenith angle (deg)",
        ylabel="Max. absolute XX power bias (%)",
        ylim=(0, 2.08),
        xlim=(0, 45),
    )
    ax.legend(frameon=False)
    for ax in axs.flat:
        ax.grid(axis="y", alpha=0.18)
    save(f, out, "bands")


def mechanism(out):
    f, axs = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    d = pd.read_csv(out / "synthetic.csv").groupby(["station", "method"]).worst.max()
    ax = axs[0]
    for i, (name, color) in enumerate((("LWAPlane", TEAL), ("LWAZenith", BLUE))):
        for j, key in enumerate(
            ["upstream_real", "upstream_w", "planar", "flat", "joint"]
        ):
            y = j + 0.32 * (i - 0.5)
            x = d[name, key] * 100
            ax.barh(
                y,
                x - 0.01,
                left=0.01,
                height=0.28,
                color=color,
                label=(["Plane", "Zenith"][i] if j == 0 else None),
            )
            ax.text(x * 1.10, y, f"{x:.3g}", va="center", fontsize=8.7)
    ax.set(
        xscale="log",
        xlim=(0.03, 33),
        yticks=range(5),
        yticklabels=[
            "Phoenix real",
            "Phoenix w",
            "Fit without w",
            "Fit without taper",
            "Joint 5×5",
        ],
        xlabel="Maximum relative L2 (%)  ·  log scale",
        title="LWA-SV geometry  ·  eight synthetic trials",
    )
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
    ax = axs[1]
    d = (
        pd.read_csv(out / "times.csv")
        .groupby(["name", "frames", "grid"])
        .p50_ms.median()
    )
    for i, (name, color) in enumerate((("fx", BLUE), ("joint", TEAL))):
        for j, (s, t) in enumerate(
            [
                ("tart-all-513", 64),
                ("tart-all-513", 1024),
                ("aavs2-all-32", 64),
                ("aavs2-all-32", 4100),
            ]
        ):
            x = d[s, t, name]
            y = j + 0.32 * (i - 0.5)
            ax.barh(
                y,
                x - 0.1,
                left=0.1,
                height=0.28,
                color=color,
                label=(["3D FX", "Joint 5×5"][i] if j == 0 else None),
            )
            ax.text(x * 1.12, y, f"{x:.2f}", va="center", fontsize=8.6)
    ax.set(
        xscale="log",
        xlim=(0.7, 3500),
        yticks=range(4),
        yticklabels=["TART 64", "TART 1024", "AAVS2 64", "AAVS2 4100"],
        xlabel="Median call time (ms)  ·  log scale",
        title="Ascend 910C  ·  1 channel, 1,605 directions",
    )
    ax.legend(frameon=False, ncol=1, fontsize=9, loc="upper right")
    ax.invert_yaxis()
    for ax in axs:
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    save(f, out, "mechanism")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    traces(args.out, Path(__file__).resolve().parents[1] / "ascend/field_study/results")
    mechanism(args.out)
