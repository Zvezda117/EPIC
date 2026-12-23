"""Observed break-even in total voltage-to-image cost across three stations."""

from pathlib import Path
import argparse
import numpy as np
from plates import title, table, finish, ink, muted, rust, teal, plt


def plot(out):
    fig = plt.figure(figsize=(12, 5.9))
    title(
        fig,
        "积分长度决定哪条计算路径更快",
        "RTX 3080   /   每张图 25,741 个有效方向、四个实平面     ·     含主机与显卡传输     ·     标记为 11 次测量的中位数",
    )
    data = table(out / "paths.csv")
    for j, station in enumerate(["LWA1", "EDA2", "AAVS2"]):
        sub = [x for x in data if x["station"] == station]
        ax = fig.add_axes([0.064 + 0.316 * j, 0.211, 0.266, 0.51])
        for name, label, col in zip(
            ["exact", "pad256", "resample"],
            ["直接 DFT", "逐帧 256² FFT", "128² FFT 与积分后重采样"],
            [rust, muted, teal],
        ):
            z = sorted(
                [x for x in sub if x["method"] == name],
                key=lambda row: int(row["samples"]),
            )
            x, y = np.array([[float(row[k]) for row in z] for k in ["samples", "ms"]])
            ax.loglog(x, y, ".-", color=col, label=label, ms=7, lw=1.65)
            use = (x == 32) | (x == 1024)
            ax.scatter(
                x[use],
                y[use],
                s=43,
                marker="o",
                edgecolors=col,
                facecolors="white",
                lw=1.4,
                zorder=3,
            )
        ax.axvspan(128, 192, fc="#cbb47a", alpha=0.25, zorder=-3)
        ax.set(xlim=(25, 2580), ylim=(0.37, 28), xlabel="积分帧数")
        ax.set_xticks([32, 128, 512, 2048], ["32", "128", "512", "2048"])
        ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        ax.grid(alpha=0.22)
        ax.set_title(
            station + ("   /   70°" if not j else "   /   55°"),
            loc="left",
            fontsize=11,
            pad=11,
        )
        if j == 0:
            ax.set_ylabel("主机到主机耗时  /  ms")
            fig.legend(
                *ax.get_legend_handles_labels(),
                ncol=3,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.016),
                fontsize=10,
                columnspacing=3
            )
    finish(fig, out, "paths")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    plot(ap.parse_args().results)
