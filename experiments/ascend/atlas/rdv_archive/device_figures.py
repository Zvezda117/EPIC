"""Render every six-station cross/auto/closure cell across the three implementations."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import SymLogNorm

from compare_full import CROSS, TRI, angle
from swin_inventory import NAMES, PAIRS

PAIR_NAMES = ["–".join((NAMES[i], NAMES[j])) for i, j in PAIRS]
CROSS_NAMES = [PAIR_NAMES[p] for p in CROSS]
TRI_NAMES = ["–".join(NAMES[i] for i in tri) for tri in TRI]


def draw(ax, values, names, kind, title, limit):
    plane = values.transpose(1, 0, 2).reshape(-1, 32)
    if kind == "phase":
        im = ax.imshow(
            plane,
            vmin=-180,
            vmax=180,
            cmap="twilight",
            aspect="auto",
            interpolation="nearest",
        )
    else:
        norm = SymLogNorm(
            linthresh=max(limit * 0.01, 1e-16),
            vmin=0 if kind == "pos" else -limit,
            vmax=limit,
        )
        im = ax.imshow(
            plane,
            norm=norm,
            cmap="viridis" if kind == "pos" else "RdBu_r",
            aspect="auto",
            interpolation="nearest",
        )
    n = values.shape[0]
    ax.set_yticks(np.arange(len(names)) * n + (n - 1) / 2, labels=names, fontsize=7)
    for j in range(1, len(names)):
        ax.axhline(j * n - 0.5, color="gray", lw=0.25)
    ax.set_xlabel("Fine channel")
    ax.set_xticks([0, 8, 16, 24, 31])
    ax.set_title(title, fontsize=10)
    return im


def pages(series, rf, path):
    with PdfPages(path) as book:
        for b in range(8):
            for label, names, rows in series:
                fig, axes = plt.subplots(
                    len(rows),
                    3,
                    figsize=(15, 13 if len(rows) == 3 else 10.5),
                    layout="constrained",
                    squeeze=False,
                )
                fig.suptitle(
                    f"RDV70 · Ascend 910C device 1 · {'X' if b < 4 else 'S'} IF {b} · {rf[b, 0] / 1e6:.2f} MHz — {label}"
                )
                for line, slots in zip(axes, rows):
                    for col, (arr, subtitle, kind, link) in zip(line, slots):
                        cap = max(
                            np.max(abs(record[0][:, :, b]))
                            for record in slots
                            if record[3] == link
                        )
                        im = draw(
                            col,
                            arr[:, :, b],
                            names,
                            kind,
                            subtitle,
                            max(float(cap), 1e-15),
                        )
                        fig.colorbar(im, ax=col, pad=0.015, fraction=0.038)
                fig.supxlabel(
                    "Within each antenna group: UTC 20:50:15, :17, :19, :21, :23, :25, :27, :29, :31, :33, :35. First center has partial input. "
                    "CPU and NPU share the input model. Small amplitudes yield uncertain phases.",
                    fontsize=9,
                )
                book.savefig(fig, dpi=110)
                plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("charts", type=Path)
    a = p.parse_args()
    z = np.load(a.comparison)
    nd, cd = z["npu_cov"], z["cpu_cov"]
    n, c, d = [z[k][:, CROSS] for k in ("npu_rho", "cpu_rho", "difx_rho")]
    ns, cs, ds = [z[k] for k in ("npu_auto_shape", "cpu_auto_shape", "difx_auto_shape")]
    nt, ct, dt = [
        z[k]
        for k in ("npu_triple_product", "cpu_triple_product", "difx_triple_product")
    ]

    def three(n, c, d, kind, fn, name):
        return [
            (fn(n), "910C " + name, kind, 0),
            (fn(c), "CPU " + name, kind, 0),
            (fn(d), "DiFX " + name, kind, 0),
        ]

    def difference(n, c, d, fn, kind, name):
        return [
            (fn(n, c), "910C − CPU " + name, kind, 0),
            (fn(n, d), "910C − DiFX " + name, kind, 1),
            (fn(c, d), "CPU − DiFX " + name, kind, 1),
        ]

    def raw(fn, label):
        return [
            (fn(nd), "910C " + label, "signed", 0),
            (fn(cd), "CPU " + label, "signed", 0),
            (fn(nd - cd), "910C − CPU " + label, "signed", 1),
        ]

    series = [
        (
            "Native digital covariances (all autos and crosses)",
            PAIR_NAMES,
            [raw(np.real, "Re(C)"), raw(np.imag, "Im(C)")],
        ),
        (
            "Cross-coherence",
            CROSS_NAMES,
            [
                three(n, c, d, "signed", np.real, "Re(ρ)"),
                three(n, c, d, "signed", np.imag, "Im(ρ)"),
                three(n, c, d, "pos", abs, "|ρ|"),
            ],
        ),
        (
            "Complex residuals",
            CROSS_NAMES,
            [
                difference(n, c, d, lambda x, y: (x - y).real, "signed", "Re(Δρ)"),
                difference(n, c, d, lambda x, y: (x - y).imag, "signed", "Im(Δρ)"),
                difference(n, c, d, lambda x, y: abs(x - y), "pos", "|Δρ|"),
            ],
        ),
        (
            "Cross phase and wrapped residuals",
            CROSS_NAMES,
            [
                three(n, c, d, "phase", lambda x: np.angle(x, deg=True), "phase (°)"),
                [
                    (angle(n, c), "910C − CPU (°)", "signed", 0),
                    (angle(n, d), "910C − DiFX (°)", "phase", 1),
                    (angle(c, d), "CPU − DiFX (°)", "phase", 1),
                ],
            ],
        ),
        (
            "Autospectra normalized to 32-bin mean",
            NAMES,
            [
                three(ns, cs, ds, "pos", lambda x: x, "autopower / mean"),
                difference(ns, cs, ds, lambda x, y: x - y, "signed", "auto shape"),
            ],
        ),
        (
            "Triangle closure and wrapped residuals",
            TRI_NAMES,
            [
                three(
                    nt, ct, dt, "phase", lambda x: np.angle(x, deg=True), "closure (°)"
                ),
                [
                    (angle(nt, ct), "910C − CPU (°)", "signed", 0),
                    (angle(nt, dt), "910C − DiFX (°)", "phase", 1),
                    (angle(ct, dt), "CPU − DiFX (°)", "phase", 1),
                ],
            ],
        ),
    ]
    pages(series, z["rf_hz"], a.charts / "npu_all_comparisons.pdf")
    times = z["centers_sod"]
    freq = z["rf_hz"][:, 0] / 1e6
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, val, title in [
        (
            axs[0],
            np.linalg.norm(n - c, axis=(1, 3)) / np.linalg.norm(c, axis=(1, 3)),
            "910C vs CPU · cross-coherence L2",
        ),
        (
            axs[1],
            np.linalg.norm(n - d, axis=(1, 3)) / np.linalg.norm(d, axis=(1, 3)),
            "910C vs DiFX · cross-coherence L2",
        ),
        (
            axs[2],
            np.percentile(abs(angle(nt, dt)), 90, axis=(1, 3)),
            "910C vs DiFX · closure |Δ| P90 (°)",
        ),
    ]:
        im = ax.imshow(val, aspect="auto", cmap="viridis", interpolation="nearest")
        fig.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
        ax.set_xticks(range(8), [f"{x:.0f}" for x in freq], rotation=55)
        ax.set_xlabel("USB lower frequency (MHz)")
        ax.set_yticks(range(len(times)), [f"20:50:{int(t) % 60:02d}" for t in times])
        ax.set_ylabel("UTC center")
        ax.set_title(title, fontsize=11)
    fig.suptitle(
        "Six RDV70 stations · Ascend 910C NPU:1 · 15 baselines / 20 closure triangles · all 32 channels"
    )
    fig.savefig(a.charts / "npu_six_station.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
