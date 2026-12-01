"""Plot all TART spectral bins, correlations, maps, calibration grids and earlier replays."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from map_pages import add, page, peak

BACKENDS = ["fx_3d", "moff", "fx_matched"]
PLANES = ["XX", "YY (absent)", "ReXY (absent)", "ImXY (absent)"]
R = "R_pre_mask_XX_YY_XY"


def triplet(d, r, e):
    common = max(peak(d), peak(r))
    return [(d, common), (r, common), (e, None)]


def plots(source, out, large):
    out.mkdir(parents=True, exist_ok=True)
    page_index = []
    with h5py.File(source) as f:
        g = f["all_513"]
        dev = g["device"]
        ref = g["reference"]
        res = g["residual"]
        fr = dev["freq_hz"][:]
        means = np.zeros((len(fr), 2))
        model = np.zeros(len(fr))
        arith = np.zeros((len(fr), 3))
        mask = dev["valid_sky"][:]
        for ch in range(len(fr)):
            r = dev[R][ch, 0]
            means[ch] = [
                r.diagonal().real.mean(),
                abs(r[np.triu_indices(len(r), 1)]).mean(),
            ]
            a = dev["fx_3d"][ch, :, :, 0][mask]
            b = dev["moff"][ch, :, :, 0][mask]
            model[ch] = np.linalg.norm(a - b) / np.linalg.norm(a)
            for j, k in enumerate(BACKENDS):
                x = ref[k][ch, :, :, 0][mask]
                arith[ch, j] = np.linalg.norm(
                    res[k][ch, :, :, 0][mask]
                ) / np.linalg.norm(x)
        fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        fig.suptitle("TART Ghana  |  Full 64.06 ms observation, all 513 real-FFT bins")
        for j, n in enumerate(("Mean station power", "Mean cross-baseline magnitude")):
            ax[0].plot(fr / 1e6, means[:, j], label=n, lw=1)
            ax[0].set_yscale("log")
        ax[0].set_ylabel("Arbitrary units")
        ax[0].legend(fontsize=8)
        ax[1].plot(fr / 1e6, model * 100, color="#a84724")
        ax[1].set_ylabel("MOFF vs ideal FX\nhorizon XX L2 (%)")
        for j, k in enumerate(BACKENDS):
            ax[2].plot(fr / 1e6, arith[:, j], label=k, lw=1)
        ax[2].set(
            ylabel="Device / reference\nrelative L2 error",
            yscale="log",
            xlabel="Engineering RF axis (MHz)",
        )
        ax[2].legend(fontsize=8, ncol=3)
        for a in ax:
            a.grid(alpha=0.25)
            a.axvline(fr[256] / 1e6, lw=0.65, color=".3", ls=":")
        fig.tight_layout()
        fig.savefig(out / "spectrum.png", dpi=145)
        plt.close(fig)
        with (out / "spectral_summary.csv").open("w", newline="") as ff:
            w = csv.writer(ff)
            w.writerow(
                [
                    "bin",
                    "RF_Hz",
                    "mean_auto",
                    "mean_abs_cross",
                    "moff_vs_fx_XX_horizon_rel_L2",
                    *BACKENDS,
                ]
            )
            w.writerows(
                (i, float(fr[i]), *means[i], model[i], *arith[i])
                for i in range(len(fr))
            )
        for kind in ("images", "covariances", "corrections"):
            with PdfPages(large / f"all-513-{kind}.pdf") as pdf:
                for start in range(0, len(fr), 6):
                    rows = []
                    for i in range(start, min(start + 6, len(fr))):
                        if kind == "images":
                            cols = [
                                "FX device",
                                "FX reference",
                                "FX − reference",
                                "MOFF device",
                                "Matched reference",
                                "MOFF − reference",
                                "Matched FX − ref",
                                "MOFF − ideal FX",
                            ]
                            k = "fx_3d"
                            q = "moff"
                            cells = (
                                triplet(
                                    dev[k][i, :, :, 0],
                                    ref[k][i, :, :, 0],
                                    res[k][i, :, :, 0],
                                )
                                + triplet(
                                    dev[q][i, :, :, 0],
                                    ref[q][i, :, :, 0],
                                    res[q][i, :, :, 0],
                                )
                                + [
                                    (res["fx_matched"][i, :, :, 0], None),
                                    (g["moff_minus_ideal"][i, :, :, 0], None),
                                ]
                            )
                        elif kind == "covariances":
                            cols = [
                                "Re(device R)",
                                "Re(reference R)",
                                "Re(R residual)",
                                "Im(device R)",
                                "Im(reference R)",
                                "Im(R residual)",
                            ]
                            d, r, e = dev[R][i, 0], ref[R][i, 0], res[R][i, 0]
                            cells = triplet(d.real, r.real, e.real) + triplet(
                                d.imag, r.imag, e.imag
                            )
                        else:
                            cols = [
                                "Device correction",
                                "CPU correction",
                                "Difference",
                                "Valid sky mask",
                                "YY output",
                                "ReXY output",
                                "ImXY output",
                            ]
                            k = "power_correction"
                            y = dev["moff"][i]
                            cells = (
                                triplet(dev[k][i], ref[k][i], res[k][i])
                                + [(mask, 1)]
                                + [(y[..., p], None) for p in (1, 2, 3)]
                            )
                        rows.append((f"bin {i}\n{fr[i] / 1e6:.5f}\nMHz", cells))
                    note = (
                        "Sky tiles: east increases right, north up; 64² full grid; science mask is in corrections. XX only measured."
                        if kind != "covariances"
                        else "24 × 24 actual station order. Station ID on x and y increases right and up. Includes diagonal powers."
                    )
                    img = page(
                        "TART Ghana  |  " + kind + "  |  all 1,024 frames",
                        cols,
                        rows,
                        note,
                        tile=100,
                    )
                    add(pdf, img)
                    if start == 252:
                        img.save(out / (kind + "-near-center.png"), optimize=True)
                    page_index.append(
                        [
                            f"all-513-{kind}.pdf",
                            start // 6 + 1,
                            start,
                            min(start + 5, len(fr) - 1),
                            kind,
                        ]
                    )
        with PdfPages(out / "historical-replays.pdf") as pdf:
            for label in [
                "current_bilinear",
                "previous_bilinear",
                "initial_bilinear",
                "npu_epic",
                "cpu_epic",
            ]:
                v = f[label]
                d, r, e = v["device"], v["reference"], v["residual"]
                for k in BACKENDS:
                    rows = [
                        (
                            name,
                            triplet(
                                d[k][0, :, :, p], r[k][0, :, :, p], e[k][0, :, :, p]
                            ),
                        )
                        for p, name in enumerate(PLANES)
                    ]
                    add(
                        pdf,
                        page(
                            "64-frame replay  |  " + label + "  |  " + k,
                            ["Measured", "FP64 reference", "Measured − ref"],
                            rows,
                            "Full 64² grid. Antennas use order from the Ghana HDF5. Image units are arbitrary power.",
                        ),
                    )
                rows = []
                for p, n in enumerate(["XX", "YY", "XY"]):
                    a, b, c = d[R][0, p], r[R][0, p], e[R][0, p]
                    rows.append(
                        (
                            n,
                            triplet(a.real, b.real, c.real)
                            + triplet(a.imag, b.imag, c.imag),
                        )
                    )
                add(
                    pdf,
                    page(
                        label + "  |  full complex covariance",
                        [
                            "Re measured",
                            "Re reference",
                            "Re residual",
                            "Im measured",
                            "Im reference",
                            "Im residual",
                        ],
                        rows,
                        "All 24 × 24 pairs. Only the XX feed is measured.",
                    ),
                )
            for case in (
                "replay_minus_prior",
                "final_minus_initial",
                "npu_minus_cpu_epic",
            ):
                g = f[case]
                rows = [
                    (n, [(g[k][0, :, :, p], None) for k in BACKENDS])
                    for p, n in enumerate(PLANES)
                ]
                add(
                    pdf,
                    page(
                        "Archived pairs  |  " + case,
                        BACKENDS,
                        rows,
                        "Signed difference on the full grid, identical inputs and geometry.",
                    ),
                )
                r = g[R][0]
                rows = [
                    (s, [(v.real, None), (v.imag, None)])
                    for s, v in zip(("XX", "YY", "XY"), r)
                ]
                add(
                    pdf,
                    page(
                        case + "  |  covariance residual",
                        ["Real", "Imaginary"],
                        rows,
                        "All station pairs; any zero tile is exactly zero.",
                    ),
                )
    with (out / "page_index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["book", "page", "first_bin", "last_bin", "product"])
        w.writerows(page_index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("h5", type=Path)
    p.add_argument("figures", type=Path)
    p.add_argument("books", type=Path)
    a = p.parse_args()
    plots(a.h5, a.figures, a.books)
