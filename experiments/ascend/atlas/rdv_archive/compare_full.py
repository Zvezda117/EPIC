"""Compare every available RDV70 integer-time, IF, antenna pair and spectral bin."""

import argparse
import csv
import gzip
import io
from contextlib import contextmanager
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from swin_inventory import NAMES, PAIRS

AUTO = [PAIRS.index((i, i)) for i in range(6)]
CROSS = [i for i, (a, b) in enumerate(PAIRS) if a != b]
TRI = list(combinations(range(6), 3))


@contextmanager
def compressed_csv(path):
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text:
                yield text


def rho(z):
    power = z[:, AUTO].real
    low = [i for i, j in PAIRS]
    high = [j for i, j in PAIRS]
    return z / np.sqrt(power[:, low] * power[:, high])


def shape(z):
    p = z[:, AUTO].real
    return p / p.mean(axis=-1, keepdims=True)


def closure(z):
    return np.array(
        [
            z[:, PAIRS.index((i, j))]
            * z[:, PAIRS.index((j, k))]
            * z[:, PAIRS.index((i, k))].conj()
            for i, j, k in TRI
        ]
    ).transpose(1, 0, 2, 3)


def angle(x, y):
    return np.where(
        (np.abs(x) > 0) & (np.abs(y) > 0), np.angle(x * y.conj(), deg=True), np.nan
    )


def rel(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def render(out, times, rf, cpu, ext, cs, es, ct, et):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import SymLogNorm

    labels = [NAMES[i] + "-" + NAMES[j] for p, (i, j) in enumerate(PAIRS) if p in CROSS]
    triangles = ["-".join(NAMES[i] for i in tri) for tri in TRI]

    def panel(ax, x, names, title, mode, limit=None):
        flat = x.transpose(1, 0, 2).reshape(-1, 32)
        if limit is None:
            limit = np.max(abs(flat))
        if mode == "phase":
            norm = None
            extra = dict(vmin=-180, vmax=180)
            cmap = "twilight"
        else:
            norm = SymLogNorm(
                linthresh=max(limit * 0.01, 1e-12),
                vmin=0 if mode == "amp" else -limit,
                vmax=limit,
            )
            extra = {}
            cmap = "viridis" if mode == "amp" else "RdBu_r"
        im = ax.imshow(
            flat,
            origin="upper",
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            **extra,
        )
        ax.set_title(title, fontsize=10)
        ax.set_yticks(
            np.arange(len(names)) * len(times) + (len(times) - 1) / 2,
            labels=names,
            fontsize=7,
        )
        for i in range(1, len(names)):
            ax.axhline(i * len(times) - 0.5, color="grey", lw=0.3)
        ax.set_xlabel("Fine channel (250 kHz spacing)")
        return im

    with PdfPages(out / "all_station_comparison.pdf") as pdf:
        for b in range(8):
            for group in ["cross", "cross_polar", "auto_closure"]:
                rows, cols = 2, 3
                fig, axs = plt.subplots(
                    rows, cols, figsize=(15, 11.5), layout="constrained"
                )
                x, y = cpu[:, CROSS, b], ext[:, CROSS, b]
                d = x - y
                if group == "cross":
                    s = max(
                        np.max(abs(x.real)),
                        np.max(abs(y.real)),
                        np.max(abs(x.imag)),
                        np.max(abs(y.imag)),
                    )
                    desc = [
                        (x.real, labels, "CPU Re(ρ)", "signed", s),
                        (y.real, labels, "DiFX Re(ρ)", "signed", s),
                        (d.real, labels, "Re(CPU − DiFX)", "signed", None),
                        (x.imag, labels, "CPU Im(ρ)", "signed", s),
                        (y.imag, labels, "DiFX Im(ρ)", "signed", s),
                        (d.imag, labels, "Im(CPU − DiFX)", "signed", None),
                    ]
                elif group == "cross_polar":
                    maximum = max(np.max(abs(x)), np.max(abs(y)))
                    desc = [
                        (abs(x), labels, "CPU |ρ|", "amp", maximum),
                        (abs(y), labels, "DiFX |ρ|", "amp", maximum),
                        (abs(d), labels, "|CPU − DiFX|", "amp", None),
                        (np.angle(x, deg=True), labels, "CPU phase (°)", "phase", None),
                        (
                            np.angle(y, deg=True),
                            labels,
                            "DiFX phase (°)",
                            "phase",
                            None,
                        ),
                        (
                            angle(x, y),
                            labels,
                            "Wrapped phase residual (°)",
                            "phase",
                            None,
                        ),
                    ]
                else:
                    x, y = cs[:, :, b], es[:, :, b]
                    scale = max(np.max(x), np.max(y))
                    desc = [
                        (x, NAMES, "CPU auto / 32-bin mean", "amp", scale),
                        (y, NAMES, "DiFX auto / 32-bin mean", "amp", scale),
                        (x - y, NAMES, "CPU − DiFX auto shape", "signed", None),
                        (
                            np.angle(ct[:, :, b], deg=True),
                            triangles,
                            "CPU closure phase (°)",
                            "phase",
                            None,
                        ),
                        (
                            np.angle(et[:, :, b], deg=True),
                            triangles,
                            "DiFX closure phase (°)",
                            "phase",
                            None,
                        ),
                        (
                            angle(ct[:, :, b], et[:, :, b]),
                            triangles,
                            "Wrapped closure residual (°)",
                            "phase",
                            None,
                        ),
                    ]
                for ax, record in zip(axs.flat, desc):
                    fig.colorbar(panel(ax, *record), ax=ax, fraction=0.04, pad=0.02)
                fig.suptitle(
                    f"RDV70 · {'X' if b < 4 else 'S'} band · IF {b} · {rf[b, 0] / 1e6:.2f} MHz USB · six stations · RR"
                )
                fig.supxlabel(
                    "Rows within each group: 20:50:15, :17, :19, :21, :23, :25, :27, :29, :31, :33, :35 UTC. First center is partial. Unweighted; low amplitude yields uncertain phase.",
                    fontsize=9,
                )
                pdf.savefig(fig, dpi=120)
                plt.close(fig)
    render_overview(out, rf, cpu, ext)


def render_overview(out, rf, cpu, ext):
    import matplotlib.pyplot as plt

    labels = [NAMES[PAIRS[p][0]] + "-" + NAMES[PAIRS[p][1]] for p in CROSS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    x, y = cpu[:, CROSS], ext[:, CROSS]
    # Average only full windows; independently retain the partial window in the PDF and tables.
    per = np.linalg.norm((x - y)[1:], axis=(0, 3)) / np.linalg.norm(y[1:], axis=(0, 3))
    phases = np.angle((x[1:] * y[1:].conj()).sum(axis=(0, 3)), deg=True)
    for ax, a, title, cmap, lim in zip(
        axes,
        [per, phases],
        ["Relative complex L2", "Phase of summed complex inner product (°)"],
        ["viridis", "RdBu_r"],
        [(0, float(per.max())), (-float(abs(phases).max()), float(abs(phases).max()))],
    ):
        im = ax.imshow(a, aspect="auto", cmap=cmap, vmin=lim[0], vmax=lim[1])
        fig.colorbar(im, ax=ax)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xticks(range(8), [f"{f / 1e6:.0f}" for f in rf[:, 0]], rotation=45)
        ax.set_xlabel("USB lower frequency (MHz)")
        ax.set_title(title)
        for i in range(len(labels)):
            for j in range(8):
                rgb = im.cmap(im.norm(a[i, j]))[:3]
                lum = np.dot(
                    [0.2126, 0.7152, 0.0722],
                    np.where(
                        np.array(rgb) <= 0.04045,
                        np.array(rgb) / 12.92,
                        ((np.array(rgb) + 0.055) / 1.055) ** 2.4,
                    ),
                )
                color = "black" if lum > 0.179 else "white"
                ax.text(
                    j,
                    i,
                    f"{a[i, j]:.3f}" if ax is axes[0] else f"{a[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=color,
                )
    fig.suptitle(
        "RDV70 CPU versus published DiFX · full windows 20:50:16–36 UTC · all 32 bins"
    )
    fig.savefig(out / "six_station_summary.png", dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "scratch", "charts"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--overlap", type=Path, help="independent three-station CPU covariance NPY"
    )
    a = p.parse_args()
    ref = np.load(a.data / "swin_reference.npz")
    sel = ref["present"].all(axis=(1, 2))
    times = ref["requested_centers_sod"][sel].astype(int)
    raw = np.array(
        [
            np.fromfile(a.scratch / f"cor_{t}.c128", "<c16").reshape(21, 8, 32)
            for t in times
        ]
    )
    frames = np.array([np.fromfile(a.scratch / f"cor_{t}.u32", "<u4") for t in times])
    assert (frames[1:] == 500000).all() and (
        (frames[0] > 0) & (frames[0] < 500000)
    ).all()
    cpu = raw / frames[:, :, None, None]
    external = ref["visibility"][sel].astype(complex)
    weight = ref["weight"][sel]
    rf = ref["rf_hz"]
    xc, yc = rho(cpu), rho(external)
    xs, ys = shape(cpu), shape(external)
    xt, yt = closure(xc), closure(yc)
    delta = angle(xc, yc)
    closures = angle(xt, yt)
    assert (
        np.isfinite(closures).all() and np.isfinite(delta).all() and np.all(weight > 0)
    )
    np.savez_compressed(
        a.data / "six_station_comparison.npz",
        centers_sod=times,
        rf_hz=rf,
        names=NAMES,
        pairs=PAIRS,
        triangles=TRI,
        polarization="RR",
        mjd=54656,
        raw_sum=raw,
        valid_window_ffts=frames,
        cpu_cov=cpu,
        difx_cov=external,
        difx_weight=weight,
        cpu_rho=xc,
        difx_rho=yc,
        cpu_minus_difx_rho=xc - yc,
        cpu_auto_shape=xs,
        difx_auto_shape=ys,
        cpu_triple_product=xt,
        difx_triple_product=yt,
        baseline_phase_residual_deg=delta,
        closure_phase_residual_deg=closures,
    )
    # Portable complete reference and reconstruction; avoid redundant large derived tensors in git.
    np.savez_compressed(
        a.charts / "all_cells.npz",
        requested_centers_sod=ref["requested_centers_sod"],
        difx_visibility=ref["visibility"],
        difx_weight=ref["weight"],
        difx_uvw_m=ref["uvw_m"],
        present=ref["present"],
        cpu_centers_sod=times,
        cpu_raw_sum=raw,
        cpu_valid_ffts=frames,
        rf_hz=rf,
        stations=NAMES,
        pairs=PAIRS,
        polarization="RR",
        mjd=54656,
    )
    with compressed_csv(a.data / "six_station_comparison.csv.gz") as file:
        wr = csv.writer(file)
        wr.writerow(
            [
                "mjd",
                "center_sod",
                "left",
                "right",
                "if",
                "fine",
                "rf_hz",
                "accepted_ffts",
                "difx_weight",
                "cpu_cov_re",
                "cpu_cov_im",
                "difx_cov_native_re",
                "difx_cov_native_im",
                "cpu_rho_re",
                "cpu_rho_im",
                "difx_rho_re",
                "difx_rho_im",
                "rho_delta_abs",
                "phase_delta_deg",
                "cpu_auto_unitmean",
                "difx_auto_unitmean",
            ]
        )
        for t, pair, b, k in np.ndindex(cpu.shape):
            i, j = PAIRS[pair]
            x = cpu[t, pair, b, k]
            y = external[t, pair, b, k]
            u = xc[t, pair, b, k]
            v = yc[t, pair, b, k]
            wr.writerow(
                [
                    54656,
                    times[t],
                    NAMES[i],
                    NAMES[j],
                    b,
                    k,
                    int(rf[b, k]),
                    frames[t, pair],
                    weight[t, pair, b],
                    x.real,
                    x.imag,
                    y.real,
                    y.imag,
                    u.real,
                    u.imag,
                    v.real,
                    v.imag,
                    abs(u - v),
                    delta[t, pair, b, k],
                    xs[t, i, b, k] if i == j else "",
                    ys[t, i, b, k] if i == j else "",
                ]
            )
    with compressed_csv(a.data / "six_station_closure.csv.gz") as file:
        wr = csv.writer(file)
        wr.writerow(
            [
                "mjd",
                "center_sod",
                "a",
                "b",
                "c",
                "if",
                "fine",
                "rf_hz",
                "cpu_phase_deg",
                "difx_phase_deg",
                "wrapped_residual_deg",
            ]
        )
        for t, c, b, k in np.ndindex(xt.shape):
            wr.writerow(
                [
                    54656,
                    times[t],
                    *(NAMES[i] for i in TRI[c]),
                    b,
                    k,
                    int(rf[b, k]),
                    np.angle(xt[t, c, b, k], deg=True),
                    np.angle(yt[t, c, b, k], deg=True),
                    closures[t, c, b, k],
                ]
            )
    meta = dict(
        reference_cells=cpu.size,
        cross_cells=xc[:, CROSS].size,
        auto_cells=xs.size,
        closure_cells=xt.size,
        first_window_fft_range=[int(frames[0].min()), int(frames[0].max())],
        full_window_fft_count=500000,
    )
    for name, s in [
        ("all", slice(None)),
        ("partial", slice(0, 1)),
        ("full", slice(1, None)),
    ]:
        meta[name] = {}
        for label, bs in [("all", slice(None)), ("X", slice(0, 4)), ("S", slice(4, 8))]:
            x = xc[s][:, CROSS, bs]
            y = yc[s][:, CROSS, bs]
            d = abs(closures[s][:, :, bs])
            ampl = abs(yt[s][:, :, bs])
            strong = ampl >= np.quantile(ampl, 0.90)
            meta[name][label] = dict(
                cross_complex_relative_l2=rel(x, y),
                cross_amplitude_relative_l2=rel(abs(x), abs(y)),
                auto_shape_relative_l2=rel(xs[s][:, :, bs], ys[s][:, :, bs]),
                cross_phase_abs_percentiles_deg=np.percentile(
                    abs(angle(x, y)), [50, 90, 99]
                ).tolist(),
                closure_phase_abs_percentiles_deg=np.percentile(
                    d, [50, 90, 99]
                ).tolist(),
                highest_decile_difx_triple_amplitude_threshold=float(
                    np.quantile(ampl, 0.9)
                ),
                highest_decile_closure_abs_percentiles_deg=np.percentile(
                    d[strong], [50, 90, 99]
                ).tolist(),
            )
    if a.overlap:
        old = np.load(a.overlap)
        common = [0, 4, 5]
        baseline = []
        aut = []
        for wi, t in enumerate((75017, 75019)):
            ti = int(np.flatnonzero(times == t)[0])
            for j, i in enumerate(common):
                for k in range(j, len(common)):
                    station = common[k]
                    z = cpu[ti, PAIRS.index((i, station)), [0, 4]]
                    orig = old[wi, :, :, j, k]
                    (aut if i == station else baseline).append(rel(z, orig))
        meta["independent_overlap"] = {
            "hermitian_cells": int(old.size),
            "packed_unique_cells": 2 * 2 * 32 * 6,
            "maximum_per_baseline_cross_relative_l2": max(baseline),
            "maximum_per_auto_relative_l2": max(aut),
        }
    (a.charts / "comparison.json").write_text(json.dumps(meta, indent=2) + "\n")
    render(a.charts, times, rf, xc, yc, xs, ys, xt, yt)


if __name__ == "__main__":
    main()
