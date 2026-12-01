"""Enumerate every SWIN header and complex channel in the fixed RDV70 release."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
from itertools import combinations_with_replacement

import numpy as np

HEADER = struct.Struct("<Iiiidiii2sidddd")
NAMES = ("KK", "KP", "LA", "NL", "NY", "ON")
PAIRS = list(combinations_with_replacement(range(6), 2))
SWIN_SHA = "9a942cbc06ea6590561b719a3c7a5903de9d488aba29614fbf93725d005bd446"
CHAN = 32


def parse(raw):
    inp = (raw / "reference_1.input").read_text()
    vals = dict(line.split(":", 1) for line in inp.splitlines() if ":" in line)
    nfreq = int(vals["FREQ ENTRIES"])
    lo = np.array([float(vals[f"FREQ (MHZ) {b}"]) * 1e6 for b in range(nfreq)])
    for b in range(nfreq):
        assert (
            vals[f"SIDEBAND {b}"].strip() == "U"
            and int(vals[f"NUM CHANNELS {b}"]) == CHAN
        )
    rf = lo[:, None] + np.arange(CHAN) * 250000.0
    start = int(vals["START SECONDS"])
    width = float(vals["INT TIME (SEC)"])
    requested = np.arange(
        start + width / 2, start + int(vals["EXECUTE TIME (SEC)"]), width
    )
    data = (raw / "DIFX_54656_074996.s0000.b0000").read_bytes()
    stride = HEADER.size + CHAN * 8
    if len(data) % stride or hashlib.sha256(data).hexdigest() != SWIN_SHA:
        raise ValueError("unexpected SWIN bytes")
    vis = np.full(
        (len(requested), len(PAIRS), nfreq, CHAN), complex(np.nan, np.nan), dtype="<c8"
    )
    weight = np.full(vis.shape[:3], np.nan)
    uvw = np.full(vis.shape[:3] + (3,), np.nan)
    for i in range(0, len(data), stride):
        (
            magic,
            version,
            base,
            mjd,
            time,
            config,
            source,
            band,
            pol,
            pulsar_bin,
            w,
            u,
            v,
            z,
        ) = HEADER.unpack_from(data, i)
        if (magic, version, mjd, config, source, pol, pulsar_bin) != (
            0xFF00FF00,
            1,
            54656,
            0,
            0,
            b"RR",
            0,
        ):
            raise ValueError("unexpected SWIN v1 header")
        a, b = divmod(base, 256)
        p = PAIRS.index((a - 1, b - 1))
        (t,) = np.flatnonzero(requested == time)
        if np.isfinite(weight[t, p, band]):
            raise ValueError("duplicate header")
        vis[t, p, band] = np.frombuffer(data, "<c8", CHAN, i + HEADER.size)
        weight[t, p, band] = w
        uvw[t, p, band] = [u, v, z]
    return requested, rf, vis, weight, uvw


def plot_all(path, times, rf, vis, weight):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import SymLogNorm

    present = np.flatnonzero(np.isfinite(weight).any(axis=(1, 2)))
    names = [f"{NAMES[i]}-{NAMES[j]}" for i, j in PAIRS]
    with PdfPages(path) as pdf:
        for b in range(len(rf)):
            block = vis[present, :, b].transpose(1, 0, 2).reshape(-1, CHAN)
            fig, axes = plt.subplots(2, 2, figsize=(11.7, 15.5), layout="constrained")
            fig.suptitle(
                f"RDV70 DiFX archive · RR · IF {b} · {rf[b, 0] / 1e6:.2f} MHz USB\n"
                "21 antenna pairs, each ordered by the 11 published UTC integrations"
            )
            for ax, arr, title in zip(
                axes.flat,
                [block.real, block.imag, abs(block), np.angle(block, deg=True)],
                ["Real visibility", "Imaginary visibility", "Amplitude", "Phase (deg)"],
            ):
                phase = title.startswith("Phase")
                amp = title == "Amplitude"
                scale = max(float(np.max(abs(arr))), 1e-16)
                norm = (
                    None
                    if phase
                    else SymLogNorm(
                        linthresh=0.001 * scale, vmin=0 if amp else -scale, vmax=scale
                    )
                )
                im = ax.imshow(
                    arr,
                    aspect="auto",
                    origin="upper",
                    interpolation="nearest",
                    cmap="twilight" if phase else ("viridis" if amp else "RdBu_r"),
                    norm=norm,
                    **({"vmin": -180, "vmax": 180} if phase else {}),
                )
                ax.set_title(title)
                ax.set_yticks(
                    np.arange(len(names)) * len(present) + (len(present) - 1) / 2,
                    labels=names,
                    fontsize=7,
                )
                ax.set_xticks([0, 8, 16, 24, 31])
                ax.set_xlabel("Fine channel (250 kHz spacing)")
                for k in range(1, len(names)):
                    ax.axhline(k * len(present) - 0.5, color="gray", lw=0.25)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            fig.supxlabel(
                "Within each pair: 20:50:15, :17, :19, :21, :23, :25, :27, :29, :31, :33, :35 UTC. "
                "Native archive units, including autocorrelations; phase physically weak in low-amplitude bins.",
                fontsize=9,
            )
            pdf.savefig(fig, dpi=130)
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--charts", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.charts.mkdir(parents=True, exist_ok=True)
    times, rf, vis, weight, uvw = parse(args.raw)
    present = np.isfinite(weight)
    used = np.flatnonzero(present.any(axis=(1, 2)))
    np.savez_compressed(
        args.output / "swin_reference.npz",
        visibility=vis,
        weight=weight,
        uvw_m=uvw,
        present=present,
        requested_centers_sod=times,
        rf_hz=rf,
        stations=NAMES,
        pairs=PAIRS,
        mjd=54656,
        polarization="RR",
        native_difx_units=True,
        interval_s=2,
    )
    with (args.output / "swin_cells.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "mjd",
                "center_sod",
                "left",
                "right",
                "if",
                "band",
                "fine_channel",
                "rf_hz",
                "polarization",
                "weight",
                "real_native",
                "imag_native",
                "u_m",
                "v_m",
                "w_m",
            ]
        )
        for t, p, b in zip(*present.nonzero()):
            i, j = PAIRS[p]
            for k, z in enumerate(vis[t, p, b]):
                wr.writerow(
                    [
                        54656,
                        int(times[t]),
                        NAMES[i],
                        NAMES[j],
                        b,
                        "X" if b < 4 else "S",
                        k,
                        int(rf[b, k]),
                        "RR",
                        weight[t, p, b],
                        float(z.real),
                        float(z.imag),
                        *uvw[t, p, b],
                    ]
                )
    cross = np.array([i != j for i, j in PAIRS])
    meta = dict(
        sha256=SWIN_SHA,
        mjd=54656,
        polarization="RR",
        requested_centers_sod=times.tolist(),
        present_centers_sod=times[used].tolist(),
        missing_centers_sod=times[~present.any(axis=(1, 2))].tolist(),
        station_order=NAMES,
        pairs=len(PAIRS),
        bands=["X", "S"],
        coarse_frequencies_hz=rf[:, 0].tolist(),
        fine_per_subband=CHAN,
        records=int(present.sum()),
        complex_fine_cells=int(present.sum()) * CHAN,
        cross_cells=int(present[:, cross].sum()) * CHAN,
        auto_cells=int(present[:, ~cross].sum()) * CHAN,
        min_weight=float(np.nanmin(weight)),
        max_weight=float(np.nanmax(weight)),
        weight_range_by_present_time={
            int(times[t]): [float(np.nanmin(weight[t])), float(np.nanmax(weight[t]))]
            for t in used
        },
        non_finite_stored_cells=int((~np.isfinite(vis[present])).sum()),
        zero_or_negative_weights=int((weight[present] <= 0).sum()),
        missing_last_axis="NaN denotes an unpublished integration. SWIN weight is per 32-channel spectrum, not per-bin flag.",
    )
    (args.charts / "inventory.json").write_text(json.dumps(meta, indent=2) + "\n")
    plot_all(args.charts / "swin_all_reference.pdf", times, rf, vis, weight)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
