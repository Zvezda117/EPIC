"""Plot every resident timing sample, stage, kernel group and frozen decision in the saved measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

COLORS = dict(
    moff_cached="#007d83",
    fx_3d="#ce5d24",
    moff_uncached="#7867a1",
    moff_asdsip="#2f668e",
)
LABEL = dict(
    moff_cached="cached butterfly",
    fx_3d="3D FX",
    moff_uncached="uncached butterfly",
    moff_asdsip="native SiP",
)


def dump(out, name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def style(ax):
    ax.grid(axis="y", alpha=0.23)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, pdf, out, name):
    fig.tight_layout(rect=(0, 0.012, 1, 0.94))
    pdf.savefig(fig)
    fig.savefig(out / (name + ".png"), dpi=118)
    plt.close(fig)


def make(result, out):
    out.mkdir(parents=True, exist_ok=True)
    read = lambda k: json.loads((result / (k + ".json")).read_text())
    rows = []
    stages = []
    work = []
    summ = []
    groups = []
    with PdfPages(out / "performance.pdf") as pdf:
        for station, aperture, prefix in [
            ("TART", "bilinear", "tart-timing"),
            ("AAVS2", "bilinear", "aavs2-timing"),
            ("TART", "EPIC GCF", "ghana-sip"),
            ("AAVS2", "EPIC GCF", "aavs2_small-sip"),
        ]:
            data = [read(prefix + "-" + str(i)) for i in range(3)]
            fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.6), sharex=True)
            fig.suptitle(
                f"{station}   |   {aperture}   |   Every device-resident timing"
            )
            for col, (case0, ax) in enumerate(zip(data[0]["cases"], axes.flat)):
                n, t = case0["n"], case0["t"]
                for proc, d in enumerate(data):
                    c = d["cases"][col]
                    assert (c["n"], c["t"]) == (n, t)
                    id = dict(
                        station=station, aperture=aperture, N=n, T=t, process=proc
                    )
                    for k in [
                        "setup_grid_ms",
                        "setup_direction_ms",
                        "geometry_h2d_ms",
                        "input_h2d_ms",
                        "output_d2h_ms",
                        "covariance_ms",
                        "fx_imaging_ms",
                    ]:
                        stages.append(dict(**id, stage=k, ms=c[k]))
                    work.append(
                        dict(
                            **id,
                            load_ms=d["load_ms"],
                            fft_plan_ms=d["fft_plan_ms"],
                            matched_scaled_max=c["matched_scaled_max"],
                            xx_rel_l2_10=c["model_relative_l2_xx"]["10"],
                            xx_rel_l2_90=c["model_relative_l2_xx"]["90"],
                            antenna_order=" ".join(map(str, c["antenna_indices"])),
                        )
                    )
                    for k, v in c["resident_ms"].items():
                        assert len(v) == 30
                        rows.extend(
                            dict(**id, method=k, iteration=i + 1, ms=ms)
                            for i, ms in enumerate(v)
                        )
                        summ.append(
                            dict(
                                **id,
                                method=k,
                                p05_ms=np.percentile(v, 5),
                                p50_ms=np.median(v),
                                p95_ms=np.percentile(v, 95),
                                max_ms=max(v),
                            )
                        )
                        ax.plot(
                            np.arange(1, 31) + 30 * proc,
                            v,
                            lw=0.85,
                            marker=".",
                            ms=2.4,
                            color=COLORS[k],
                            label=LABEL[k] if proc == 0 else None,
                        )
                for boundary in (30.5, 60.5):
                    ax.axvline(boundary, color=".7", ls=":", lw=1)
                ax.set(
                    title=f"N = {n}   ·   T = {t}",
                    ylabel="Wall time (ms)",
                    yscale="log",
                    xlabel="Iteration, three fresh processes",
                )
                style(ax)
            axes[0, 0].legend(fontsize=7, ncol=2)
            save(fig, pdf, out, prefix)
        dump(out, "resident_samples", rows)
        dump(out, "resident_percentiles", summ)
        dump(out, "stages", stages)
        dump(out, "workloads", work)
        for station in ("TART", "AAVS2"):
            subset = [r for r in stages if r["station"] == station]
            keys = list(dict.fromkeys((r["aperture"], r["N"], r["T"]) for r in subset))
            names = list(dict.fromkeys(r["stage"] for r in subset))
            fig, axes = plt.subplots(
                1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [2, 1]}
            )
            for i, k in enumerate(names):
                ys = [
                    [
                        r["ms"]
                        for r in subset
                        if (r["aperture"], r["N"], r["T"]) == case and r["stage"] == k
                    ]
                    for case in keys
                ]
                axes[0].plot(
                    range(len(keys)),
                    np.median(ys, axis=1),
                    ".-",
                    ms=5,
                    label=k.removesuffix("_ms"),
                )
                axes[0].scatter(
                    np.repeat(np.arange(len(keys)), 3), np.ravel(ys), s=5, alpha=0.4
                )
            axes[0].set(
                yscale="log",
                title="Preparation, I/O and individual FX stages",
                ylabel="ms (synchronized)",
                xticks=range(len(keys)),
                xticklabels=[f"{a.split()[0]}\n{n}/{t}" for a, n, t in keys],
            )
            axes[0].legend(fontsize=7, ncol=2)
            style(axes[0])
            w = [r for r in work if r["station"] == station]
            for k in ["xx_rel_l2_10", "xx_rel_l2_90", "matched_scaled_max"]:
                axes[1].plot(
                    range(len(keys)),
                    [
                        np.median(
                            [r[k] for r in w if (r["aperture"], r["N"], r["T"]) == case]
                        )
                        for case in keys
                    ],
                    ".-",
                    label=k,
                )
            axes[1].axhline(0.05, ls=":", color="grey")
            axes[1].set(
                yscale="log",
                title="Model and arithmetic errors",
                xticks=range(len(keys)),
                xticklabels=[f"{n}/{t}" for _, n, t in keys],
            )
            axes[1].legend(fontsize=7)
            style(axes[1])
            fig.suptitle(station + "   |   Stage costs and paired image errors")
            save(fig, pdf, out, "stages-" + station.lower())
        compact = read("full-array-compact-grid-npu1")["records"]
        cr = []
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        fig.suptitle("Occupied-cell gridding   |   All 20 paired calls, native SiP")
        for c, ax in zip(compact, axes.flat):
            for k, v in c["timing_ms"].items():
                cr.extend(
                    dict(
                        station=c["input_name"],
                        N=c["n"],
                        T=c["t"],
                        method=k,
                        pair=i + 1,
                        ms=ms,
                    )
                    for i, ms in enumerate(v)
                )
                ax.plot(range(1, len(v) + 1), v, ".-", label=k)
            ax.set(
                title=f"{c['input_name']}  ·  N={c['n']}, T={c['t']}",
                ylabel="ms",
                xlabel="Pair",
            )
            ax.legend(fontsize=8)
            style(ax)
        dump(out, "compact_pairs", cr)
        save(fig, pdf, out, "compact-pairs")
        fft = read("tart-epic-fft-ablation")["records"]
        dump(out, "fft_pairs", fft)
        cold = [
            dict(
                station=station,
                input_bytes=d["input_bytes"],
                observation_s=d["observation_seconds"],
                **r,
            )
            for station in ["tart", "aavs2"]
            for d in [read(station + "-cli")]
            for r in d["records"]
        ]
        dump(out, "cold_cli", cold)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle("TART paired FFT ablation and cold file-to-image measurements")
        for k in ("butterfly", "asdsip"):
            sub = [r for r in fft if r["fft"] == k]
            axes[0].plot(
                [r["pair"] + 1 for r in sub], [r["ms"] for r in sub], ".-", label=k
            )
        axes[0].set(xlabel="Pair", ylabel="Resident time (ms)")
        axes[0].legend()
        style(axes[0])
        axes[1].bar(
            [r["station"] + "\n" + r["backend"] for r in cold],
            [r["wall_s"] for r in cold],
            color=["#047e80", "#bf5625"] * 2,
        )
        axes[1].set(
            ylabel="Cold CLI wall time (s)",
            title="One new process per file and backend",
        )
        style(axes[1])
        save(fig, pdf, out, "fft-cold")
        kern = []
        for file in ("tart-cann-kernels-npu1", "tart-compact-grid-cann-npu1"):
            d = read(file)
            for p, rec in d["paths"].items():
                rs = rec["groups"]
                kern.extend(dict(capture=file, path=p, **a) for a in rs)
                fig, ax = plt.subplots(figsize=(9, max(3.4, len(rs) * 0.25 + 1.4)))
                y = np.arange(len(rs))
                ax.barh(y, [r["total_us"] for r in rs], color="#317e84")
                ax.set(
                    yticks=y,
                    yticklabels=[
                        f"{r['op']} · {r['core']} · n={r['count']}" for r in rs
                    ],
                    xlabel="Sum of device-task durations (µs)",
                    xscale="log",
                )
                ax.invert_yaxis()
                ax.tick_params(labelsize=8)
                fig.suptitle(
                    f"TART CANN  ·  {p}   |   {rec['kernel_count']} recorded tasks"
                )
                save(fig, pdf, out, "cann-" + file.split("-")[1] + "-" + p)
        dump(out, "kernel_groups", kern)
        frozen = read("aavs2-frozen")
        scores = read("aavs2-heldout")["comparisons"]
        dump(out, "holdout_decisions", scores)
        pred = [
            dict(
                n=c["n"],
                t=c["t"],
                radius=c["radius"],
                footprint_pred=c["footprint_predicted_xx"],
                cheap_pred=c["cheap_predicted_xx"],
                moff_ms=c["model_ms"][0],
                fx_ms=c["model_ms"][1],
                response_setup_ms=c["cpu_response_setup_ms"],
            )
            for c in frozen["predictions"]
        ]
        dump(out, "frozen_predictions", pred)
        rules = list(dict.fromkeys(r["rule"] for r in scores))
        cases = [(p["n"], p["t"], p["radius"]) for p in pred]
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), height_ratios=[1, 1])
        fig.suptitle(
            "Frozen AAVS2 holdout   |   Decisions, latency cost and XX quality"
        )
        mat = np.array(
            [
                [
                    next(
                        r
                        for r in scores
                        if (r["n"], r["t"], r["radius"]) == c and r["rule"] == s
                    )
                    for c in cases
                ]
                for s in rules
            ]
        )
        vals = np.array([[r["hot_ratio"] for r in row] for row in mat])
        im = axes[0].imshow(
            np.log10(vals),
            aspect="auto",
            cmap="Blues",
            vmin=0,
            vmax=max(1, np.log10(vals).max()),
        )
        for i, row in enumerate(mat):
            for j, r in enumerate(row):
                axes[0].text(
                    j,
                    i,
                    ("FX" if r["choice"] == "fx_3d" else "M")
                    + ("" if r["accepted_correctly"] else " ×"),
                    ha="center",
                    va="center",
                    color="white" if np.log10(r["hot_ratio"]) > 0.65 else "black",
                    fontsize=8,
                )
        labels = [f"{n}/{t}/{r}°" for n, t, r in cases]
        axes[0].set(
            yticks=range(len(rules)),
            yticklabels=rules,
            xticks=range(len(cases)),
            xticklabels=labels,
        )
        fig.colorbar(im, ax=axes[0], label="log10 hot time / qualified optimum")
        for k, lbl in [
            ("footprint_pred", "Footprint prediction"),
            ("cheap_pred", "Cheap prediction"),
        ]:
            axes[1].plot(range(8), [p[k] for p in pred], ".-", label=lbl)
        axes[1].plot(
            range(8), [r["xx_l2"] for r in mat[0]], "o-", label="Measured MOFF error"
        )
        axes[1].axhline(0.05, color=".3", ls=":", label="5% criterion")
        axes[1].set(
            xticks=range(8),
            xticklabels=labels,
            ylabel="Relative L2",
            xlabel="N / T / field radius",
        )
        axes[1].legend(ncol=2, fontsize=8)
        style(axes[1])
        save(fig, pdf, out, "holdout")
    print(
        len(rows),
        "resident samples;",
        len(cr),
        "compact measurements;",
        len(kern),
        "kernel groups;",
        len(scores),
        "decisions",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    make(args.results, args.output)
