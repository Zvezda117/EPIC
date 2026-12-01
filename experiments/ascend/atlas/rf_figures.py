"""Create the RF atlas (full arrays, tabular data, printable plots and channel browser)."""

import argparse
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HANDS = ["XX", "XY", "YX", "YY"]
EXPECTED = ["XX", "YY", "ReXY", "ImXY"]
KINDS = ["fx_3d", "epic_bilinear"]
BASELINES = [(0, 1), (1, 2), (2, 0)]
TOP = ["KK–NY", "NY–ON", "ON–KK"]


def rel(a, b):
    return float(
        np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-30)
    )


def normalized(cov):
    d = cov.diagonal(axis1=-2, axis2=-1).real
    den = np.sqrt(d[..., None, :] * d[..., :, None])
    return np.divide(cov, den, out=np.zeros_like(cov), where=den > 0)


def saved(fig, path):
    fig.savefig(path, dpi=125, bbox_inches="tight")
    plt.close(fig)


def draw_waterfall(root, figdir, summary):
    t = np.load(root / "ata_axes.npz")["time_s"]
    frequency = np.load(root / "ata_axes.npz")["rf_hz"]
    cat = {}
    hands = [(0, 2), (0, 3), (1, 2), (1, 3)]
    for stream in ["voltage", "tracked"]:
        cpu = np.load(root / f"ata_cov_{stream}_cpu.npy")
        npu = np.load(root / f"ata_cov_{stream}_npu.npy")
        error = npu - cpu
        cc, cn = normalized(cpu), normalized(npu)
        cat[f"cov_difference_{stream}"] = error
        cat[f"coherence_{stream}_cpu"] = cc[:, :, 0:2, 2:4]
        cat[f"coherence_{stream}_npu"] = cn[:, :, 0:2, 2:4]
        cat[f"valid_{stream}"] = np.all(
            cpu.diagonal(axis1=-2, axis2=-1).real > 0, axis=-1
        )
        summary[f"ata_cov_{stream}"] = dict(
            relative_l2=rel(npu, cpu), max_abs_adu2=float(np.max(abs(error)))
        )
        long_cpu = normalized(cpu.mean(axis=0, dtype=np.complex128))
        long_npu = normalized(npu.mean(axis=0, dtype=np.complex128))
        offset_khz = (frequency - 8417525000.0) / 1000.0
        with (figdir / f"ata_frequency_{stream}.csv").open("w") as table:
            writer = csv.writer(table)
            writer.writerow(
                [
                    "rf_hz",
                    "hand",
                    "cpu_real",
                    "cpu_imag",
                    "npu_real",
                    "npu_imag",
                    "error_real",
                    "error_imag",
                    "absolute_complex_error",
                    "valid",
                ]
            )
            phase_fig, phase_ax = plt.subplots(
                4, 3, figsize=(13, 9), layout="constrained"
            )
            for h, (ia, ib) in enumerate(hands):
                v, r = long_npu[:, ia, ib], long_cpu[:, ia, ib]
                for j, hz in enumerate(frequency):
                    error = v[j] - r[j]
                    writer.writerow(
                        [
                            hz,
                            HANDS[h],
                            r[j].real,
                            r[j].imag,
                            v[j].real,
                            v[j].imag,
                            error.real,
                            error.imag,
                            abs(error),
                            bool(cat[f"valid_{stream}"][:, j].all()),
                        ]
                    )
                for col, component in enumerate(("real", "imag")):
                    ax = phase_ax[h, col]
                    ax.plot(offset_khz, getattr(r, component), "k-", label="CPU")
                    ax.plot(offset_khz, getattr(v, component), "C1:", label="910C")
                    ax.set_title(f"{HANDS[h]} · {component} coherence")
                    ax.legend(fontsize=7)
                phase_ax[h, 2].plot(offset_khz, abs(v - r), linewidth=0.8)
                phase_ax[h, 2].set_title(f"{HANDS[h]} · absolute complex error")
            for ax in phase_ax.flat:
                ax.set_xlabel("Offset from 8417.525 MHz (kHz)")
            phase_fig.suptitle(f"ATA / Psyche · 16.384 s integrated · {stream}")
            saved(phase_fig, figdir / f"ata_spectrum_{stream}.png")
        fig, ax = plt.subplots(4, 3, figsize=(13, 10), constrained_layout=True)
        for h, (a, b) in enumerate(hands):
            ref = abs(cc[:, :, a, b])
            actual = abs(cn[:, :, a, b])
            diff = abs(actual - ref)
            for col, (label, x) in enumerate(
                [
                    ("CPU |coherence|", ref),
                    ("910C |coherence|", actual),
                    ("absolute difference", diff),
                ]
            ):
                im = ax[h, col].imshow(
                    x,
                    extent=[
                        (frequency[0] - 8417525000 - 62.5) / 1e3,
                        (frequency[-1] - 8417525000 + 62.5) / 1e3,
                        t[-1] + 0.004,
                        t[0] - 0.004,
                    ],
                    origin="upper",
                    aspect="auto",
                    vmin=0,
                    vmax=1 if col < 2 else max(diff.max(), 1e-15),
                    cmap="viridis" if col < 2 else "magma",
                    interpolation="nearest",
                )
                ax[h, col].set_title(f"{HANDS[h]} · {label}")
                ax[h, col].set_xlabel("Offset (kHz)")
                ax[h, col].set_ylabel("Time since first sample (s)")
                fig.colorbar(im, ax=ax[h, col], shrink=0.8)
        fig.suptitle(
            f"ATA / Psyche · complete 16.384 s · {stream} · mean over 16 FFTs (0.128 s)"
        )
        saved(fig, figdir / f"ata_waterfall_{stream}.png")
    for k, v in cat.items():
        np.save(root / f"ata_{k}.npy", v)


def images(root, figdir, summary):
    with np.load(root / "ata_images_cpu.npz") as z:
        axis = z["direction_cosine_axis"]
        freq = z["rf_hz"]
        ref = {k: z[k] for k in KINDS}
    with np.load(root / "ata_images_npu.npz") as z:
        device = {k: z[k] for k in KINDS}
    model_components(root, figdir, axis, freq, ref, summary)
    # An explicit model comparison between the two measured NPU images.
    ref["epic_vs_fx"] = device["fx_3d"]
    device["epic_vs_fx"] = device["epic_bilinear"]
    diff = {k: device[k] - ref[k] for k in ref}
    np.savez(
        root / "ata_image_difference.npz",
        **diff,
        direction_cosine_axis=axis,
        rf_hz=freq,
        valid_sky=np.ones((16, 16), bool),
    )
    scales = {}
    with (figdir / "ata_image_metrics.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "rf_index",
                "rf_hz",
                "backend",
                "plane",
                "n_pixels",
                "ref_peak_abs_ADU2",
                "max_abs_err_ADU2",
                "rms_err_ADU2",
                "relative_L2",
            ]
        )
        for kind in ref:
            summary[f"ata_image_{kind}"] = dict(
                relative_l2=rel(device[kind], ref[kind]),
                max_abs_adu2=float(np.max(abs(diff[kind]))),
            )
            for c, hz in enumerate(freq):
                for h, name in enumerate(EXPECTED):
                    r = ref[kind][c, :, :, h]
                    d = diff[kind][c, :, :, h]
                    wr.writerow(
                        [
                            c,
                            hz,
                            kind,
                            name,
                            r.size,
                            np.max(abs(r)),
                            np.max(abs(d)),
                            np.sqrt(np.mean(d * d)),
                            rel(r + d, r),
                        ]
                    )
            for h in range(4):
                r = ref[kind][:, :, :, h]
                v = device[kind][:, :, :, h]
                d = diff[kind][:, :, :, h]
                scale = np.maximum(abs(r).max(axis=(1, 2)), abs(v).max(axis=(1, 2)))
                err = abs(d).max(axis=(1, 2))
                scales[f"{kind}_{h}"] = [scale.tolist(), err.tolist()]
                for which, a, lim in [
                    ("cpu", r, scale),
                    ("npu", v, scale),
                    ("diff", d, err),
                ]:
                    x = (
                        np.clip(a / np.maximum(lim[:, None, None], 1e-30), -1, 1) * 0.5
                        + 0.5
                    )
                    rgb = matplotlib.colormaps["RdBu_r"](x, bytes=True)[..., :3]
                    sprite = (
                        rgb[:, ::-1]
                        .reshape(32, 32, 16, 16, 3)
                        .transpose(0, 2, 1, 3, 4)
                        .reshape(512, 512, 3)
                    )
                    Image.fromarray(sprite).save(figdir / f"ata_{kind}_{h}_{which}.png")
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for h, name in enumerate(EXPECTED):
        for kind in ref:
            numerator = np.linalg.norm(diff[kind][..., h], axis=(1, 2))
            denominator = np.linalg.norm(ref[kind][..., h], axis=(1, 2))
            ax.flat[h].semilogy(
                (freq - 8417525000.0) / 1000.0,
                numerator / np.maximum(denominator, 1e-30),
                label=kind,
                linewidth=0.9,
            )
        ax.flat[h].set_title(name)
        ax.flat[h].set_xlabel("Offset from 8417.525 MHz (kHz)")
        ax.flat[h].set_ylabel("Image relative L2")
        ax.flat[h].legend()
    saved(fig, figdir / "ata_image_error_frequency.png")
    c = int(np.argmin(abs(freq - 8417541000.0)))
    for kind in ref:
        fig, axs = plt.subplots(4, 3, figsize=(11, 10), layout="constrained")
        for h, name in enumerate(EXPECTED):
            r = ref[kind][c, :, :, h]
            v = device[kind][c, :, :, h]
            d = v - r
            scale = max(abs(r).max(), abs(v).max())
            for ax, a, lim, label in zip(
                axs[h],
                [r, v, d],
                [scale, scale, max(abs(d).max(), 1e-12)],
                ["910C FX", "910C EPIC", "EPIC minus FX"]
                if kind == "epic_vs_fx"
                else ["CPU field sum", "910C", "910C minus CPU"],
            ):
                im = ax.imshow(
                    a,
                    origin="lower",
                    extent=[
                        (axis[0] - (axis[1] - axis[0]) / 2) * 1e3,
                        (axis[-1] + (axis[1] - axis[0]) / 2) * 1e3,
                        (axis[0] - (axis[1] - axis[0]) / 2) * 1e3,
                        (axis[-1] + (axis[1] - axis[0]) / 2) * 1e3,
                    ],
                    cmap="RdBu_r",
                    vmin=-lim,
                    vmax=lim,
                    interpolation="nearest",
                )
                ax.set_title(f"{name} · {label}", fontsize=9)
                ax.set_xlabel("l × 1000")
                ax.set_ylabel("m × 1000")
                fig.colorbar(im, ax=ax, shrink=0.63)
        fig.suptitle(
            f"ATA two-station fringe response · {kind} · {freq[c] / 1e6:.6f} MHz · ADU²"
        )
        saved(fig, figdir / f"ata_carrier_{kind}.png")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>ATA 全频道干涉响应</title><style>body{font:17px system-ui;max-width:940px;margin:2em auto;padding:0 1em;color:#132f43}label{display:inline-block;margin:.5em}main{display:flex;gap:1em;flex-wrap:wrap}figure{margin:.4em}canvas{width:245px;height:245px;image-rendering:pixelated;border:1px solid #bbb}p{line-height:1.65}small{display:block}</style><h1>ATA 双天线干涉响应</h1><p>全部 1,024 个频道。每幅图对应 16.384 秒平均，已按飞船星历消条纹及扣除各天线自项。水平方向 l、垂直方向 m 向上增加。每个像素均有独立 CPU 电场求和参考。颜色蓝、白、红对应 −上限、0、+上限。</p><label>后端 <select id="kind"><option value="fx_3d">三维 FX</option><option value="epic_bilinear">EPIC/MOFF 双线性孔径</option><option value="epic_vs_fx">昇腾 EPIC 与 FX</option></select></label><label>极化 <select id="pol"><option>XX</option><option>YY</option><option>ReXY</option><option>ImXY</option></select></label><label>频道 <input id="num" type="number" min="0" max="1023" value="640"></label><input id="slider" type="range" min="0" max="1023" value="640"><p id="rf"></p><main id="imgs"></main><script>const scales=SCALES;
const kin=document.querySelector('#kind'),pol=document.querySelector('#pol'),num=document.querySelector('#num'),slider=document.querySelector('#slider');
function update(){const i=Number(num.value);if(!Number.isInteger(i)||i<0||i>1023)return;slider.value=i;const key=kin.value+'_'+pol.selectedIndex;
rf.textContent=((8417461000+i*125)/1e6).toFixed(6)+' MHz · 角坐标格距 1/(16×512)';imgs.replaceChildren();
['cpu','npu','diff'].forEach((type,j)=>{const fig=document.createElement('figure');const cap=document.createElement('figcaption');cap.textContent=(kin.value==='epic_vs_fx'?['昇腾 FX','昇腾 EPIC','EPIC 减 FX']:['CPU 双精度电场','昇腾 910C','昇腾减 CPU'])[j];const canvas=document.createElement('canvas');canvas.width=canvas.height=16;fig.append(cap,canvas);const val=document.createElement('small');val.textContent='对称色标上限 '+scales[key][j===2?1:0][i].toPrecision(5)+' ADU²';fig.append(val);imgs.append(fig);const img=new Image();img.onload=()=>canvas.getContext('2d').drawImage(img,(i%32)*16,Math.floor(i/32)*16,16,16,0,0,16,16);img.src='ata_'+key+'_'+type+'.png'});}
num.oninput=kin.onchange=pol.onchange=update;slider.oninput=()=>{num.value=slider.value;update()};update();</script></html>"""
    (figdir / "ata_channels.html").write_text(
        html.replace("SCALES", json.dumps(scales, separators=(",", ":")))
    )


def model_components(root, out, axis, frequency, ref, summary):
    positions = np.load(root / "ata_axes.npz")["signed_tangent_positions"]
    baseline = positions[0] - positions[1]
    dir_l, dir_m = np.meshgrid(axis, axis)
    uv_distance = baseline[0] * dir_l + baseline[1] * dir_m
    rate = 2j * np.pi * frequency[:, None, None] / 299792458.0
    phase = np.exp(rate * uv_distance[None])
    cov = np.load(root / "ata_cov_tracked_cpu.npy", mmap_mode="r").mean(axis=0)

    def vis(first, second):
        return cov[:, first, second, None, None]

    xx = 2 * (phase * vis(0, 2)).real
    yy = 2 * (phase * vis(1, 3)).real
    xy = phase * vis(0, 3) + phase.conj() * vis(2, 1)
    flat = np.stack((xx, yy, xy.real, xy.imag), axis=-1)
    w_loss = flat - ref["fx_3d"]
    grid_loss = ref["epic_bilinear"] - flat
    np.savez(
        root / "ata_physical_components.npz",
        exact_planar=flat,
        planar_minus_exact_3d=w_loss,
        bilinear_minus_planar=grid_loss,
        rf_hz=frequency,
        direction_cosine_axis=axis,
        valid_sky=np.ones(dir_l.shape, bool),
    )
    center = (dir_l == 0) & (dir_m == 0)
    summary["ata_physical_components"] = {
        "flat_minus_3d_over_3d_l2": rel(flat, ref["fx_3d"]),
        "bilinear_minus_flat_over_3d_l2": float(
            np.linalg.norm(grid_loss.ravel()) / np.linalg.norm(ref["fx_3d"].ravel())
        ),
        "bilinear_vs_3d_center_l2": rel(
            ref["epic_bilinear"][:, center], ref["fx_3d"][:, center]
        ),
        "max_baseline_w_phase_rad": float(
            abs(rate).max()
            * abs(baseline[2])
            * np.max(1 - np.sqrt(1 - dir_l**2 - dir_m**2))
        ),
    }
    components = {
        "omit_w": w_loss,
        "aperture_bilinear": grid_loss,
        "both": w_loss + grid_loss,
    }
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    with (out / "ata_model_components.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "rf_hz",
                "plane",
                "relative_l2_omit_w",
                "relative_l2_aperture",
                "relative_l2_both",
            ]
        )
        for h, name in enumerate(EXPECTED):
            denominator = np.linalg.norm(ref["fx_3d"][..., h], axis=(1, 2))
            curves = [
                np.linalg.norm(v[..., h], axis=(1, 2)) / denominator
                for v in components.values()
            ]
            for label, curve in zip(components, curves):
                axs.flat[h].semilogy(
                    (frequency - 8417525000.0) / 1000.0, curve, label=label
                )
            for i, hz in enumerate(frequency):
                wr.writerow([hz, name, *(line[i] for line in curves)])
            axs.flat[h].set_title(name)
            axs.flat[h].set_xlabel("Offset from 8417.525 MHz (kHz)")
            axs.flat[h].set_ylabel("Residual L2 / exact 3D L2")
            axs.flat[h].legend()
    saved(fig, out / "ata_model_components.png")


def rdv(root, out, summary):
    external = np.load(root / "rdv_external.npz")
    ref = normalized(external["swin"])
    raw_cpu = np.load(root / "rdv_cov_cpu.npy")
    cpu = normalized(raw_cpu)
    raw_npu = np.load(root / "rdv_cov_npu.npy")
    npu = normalized(raw_npu)
    weight = external["weight"]
    freq = external["rf_hz"]

    def pairs(z):
        return np.stack([z[..., a, b] for a, b in BASELINES], axis=2)

    pc, pn, pr = map(pairs, (cpu, npu, ref))
    bc, bn, br = (np.prod(k, axis=2) for k in (pc, pn, pr))
    m = (weight > 0) & np.isfinite(ref) & np.isfinite(npu)

    def phase(d, r):
        return np.angle(d * r.conj(), deg=True)

    save = dict(
        rho_cpu=cpu,
        rho_npu=npu,
        rho_difx=ref,
        error_cpu_difx=cpu - ref,
        error_npu_difx=npu - ref,
        error_npu_cpu=npu - cpu,
        phase_npu_difx_deg=phase(npu, ref),
        phase_cpu_difx_deg=phase(cpu, ref),
        phase_npu_cpu_deg=phase(npu, cpu),
        closure_cpu=bc,
        closure_npu=bn,
        closure_difx=br,
        closure_phase_cpu_difx_deg=phase(bc, br),
        closure_phase_npu_difx_deg=phase(bn, br),
        closure_phase_npu_cpu_deg=phase(bn, bc),
        valid=m,
        phase_defined=m & (abs(ref) > 0) & (abs(cpu) > 0) & (abs(npu) > 0),
        weights=weight,
        frequency_hz=freq,
        closure_valid=np.all(pairs(m), axis=2) & (abs(bn * bc * br) > 0),
        baseline_order=["KK-NY", "NY-ON", "ON-KK"],
    )
    np.savez(root / "rdv_comparison.npz", **save)
    headers = [
        "window_center_sod",
        "band",
        "fine",
        "rf_hz",
        "baseline",
        "weight",
        "valid",
    ]
    for key in ["cpu", "npu", "difx"]:
        headers.extend([key + "_real", key + "_imag"])
    for key in ["npu_cpu", "npu_difx", "cpu_difx"]:
        headers.extend([key + "_abs_complex_residual", key + "_phase_deg"])
    with (out / "rdv_all_spectra.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(headers)
        for wi, center in enumerate(external["center_sod"]):
            for bi, band in enumerate(["X", "S"]):
                for pi, (a, b) in enumerate(BASELINES):
                    for k, hz in enumerate(freq[bi]):
                        ix = (wi, bi, k, a, b)
                        c, n, r = cpu[ix], npu[ix], ref[ix]
                        row = [
                            center,
                            band,
                            k,
                            hz,
                            TOP[pi],
                            weight[ix],
                            m[ix],
                            c.real,
                            c.imag,
                            n.real,
                            n.imag,
                            r.real,
                            r.imag,
                        ]
                        for v, o in [(n, c), (n, r), (c, r)]:
                            row.extend([abs(v - o), phase(v, o)])
                        wr.writerow(row)
    with (out / "rdv_all_closure.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "window_sod",
                "band",
                "fine",
                "rf_hz",
                "valid",
                "cpu_angle_deg",
                "npu_angle_deg",
                "difx_angle_deg",
                "npu_minus_cpu_deg",
                "npu_minus_difx_deg",
                "cpu_minus_difx_deg",
            ]
        )
        for w, center in enumerate(external["center_sod"]):
            for b, band in enumerate(["X", "S"]):
                for k, hz in enumerate(freq[b]):
                    ix = w, b, k
                    vals = [x[ix] for x in (bc, bn, br)]
                    wr.writerow(
                        [
                            center,
                            band,
                            k,
                            hz,
                            save["closure_valid"][ix],
                            *np.angle(vals, deg=True),
                            phase(vals[1], vals[0]),
                            phase(vals[1], vals[2]),
                            phase(vals[0], vals[2]),
                        ]
                    )
    summary["rdv_cov_all"] = dict(
        raw_covariance_l2=rel(raw_npu, raw_cpu),
        normalized_rho_l2=rel(npu, cpu),
        relative_l2=rel(npu, cpu),
        max_abs=float(abs(npu - cpu).max()),
        device_vs_difx_cross_rho_l2=rel(pn, pr),
        valid_complex_cross_bins=int(np.count_nonzero(pairs(m))),
        closure_cpu_npu_max_abs_deg=float(abs(phase(bn, bc)).max()),
    )
    for w in range(2):
        for b, band in enumerate(["X", "S"]):
            summary[f"rdv_{band}_w{w}"] = {
                "unweighted_median_abs_closure_vs_difx_deg": float(
                    np.median(abs(phase(bn[w, b], br[w, b])))
                ),
                "unweighted_p90_abs_closure_vs_difx_deg": float(
                    np.percentile(abs(phase(bn[w, b], br[w, b])), 90)
                ),
                "baseline_order": ["KK-NY", "NY-ON", "ON-KK"],
                "complex_spectral_mean_phase_npu_difx_deg": [
                    float(np.angle(np.vdot(r, n), deg=True))
                    for n, r in zip(pn[w, b], pr[w, b])
                ],
            }
            fig, axs = plt.subplots(4, 3, figsize=(13, 10), layout="constrained")
            hz = freq[b] / 1e6
            for pi in range(3):
                a, n, r = pc[w, b, pi], pn[w, b, pi], pr[w, b, pi]
                for col, (attr, title) in enumerate(
                    [("real", "Real coherence"), ("imag", "Imag coherence")]
                ):
                    for v, label, fmt in [
                        (r, "DiFX", "k.-"),
                        (a, "CPU", "C0--"),
                        (n, "910C", "C3:"),
                    ]:
                        axs[pi, col].plot(
                            hz, getattr(v, attr), fmt, label=label, linewidth=1
                        )
                    axs[pi, col].set_title(f"{TOP[pi]} · {title}", fontsize=9)
                axs[pi, 2].plot(hz, phase(n, r), "C3.-", label="910C − DiFX")
                axs[pi, 2].plot(hz, phase(a, r), "C0--", label="CPU − DiFX")
                axs[pi, 2].plot(hz, phase(n, a), "k:", label="910C − CPU")
                axs[pi, 2].set_title(f"{TOP[pi]} · wrapped residual (deg)", fontsize=9)
            for v, label, fmt in [
                (bc, "CPU", "C0--"),
                (bn, "910C", "C3:"),
                (br, "DiFX", "k.-"),
            ]:
                axs[3, 0].plot(hz, np.angle(v[w, b], deg=True), fmt, label=label)
            axs[3, 0].set_title("Closure angle (deg)")
            axs[3, 1].plot(hz, phase(bn[w, b], br[w, b]), "C3.-", label="910C − DiFX")
            axs[3, 1].plot(hz, phase(bc[w, b], br[w, b]), "C0--", label="CPU − DiFX")
            axs[3, 1].set_title("Closure residual (deg)")
            axs[3, 2].plot(hz, phase(bn[w, b], bc[w, b]), "C3.-", label="910C − CPU")
            axs[3, 2].set_title("Device-only closure residual (deg)")
            for ax in axs.flat:
                ax.grid(alpha=0.2)
                ax.set_xlabel("RF (MHz)")
                ax.legend(fontsize=6)
            fig.suptitle(
                f"RDV70 · RR · {band} · UTC 20:50:{16 + w * 2:02d}–{18 + w * 2:02d} · all 32 fine frequencies"
            )
            saved(fig, out / f"rdv_{band}_w{w}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    draw_waterfall(a.root, a.out, summary)
    images(a.root, a.out, summary)
    rdv(a.root, a.out, summary)
    (a.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (a.out / "arrays.sha256").open("w") as f:
        for p in sorted(a.root.iterdir()):
            if p.is_file() and p.suffix in (".npy", ".npz"):
                with p.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                f.write(digest + "  " + p.name + "\n")
