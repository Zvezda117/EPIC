"""Compare three TART images only on exactly shared direction-cosine pixels."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


CONFIGS = ((32, 1.0, "n32-s1"), (64, 0.5, "n64-s05"), (128, 0.25, "n128-s025"))
PLANES = ("XX", "YY", "ReXY", "ImXY")
FIELDS = (10, 25, 45, 90)
NAMES = ("fx_3d", "fx_matched", "moff")
COMPARE = {
    "arithmetic": ("moff", "fx_matched"),
    "model": ("fx_matched", "fx_3d"),
    "total": ("moff", "fx_3d"),
    "fx_cpu": ("fx_3d", "cpu_exact"),
}


def load(path):
    with np.load(path, allow_pickle=False) as blob:
        return {k: blob[k] for k in blob}


def direct_field(input_data, axis):
    """Independent FP64 ideal field sum over frames, then remove each antenna's auto."""
    voltage = input_data["voltage"][:, 0].astype(np.complex128)
    freq = float(input_data["freq_hz"][0])
    u, v = np.meshgrid(axis, axis)
    unit = np.stack((u, v, np.sqrt(np.maximum(0.0, 1 - u * u - v * v)) - 1), axis=-1)
    # A common phase from translating all antennas cancels exactly in the image.
    phase = np.exp(
        2j * np.pi * freq / 299792458.0 * (unit @ input_data["enu_m"].T)
    ).reshape(-1, len(input_data["enu_m"]))
    values = phase[None] @ voltage
    x, y = values[..., 0], values[..., 1]
    vx, vy = voltage[..., 0], voltage[..., 1]
    xx = np.mean(abs(x) ** 2, axis=0) - np.mean(np.sum(abs(vx) ** 2, axis=1))
    yy = np.mean(abs(y) ** 2, axis=0) - np.mean(np.sum(abs(vy) ** 2, axis=1))
    xy = np.mean(x * y.conj(), axis=0) - np.mean(np.sum(vx * vy.conj(), axis=1))
    return np.stack((xx, yy, xy.real, xy.imag), axis=-1).reshape(*u.shape, 4)


def radial(axis, angle):
    x, y = np.meshgrid(axis, axis)
    # At 45 degrees the squared radius is exactly 1/2, including (-1/2,-1/2).
    threshold = {45: 0.5, 90: 1.0}.get(angle, math.sin(math.radians(angle)) ** 2)
    return x * x + y * y <= threshold


def prepare(root, input_path):
    input_data = load(input_path)
    if input_data["voltage"].shape != (64, 1, 24, 2) or np.any(
        input_data["voltage"][..., 1]
    ):
        raise ValueError("This experiment expects the one-hand TART 64-frame replay")
    raw = {}
    common = None
    for size, spacing, name in CONFIGS:
        cur = load(root / f"device-{name}.npz")
        axis = cur["direction_cosine_axis"]
        if not np.array_equal(axis, np.fft.fftshift(np.fft.fftfreq(size, d=spacing))):
            raise ValueError(f"Grid axis/spacing mismatch: {name}")
        if not (
            cur["remove_auto"]
            and cur["spacing_lambda"] == spacing
            and str(cur["aperture"]) == "epic"
            and np.array_equal(cur["freq_hz"], input_data["freq_hz"])
            and tuple(cur["products"]) == PLANES
        ):
            raise ValueError(f"Incomparable metadata: {name}")
        if not np.array_equal(cur["valid_sky"], radial(axis, 90)):
            raise ValueError(f"Invalid horizon mask: {name}")
        if not all(
            cur[k].shape == (1, size, size, 4) and np.isfinite(cur[k]).all()
            for k in NAMES
        ):
            raise ValueError(f"Invalid image products: {name}")
        raw[name] = cur
        common = axis if common is None else np.intersect1d(common, axis)
    oracle = direct_field(input_data, common)
    aligned = {}
    masks = []
    native = []
    for size, spacing, name in CONFIGS:
        cur = raw[name]
        axis = cur["direction_cosine_axis"]
        idx = np.searchsorted(axis, common)
        if not np.array_equal(axis[idx], common):
            raise ValueError("Non-exact sky-axis join")
        at = np.ix_(idx, idx)
        correction = cur["power_correction"][0]
        good = np.isfinite(correction) & (correction > 0)
        mask = cur["valid_sky"] & good
        masks.append(mask[at])
        az = {k: cur[k][0][at].astype(np.float64) for k in NAMES}
        az.update(cpu_exact=oracle, correction=correction[at], native_mask=mask[at])
        aligned[name] = az
        for angle in FIELDS:
            circle = radial(axis, angle)
            native.append(
                dict(
                    config=name,
                    size=size,
                    spacing_lambda=spacing,
                    fov_deg=angle,
                    axis_min=axis[0],
                    axis_max=axis[-1],
                    sky_pixel_step=axis[1] - axis[0],
                    native_total=size * size,
                    native_horizon=int(cur["valid_sky"].sum()),
                    native_positive_finite_correction=int(good.sum()),
                    native_zero_correction=int((correction == 0).sum()),
                    native_nonfinite_correction=int((~np.isfinite(correction)).sum()),
                    native_in_fov=int(circle.sum()),
                    native_usable_in_fov=int((circle & mask).sum()),
                    common_in_fov=int(radial(common, angle).sum()),
                    this_grid_usable_on_common_fov=int(
                        (radial(common, angle) & mask[at]).sum()
                    ),
                )
            )
    usable = np.logical_and.reduce(masks)
    for row in native:
        row["all_grids_usable_on_common_fov"] = int(
            (radial(common, row["fov_deg"]) & usable).sum()
        )
    return raw, common, aligned, usable, native


def metrics(actual, ref, m):
    x = actual[m]
    r = ref[m]
    d = x - r
    if x.size == 0:
        raise ValueError("Empty field intersection")
    rms = float(np.sqrt(np.mean(d**2)))
    nref = np.linalg.norm(r)
    return dict(
        n=x.size,
        reference_norm=float(nref),
        rms=rms,
        bias=float(d.mean()),
        min_signed=float(d.min()),
        max_signed=float(d.max()),
        max_abs=float(abs(d).max()),
        relative_l2=(float(np.linalg.norm(d) / nref) if nref else None),
        nonzero_residual=int(np.count_nonzero(d)),
    )


def write_table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def tables(out, common, aligned, usable, native):
    rows = []
    for _, _, name in CONFIGS:
        z = aligned[name]
        for angle in FIELDS:
            m = usable & radial(common, angle)
            for i, h in enumerate(PLANES):
                for comparison, (a, r) in COMPARE.items():
                    rows.append(
                        dict(
                            config=name,
                            fov_deg=angle,
                            plane=h,
                            comparison=comparison,
                            **metrics(z[a][..., i], z[r][..., i], m),
                        )
                    )
    write_table(out / "error_metrics.csv", rows)
    write_table(out / "sky_coverage.csv", native)
    with gzip.open(out / "common_pixels.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "configuration",
                "l",
                "m",
                "plane",
                "native_usable_here",
                "usable_all",
                "power_correction",
                *NAMES,
                "cpu_exact",
                "moff_minus_matched",
                "matched_minus_exact",
                "moff_minus_exact",
                "exact_minus_cpu",
            ]
        )
        for _, _, name in CONFIGS:
            v = aligned[name]
            for j, m in enumerate(common):
                for k, direction_l in enumerate(common):
                    for i, h in enumerate(PLANES):
                        vals = [v[key][j, k, i] for key in (*NAMES, "cpu_exact")]
                        fx, matched, moff, cpu = vals
                        w.writerow(
                            [
                                name,
                                direction_l,
                                m,
                                h,
                                v["native_mask"][j, k],
                                usable[j, k],
                                v["correction"][j, k],
                                *vals,
                                moff - matched,
                                matched - fx,
                                moff - fx,
                                fx - cpu,
                            ]
                        )
    return rows


def timing_rows(data):
    out = []
    if len(data["cases"]) != len(CONFIGS):
        raise ValueError("Expected three timing cases")
    for size, spacing, name in CONFIGS:
        (case,) = [
            c
            for c in data["cases"]
            if c["size"] == size and c["spacing_lambda"] == spacing
        ]
        for method in ("moff", "fx_3d"):
            t = np.asarray(case["samples_ms"][method], dtype=float)
            if len(t) != 20 or not np.isfinite(t).all() or np.any(t <= 0):
                raise ValueError(f"Incomplete resident timing: {name}/{method}")
            p10, p50, p90 = np.percentile(t, [10, 50, 90])
            out.append(
                dict(
                    config=name,
                    method=method,
                    calls=len(t),
                    p10_ms=p10,
                    median_ms=p50,
                    p90_ms=p90,
                )
            )
    control = data["control_25deg"]
    t = np.asarray(control["samples_ms"], float)
    if (
        control["angular_radius_deg"] != 25
        or len(t) != 20
        or not np.isfinite(t).all()
        or np.any(t <= 0)
    ):
        raise ValueError("Invalid fixed-field timing control")
    p10, med, p90 = np.percentile(t, [10, 50, 90])
    out.append(
        dict(
            config="common_25deg",
            method="fx_3d",
            calls=len(t),
            p10_ms=p10,
            median_ms=med,
            p90_ms=p90,
        )
    )
    return out


def overview(rows, timing, counts):
    fig, ax = plt.subplots(1, 3, figsize=(14.0, 4.5), layout="constrained")
    colors = ("C0", "C1", "C2")
    for (size, spacing, name), colour in zip(CONFIGS, colors):
        selected = [v for v in rows if v["plane"] == "XX" and v["config"] == name]
        for mode, style in (("model", "-o"), ("arithmetic", ":s")):
            ys = [v["relative_l2"] for v in selected if v["comparison"] == mode]
            ax[0].semilogy(
                range(4),
                ys,
                style,
                label=f"{size}, {spacing:g}λ / {mode}",
                color=colour,
                linewidth=1.3,
            )
        err = next(
            v["relative_l2"]
            for v in selected
            if v["comparison"] == "total" and v["fov_deg"] == 25
        )
        t = next(v for v in timing if v["method"] == "moff" and v["config"] == name)
        ax[1].errorbar(
            t["median_ms"],
            err,
            xerr=[[t["median_ms"] - t["p10_ms"]], [t["p90_ms"] - t["median_ms"]]],
            fmt="o",
            color=colour,
            capsize=4,
            label=f"{size}, {spacing:g}λ",
        )
    ax[0].set_xticks(range(4), [f"{ang}°\n{counts[ang]} pix" for ang in FIELDS])
    ax[0].set_xlabel("Zenith-angle cut on the common positive-correction sky")
    ax[0].set_ylabel("XX relative L2, against the indicated reference")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].set_xlabel("Native MOFF resident time per call (ms), P10 / median / P90")
    ax[1].set_ylabel("MOFF vs exact 3D FX, XX relative L2 (25°)")
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=8)
    pos = np.arange(len(CONFIGS))
    for method, style, shift in (("moff", "o", -0.12), ("fx_3d", "s", 0.12)):
        r = [
            next(t for t in timing if t["config"] == name and t["method"] == method)
            for _, _, name in CONFIGS
        ]
        mid = np.array([v["median_ms"] for v in r])
        lo = np.array([v["p10_ms"] for v in r])
        hi = np.array([v["p90_ms"] for v in r])
        ax[2].errorbar(
            pos + shift,
            mid,
            yerr=[mid - lo, hi - mid],
            fmt=style,
            label=method,
            capsize=4,
        )
    (control,) = [t for t in timing if t["config"] == "common_25deg"]
    ax[2].axhspan(control["p10_ms"], control["p90_ms"], color="0.7", alpha=0.3)
    ax[2].axhline(control["median_ms"], ls=":", color="0.25", label="25° FX control")
    ax[2].set_xticks(pos, [str(size) for size, _, _ in CONFIGS])
    ax[2].set_xlabel("Native grid side N")
    ax[2].set_ylabel("Resident time (ms) | P10 / P50 / P90")
    ax[2].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.24)
    fig.suptitle("TART Ghana / native GCF  |  fixed sampled aperture width: 32 λ")
    return fig


def array_page(name, z, common, usable):
    panels = ("fx_3d", "fx_matched", "moff", "arithmetic", "model", "total")
    titles = (
        "Exact FX",
        "Matched FX",
        "MOFF",
        "MOFF − matched",
        "Matched − exact",
        "MOFF − exact",
    )
    fig, axes = plt.subplots(4, 6, figsize=(12.8, 8), layout="constrained")
    px = common[1] - common[0]
    extent = (common[0] - px / 2, common[-1] + px / 2) * 2
    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="0.66")
    for i, h in enumerate(PLANES):
        first = max(abs(z[k][..., i][usable]).max() for k in NAMES)
        for j, k in enumerate(panels):
            if k in COMPARE:
                a, b = COMPARE[k]
                v = z[a][..., i] - z[b][..., i]
            else:
                v = z[k][..., i]
            limit = first if j < 3 else abs(v[usable]).max()
            ax = axes[i, j]
            ax.imshow(
                np.ma.masked_where(~usable, v),
                origin="lower",
                extent=extent,
                interpolation="none",
                cmap=cmap,
                vmin=-limit if limit else -1,
                vmax=limit if limit else 1,
            )
            if not np.any(v[usable]):
                ax.text(
                    0.5,
                    0.5,
                    "all zero",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7,
                )
            if j == 0:
                ax.set_ylabel(h + " / m")
            if i == 0:
                ax.set_title(titles[j], fontsize=9)
            ax.set_xlabel(f"l   |   ±{limit:.4g}", fontsize=8)
            ax.tick_params(labelsize=6)
    fig.suptitle(
        f"{name} | common sky, full 32 x 32 coordinate intersection | digital power units\nGray: excluded by joint horizon/correction mask; symmetric limits shown below each panel",
        fontsize=12,
    )
    return fig


def support_page(raw, common, usable):
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    px = common[1] - common[0]
    for i, (size, spacing, name) in enumerate(CONFIGS):
        v = raw[name]
        axis = v["direction_cosine_axis"]
        step = axis[1] - axis[0]
        ext = (axis[0] - step / 2, axis[-1] + step / 2) * 2
        c = v["power_correction"][0]
        valid = v["valid_sky"]
        good = np.isfinite(c) & (c > 0)
        m = axes[0, i].imshow(
            np.ma.masked_where(~good, np.log10(np.maximum(c, np.finfo(float).tiny))),
            extent=ext,
            origin="lower",
            interpolation="none",
        )
        axes[0, i].set_title(f"{name}  |  log10(power correction)")
        fig.colorbar(m, ax=axes[0, i], shrink=0.65)
        keep = np.where(valid, 1, 0) + 2 * np.where(good, 1, 0)
        m = axes[1, i].imshow(
            keep,
            extent=ext,
            origin="lower",
            vmin=-0.5,
            vmax=3.5,
            interpolation="none",
            cmap=matplotlib.colormaps["viridis"].resampled(4),
        )
        for ax in axes[:, i]:
            ax.add_patch(
                plt.Rectangle(
                    (common[0] - px / 2,) * 2,
                    len(common) * px,
                    len(common) * px,
                    fill=False,
                    color="red",
                    linewidth=1,
                )
            )
            ax.set(xlabel="l", ylabel="m")
        axes[1, i].set_title("Native support (codes 0..3)")
    fig.colorbar(m, ax=axes[1, :].tolist(), ticks=[0, 1, 2, 3], shrink=0.6)
    fig.suptitle(
        f"Native grid support  |  red rectangle: shared direction-cosine cells, {usable.sum()} jointly usable\n0 neither; 1 sky only; 2 correction only; 3 usable physical sky",
        fontsize=12,
    )
    return fig


def native_xx(raw):
    fig, axes = plt.subplots(3, 4, figsize=(12, 8), layout="constrained")
    for i, (_, _, name) in enumerate(CONFIGS):
        g = raw[name]
        axis = g["direction_cosine_axis"]
        px = axis[1] - axis[0]
        ext = (axis[0] - px / 2, axis[-1] + px / 2) * 2
        c = g["power_correction"][0]
        mask = g["valid_sky"] & np.isfinite(c) & (c > 0)
        fx, mx, mo = [g[k][0, :, :, 0].astype(float) for k in NAMES]
        limit = max(abs(z[mask]).max() for z in (fx, mx, mo))
        for j, (label, value) in enumerate(
            zip(
                ("Exact 3D FX", "Matched FX", "MOFF", "MOFF − exact"),
                (fx, mx, mo, mo - fx),
            )
        ):
            ax = axes[i, j]
            cap = limit if j < 3 else abs(value[mask]).max()
            ax.imshow(
                np.ma.masked_where(~mask, value),
                origin="lower",
                extent=ext,
                interpolation="none",
                cmap=matplotlib.colormaps["RdBu_r"].with_extremes(bad=".65"),
                vmin=-cap,
                vmax=cap,
            )
            ax.set_title(f"{label}   ±{cap:.3g}", fontsize=9)
            ax.set_xlabel("l")
            ax.set_ylabel(f"{name} / m" if not j else "m")
    fig.suptitle(
        "XX on each native grid  |  gray: outside its horizon / correction support\nPanels use different sky extents; use the common-grid pages for comparisons.",
        fontsize=12,
    )
    return fig


def write_readme(out, rows, timings, common, usable, native, input_path):
    def find(name, theta, kind):
        return next(
            r
            for r in rows
            if r["config"] == name
            and r["fov_deg"] == theta
            and r["plane"] == "XX"
            and r["comparison"] == kind
        )

    coarse = find(CONFIGS[0][2], 25, "total")["relative_l2"]
    fine = find(CONFIGS[-1][2], 25, "total")["relative_l2"]
    mt = [r["median_ms"] for r in timings if r["method"] == "moff"]
    fixed = next(r["median_ms"] for r in timings if r["config"] == "common_25deg")
    full = [r for r in native if r["fov_deg"] == 90]
    lines = [
        "# TART 网格采样与成像误差",
        "",
        "Ghana 的同一份 64 帧、24 台站单频电压输入在 910C 上运行三次。频率为 1,575.42 MHz。表中比较实际落在同一方向、同时通过三套天区和校正掩码的像素。10°、25°、45°、90° 是在计算图像结果前固定的天顶角。25° 内的时间与模型差别见下表。",
        "",
        "| N、格距 | 25° 共同像素 | MOFF 对匹配 FX 算术相对 L2 | 匹配 FX 对精确 FX 模型相对 L2 | MOFF 对精确 FX 总相对 L2 | MOFF 耗时 P10 / P50 / P90（ms） | 全原生网格精确 FX P50（ms） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size, spacing, name in CONFIGS:
        e = [find(name, 25, kind) for kind in ("arithmetic", "model", "total")]
        mo = next(t for t in timings if t["config"] == name and t["method"] == "moff")
        fx = next(t for t in timings if t["config"] == name and t["method"] == "fx_3d")
        lines.append(
            f"| {size}、{spacing:g} λ | {e[0]['n']} | {e[0]['relative_l2']:.3g} | {e[1]['relative_l2']:.3g} | {e[2]['relative_l2']:.3g} | {mo['p10_ms']:.3f} / {mo['median_ms']:.3f} / {mo['p90_ms']:.3f} | {fx['median_ms']:.3f} |"
        )
    lines += [
        "",
        f"在 25° 共同天区，0.25 λ 配置相对精确 FX 的 XX 总相对误差为 {fine:.2%}，1 λ 配置为 {coarse:.2%}；相应 MOFF 中位用时从 {mt[0]:.3f} ms 增至 {mt[-1]:.3f} ms（{mt[-1] / mt[0]:.2f} 倍）。直接只计算同一批 25° 方向的精确 FX 中位用时为 {fixed:.3f} ms。在此 24 站、64 帧和这一次驻留运行上，精确 FX 用时更短，同时保留了精确三维阵列模型。",
        "",
        "![网格规模、XX 相对误差与设备驻留时间](overview.png)",
        "",
        "四个天顶角分别保留 "
        + "、".join(str((radial(common, t) & usable).sum()) for t in FIELDS)
        + " 个共同有效像素。方向轴按 NPZ 中实际浮点值精确求交，不插值。三组的 N×格距均为 32 λ，方向余弦采样步长相同，等于 1/32。共同方格的 l、m 均从 −0.5 至 +0.46875。10° 和 25° 圆都完整落入方格，45° 和地平线统计仅覆盖与方格相交的部分。校正图要求有限且严格大于零，天区同时要求 l²+m²≤1；每个天区按 l²+m²≤sin²θ 再裁剪。共同样本数和各组原生有效数可逐项核查。[支持域数表](sky_coverage.csv)",
        "",
        "各原生网格的总像素依次为 "
        + "、".join(str(r["native_total"]) for r in full)
        + "，其自身地平线与校正掩码相交可用像素依次为 "
        + "、".join(str(r["native_usable_in_fov"]) for r in full)
        + "。粗网的 63 个零校正方格不参与公共比较，因此 45° 与 90° 两档在这个切片上给出同一结果。",
        "",
        "精确 FX 使用实际天线三维坐标和天顶相位中心。同响应 FX 对站间协方差施加与 MOFF 相同的离散孔径响应与功率校正。三个误差的符号统一取前者减后者，每个像素的总误差等于算术项加模型项。相对 L2 分别使用各自参考图的范数。另用同一输入的 FP64 逐帧电场求和和逐天线自项扣除，独立检查精确 FX。此输入仅填 X 手，公开表格保留 YY、ReXY、ImXY 和完整像素，即使整面为零。参考范数为零时相对 L2 留空；绝对误差和非零残差计数仍有定义。",
        "",
        "固定的两格 GCF 支撑在三种网格上的宽度依次为 2 λ、1 λ、0.5 λ。上游兼容纹理计算将 `10×波长（m）×格距（λ）` 截断为整数分米，当前实际粗网尺度依次为 1、0、0，二倍过采样后均截断为 0。这同时改变了站位落点、有效孔径和校正；三组的结果只比较这组联合配置。天线质心、足迹和功率校正的逐项归因可查看[分解图](centroid_terms.pdf)、[数表](centroid_terms.csv)、[逐站偏移](centroid_positions.csv)及[带符号分量图数组](centroid_maps.npz)。",
        "",
        "驻留计时从已就绪的器件输入与预计算响应开始，MOFF 与精确 FX 各暖机 3 次后进行 20 次测量，前后同步，交替顺序。每组计算其完整原生视场，因此 N 增大时精确 FX 的像素数也增加；表中的运行耗时不包含数据读取、主机传输或绘图。20 次来自同一个短输入和运行会话，P10/P90 表示调用离散度。固定 25° 方向数的精确 FX 对照另见 `resident.json` 的 `control_25deg`。[逐次计时与设备配置](resident.json) · [原生时间统计](timing_summary.csv)",
        "",
        "同为 128×128、0.25 λ 的定向双线性足迹控制见[站位质心控制](moment_control.md)。",
        "",
        "## 图、表与重算",
        "",
        "- [六页 PDF](grid_sampling.pdf) 含误差与时延概览、三份按共同方向对齐的四平面对照、各原生校正/地平线掩码及各自原生 XX 图。误差图保留正负号，灰色表示排除，面板下面标示色标上限。",
        "- [逐视场误差表](error_metrics.csv) 含 3 套配置 × 4 个视场 × 4 手 × 4 项比较的 192 行结果，给出带符号均值、上下界、绝对最大值、RMS、相对 L2 和非零残差个数。",
        "- [逐像素完整数表](common_pixels.csv.gz) 含全部 12,288 行，共同方格上每个像素、每手和每种配置均保留原始数值、各项差及校正掩码。[配准坐标与掩码 NPZ](common_grid.npz) 给出原生下标、配准后的方向和天区掩码。",
        "",
        "在仓库根目录运行。下载[各配置的原生设备输出](device_outputs.zip)和[前一轮保留的真实输入](../restart/replay_arrays.zip)后即可在 CPU 上复算图表。",
        "",
        "```bash",
        "A=experiments/ascend/atlas/grid_sampling",
        "GRID_WORK=$(mktemp -d)",
        'unzip -q "$A/device_outputs.zip" -d "$GRID_WORK/device"',
        'unzip -q "$A/../restart/replay_arrays.zip" input.npz -d "$GRID_WORK/input"',
        'python "$A/plot_grid_sampling.py" --data "$GRID_WORK/device" --input "$GRID_WORK/input/input.npz" --timing "$A/resident.json" --out "$A"',
        "```",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    raw, common, aligned, usable, native = prepare(args.data, args.input)
    counts = {angle: int((usable & radial(common, angle)).sum()) for angle in FIELDS}
    index = dict(
        axis=common,
        joint_usable=usable,
        **{f"joint_{a}deg": usable & radial(common, a) for a in FIELDS},
    )
    for _, _, name in CONFIGS:
        index[name + "_native_index"] = np.searchsorted(
            raw[name]["direction_cosine_axis"], common
        )
        index[name + "_usable_on_common"] = aligned[name]["native_mask"]
    np.savez_compressed(out / "common_grid.npz", **index)
    rows = tables(out, common, aligned, usable, native)
    device_record = json.loads(args.timing.read_text())
    if device_record["control_25deg"]["sky_samples"] != counts[25]:
        raise ValueError(
            "Fixed-view timing control and scientific comparison use different sky samples"
        )
    tm = timing_rows(device_record)
    write_table(out / "timing_summary.csv", tm)
    with PdfPages(
        out / "grid_sampling.pdf",
        metadata={"Title": "TART grid sampling", "CreationDate": None},
    ) as pdf:
        fig = overview(rows, tm, counts)
        fig.savefig(out / "overview.png", dpi=160)
        pdf.savefig(fig)
        plt.close(fig)
        for _, _, name in CONFIGS:
            fig = array_page(name, aligned[name], common, usable)
            pdf.savefig(fig)
            plt.close(fig)
        fig = support_page(raw, common, usable)
        pdf.savefig(fig)
        plt.close(fig)
        fig = native_xx(raw)
        pdf.savefig(fig)
        plt.close(fig)
    write_readme(out, rows, tm, common, usable, native, args.input)
    print(f"Six pages; {len(rows)} comparisons; usable sky counts {counts}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "input", "timing", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    main(cli.parse_args())
