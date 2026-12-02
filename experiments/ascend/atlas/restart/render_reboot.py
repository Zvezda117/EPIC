"""Build the two-page scientific figure and per-key audit from saved reboot products."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

IMAGES = ("moff", "fx_matched", "fx_3d")
PLANES = ("XX", "YY", "ReXY", "ImXY")
COV = "R_pre_mask_XX_YY_XY"
HANDS = ("XX", "YY", "XY")
TOL = 4e-5
CASES = (
    (
        "historical",
        "historical-reboot.npz",
        None,
        "cpu-reference-bilinear.npz",
        "bilinear",
        False,
    ),
    (
        "published",
        "published-reboot.npz",
        "archive-current-bilinear.npz",
        "cpu-reference-bilinear.npz",
        "bilinear",
        False,
    ),
    (
        "epic_native",
        "epic-native-reboot.npz",
        "archive-npu-epic.npz",
        "cpu-reference-epic.npz",
        "epic",
        True,
    ),
)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data}


def samples(key, array):
    if key in IMAGES:
        assert array.shape == (1, 64, 64, 4)
        return [(name, array[0, :, :, h]) for h, name in enumerate(PLANES)]
    if key == COV:
        assert array.shape == (1, 3, 24, 24)
        return [(name, array[0, h]) for h, name in enumerate(HANDS)]
    return [("all", array)]


def describe(a):
    if a.size <= 4:
        return str(a.tolist())
    if a.dtype.kind == "b":
        return f"{a.sum()}/{a.size} true"
    return ""


def score(case, key, hand, label, src, ref, measured, exact):
    r = np.asarray(ref)
    v = np.asarray(measured)
    if r.shape != v.shape:
        raise ValueError(f"{case}: {key}/{hand} shape {v.shape} vs {r.shape}")
    numeric = r.dtype.kind in "ufci"
    row = dict(
        case=case,
        key=key,
        plane=hand,
        reference=label,
        reference_file=src,
        shape="x".join(map(str, v.shape)) or "scalar",
        dtype=v.dtype.name,
        ref_dtype=r.dtype.name,
        n_values=v.size,
        ref_value=describe(r),
        output_value=describe(v),
        mismatched=int(np.count_nonzero(v != r)),
        max_abs="",
        rms_abs="",
        ref_peak="",
        relative_l2="",
        max_allowed_fraction="",
        criterion="exact",
        passed=False,
    )
    if not numeric:
        row["passed"] = np.array_equal(v, r)
        return row
    kind = np.complex128 if r.dtype.kind == "c" or v.dtype.kind == "c" else np.float64
    r, v = r.astype(kind), v.astype(kind)
    d = abs(v - r)
    peak = float(np.abs(r).max())
    row.update(
        ref_peak=peak, max_abs=float(d.max()), rms_abs=float(np.sqrt(np.mean(d**2)))
    )
    rn = np.linalg.norm(r.ravel())
    if rn:
        row["relative_l2"] = float(np.linalg.norm(d.ravel()) / rn)
    if exact or peak == 0:
        row.update(
            criterion="exact" if exact else "exact_zero", passed=bool(np.all(d == 0))
        )
    else:
        row["criterion"] = (
            "fp64_per_element" if label == "cpu_fp64" else "history_per_element"
        )
        threshold = TOL * (abs(r) + (max(1.0, peak) if label == "cpu_fp64" else peak))
        row["max_allowed_fraction"] = float((d / threshold).max())
        row["passed"] = bool(np.isfinite(d).all() and np.all(d <= threshold))
    return row


def rows_for(
    case, current, history, oracle, input_data, archive, cpu_name, aperture, compact
):
    axis = np.fft.fftshift(np.fft.fftfreq(64, d=0.5))
    x, y = np.meshgrid(axis, axis)
    expectations = dict(
        direction_cosine_axis=axis,
        valid_sky=x * x + y * y <= 1,
        freq_hz=input_data["freq_hz"],
        products=np.array(PLANES),
        spacing_lambda=np.array(0.5),
        remove_auto=np.array(True),
        aperture=np.array(aperture),
        compact_grid=np.array(compact),
    )
    rows = []
    for key, value in current.items():
        if key in (*IMAGES, COV, "power_correction"):
            references = [
                ("cpu_fp64", cpu_name, oracle[key]),
                ("history_910c", archive, history[key]),
            ]
        else:
            if key not in expectations:
                raise KeyError(f"Unclassified output {case} / {key}")
            references = [
                ("input_or_setting", "input.npz + run settings", expectations[key])
            ]
            if key in history:
                references.append(("history_910c", archive, history[key]))
        exact = key not in (*IMAGES, COV)
        for label, source, reference in references:
            for (h, v), (k, r) in zip(
                samples(key, value), samples(key, reference), strict=True
            ):
                if k != h:
                    raise ValueError("Inconsistent product order")
                rows.append(score(case, key, k, label, source, r, v, exact))
    return rows


def signed_panel(ax, array, limit, image):
    a = np.asarray(array, dtype=float)
    extent = (
        (-1.015625, 0.984375, -1.015625, 0.984375)
        if image
        else (-0.5, 23.5, -0.5, 23.5)
    )
    ax.imshow(
        a,
        origin="lower",
        interpolation="nearest",
        extent=extent,
        cmap="RdBu_r",
        vmin=-limit if limit else -1,
        vmax=limit if limit else 1,
    )
    if image:
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, ls=":", lw=0.45, color="0.4"))
        ax.set_xticks([-0.75, 0, 0.75])
        ax.set_yticks([-0.75, 0, 0.75])
    else:
        ax.set_xticks([0, 12, 23])
        ax.set_yticks([0, 12, 23])
    ax.tick_params(labelsize=6, pad=0, length=2)
    if not np.any(a):
        ax.text(
            0.5,
            0.5,
            "all zero",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            color=".25",
        )
    ax.set_xlabel(f"±{limit:.3g}" if limit else "0", fontsize=7, labelpad=1)


def figure(pdf, current, prior, gold, mode):
    columns = (
        "FP64 reference",
        "910C after reboot",
        "910C minus FP64",
        "910C minus 1 Dec",
    )
    rows = []
    if mode == "image":
        for j, name in enumerate(PLANES):
            rows.append(
                (name, *[z["moff"][0, :, :, j] for z in (gold, current, prior)])
            )
        title = "EPIC native aperture / SiP | MOFF image, all polarization planes"
        subtitle = "Full 64 x 64 grid; horizontal l and vertical m increase right/up; dotted circle is the horizon."
    else:
        for j, name in enumerate(HANDS):
            for part in ("real", "imag"):
                rows.append(
                    (
                        name + " " + part,
                        *[getattr(z[COV][0, j], part) for z in (gold, current, prior)],
                    )
                )
        title = "FX | Complex 24 x 24 pre-mask covariance, all hands"
        subtitle = "Column j and row i encode E[i] times conjugate(E[j]); indices follow the input station order."
    fig, axes = plt.subplots(
        len(rows), 4, figsize=(9.5, 8.4 if mode == "image" else 10.8), squeeze=False
    )
    fig.subplots_adjust(
        top=0.89, bottom=0.075, left=0.08, right=0.98, wspace=0.05, hspace=0.36
    )
    fig.suptitle(title, fontsize=15, y=0.985)
    fig.text(0.5, 0.946, subtitle, ha="center", fontsize=8)
    for i, (name, r, v, p) in enumerate(rows):
        r, v, p = [a.astype(np.float64) for a in (r, v, p)]
        d = v - r
        h = v - p
        main = float(max(abs(r).max(), abs(v).max()))
        for j, (a, scale) in enumerate(
            zip((r, v, d, h), (main, main, abs(d).max(), abs(h).max()))
        ):
            ax = axes[i, j]
            signed_panel(ax, a, scale, mode == "image")
            if i == 0:
                ax.set_title(columns[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(name, fontsize=9, weight="bold")
    fig.text(
        0.5,
        0.035,
        "TART Ghana | 1575.42 MHz | 64 frames | blue: negative, red: positive | per-panel limits below (digital power units).",
        ha="center",
        fontsize=8,
    )
    pdf.savefig(fig)
    plt.close(fig)


def main(run, historical, out):
    out.mkdir(parents=True, exist_ok=True)
    inp = load(run / "input.npz")
    rows = []
    views = {}
    counts = {}
    if inp["voltage"].shape != (64, 1, 24, 2) or np.any(inp["voltage"][..., 1]):
        raise ValueError("Expected 64 real-data frames, 24 stations, empty Y receptor")
    for case, device, archive, cpu_name, aperture, compact in CASES:
        old = historical if archive is None else run / archive
        v = load(run / device)
        p = load(old)
        r = load(run / cpu_name)
        rows.extend(rows_for(case, v, p, r, inp, old.name, cpu_name, aperture, compact))
        counts[case] = len(v)
        views[case] = (v, p, r)
    if set(counts) != {r["case"] for r in rows}:
        raise ValueError("Missing case")
    with (out / "key_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    with PdfPages(
        out / "reboot_comparison.pdf",
        metadata={"Title": "TART / 910C restart comparison", "CreationDate": None},
    ) as pdf:
        for mode in ("image", "covariance"):
            figure(pdf, *views["epic_native"], mode)
    failed = sum(not r["passed"] for r in rows)
    g = next(
        r
        for r in rows
        if r["case"] == "epic_native"
        and r["key"] == "moff"
        and r["reference"] == "history_910c"
        and r["plane"] == "XX"
    )
    cpu = [r for r in rows if r["reference"] == "cpu_fp64" and r["key"] in IMAGES]
    historical_differences = [
        r for r in rows if r["reference"] == "history_910c" and r["mismatched"]
    ]
    equal_cases = [
        case
        for case in counts
        if not any(r["case"] == case for r in historical_differences)
    ]
    changed = (
        "、".join(
            f"{r['case']} / {r['key']} / {r['plane']}（{r['mismatched']} 个值）"
            for r in historical_differences
        )
        or "无"
    )
    source_hash = hashlib.sha256((run / "input.npz").read_bytes()).hexdigest()
    msg = f"""# 12 月 2 日 TART 重启复验

同一份 Ghana 实测电压包含 24 台站、64 帧、一个 1,575.42 MHz 频道。Y 路输入全部为零。每次运行保存全 64×64 图、四个极化实平面和去除自项前的复协方差。本次三套输出分别有 {counts["historical"]}、{counts["published"]}、{counts["epic_native"]} 个实际键，共 {len(rows)} 条逐键、逐手、逐参考比较，{failed} 条未达到判据。输入 NPZ 的 SHA-256 为 `{source_hash}`。

[两页科学图册](reboot_comparison.pdf)分别展示原生 EPIC 孔径的 MOFF 全四平面图，以及 FX 的 XX、YY、XY 三组复矩阵实部与虚部。每行共享前两列色标，后两列分别显示设备减 FP64、设备减 12 月 1 日留档的实际带符号差，色标在每幅下方。图像纳入地平线内外全部像素。此输入只填充 X 手，YY、ReXY、ImXY 的全零输出是本次数据可检验的结果。

[逐键数表](key_metrics.csv)覆盖三种回放。historical 使用同一历史程序和单块 64 帧，对照原始 `tart_910c.npz`；published 使用发布版双线性孔径和蝶形 FFT，以 17+17+17+13 帧运行，对照 `archive-current-bilinear.npz`；epic_native 使用原生 GCF、SiP 和占用格压缩，对照 `archive-npu-epic.npz`。归档已有同名键逐值一致的回放为 {"、".join(equal_cases) or "无"}。历史比较中有差异的项目为 {changed}。原生 GCF 的旧运行 T16，本次 T64 且开启占用格压缩。其 MOFF XX 与旧设备图相对 L2 为 {g["relative_l2"]:.3g}、最大绝对差 {g["max_abs"]:.3g} 数字功率单位。三套共 36 个图像平面相对 FP64 的最大绝对差为 {max(r["max_abs"] for r in cpu):.3g}，单行精度见数表。

FP64 图像来自相应孔径的独立双精度参考，复相关来自同一输入的双精度逐样本积。科学量按整个图面或复矩阵手计算。设 P 为该参考平面的最大绝对值，设备相对 FP64 每个元素要求 |差| ≤ 4×10⁻⁵(max(1,P)+|参考|)，相对历史输出每个元素要求 |差| ≤ 4×10⁻⁵(P+|参考|)。全零参考要求逐值严格为零，参考范数为零时留空相对 L2。方向轴、频率、天区掩码、校正图和运行设置逐值检查。程序从主机写入的功率校正图按保存的校正参考核验；数表的 input_or_setting 行将几何或配置字段与输入及运行参数核对。CSV 的 mismatched 统计逐值不等的元素数，max_allowed_fraction 给出占容差的最大比例。几何与配置字段无需重复绘图。

将随附的 replay_arrays.zip 置于脚本所在目录，解包到 replay_arrays 子目录后即可复算。依赖为 Python、NumPy 和 Matplotlib。
"""
    msg += "\n```bash\nunzip -q replay_arrays.zip -d replay_arrays\npython render_reboot.py --run replay_arrays --historical replay_arrays/tart_910c.npz --out .\n```\n"
    (out / "index.md").write_text(msg)
    print(f"{len(rows)} comparisons, {failed} failed")
    return bool(failed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--historical", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.exit(main(args.run, args.historical, args.out))
