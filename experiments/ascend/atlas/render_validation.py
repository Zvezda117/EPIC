"""Render every validation channel/product, indexed PNG sheets and printable PDF volumes."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import html
import json
from pathlib import Path
import shutil

import numpy as np
from matplotlib import colormaps
from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    JpegImagePlugin,
)  # register the PDF RGB encoder

GROUPS = ("cuda-fixed", "weak-9178", "layout", "rf-axis", "point", "self", "gcf-cuda")
TITLES = {
    "cuda-fixed": "Fixed FX benchmark | 128 RF channels",
    "weak-9178": "9178 | weak-source injection",
    "layout": "AAVS2 survey | layout and wavelength",
    "rf-axis": "RF axis | descending tail and reverse block",
    "point": "Analytic five-antenna point source",
    "self": "Physical-antenna self terms",
    "gcf-cuda": "EPIC GCF | upstream C++ DFT on CPU",
}
REVIEW_PAGES = {
    "cuda-fixed": "ch-000-images",
    "weak-9178": "moff_epic-T128-r0.70-x18-y-12-images",
    "layout": "spread-high_fixed_Dlambda-moff_epic-fov-25",
    "rf-axis": "descending-02-moff-ordering",
    "point": "analytic-five-00-moff-images",
    "self": "disjoint-00-moff-images",
    "gcf-cuda": "autoremoval-1-images",
}
FONTS = {}


def font(n):
    if n not in FONTS:
        try:
            FONTS[n] = ImageFont.truetype("DejaVuSans.ttf", n)
        except OSError:
            FONTS[n] = ImageFont.load_default(size=n)
    return FONTS[n]


def compare_page(
    title,
    subtitle,
    cols,
    mask,
    axis,
    *,
    channel_labels=("XX", "YY", "Re XY*", "Im XY*"),
    matrix=False,
):
    h, w = 178, 268
    height = 120 + h * len(channel_labels) + 42
    page = Image.new("RGB", (115 + w * len(cols), height), "#fcfcfa")
    d = ImageDraw.Draw(page)
    d.text((18, 12), title, font=font(19), fill="#142536")
    d.text((18, 40), subtitle, font=font(14), fill="#27323b")
    for j, (name, _, _) in enumerate(cols):
        d.text((112 + j * w, 72), name, font=font(14), fill="#233342")
    square = 128
    for row, label in enumerate(channel_labels):
        y = 104 + row * h
        d.text((12, y + 48), label, font=font(14), fill="#1d313f")
        # Shared scales for values representing the same physical signal.
        levels = {}
        for _, a, kind in cols:
            z = np.asarray(a)[..., row][mask]
            lo, hi = float(z.min()), float(z.max())
            if kind in levels:
                lo = min(lo, levels[kind][0])
                hi = max(hi, levels[kind][1])
            levels[kind] = lo, hi
        for j, (_, a, kind) in enumerate(cols):
            lo, hi = levels[kind]
            a = a[..., row]
            residual = kind.startswith("diff")
            if residual:
                hi = max(abs(lo), abs(hi))
                lo = -hi
            cmap = colormaps["RdBu_r" if residual else "viridis"]
            frac = (a - lo) / (hi - lo) if hi > lo else np.full_like(a, 0.5)
            table = cmap(np.clip(frac, 0, 1), bytes=True)[..., :3].copy()
            table[~mask] = [189, 191, 189]
            x = 110 + j * w
            panel = Image.fromarray(table[::-1]).resize(
                (square, square), Image.Resampling.NEAREST
            )
            page.paste(panel, (x, y))
            d.rectangle([x, y, x + square - 1, y + square - 1], outline="#394247")
            grad = np.broadcast_to(np.linspace(1, 0, square)[:, None], (square, 9))
            page.paste(
                Image.fromarray(cmap(grad, bytes=True)[..., :3]), (x + square + 13, y)
            )
            d.text((x + square + 27, y), f"{hi:.3g}", font=font(12), fill="#25323b")
            d.text(
                (x + square + 27, y + square - 16),
                f"{lo:.3g}",
                font=font(12),
                fill="#25323b",
            )
            d.text((x, y + square + 3), f"{axis[0]:.3g}", font=font(11), fill="#43515a")
            right = f"{axis[-1]:.3g}"
            d.text(
                (x + square - 6 * len(right), y + square + 3),
                right,
                font=font(11),
                fill="#43515a",
            )
            d.text(
                (x, y + square + 21),
                f"{'antenna column / row' if matrix else 'l right / m up'}",
                font=font(11),
                fill="#43515a",
            )
    d.text(
        (16, height - 29),
        f"Native numeric units | matching colours within each signal row | valid cells {mask.sum()}/{mask.size} | grey is outside selection",
        font=font(12),
        fill="#34434c",
    )
    return page


def case_pages(group, file):
    with np.load(file, allow_pickle=False) as a:
        axis, mask = a["axis_l"], a["valid"]
        dev, ref, dif = a["device"], a["reference"], a["difference"]
        title = TITLES[group]
        subtitle = f"{file.stem}   |   {float(a['rf_hz']) / 1e6:.6f} MHz   |   signed differences"
        can = [
            ("NPU 1", dev, "signal"),
            ("CPU reference", ref, "signal"),
            ("NPU minus reference", dif, "diff"),
        ]
        if group == "cuda-fixed":
            can = [
                ("NPU exact FX", dev, "signal"),
                ("CPU complex128", ref, "signal"),
                ("CPU complex64", a["cpu_float32"], "signal"),
                ("NPU minus CPU64", dif, "diff1"),
                ("CPU32 minus CPU64", a["cpu_float32_minus_float64"], "diff2"),
            ]
        elif group == "gcf-cuda":
            can = [
                ("NPU MOFF", dev, "signal"),
                ("C++ DFT (CPU)", ref, "signal"),
                ("NumPy GCF", a["cpu_host_math"], "signal"),
                ("NPU minus C++", dif, "diff1"),
                ("NumPy minus C++", a["cpu_host_math"] - ref, "diff2"),
            ]
        if group == "layout":
            for degree in (10, 25):
                yield (
                    f"fov-{degree}",
                    compare_page(
                        title,
                        subtitle + f"   |   {degree} degree radius",
                        can,
                        a[f"valid_{degree}deg"],
                        axis,
                    ),
                )
            yield (
                "all-cells",
                compare_page(
                    title,
                    subtitle + "   |   entire FFT grid",
                    can,
                    np.ones_like(mask),
                    axis,
                ),
            )
        else:
            yield "images", compare_page(title, subtitle, can, mask, axis)
        if group == "weak-9178" and "plus" in a:
            stages = [
                ("Base + source", a["plus"], "signal"),
                ("Base - source", a["minus"], "signal"),
                ("Base", a["background"], "signal"),
                ("One-sided on - off", a["single_on_minus_off"], "weak"),
                (
                    "One-sided minus model",
                    a["single_on_minus_off_minus_source_only"],
                    "diff",
                ),
            ]
            yield (
                "injection",
                compare_page(
                    title, subtitle + "   |   common-noise controls", stages, mask, axis
                ),
            )
            yield (
                "all-cells",
                compare_page(
                    title,
                    subtitle + "   |   entire FFT grid",
                    can,
                    np.ones_like(mask),
                    axis,
                ),
            )
        if (
            group == "rf-axis"
            and "reverse_aligned" in a
            and not file.stem.endswith("-reverse")
        ):
            controls = [
                ("Descending / T7", dev, "signal"),
                ("Reverse / T19 aligned", a["reverse_aligned"], "signal"),
                ("T7 minus T19", a["difference_desc_tail_minus_reverse_full"], "diff"),
            ]
            yield (
                "ordering",
                compare_page(
                    title, subtitle + "   |   ordering and tail", controls, mask, axis
                ),
            )
        if group in ("rf-axis", "self", "point") and (file.stem.endswith("-fx_3d")):
            cov, cv = a["covariance_device"], a["covariance_reference"]

            # Add both real and imaginary values of each of the three matrices.
            def six(z):
                return np.stack([val for q in z for val in (q.real, q.imag)], -1)

            v = six(cov)
            r = six(cv)
            n = v.shape[0]
            yield (
                "pre-mask-covariance",
                compare_page(
                    title,
                    file.stem + "   |   all antenna pairs before masking",
                    [
                        ("Device covariance", v, "signal"),
                        ("CPU covariance", r, "signal"),
                        ("Difference", v - r, "diff"),
                    ],
                    np.ones((n, n), bool),
                    np.arange(n),
                    channel_labels=(
                        "Re XX",
                        "Im XX",
                        "Re YY",
                        "Im YY",
                        "Re XY",
                        "Im XY",
                    ),
                    matrix=True,
                ),
            )
        if group == "cuda-fixed":
            cv = a["covariance_cpu64"]
            nv = a["covariance_npu"]
            c32 = a["covariance_cpu32"]

            def six(z):
                return np.stack([v for q in z for v in (q.real, q.imag)], -1)

            yield (
                "covariance",
                compare_page(
                    title,
                    subtitle + "   |   all 16 x 16 antenna pairs",
                    [
                        ("NPU", six(nv), "signal"),
                        ("CPU complex128", six(cv), "signal"),
                        ("CPU complex64", six(c32), "signal"),
                        ("NPU minus CPU64", six(nv - cv), "diff1"),
                        ("CPU32 minus CPU64", six(c32 - cv), "diff2"),
                    ],
                    np.ones(cv.shape[-2:], bool),
                    np.arange(cv.shape[-1]),
                    channel_labels=(
                        "Re XX",
                        "Im XX",
                        "Re YY",
                        "Im YY",
                        "Re XY",
                        "Im XY",
                    ),
                    matrix=True,
                ),
            )
        if group == "gcf-cuda":
            expected, pred = a["legacy_layout_cpp"], a["legacy_layout_host"]
            yield (
                "cuda-native-layout",
                compare_page(
                    title,
                    file.stem
                    + "   |   original unshifted transposed buffer | native pixel index",
                    [
                        ("CPU C++ direct DFT", expected, "signal"),
                        ("CPU host projection", pred, "signal"),
                        ("Host minus C++", pred - expected, "diff"),
                    ],
                    np.ones_like(mask),
                    np.arange(len(axis)),
                    matrix=True,
                ),
            )


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def render(data, review):
    review.mkdir(parents=True, exist_ok=True)
    manifest = {}
    summary_rows = []
    for group in GROUPS:
        folder = data / group
        pages = folder / "pages"
        pages.mkdir(exist_ok=True)
        files = sorted(folder.glob("*.npz"))
        page_files = []
        entries = []
        for file in files:
            with np.load(file, allow_pickle=False) as d:
                chk = d["device"].astype(float) - d["reference"].astype(float)
                if not np.isfinite(chk).all() or not np.array_equal(
                    chk, d["difference"]
                ):
                    raise ValueError(f"inconsistent saved difference in {file}")
                errors = abs(chk[d["valid"]]).max(axis=0)
                summary_rows.append(
                    dict(
                        group=group,
                        file=file.name,
                        valid_cells=int(d["valid"].sum()),
                        per_product_max_abs=errors.tolist(),
                        rf_hz=float(d["rf_hz"]),
                    )
                )
            for suffix, img in case_pages(group, file):
                page = pages / (file.stem + "-" + suffix + ".png")
                img.save(page, compress_level=2)
                page_files.append(page)
                if page.stem == REVIEW_PAGES[group]:
                    shutil.copyfile(page, review / (group + ".png"))
                entries.append((file.stem, suffix, page.name))
        pdfs = []
        for start in range(0, len(page_files), 16):
            dest = folder / f"atlas-{start // 16 + 1:02}.pdf"
            with ExitStack() as stack:
                batch = [
                    stack.enter_context(Image.open(f))
                    for f in page_files[start : start + 16]
                ]
                batch[0].save(
                    dest,
                    save_all=True,
                    append_images=batch[1:],
                    resolution=130.0,
                    quality=92,
                    title=TITLES[group],
                )
            pdfs.append(dest.name)
        body = "".join(
            f'<p><a href="{html.escape(n)}">PDF {j + 1}</a></p>'
            for j, n in enumerate(pdfs)
        )
        items = "".join(
            f'<figure><a href="pages/{n}"><img loading="lazy" alt="{key} {kind}" src="pages/{n}"></a><figcaption>{key} / {kind} · <a href="{key}.npz">arrays</a></figcaption></figure>'
            for key, kind, n in entries
        )
        (folder / "index.html").write_text(
            '<!doctype html><meta charset="utf-8"><style>body{font:16px sans-serif;margin:2em}figure{display:inline-block;width:min(100%,500px);margin:1em .5em}img{width:100%}</style><h1>'
            + TITLES[group]
            + "</h1>"
            + body
            + items
        )
        manifest[group] = dict(files=len(files), sheets=len(page_files), pdfs=pdfs)
    (review / "coverage.json").write_text(json.dumps(manifest, indent=2))
    (data / "numeric-review.json").write_text(json.dumps(summary_rows, indent=2))
    (data / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><h1>Ascend numerical validation</h1>'
        + "".join(
            f'<p><a href="{group}/index.html">{TITLES[group]}</a> · {d["files"]} image arrays, {d["sheets"]} sheets</p>'
            for group, d in manifest.items()
        )
    )
    files = [
        p for p in sorted(data.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"
    ]
    (data / "SHA256SUMS").write_text(
        "".join(f"{digest(f)}  {f.relative_to(data)}\n" for f in files)
    )
    (review / "data-checksums.sha256").write_text((data / "SHA256SUMS").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    render(args.data, args.review)
