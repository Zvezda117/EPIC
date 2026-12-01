"""Merge the original Ascend figure books, preserving page content and source mappings."""

import argparse
import csv
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image
import pypdfium2 as pdfium
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, NameObject, _base


ATLAS = Path(__file__).resolve().parent
DATA = Path("/home/developer/EPIC_Ascend/完整对照数据")
RF_NAME = "ATA_RDV70_full_channels_144p.pdf"
GROUPS = {
    "overview": ("图件目录与观测概览", "Contents and observation overviews"),
    "aavs2": ("AAVS2 太阳全阵观测", "AAVS2: all-array solar observation"),
    "tart": ("TART 实测与历史回归", "TART: observations and historical replays"),
    "rf": ("ATA 与三站 RDV70", "ATA / Psyche and three-station RDV70"),
    "rdv_archive": ("RDV70 六站全档案", "RDV70: six-station archive"),
    "validation": ("数值校验", "Numerical validation"),
    "performance": ("性能与计时输出", "Performance and timed outputs"),
}
EXTRA = (
    ("../results/aavs2-solar.png", "AAVS2 | initial solar-direction reconstruction"),
    ("aavs2/visibility.png", "AAVS2 | public visibility and receiver comparisons"),
    ("aavs2/solar_models.png", "AAVS2 | solar direction and algorithmic residuals"),
    ("aavs2/published_gains.png", "AAVS2 | published gain solutions"),
    ("tart/spectrum.png", "TART | frequency-resolved spectrum and error"),
    ("PARENT/tart_910c.png", "TART | initial 910C reconstruction"),
    (
        "rdv_archive/six_station_summary.png",
        "RDV70 | all-station CPU and published DiFX",
    ),
    ("rdv_archive/npu_six_station.png", "RDV70 | all-station 910C comparison"),
)


@dataclass
class Book:
    section: str
    title: str
    path: Path
    count: int


def catalog(data):
    books = []

    def add(section, title, path, count):
        books.append(Book(section, title, path, count))

    add("overview", "总目录与八张观测概览", ATLAS / "supplemental_figures.pdf", 9)
    for name, title, n in (
        ("all_channels.pdf", "全阵图像", 160),
        ("all_visibilities.pdf", "全阵复相关", 32),
    ):
        add("aavs2", title, data / "aavs2" / name, n)
    for kind, title in (
        ("images", "全频图像"),
        ("covariances", "全频协方差"),
        ("corrections", "全频修正项"),
    ):
        add("tart", title, data / "tart" / f"all-513-{kind}.pdf", 86)
    add("tart", "历史回放", ATLAS / "tart/historical-replays.pdf", 26)
    add("tart", "匹配响应 FX 全频 XX", ATLAS / "tart/matched-fx-all.pdf", 11)
    add("rf", "全频道打印原册", data / "rf" / RF_NAME, 144)
    for name, title, n in (
        ("swin_all_reference.pdf", "SWIN 公开参考", 8),
        ("all_station_comparison.pdf", "六站 CPU 对 DiFX", 24),
        ("npu_all_comparisons.pdf", "六站昇腾、CPU 与 DiFX", 48),
    ):
        add("rdv_archive", title, ATLAS / "rdv_archive" / name, n)
    groups = json.loads((ATLAS / "validation/coverage.json").read_text())
    for group, meta in groups.items():
        for i, name in enumerate(meta["pdfs"]):
            add(
                "validation",
                f"{group} / {i + 1:02}",
                data / "validation" / group / name,
                min(16, meta["sheets"] - 16 * i),
            )
    add(
        "performance", "性能统计与 CANN 分析", ATLAS / "performance/performance.pdf", 14
    )
    add("performance", "计时工作量全部输出", data / "performance/timing-images.pdf", 80)
    return books


def image_path(key, data):
    return (
        data.parent / key.removeprefix("PARENT/")
        if key.startswith("PARENT/")
        else ATLAS / key
    )


def overview(books, data):
    out = books[0].path
    with PdfPages(
        out, metadata={"Title": "Observation figure overviews", "CreationDate": None}
    ) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.05, 0.91, "EPIC / FX on Ascend 910C", fontsize=24, weight="bold")
        fig.text(0.05, 0.85, "Experiment figure atlas", fontsize=17)
        first = 1
        for i, (section, (_, title)) in enumerate(GROUPS.items()):
            count = sum(b.count for b in books if b.section == section)
            y = 0.75 - 0.079 * i
            fig.text(0.06, y, f"{first:,} – {first + count - 1:,}", fontsize=13)
            fig.text(0.28, y, title, fontsize=13)
            first += count
        fig.text(
            0.05,
            0.12,
            "Every original page retains its own coordinate axes, units and color scales. Global page numbers count from this page.",
            fontsize=10,
        )
        fig.text(
            0.05,
            0.085,
            "The figure_register.csv companion maps every page to its original book and GitHub reading copy.",
            fontsize=10,
        )
        pdf.savefig(fig)
        plt.close(fig)
        for i, (key, caption) in enumerate(EXTRA, 2):
            with Image.open(image_path(key, data)) as inp:
                image = np.asarray(inp.convert("RGB"))
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.suptitle(f"{i} | {caption}", y=0.971, fontsize=13)
            ax = fig.add_axes((0.025, 0.025, 0.95, 0.90))
            ax.imshow(image, interpolation="none")
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)


def split_rf(source):
    # Matplotlib stores every image in a shared resource dictionary. For each
    # standalone copy retain only images actually invoked by the page stream.
    reader = PdfReader(source)
    out = ATLAS / "rf/books"
    out.mkdir(exist_ok=True)
    spans = [(i, i + 1) for i in range(16)] + [(i, i + 8) for i in range(16, 144, 8)]
    records = []
    for vol, (start, stop) in enumerate(spans, 1):
        writer = PdfWriter()
        for i in range(start, stop):
            page = reader.pages[i]
            resources = DictionaryObject(page["/Resources"])
            if "/XObject" in resources:
                xobjects = resources["/XObject"]
                names = re.findall(
                    rb"/([^\s/]+)\s+Do\b", page.get_contents().get_data()
                )
                keep = DictionaryObject()
                for name in names:
                    key = NameObject("/" + name.decode("ascii"))
                    keep[key] = xobjects.raw_get(key)
                resources[NameObject("/XObject")] = keep
            page[NameObject("/Resources")] = resources
            writer.add_page(page)
        name = f"volume-{vol:03d}.pdf"
        dest = out / name
        with dest.open("wb") as target:
            writer.write(target)
        for j in range(start, stop):
            records.append((f"rf/{source.name}", j + 1, name, j - start + 1))
    with (out / "pages.csv").open("w") as fh:
        csv.writer(fh).writerows(
            [
                ["original_book", "original_page", "reading_volume", "volume_page"],
                *records,
            ]
        )
    lines = [
        "# ATA 与 RDV70 打印分册",
        "",
        "32 份可独立下载的无损 PDF 覆盖全部 144 页。前 16 页分别成册，后 128 页每 8 页成册。各分册保留原 PDF 中的图块和文字。可对照[印刷原页与分册页](pages.csv)及[频道索引](../print_pages.csv)。",
        "",
    ]
    for i, (start, stop) in enumerate(spans, 1):
        name = f"volume-{i:03d}.pdf"
        lines.append(f"- [原册第 {start + 1}–{stop} 页]({name})")
    (out / "index.md").write_text("\n".join(lines) + "\n")


def local(path):
    return os.path.relpath(path, ATLAS)


def source_details(data):
    details = {}
    for i, (key, title) in enumerate(EXTRA, 2):
        details[("supplemental_figures.pdf", i)] = (title, local(image_path(key, data)))
    details[("supplemental_figures.pdf", 1)] = ("总目录", "figure_register.csv")
    for row in csv.DictReader((ATLAS / "rf/print_pages.csv").open()):
        desc = " ".join(
            row[k]
            for k in ("content", "plane", "first_channel", "last_channel")
            if row[k]
        )
        details[(RF_NAME, int(row["pdf_page"]))] = (desc, row["source"])
    for row in csv.DictReader((ATLAS / "tart/page_index.csv").open()):
        details[(row["book"], int(row["page"]))] = (
            f"{row['product']} bins {row['first_bin']}-{row['last_bin']}",
            "tart/page_index.csv",
        )
    for row in csv.DictReader((ATLAS / "performance/timing_image_pages.csv").open()):
        details[("timing-images.pdf", int(row["page"]))] = (
            row["fixture"] + " / " + row["figure"],
            "performance/timing_image_pages.csv",
        )
    for g, meta in json.loads((ATLAS / "validation/coverage.json").read_text()).items():
        folder = data / "validation" / g
        names = re.findall(
            r'<figure><a href="(pages/[^"]+)">', (folder / "index.html").read_text()
        )
        assert len(names) == meta["sheets"]
        for i, name in enumerate(names):
            details[(f"{g}/atlas-{i // 16 + 1:02d}.pdf", i % 16 + 1)] = (
                name.rsplit("/", 1)[1][:-4],
                local(folder / name),
            )
    for ch in range(32):
        for case, name in enumerate(
            (
                "raw ideal",
                "flagged bilinear",
                "flagged EPIC",
                "solar bilinear",
                "solar EPIC",
            )
        ):
            details[("all_channels.pdf", 5 * ch + case + 1)] = (
                f"channel {ch} / {name}",
                "aavs2/index.md",
            )
        details[("all_visibilities.pdf", ch + 1)] = (
            f"channel {ch} / complex covariance",
            "aavs2/index.md",
        )
    for b in range(8):
        details[("swin_all_reference.pdf", b + 1)] = (
            f"band {b}: native SWIN coverage",
            "rdv_archive/all_cells.npz",
        )
        for i, prod in enumerate(
            ("complex real/imaginary", "amplitude and phase", "autospectra and closure")
        ):
            details[("all_station_comparison.pdf", b * 3 + i + 1)] = (
                f"band {b}: {prod}",
                "rdv_archive/all_cells.npz",
            )
        for i, prod in enumerate(
            (
                "native complex covariance",
                "cross-coherence",
                "complex residuals",
                "cross phase",
                "auto shape",
                "twenty closure triangles",
            )
        ):
            details[("npu_all_comparisons.pdf", b * 6 + i + 1)] = (
                f"band {b}: {prod}",
                "rdv_archive/npu_all_cells.npz",
            )
    for i in range(11):
        details[("matched-fx-all.pdf", i + 1)] = (
            f"matched 910C FX XX, bins {48 * i}-{min(512, 48 * i + 47)}",
            "tart/index.md",
        )
    hdf = local(data / "tart/tart-comparisons.h5")
    products = ("fx_3d", "moff", "fx_matched", "covariance")
    for j, label in enumerate(
        (
            "current_bilinear",
            "previous_bilinear",
            "initial_bilinear",
            "npu_epic",
            "cpu_epic",
        )
    ):
        for i, prod in enumerate(products):
            details[("historical-replays.pdf", 4 * j + i + 1)] = (
                label + " / " + prod,
                hdf,
            )
    for j, label in enumerate(
        ("replay_minus_prior", "final_minus_initial", "npu_minus_cpu_epic")
    ):
        for i, prod in enumerate(("images", "covariance")):
            details[("historical-replays.pdf", 21 + 2 * j + i)] = (
                label + " / " + prod,
                hdf,
            )
    stats = (
        "tart-timing",
        "aavs2-timing",
        "ghana-sip",
        "aavs2_small-sip",
        "stages-tart",
        "stages-aavs2",
        "compact-pairs",
        "fft-cold",
        "cann-cann-moff_epic_asdsip",
        "cann-cann-fx_3d",
        "cann-cann-native_fft_only_control",
        "cann-compact-dense",
        "cann-compact-compact",
        "holdout",
    )
    for i, label in enumerate(stats, 1):
        details[("performance.pdf", i)] = (label, "performance/" + label + ".png")
    return details


def readers():
    choices = {}
    for section in ("aavs2", "tart", "rf", "performance", "validation"):
        folder = ATLAS / section / "books"
        for row in csv.DictReader((folder / "pages.csv").open()):
            key = (section, row["original_book"], int(row["original_page"]))
            path = folder / row["reading_volume"]
            if not path.is_file() or key in choices:
                raise ValueError(f"Unresolved or duplicate reading source: {key}")
            choices[key] = (path, int(row["volume_page"]))
    return choices


def signature(page):
    return tuple(float(n) for n in page.mediabox), hashlib.sha256(
        page.get_contents().get_data()
    ).digest()


def verify(books, counts, output):
    # Every merged page must have the original commands and geometry. Also
    # rasterize every source and output at thumbnail scale and compare pixels,
    # covering the shared resources dereferenced by those commands.
    merged = PdfReader(output)
    if len(merged.pages) != sum(counts) or len(merged.outline) != 2 * len(GROUPS):
        raise ValueError("Unexpected page or chapter count")
    start = 0
    for k, section in enumerate(GROUPS):
        heading, subbooks = merged.outline[2 * k : 2 * k + 2]
        chapter = [b for b in books if b.section == section]
        if (
            heading.title != GROUPS[section][0]
            or merged.get_destination_page_number(heading) != start
            or len(subbooks) != len(chapter)
        ):
            raise ValueError(f"Broken chapter bookmark {section}")
        for bookmark, b in zip(subbooks, chapter):
            if (
                bookmark.title != b.title
                or merged.get_destination_page_number(bookmark) != start
            ):
                raise ValueError(f"Broken book bookmark {b.title}")
            start += b.count
    render = pdfium.PdfDocument(output)
    at = 0
    for book in books:
        original = PdfReader(book.path)
        source = pdfium.PdfDocument(book.path)
        for j, pg in enumerate(original.pages):
            if signature(pg) != signature(merged.pages[at]):
                raise ValueError(f"Page stream changed at page {at + 1}")
            with closing(source[j]) as x, closing(render[at]) as y:
                scale = 100 / max(x.get_size())
                with (
                    closing(x.render(scale=scale)) as a,
                    closing(y.render(scale=scale)) as b,
                ):
                    if not np.array_equal(a.to_numpy(), b.to_numpy()):
                        raise ValueError(f"Rendered page differs at page {at + 1}")
            at += 1
        source.close()
    render.close()


def write_package(data, output):
    books = catalog(data)
    overview(books, data)
    split_rf(data / "rf" / RF_NAME)
    mapping = readers()
    details = source_details(data)
    records = []
    counts = []
    writer = PdfWriter()
    chapters = {}
    masks = {}
    for b in books:
        reader = PdfReader(b.path)
        if len(reader.pages) != b.count:
            raise ValueError(f"Unexpected count: {b.path}")
        start = len(writer.pages)
        writer.append(reader, import_outline=False)
        if b.section not in chapters:
            chapters[b.section] = writer.add_outline_item(
                title=GROUPS[b.section][0], page_number=start
            )
        writer.add_outline_item(
            title=b.title, page_number=start, parent=chapters[b.section]
        )
        counts.append(b.count)
        short = f"{b.path.parent.name}/{b.path.name}"
        key = short if b.section == "validation" else b.path.name
        for i in range(1, b.count + 1):
            page = start + i
            read_path, read_page = mapping.get((b.section, short, i), (b.path, i))
            item, source = details.get((key, i), (b.title, ""))
            if b.section == "rf" and source:
                source = (
                    f"rf/{source}"
                    if source.endswith((".html", ".md", ".png"))
                    else local(data / "rf" / source)
                )
            if "{cpu,npu}" in source:
                source = " | ".join(
                    source.replace("{cpu,npu}", backend) for backend in ("cpu", "npu")
                )
            row = [
                page,
                b.section,
                b.title,
                i,
                item,
                local(b.path),
                i,
                local(read_path),
                read_page,
                f"{local(read_path)}#page={read_page}",
                source,
                f"{local(output)}#page={page}",
            ]
            records.append(row)
            masks.setdefault(b.section, []).append(page)
    writer.add_metadata({"/Title": "EPIC / FX on Ascend 910C | 全部实验图册"})
    writer.page_mode = "/UseOutlines"
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        pending = Path(temp) / "all.pdf"
        # The pypdf default truncates nonintegral MediaBoxes to six decimals.
        # Keep the precision needed to round-trip original Matplotlib dimensions.
        previous_precision = _base.FLOAT_WRITE_PRECISION
        try:
            _base.FLOAT_WRITE_PRECISION = 16
            with pending.open("wb") as out:
                writer.write(out)
        finally:
            _base.FLOAT_WRITE_PRECISION = previous_precision
        print(
            "checking",
            len(records),
            "pages, from",
            len(books),
            "source books",
            flush=True,
        )
        verify(books, counts, pending)
        pending.replace(output)
    with (ATLAS / "figure_register.csv").open("w") as out:
        csv.writer(out).writerows(
            [
                [
                    "global_page",
                    "section",
                    "book",
                    "page_in_book",
                    "figure",
                    "original_file",
                    "original_page",
                    "reading_file",
                    "reading_page",
                    "reading_link",
                    "figure_or_dataset",
                    "local_atlas_link",
                ],
                *records,
            ]
        )
    report = dict(
        output=output.name,
        pages=len(records),
        books=len(books),
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        sections={k: [min(v), max(v)] for k, v in masks.items()},
        verification="Every source page and merged page has identical media box, content stream SHA-256 and 100-pixel long-edge PDFium rendering.",
    )
    (ATLAS / "figure_register.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--output", type=Path, default=DATA.parent / "全部实验图册.pdf")
    args = ap.parse_args()
    write_package(args.data.resolve(), args.output.resolve())
