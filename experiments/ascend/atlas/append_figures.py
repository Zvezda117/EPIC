"""Append the December 2 experiment books to the original 1,253-page PDF."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from pypdf import PdfReader, PdfWriter


HERE = Path(__file__).resolve().parent
BOOKS = (
    ("rdv_delay/heldout.pdf", "RDV70 台站时延的时间留出检验"),
    ("restart/reboot_comparison.pdf", "TART 重启后实机图像与复协方差"),
    ("grid_sampling/grid_sampling.pdf", "TART 共同天空方向上的网格误差与计算时间"),
    ("grid_sampling/centroid_terms.pdf", "天线落点、孔径足迹和功率校正"),
    ("grid_sampling/moment_control.pdf", "128² 双线性与 GCF 的实机对照"),
    ("grid_transfer/transfer.pdf", "AAVS2 外部可见度上的固定网格迁移"),
    ("grid_transfer/device_public.pdf", "AAVS2 昇腾电压成图与外部可见度成图"),
    ("rdv_baseline/kp_on.pdf", "KP–ON 基线的幅度与相位残差"),
)


def append(base, output, register):
    if base.resolve() == output.resolve():
        raise ValueError("Choose a new output filename to preserve the original volume")
    writer = PdfWriter(fileobj=str(base), incremental=True)
    if len(writer.pages) != 1253:
        raise ValueError("Expected the original 1,253-page atlas")
    rows = []
    for source, title in BOOKS:
        path = HERE / source
        first = len(writer.pages)
        writer.append(str(path), import_outline=False)
        writer.add_outline_item(title, first)
        for page in range(first, len(writer.pages)):
            rows.append((page + 1, title, source, page - first + 1))
    tmp = None
    try:
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            tmp = Path(stream.name)
            writer.write(stream)
        writer.close()
        if len(PdfReader(tmp).pages) != rows[-1][0]:
            raise ValueError("Incomplete PDF")
        tmp.replace(output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    with register.open("w", newline="") as out:
        table = csv.writer(out)
        table.writerow(("global_page", "section", "original_file", "original_page"))
        table.writerows(rows)
    print(len(rows), "supplement pages; final page", rows[-1][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--register", type=Path, default=HERE / "supplement_pages.csv")
    options = parser.parse_args()
    append(options.base, options.output, options.register)
