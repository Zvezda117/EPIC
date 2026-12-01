"""Build size-bounded PDF reading copies and a one-to-one source-page index."""

import argparse
import csv
import io
from pathlib import Path
import re

import pypdfium2 as pdfium
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    EncodedStreamObject,
    NameObject,
    NumberObject,
)


def append(writer, jpeg, width, height):
    # Keep original aspect ratio and give the reader a conventional physical size.
    w, h = width * 0.6, height * 0.6
    page = writer.add_blank_page(w, h)
    image = EncodedStreamObject()
    image._data = jpeg
    image.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(width),
            NameObject("/Height"): NumberObject(height),
            NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
            NameObject("/BitsPerComponent"): NumberObject(8),
            NameObject("/Filter"): NameObject("/DCTDecode"),
        }
    )
    ref = writer._add_object(image)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/I"): ref})}
    )
    content = DecodedStreamObject()
    content.set_data(f"q {w:.3f} 0 0 {h:.3f} 0 0 cm /I Do Q".encode())
    page[NameObject("/Contents")] = writer._add_object(content)


def make(sources, destination, target):
    destination.mkdir(parents=True, exist_ok=True)
    index = []
    writer = PdfWriter()
    volume = 1
    total = 0

    def flush():
        path = destination / f"volume-{volume:03}.pdf"
        with path.open("wb") as stream:
            writer.write(stream)
        assert len(PdfReader(path).pages) == len(writer.pages)

    for source in sources:
        doc = pdfium.PdfDocument(source)
        for n in range(len(doc)):
            page = doc[n]
            width, height = page.get_size()
            bitmap = page.render(scale=target / max(width, height))
            im = bitmap.to_pil().convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=78, subsampling=0, optimize=True)
            data = buf.getvalue()
            if total and total + len(data) > 1350000:
                flush()
                writer = PdfWriter()
                volume += 1
                total = 0
            append(writer, data, *im.size)
            total += len(data)
            index.append(
                (
                    source.parent.name + "/" + source.name,
                    n + 1,
                    f"volume-{volume:03}.pdf",
                    len(writer.pages),
                )
            )
            bitmap.close()
            page.close()
        doc.close()
    if total:
        flush()
    with (destination / "pages.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["original_book", "original_page", "reading_volume", "volume_page"])
        w.writerows(index)
    with (destination / "index.md").open("w") as f:
        f.write(
            f"# 全部阅读卷\n\n共 {len(index)} 页；[逐页对照表](pages.csv) 对应本机原始图册。阅读卷经过图片压缩，定量检查请使用逐元素数组。\n\n"
        )
        for v in dict.fromkeys(x[2] for x in index):
            items = [r for r in index if r[2] == v]
            f.write(
                f"- [{v}]({v}) · {len(items)} 页 · {items[0][0]} 第 {items[0][1]} 页至 {items[-1][0]} 第 {items[-1][1]} 页\n"
            )
    print(destination, len(index), "pages,", volume, "volumes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--long-edge", type=int, default=1380)
    a = p.parse_args()
    make(a.sources, a.destination, a.long_edge)
