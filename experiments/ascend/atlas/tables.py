"""Collect the original measurements and current CSV/TSV tables in a typed Excel workbook."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import re

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill


def header(sheet, row):
    out = []
    for value in row:
        cell = WriteOnlyCell(sheet, value=value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="165C66")
        out.append(cell)
    sheet.append(out)


def leaf(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaf(v, path + "." + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaf(v, f"{path}[{i}]")
    else:
        yield path, obj


def scalar(x):
    if x == "":
        return None
    if re.fullmatch(r"[+-]?(?:0|[1-9][0-9]{0,13})", x):
        return int(x)
    if (
        re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", x)
        and len(x) < 28
    ):
        return float(x)
    if x.lower() in ("true", "false"):
        return x.lower() == "true"
    return x


def build(atlas, results, target, data=None):
    wb = Workbook(write_only=True)
    index = wb.create_sheet("目录")
    index.freeze_panes = "A2"
    index.column_dimensions["A"].width = 33
    index.column_dimensions["B"].width = 66
    header(index, ["表名", "源文件/位置", "数据行数"])
    raw = wb.create_sheet("上轮逐项记录")
    raw.freeze_panes = "C2"
    header(raw, ["原 JSON", "字段路径", "数值或文字"])
    n = 0
    for p in sorted(results.glob("*.json")):
        for key, val in leaf(json.loads(p.read_text())):
            raw.append((p.name, key, val))
            n += 1
    index.append([raw.title, "../results/*.json", n])

    def sheet(name):
        name = name[:31]
        base = name
        num = 1
        while name in wb.sheetnames:
            num += 1
            name = base[:27] + f"_{num}"
        s = wb.create_sheet(name)
        s.freeze_panes = "B2"
        return s

    sources = [(f, f.relative_to(atlas)) for f in sorted(atlas.rglob("*"))]
    if data:
        sources.extend(
            (f, Path("data") / f.relative_to(data))
            for f in sorted((data / "rdv_archive").glob("*.csv*"))
        )
    for f, relative in sources:
        if not f.is_file() or not any(
            f.name.endswith(suffix) for suffix in (".csv", ".tsv", ".csv.gz", ".tsv.gz")
        ):
            continue
        name = "_".join((relative.parts[0], f.name.split(".")[0]))
        ws = sheet(name)
        delimiter = "\t" if ".tsv" in f.name else ","
        with (
            gzip.open(f, "rt", encoding="utf-8-sig", newline="")
            if f.suffix == ".gz"
            else f.open(encoding="utf-8-sig", newline="")
        ) as stream:
            table = csv.reader(stream, delimiter=delimiter)
            fields = next(table)
            header(ws, fields)
            n = 0
            for row in table:
                if n >= 1048575:
                    index.append([ws.title, str(relative), n])
                    ws = sheet(name)
                    header(ws, fields)
                    n = 0
                ws.append([scalar(s) for s in row])
                n += 1
        index.append([ws.title, str(relative), n])
    wb.save(target)
    print(len(wb.sheetnames), "worksheets", target.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--data", type=Path, help="Include the full six-station cell and closure tables"
    )
    a = p.parse_args()
    build(a.atlas, a.results, a.output, a.data)
