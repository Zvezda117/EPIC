"""Render the checked-out research report with offline evidence downloads."""

from pathlib import Path
import argparse, re, base64, zipfile, io
from markdown_it import MarkdownIt
from latex2mathml.converter import convert
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

root = Path(__file__).resolve().parents[2]
folder = root / "experiments/bounded_window"
md = MarkdownIt().enable("table")


def binary(blob):
    return base64.b64encode(blob).decode()


def link(data, label, name):
    return f'<a download="{name}" href="data:application/octet-stream;base64,{binary(data)}">{label}</a>'


def render(name):
    text = (folder / name).read_text()
    math = []

    def repl(m):
        s = m[0]
        eq = convert(
            s.strip("$").strip(), display="block" if s.startswith("$$") else "inline"
        )
        ET.fromstring(eq)
        math.append(eq)
        return "MATHCODE%03dZ" % len(math)

    if name == "README.md":
        text = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", repl, text, flags=re.S)
    page = md.render(text)
    for i, eq in enumerate(math, 1):
        page = page.replace("MATHCODE%03dZ" % i, eq)
    page = re.sub(
        'src="(results/[^"]+.png)"',
        lambda m: 'src="data:image/png;base64,'
        + binary((folder / m[1]).read_bytes())
        + '"',
        page,
    )

    def href(m):
        ref, label = m.groups()
        if ref.startswith("https://"):
            return m[0]
        if ref.endswith(".md"):
            return f'<a href="#{ref[:-3]}">{label}</a>'
        f = (folder / ref).resolve()
        if not f.is_relative_to(root) or not f.is_file():
            raise ValueError(ref)
        return link(f.read_bytes(), label, f.name)

    page = re.sub('<a href="([^"]+)">([^<]+)</a>', href, page)
    return page.replace("<table>", '<div class="scroll"><table>').replace(
        "</table>", "</table></div>"
    )


def build(out):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, mode="w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted((folder / "results").iterdir()):
            if (
                f.suffix in (".csv", ".json", ".pdf", ".png")
                and f.is_file()
                and not f.is_symlink()
            ):
                z.write(f, "results/" + f.name)
    css = """
    *{box-sizing:border-box}html{background:#edf1f3;color:#173149;font:17px/1.86 system-ui,'Noto Sans CJK SC',sans-serif}body{max-width:1070px;margin:auto;background:white;padding:4vw 5vw 7vw;border-top:8px solid #177668}a,strong{color:#00685e}a{text-underline-offset:4px}h1,h2{line-height:1.4}h1{font-size:clamp(27px,3vw,36px)}h2{margin:2em 0 .8em;border-bottom:1px solid #c7dadd;padding-bottom:.5em;font-size:1.38em}p,li{margin:1em auto}img{max-width:100%;height:auto}pre{padding:1.1em;background:#f3f7f8;overflow:auto;font-size:.83em}code{overflow-wrap:anywhere}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:.5em .8em;border-bottom:1px solid #d3e1e3;font-size:.89em;white-space:nowrap;text-align:right}th{color:white;background:#1c3950}th:first-child,td:first-child{text-align:left}tbody tr:nth-child(even){background:#f2f8f7}aside{padding:.8em 1em;background:#eaf5f2;border-left:4px solid #00786d}article{border-top:4px solid #1c3950;margin-top:3em;padding-top:1em}math[display=block]{overflow:auto;padding:1em 0}small{color:#415c6e;font-size:.79em;letter-spacing:.06em}@media print{body{padding:0}html{background:white;font-size:11pt}img,table,tr{break-inside:avoid}h1,h2{break-after:avoid}article{break-before:page}pre{white-space:pre-wrap;overflow-wrap:anywhere}}
    """
    doc = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EPIC 宽视场成像研究 · 2026-12-23</title><style>'
        + css
        + "</style></head><body><small>EPIC　/　宽视场成像研究　　2026.12.23</small>"
    )
    doc += render("README.md")
    doc += (
        "<aside>"
        + link(
            payload.getvalue(),
            "下载全部实验数表、运行清单和论文图件",
            "EPIC-results.zip",
        )
        + "　·　下方附实验约定和复现步骤</aside>"
    )
    for n in ["PROTOCOL", "EXTENSION", "REPRODUCE"]:
        doc += f'<article id="{n}">' + render(n + ".md") + "</article>"
    doc += "</body></html>"
    assert (
        "MATHCODE" not in doc and doc.count("<math ") > 10 and doc.count("<img ") == 3
    )
    assert set(re.findall(r'href="#([^"]+)', doc)) == {
        "EXTENSION",
        "PROTOCOL",
        "REPRODUCE",
    }
    assert zipfile.ZipFile(payload).testzip() is None
    HTMLParser().feed(doc)
    out.write_text(doc)
    print(out, out.stat().st_size, doc.count("<math "), doc.count("download="))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.out)
