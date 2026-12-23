"""Render a single-file Chinese reader with a filterable device summary table."""

import argparse
from base64 import b64encode
import csv
import json
from pathlib import Path
import re

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
STYLE = """
body{margin:0;background:#f1f5f5;color:#193149;font-family:system-ui,"Microsoft YaHei",sans-serif}
main{max-width:990px;padding:38px 5vw 68px;margin:0 auto;background:white;line-height:1.85}
h1,h2,h3{line-height:1.35;letter-spacing:.015em}h1{font-size:clamp(25px,4vw,39px);border-top:7px solid #08756e;padding-top:24px}
h2{margin-top:2.1em;padding-bottom:12px;border-bottom:1px solid #cadadf;font-size:1.45em}
h3{margin-top:2em}a,strong{color:#006e65}a{text-underline-offset:4px}
p,li{font-size:16px}li{margin:.7em 0}code{overflow-wrap:anywhere;font-size:.93em}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;border-bottom:1px solid #d5e3e4;line-height:1.6}
th{background:#153850;color:white;text-align:left}tr:nth-child(even){background:#f2f8f7}
td:first-child{min-width:8em}section{margin:28px 0;background:#eef6f5;padding:8px 18px 18px}
label{display:inline-block;margin-right:18px;margin-bottom:10px}
select{border:1px solid #9aadba;padding:6px;margin:0 0 0 8px;color:#153850;background:white;font-size:15px}
img{max-width:100%;height:auto}small{color:#466178}details{margin:20px 0}
summary{cursor:pointer;font-weight:bold;color:#006e65}pre{overflow:auto;background:#f3f7f9;padding:12px}
.scroll{overflow-x:auto}#score td:nth-child(n+2){text-align:right}#score th{text-align:right}#score th:first-child{text-align:left}
@media print{main{padding:0}section,table,img,tr{break-inside:avoid}h2,h3{break-after:avoid}body{background:white}}
"""
PANEL = """
<section><h3>实测数据查询</h3>
<label>观测<select id="station"><option value="AAVS2">AAVS2 首窗</option><option value="AAVS2-tail">AAVS2 后窗</option><option>TART</option></select></label>
<label>天顶半径<select id="radius"><option>10</option><option selected>25</option><option>45</option><option>90</option></select> °</label>
<label>平面<select id="plane"></select></label>
<div class="scroll"><table id="score"><thead><tr><th>设备路径</th><th>中位数</th><th>P95</th><th>最大图差</th><th>最差道</th><th>≤ 5% 道数</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<small>按频道统计相对三维参考的 L2。最差道从 0 开始。全平面模式在每道先取各实测平面的最大值。</small></section>
"""
JS = """
const labels={fx:"精确 FX",linear64:"64² 双线性",linear128:"128² 双线性",cubic64:"64² 三次",cubic64_corrected:"64² 三次加补偿",cubic128:"128² 三次"};
const byId = id=>document.getElementById(id);
const plane=byId("plane"),station=byId("station"),radius=byId("radius");
function pct(x){return x<.0001?(x*100).toExponential(2)+"%":(x*100).toFixed(3)+"%"}
function render(){
  const filtered=data.filter(r=>r.station===station.value && r.radius===radius.value && r.plane===plane.value);
  byId("rows").innerHTML=filtered.map(r=>"<tr><td>"+labels[r.grid]+"</td><td>"+pct(r.median)+"</td><td>"+pct(r.p95)+"</td><td>"+pct(r.worst)+"</td><td>"+r.worst_ch+"</td><td>"+r.passed+" / "+r.count+"</td></tr>").join("");
}
function reset(){
  plane.innerHTML='<option value="all">全部实测平面</option><option>XX</option>'+(station.value==="TART"?"":"<option>YY</option><option>ReXY</option><option>ImXY</option>");
  plane.value="all";
  render();
}
station.onchange=reset;plane.onchange=radius.onchange=render;reset();
"""


def render(output):
    md = MarkdownIt().enable("table")

    def article(name):
        text = md.render((HERE / name).read_text())

        def embed(m):
            src = HERE / m[1]
            if not src.is_file():
                raise FileNotFoundError(src)
            return (
                'src="data:image/png;base64,'
                + b64encode(src.read_bytes()).decode()
                + '"'
            )

        text = re.sub(r'src="(results/[^"]+\.png)"', embed, text)
        text = re.sub(
            r'<a href="\.\./(?:atlas/[^"]*|prepare_tart\.py)">([^<]+)</a>',
            r"\1（原仓库）",
            text,
        )
        text = text.replace('href="results/', 'href="field_study/results/')
        for key in ("REPRODUCE", "ADJACENT", "PROTOCOL", "EXTENSION"):
            text = text.replace('href="' + key + '.md"', 'href="#' + key + '"')
        return text.replace("<table>", '<div class="scroll"><table>').replace(
            "</table>", "</table></div>"
        )

    body = article("README.md")
    body = body.replace("<h2>一", PANEL + "<h2>一", 1)
    for name, title in [
        ("REPRODUCE", "复现步骤"),
        ("PROTOCOL", "主实验约定"),
        ("EXTENSION", "补偿实验约定"),
        ("ADJACENT", "相邻时间窗约定"),
    ]:
        body += (
            f'<details id="{name}"><summary>{title}</summary>'
            + article(name + ".md")
            + "</details>"
        )
    with (HERE / "results/device_summary.csv").open() as f:
        data = list(csv.DictReader(f))
    html = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EPIC 昇腾版 · 视场实验与论文复核</title><style>'
        + STYLE
        + "</style><main>"
        + body
        + "</main>"
    )
    html += (
        "<script>const data="
        + json.dumps(data)
        + ";"
        + JS
        + """
    document.querySelectorAll('a[href^="#"]').forEach(a=>a.onclick=()=>{byId(a.hash.slice(1)).open=true});
    </script></html>"""
    )
    output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
