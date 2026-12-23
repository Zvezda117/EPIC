"""Produce an offline report with per-plane comparisons and embedded plots."""

import argparse
from base64 import b64encode
import csv
import json
from pathlib import Path
import re

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
STYLE = """
:root{color:#19334b;background:#e9eff2;font-family:system-ui,"Microsoft YaHei",sans-serif}
body{margin:0}main{background:white;margin:auto;max-width:1000px;padding:36px 5vw 64px;line-height:1.85}
h1{font-size:clamp(26px,4vw,37px);border-top:7px solid #127766;padding-top:18px}
h1,h2,h3{line-height:1.42}h2{margin-top:2em;padding-bottom:12px;border-bottom:1px solid #c0d2d1}
a,strong{color:#036d62}a{text-underline-offset:3px}li{margin:.7em 0}code{overflow-wrap:anywhere}
pre{overflow:auto;background:#eff5f5;padding:16px}img{max-width:100%;height:auto}
table{border-collapse:collapse;font-size:14px;line-height:1.65;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;border-bottom:1px solid #d8e4e5}th{background:#183855;color:white;text-align:left}
td:first-child{min-width:8.5em}tr:nth-child(even){background:#f6f9fa}.scroll{overflow:auto}
section{padding:1px 16px 16px;background:#ecf6f4;margin:28px 0}section table{background:white}
label{display:inline-block;margin:0 14px 10px 0;font-size:15px}select{padding:6px;margin-left:7px;color:#19334b;border:1px solid #b3c4cf;font-size:15px;background:white}
section td:not(:first-child),section th:not(:first-child){text-align:right}section tr:last-child{font-weight:bold;color:#006d60}
summary{cursor:pointer;font-weight:bold;color:#006d60}details{margin-top:20px}small{color:#40596c}
@media print{main{padding:0}h1,h2,h3{break-after:avoid}tr,section,img{break-inside:avoid}}
"""
PANEL = """
<section><h3>逐平面对照</h3>
<label>观测<select id="station"><option value="AAVS2">AAVS2 首窗</option><option value="AAVS2-tail">AAVS2 后窗</option><option>TART</option></select></label>
<label>半径<select id="radius"><option>25</option><option selected>45</option></select> °</label>
<label>平面<select id="plane"></select></label>
<div class="scroll"><table><thead><tr><th>方法</th><th>中位数</th><th>P95</th><th>最差图差</th><th>最差道</th><th>≤5% 道数</th></tr></thead><tbody id="rows"></tbody></table></div>
<small>图差相对于三维 FP64 参考。全部平面模式在每道先取最差实平面。频道编号从 0 开始。</small></section>
"""
JS = """
const id=k=>document.getElementById(k), st=id('station'),ra=id('radius'),pl=id('plane');
const labels={cubic64_corrected:'64² 补偿三次 · 910C',cubic128:'128² 三次 · 910C',ideal_plane:'精确平面投影 · FP64',planar:'禁用高度 · FP64',flat:'禁用窗函数 · FP64',joint:'联合核 · FP64',cpu:'联合核 · CPU',npu:'联合核 · 910C'};
function pct(n){return (Number(n)*100).toFixed(4)+'%'}
function render(){
 const data=table.filter(x=>x.station===st.value&&x.radius===ra.value&&x.plane===pl.value);
 id('rows').innerHTML=Object.keys(labels).map(key=>{
  const r=data.find(x=>x.grid===key);
  return '<tr><td>'+labels[key]+'</td><td>'+pct(r.median)+'</td><td>'+pct(r.p95)+'</td><td>'+pct(r.worst)+'</td><td>'+r.worst_ch+'</td><td>'+r.passed+' / '+r.count+'</td></tr>';
 }).join('');
}
function reset(){
 pl.innerHTML='<option value="all">全部有效平面</option><option>XX</option>'+(st.value==='TART'?'':'<option>YY</option><option>ReXY</option><option>ImXY</option>');
 pl.value='all';render();
}
st.onchange=reset;pl.onchange=ra.onchange=render;reset();
document.querySelectorAll('a[href^="#"]').forEach(a=>a.onclick=()=>{id(a.hash.slice(1)).open=true});
"""


def main(path):
    md = MarkdownIt().enable("table")

    def render(name):
        doc = md.render((HERE / f"{name}.md").read_text())

        def embed(m):
            return (
                'src="data:image/png;base64,'
                + b64encode((HERE / m[1]).read_bytes()).decode()
                + '"'
            )

        doc = re.sub(r'src="(results/[^"]+\.png)"', embed, doc)
        doc = re.sub(r'<a href="\.\./ascend/[^"]+">([^<]+)</a>', r"\1（原仓库）", doc)
        doc = re.sub(r'href="(PROTOCOL|REPRODUCE)\.md"', r'href="#\1"', doc)
        doc = doc.replace('href="results/', 'href="epic_widefield/results/')
        return doc.replace("<table>", '<div class="scroll"><table>').replace(
            "</table>", "</table></div>"
        )

    with (HERE / "results/summary.csv").open() as f:
        table = list(csv.DictReader(f))
    with (HERE.parent / "ascend/field_study/results/device_summary.csv").open() as f:
        table.extend(
            r
            for r in csv.DictReader(f)
            if r["grid"] in ("cubic64_corrected", "cubic128")
        )
    main = render("README").replace("<h2>一", PANEL + "<h2>一", 1)
    for key, title in [("PROTOCOL", "试验约定"), ("REPRODUCE", "复现与移植说明")]:
        main += (
            f'<details id="{key}"><summary>{title}</summary>'
            + render(key)
            + "</details>"
        )
    page = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EPIC · 视场约束与跨平台验证</title><style>'
        + STYLE
        + "</style><main>"
        + main
        + "</main>"
    )
    path.write_text(
        page
        + "<script>const table="
        + json.dumps(table)
        + ";"
        + JS
        + "</script></html>"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    main(p.parse_args().path)
