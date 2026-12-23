"""Build a self-contained, offline cadence explorer from checked result tables."""

from pathlib import Path
import argparse
import csv
import json

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EPIC · 512 帧电压，出多少张图</title>
<style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#183754;background:#e9eff1}
body{max-width:860px;margin:3vh auto;padding:0 12px}main{background:white;border-top:7px solid #007d70;padding:clamp(16px,4vw,40px);border-radius:8px}
h1{font-size:clamp(22px,4vw,32px);margin:6px 0 12px}p,small{line-height:1.7}small{color:#526782}
section{background:#f2f6f8;padding:16px;border-radius:8px}select{font:inherit;border:1px solid #b3c5cb;color:inherit;padding:5px;max-width:100%}
input{accent-color:#007d70;width:100%;margin:14px 0 1px}#scale{display:flex;justify-content:space-between;font-size:14px}
#headline{font-size:20px;font-weight:700;margin:16px 0 8px}#detail{margin:6px 0 18px;color:#335267}
.line{margin:14px 0 0;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-variant-numeric:tabular-nums}
.bar{height:13px;border-radius:3px;margin:6px 0;background:#eef3f6}.fill{height:100%;border-radius:3px}
aside{margin-top:24px;border-top:1px solid #bdcdd3;padding-top:10px}strong{color:#006c62}summary{cursor:pointer;font-weight:650}
</style><main>
<small>EPIC　/　AAVS2　/　昇腾 910C　/　2026.12.23</small>
<h1>同样的 512 帧电压，出多少张图？</h1>
<p>每张图都要保留自己的时间段。选出图张数，比较同一批数据传入设备、完成计算并返回所有图像所需的时间。柱越短越快。</p>
<section>
<label>观测片段　<select id="source"></select></label>
<div id="headline" aria-live="polite"></div>
<input id="slider" aria-label="每批输出图像数，离散实测值" type="range" min="0" step="1">
<div id="scale"></div>
</section>
<div id="detail" aria-live="polite"></div>
<div id="bars"></div>
<aside><p><strong>读数提示</strong>　每个位置对应实测配置，未在相邻点之间插值。FX 的相对速度固定为 1，其他行按 FX 耗时除以该方案耗时计算。整批耗时包括收发和有限性检查，不含首批建表、读盘和校准。分批到达的观测还要等待数据积累。</p>
<details><summary>四类计算方法有什么区别</summary>
<p>FX 先为每张图计算天线之间的相关，再投影到天空。每种配置取已测 FX 中位耗时最小者。后窗还测试每次 8 或 32 张的小批量 FX。</p>
<p>两种 FFT 都用 5×5 复权和 64² 二维电场变换。稀疏版按格取数，稠密版将固定网格权重预存为矩阵。投影版直接乘方向响应，不经过 FFT。精确三维投影不含插值误差。</p>
<p>每次单道成像，45° 半径、1605 个方向、四个实平面，已扣物理同站项。每个数据点为 3 次独立进程中位数的中位数。首窗与后窗使用同一场观测和校准。跨频段、其他阵列或其他加速器需要重测。</p>
</details></aside>
</main>
<script>
const runs=DATASET;
const el=id=>document.getElementById(id), src=el('source'), range=el('slider');
for(const name of Object.keys(runs)){let o=document.createElement('option');o.value=name;o.textContent=name;src.appendChild(o)}
const names=[['fx_ms','最快的精确三维 FX','#193a60'],['fft_dense','稠密网格 + FFT','#007d70'],['fft_sparse','稀疏网格 + FFT','#69a59b'],['project_joint','联合核直接投影','#da9768'],['project_3d','精确三维电场直接投影','#b7552c']];
function draw(){
 const r=runs[src.value][+range.value],max=Math.max(...names.map(([k])=>+r[k]));
 el('headline').textContent='每 '+r.frames+' 帧积分一次，共 '+r.images+' 张图';
 el('detail').textContent='整批耗时（毫秒）　·　当前最快 FX 实现为 '+r.best_fx;
 el('bars').innerHTML=names.map(([k,label,color])=>'<div class="line"><span>'+label+'</span><b>'+(+r[k]).toFixed(3)+' ms　'+(r.fx_ms/r[k]).toFixed(2)+'×</b></div><div class="bar"><div class="fill" style="background:'+color+';width:'+(r[k]/max*100)+'%"></div></div>').join('');
}
function select(){
 let rows=runs[src.value];range.max=rows.length-1;range.value=range.max;
 el('scale').innerHTML=rows.map(r=>'<span>'+r.images+'</span>').join('');draw();
}
src.onchange=select;range.oninput=draw;src.value=Object.keys(runs)[0];select();
</script></html>"""


def main(folder):
    with (folder / "summary.csv").open() as f:
        first = [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "api" and r["case"].startswith("aavs2-512-")
        ]
    with (folder / "tail_summary.csv").open() as f:
        later = list(csv.DictReader(f))
    runs = {
        "后窗 · 第 16 道": [r for r in later if r["ch"] == "16"],
        "首窗 · 第 16 道": first,
    }
    for ch in ("0", "31"):
        runs[f"后窗 · 第 {ch} 道"] = [r for r in later if r["ch"] == ch]
    if [len(r) for r in runs.values()] != [4, 8, 4, 4]:
        raise ValueError("incomplete cadence sweep")
    (folder / "cadence.html").write_text(
        PAGE.replace(
            "DATASET", json.dumps(runs, ensure_ascii=False).replace("<", r"\u003c")
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
