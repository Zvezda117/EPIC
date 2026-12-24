"""Export a standalone time-linked 55.25 MHz atlas. Only the colour indices are quantized."""

import argparse, base64, json, sys
from pathlib import Path
import numpy as np
from measure import HERE, DEVICE, configure, read
from search import LM, INDEX, model, tensor, normalise
from pulse_cuda import HISTORY, intensity

sys.path.insert(0, str(HERE.parent / "lwa_sky"))
from north import channels, coords, zenith
from echo import BINS, FS, index
from plates import sky


def build(root):
    configure(DEVICE)
    path = root / "archive-search/lwa_continuous.tbn"
    ix = index(path)
    m, past = channels(path, 130, BINS, ix)
    _, test = channels(path, 131, BINS, ix)
    samples = np.unique(np.r_[np.arange(1, 3126, 8), 550, 2693, 3125])
    frames = []
    peaks = []
    rows = [r for r in read(HERE / "results/event.csv") if r["best"] == "1"]
    for i, ch in enumerate(BINS):
        xyz = coords(m["enu"], m["hz"][ch])
        p = intensity(
            tensor(zenith(np.concatenate((past[i], test[i])), xyz)), model(xyz)
        )
        scale = normalise(p[:3125], np.ones(len(LM), bool)).cpu().numpy()
        u = p[3125 - HISTORY :].cpu().numpy().astype(float)
        s = np.concatenate((np.zeros((1, len(LM))), u.cumsum(0)))
        k = samples + HISTORY
        img = (
            ((s[k] - s[k - 64]) / 64 - (s[k - 64] - s[k - 192]) / 128)
            * scale
            / np.sqrt(1 / 64 + 1 / 128)
        )
        j = img.max(1).argmax()
        assert abs(11 + samples[j] / FS - float(rows[i]["end"])) < 1e-8
        np.testing.assert_allclose(img[j].max(), float(rows[i]["score"]), rtol=2e-5)
        peaks.append(img.max(1).round(2).tolist())
        frames.append(
            np.clip(
                np.rint(255 * (np.arcsinh(img / 2) + 1.1) / (np.arcsinh(4500) + 1.1)),
                0,
                255,
            ).astype("u1")
        )
    info = dict(
        images=base64.b64encode(np.array(frames).tobytes()).decode(),
        pixels=INDEX.tolist(),
        peaks=peaks,
        lut=sky(np.linspace(0, 1, 256), bytes=True).tolist(),
        times=(11 + samples / FS).round(5).tolist(),
    )
    out = root / "cuda-cadence/event.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(info, separators=(",", ":"))))
    print(out, out.stat().st_size)


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LWA1 · 三道同步天图</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#06192c;color:#e9f5fe;font:16px/1.6 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:3vw 4vw}
header{color:#76decc;letter-spacing:.13em;font-size:13px}h1{font-size:clamp(22px,3vw,34px);margin:.28em 0}p{color:#aac3d6;margin:.36em 0}
section{display:grid;grid-template-columns:repeat(3,1fr);margin:18px 0;gap:2%}figure{margin:0;min-width:0;text-align:center}figcaption{font-weight:650}
canvas{display:block;width:100%}.disk{image-rendering:pixelated;max-width:280px;margin:auto}
nav{display:flex;gap:9px;align-items:center;flex-wrap:wrap}button{border:1px solid #39708b;border-radius:5px;background:#103352;padding:7px 12px;color:#f6faff;font:inherit;cursor:pointer}button:hover{background:#19616c}
output{font-size:19px;color:#75e8cb;margin-right:auto}small,footer{color:#a6c1d3;font-size:14px}#signal{margin:10px 0 0;cursor:crosshair;height:110px}input{width:100%;accent-color:#65e0ca;margin:0}
footer{border-top:1px solid #294862;padding-top:15px;margin-top:16px}b{font-variant-numeric:tabular-nums}#scale{height:9px;margin:8px auto}.legend{display:flex;justify-content:space-between;font-size:12px;color:#b5cada}
@media(max-width:580px){main{padding:6vw 3vw}figcaption,small,button{font-size:12px}output{width:100%}}
</style>
<main><header>EPIC　/　LWA1　·　LH011　·　2014-04-14 UTC</header>
<h1>在三个相邻频道中追踪两次起亮</h1>
<p>选择早峰或晚峰，再拖动时间轴。三幅图使用同一时窗、同一色标，北向上，东向右。</p>
<section></section>
<canvas id="scale" height="1" width="256"></canvas><div class="legend" id="labels"></div>
<canvas id="signal" width="1600" height="190" aria-label="各道最大分数随时间变化"></canvas>
<input type="range" min="0" step="1" aria-label="窗口结束时刻">
<nav><output></output><button id="a">早峰</button><button id="b">晚峰</button><button id="back" aria-label="前一帧">←</button><button id="next" aria-label="后一帧">→</button></nav>
<footer>图中分数为最近 64 帧（20.48 ms）与前 128 帧的均值差，按上一秒各方向的波动标准化。三条曲线显示每幅图的最高分，纵轴取对数。色标为反双曲正弦变换。每隔 8 帧取样，另保留两个峰值时刻。<br>早峰在第 16 道也很强。原始 IQ 检验显示，第 15、17 道的早峰主要源于 +839 Hz 附近载波的频谱泄漏。晚峰在另一方向，同窗窄带测得两者相隔约 8.66°。</footer></main>
<script>
const data=__DATA__;
const select=s=>document.querySelector(s), t=data.times, n=t.length, pixels=data.pixels, raw=atob(data.images), colours=['#73acff','#ff8c61','#50dbbe'];
const slider=select('input'); slider.max=n-1;
const maps=colours.map((c,i)=>{
let el=document.createElement('figure');el.innerHTML='<figcaption style="color:'+c+'">第 '+(15+i)+' 道</figcaption><canvas class="disk" width=48 height=48></canvas><small>最高分 <b></b></small>';
select('section').append(el);return [el.querySelector('canvas').getContext('2d'),el.querySelector('b')]});
const bar=select('#scale').getContext('2d');
data.lut.forEach((c,i)=>{bar.fillStyle='rgb('+c.slice(0,3).join(',')+')';bar.fillRect(i,0,1,1)});
for(let i=0;i<=7;i++){const v=Number((2*Math.sinh(i*(Math.asinh(4500)+1.1)/7-1.1)).toPrecision(2));
const e=document.createElement('span');e.textContent=v;select('#labels').append(e)}
const plot=select('#signal'), ctx=plot.getContext('2d');
function draw(j){
slider.value=j=Math.max(0,Math.min(n-1,j));select('output').textContent='窗末 11:02:'+t[j].toFixed(5);
maps.forEach(([g,label],i)=>{
const img=g.createImageData(48,48);
pixels.forEach((k,p)=>{const x=k%64-8,y=55-Math.floor(k/64);img.data.set(data.lut[raw.charCodeAt((i*n+j)*pixels.length+p)],4*(y*48+x))});
g.putImageData(img,0,0);label.textContent=data.peaks[i][j].toFixed(1)});
ctx.clearRect(0,0,1600,190);
function x(k){return (t[k]-11)*1598}
data.peaks.forEach((a,i)=>{ctx.beginPath();ctx.strokeStyle=colours[i];ctx.lineWidth=2.4;a.forEach((v,k)=>ctx.lineTo(x(k),166-40*Math.log10(Math.max(1,v))));ctx.stroke()});
ctx.strokeStyle='#fff';ctx.beginPath();ctx.moveTo(x(j),0);ctx.lineTo(x(j),168);ctx.stroke();
ctx.font='20px sans-serif';ctx.fillStyle='#b3cce0';for(let k=0;k<6;k++)ctx.fillText((11+k/5).toFixed(1)+' s',k*303,187)}
slider.oninput=()=>draw(+slider.value);
select('#a').onclick=()=>draw(t.indexOf(11.176));select('#b').onclick=()=>draw(t.indexOf(11.86176));
select('#next').onclick=()=>draw(+slider.value+1);select('#back').onclick=()=>draw(+slider.value-1);
plot.onclick=e=>{const b=plot.getBoundingClientRect(),u=11+(e.clientX-b.left)/b.width;draw(t.reduce((k,v,i)=>Math.abs(v-u)<Math.abs(t[k]-u)?i:k,0))};
select('#a').click();
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
