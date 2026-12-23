# 2023 年 EDA2 快照与全天巡天的对照

[首次成图前的约定](PROTOCOL.md) · [旋转与符号对照](eda23.json) · [论文插图](../results/eda23.pdf) · [数据清单](eda_sources.json)

**2023 年 2 月 5 日的 EDA2 快照复现了银心和银河平面。** 扣除长基线估计的太阳响应后，实测图与 159 MHz、150 MHz 巡天图的相关系数分别为 0.889 和 0.869。两张巡天图在 36 个旋转方向中都以正确朝向排名第一。

## 数据与校准

[BLINK 项目的数据说明](https://github.com/PaCER-BLINK-Project/imager/blob/e3987ed92c507133a299f18578d49424054c10d6/scripts/simul/eda2/20230205/templates/README.txt)将 `chan_204_20230205T034618.uv` 列为真实 EDA2 观测模板。其 [MIRIAD 处理历史](https://github.com/PaCER-BLINK-Project/imager/blob/e3987ed92c507133a299f18578d49424054c10d6/scripts/simul/eda2/20230205/templates/chan_204_20230205T034618.uv/history)记载从同名 UVFITS 导入。本文排除同目录中的仿真可见度和仿真图，另用发布者拆分的 XX、YY 文件核对原件。每手 32,896 个含自项的天线对，基线号、时间、极化、复数值和有效标志均逐项一致。文件内 UVW 与站表三维基线经同一坐标旋转后的最大残差为 2.37 微米。

文件时标为 2023-02-05 03:46:18.991 UTC，中心频率 159.375 MHz，`inttime` 字段为 10 s。256 架天线中，按[预定掩膜](PROTOCOL.md)保留 249 路 X 和 252 路 Y。先将每条基线除以两端自功率的几何均值，再取长度至少为 5 个波长的基线，求相干矩阵主特征向量，用其相位将太阳对齐到星历位置。成图时恢复所有有效交叉基线。X、Y 两手各自求解。这个快照提供了新日期的实测相关矩阵，校准来自同窗太阳，未提供逐天线电压或独立增益表。

## 符号修正与追加检验

首次处理把 MIRIAD 的原生电压约定直接用于 EPIC 正指向响应，导致基线共轭方向相反。第一轮也误把 159 MHz 图按银道坐标读取。复核后按该 FITS 的 `COORDSYS=C` 使用赤道坐标，150 MHz 图使用银道坐标。[MIRIAD 基线约定](https://pyuvdata.readthedocs.io/en/latest/conventions.html)以 b−a 表示基线，记录 ⟨E(a)* E(b)⟩。在本项目的正指向约定中 x = E*，所以记录值直接填入 R(a,b) = ⟨x(a) x(b)*⟩。两套符号都能把太阳对齐，故须用太阳以外的结构核对。下表在同一正确巡天坐标系中保留反向符号的结果。

| 处理 | 159 MHz 相关 | 排名 | 150 MHz 相关 | 排名 |
|---|---:|---:|---:|---:|
| 共轭方向相反 | 0.223 | 5 / 36 | 0.247 | 5 / 36 |
| 正确约定，保留太阳响应 | 0.867 | 1 / 36 | 0.852 | 1 / 36 |
| 正确约定，扣除太阳响应 | 0.889 | 1 / 36 | 0.869 | 1 / 36 |

看到首次结果后，追加了沿用[前轮实验](../../sky_validation/README.md)的太阳扣除。对每手有效长基线单独拟合星历方向点源的实数非负幅度，得到 X、Y 的相干系数 0.1142 和 0.1123，再从完整基线矩阵扣除。旋转检验始终使用原生 64² 网格、55° 天顶半径和固定的太阳周围 10° 遮挡。圆内 1,605 个方向保留 1,536 个，每隔 5° 天顶距分别减去环内均值，计算双手均图与模板的 Pearson 相关。正向以外，两个频率的最佳相关分别为 0.661 和 0.710。

[159 MHz 无先验图](https://lambda.gsfc.nasa.gov/product/foreground/fg_eda2_info.html)来自同一阵列的另一批观测。[150 MHz 图](https://lambda.gsfc.nasa.gov/product/foreground/fg_all_sky150_mhzmap_info.html)来自其他仪器，提供大尺度方向复核。两者都没有参与增益拟合。图左、图中按 256² 网格对同一天球投影加密采样，右图采用上表原生网格的统计量。加密后的 25,741 个有效方向中，太阳扣除后最高像素距银道坐标原点 0.149°。银心是延展亮区，该角距描述像素位置。

## 复算和 FITS

从项目根目录运行，需 Python 3.11 以上、NumPy、Astropy、astropy-healpix、Matplotlib 和 Noto Sans CJK 字体。巡天图使用[前轮获取的两个文件](../../sky_validation/REPRODUCE.md)，脚本会复核 SHA-256。生成过程仅需 CPU。

```bash
E=experiments/power_domain/eda23
A=../epic-data/independent-search
M=../epic-data/sky/maps
P=../epic-data/power-domain
export OPENBLAS_NUM_THREADS=2
python "$E/acquire_eda23.py" "$A/eda"
python "$E/eda23.py" "$A/eda" "$M" "$A"
python "$E/plate_eda23.py" "$A/eda23.npz" "$M" "$P"
```

获取脚本只在 curl 子进程中禁用代理。已有原件时可加 `--check` 离线核验。最后一条命令在 P 下写入 `eda23.png` 和 `eda23.fits`，PDF 默认写入 `experiments/power_domain/results/eda23.pdf`。用 `--pdf` 可另选 PDF 输出目录。

FITS 主图 `SUBTRACT` 是扣除太阳后的 XX、YY 均图，`OBSERVED` 和 `SUNMODEL` 分别为扣除前图和太阳模型，`XX_SUB`、`YY_SUB` 保留分手结果。各图保存按相干系数求和的无量纲脏图值，只有插图将左图除以自身峰值。`SURV159`、`SURV150` 为投影到本地视场的巡天亮温，单位 K。`RA_ICRS`、`DEC_ICRS` 按每个像素的当地坐标无折射转换，标准 SIN WCS 与之最大相差 0.00333°。`SAMPLE64` 的值为 1 时表示该点进入原生网格的定量检验。`ROT64` 表中 PRE 和 R 分别记录扣除前后各旋转角的相关系数。脚本从加密图逐点抽回原生样本，复核 0° 的四个统计量。
