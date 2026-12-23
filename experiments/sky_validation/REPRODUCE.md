# 复算、阅读 FITS 与数据归属

> [实验数据与恢复步骤](../../RESULTS.md)　仓库保留代码、汇总表和论文 PDF。完整明细、FITS、PNG 与中间数组按版本单独分发。

从仓库根运行。保留上一轮的 Python 3.12.13 环境与 RTX 3080 配置，新增 astropy-healpix 2.0.1。需要 NumPy、SciPy、Astropy、h5py、PyTorch、Triton 和 Matplotlib。离线报告另用 markdown-it-py 4.0.0，制图机安装有 Noto Sans CJK。主图的数值数组来自实测电压。发布的 256² FITS 在 45° 和 55° 各有 25741 个有效像素，原生 64² 图各有 1605 个。超出指定视场处为 NaN。

## 快速核验

```bash
export PATH="$(realpath ../epic-data/venv/bin):/home/zhoudj/miniconda3/envs/kt/bin:$PATH"
S=experiments/sky_validation
python "$S/sky_audit.py"
python "$S/sky_audit.py" --archive ../epic-data/sky
python -m unittest discover -s tests -p 'test_sky_*.py' -v
```

第一条审计可以在不访问原始电压时运行。它读取随库 FITS，复核文件和源代码摘要、幅度、坐标、掩膜和峰位，检查主要误差表、旋转表与扣除试验完整性。第二条还核对 25 个公开文件及两批回放输出。在更改受核验的源文件之后，应另存一轮结果及其运行清单。档案目录内 NPZ 的哈希只对应本次运行。

## 从原始记录重建

新建数据目录，其父目录的 inputs 需含上一轮 aavs2-all-32.npz、aavs2-tail.npz、published.npy。脚本会核对这些输入与上一轮运行清单中的指纹。本机可直接使用以下步骤。新机器可按上一轮 experiments/bounded_window/REPRODUCE.md 的 AAVS2 部分从原件重建，下载时使用下列子 shell 中的直连设置。

```bash
set -e
export PATH="$(realpath ../epic-data/venv/bin):/home/zhoudj/miniconda3/envs/kt/bin:$PATH"
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
S=experiments/sky_validation
A=$(mktemp -d ../epic-data/sky-replay.XXXXXX)
O="$A/results"
mkdir -p "$O"
(
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY FTP_PROXY http_proxy https_proxy all_proxy ftp_proxy
  export NO_PROXY='*' no_proxy='*'
  python "$S/acquire.py" "$A"
)
python "$S/eda.py" "$A"
python "$S/imaging.py" "$A"
python "$S/survey.py" "$A"
python "$S/holdout.py" "$A"
python "$S/wide_study.py" "$A"
python "$S/subtract.py" "$A"
python "$S/voltage_control.py" "$A"
python "$S/products.py" "$A" "$O"
python "$S/plots.py" "$A" "$O"
cp "$A"/{recovery.json,imaging.json,solar.csv,metrics.csv,orientation.csv,peaks.csv,exclusion.csv,wide.json,wide_metrics.csv,cen.csv,solar_model.csv,subtraction.csv,voltage_control.csv} "$O/"
python "$S/sky_audit.py" --results "$O" --archive "$A"
```

acquire.py 仅在本进程使用空代理处理器，直连失败时不会回退到代理。每个下载文件检查长度和首次采集时记录的 SHA-256。摘要用于复跑防漂移，发布者参考矩阵另作内容检查。已有档案可用 --offline 只核对文件。当前整套数据在 /home/zhoudj/code/epic-data/sky。所有星历运算禁用 IERS 联网自动更新。论文数值与附表以本次运行清单为准，不把不同机器不同库版本的最后几位差别解读为物理效应。

## 成图文件

[EDA2 45°（数据包）](../../RESULTS.md) · [AAVS2 45°（数据包）](../../RESULTS.md) · [EDA2 55°（数据包）](../../RESULTS.md) · [AAVS2 55°（数据包）](../../RESULTS.md) · [FITS 清单](results/products.csv)

主 HDU 为 EPIC 高预算双手平均脏图。XX 和 YY 为分手图。EXACT 为相应外部平行手参考图。GAUSS、BOUND6 和 KB_LS 均用本视场的相同格距。RESID 为 EPIC 减 EXACT。55° 文件再含 SUNMODEL 和 SUBTRACT。各功率层按该文件中精确均图的峰值归一化，主图不强制等于 1。RA_ICRS、DEC_ICRS 是逐像素天球坐标，单位度。近似 SIN WCS 便于天文软件加载，四图最大坐标近似误差小于 0.0033°。这只衡量坐标表达误差。EXPTIME 指电压覆盖时间。科学比较优先使用逐像素坐标。各图以当地天顶为中心，横轴向左为东。

```python
from astropy.io import fits
import numpy as np
with fits.open("experiments/sky_validation/results/AAVS2-55.fits") as h:
    print(h[0].header["DATE-AVG"], h[0].header["FREQ"])
    print(np.nanmax(abs(h[0].data - h["SUNMODEL"].data - h["SUBTRACT"].data)))
```

## 离线报告与归属

运行 `python experiments/sky_validation/report.py ../epic-data/EPIC天空成像.html` 从随库数表、FITS 和图片重建。附带的滑块只计算已有脏图减去所选比例的模板。主实验选择 1.0，不用滑块选择判据。

EDA2 数据及 MATLAB 参考由 U. Kiefner 于 2020 年在 Curtin University 发布，DOI [10.25917/5f35032844ed8](https://doi.org/10.25917/5f35032844ed8)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目将其重新解析、标定和成图。[AAVS2 电压与标定](https://zenodo.org/records/10039078)由 J. N. Thekkeppattu、R. B. Wayth 与 M. Sokolowski 发布。感谢 [NASA LAMBDA](https://lambda.gsfc.nasa.gov/) 提供 [Kriele 等 159 MHz 数据](https://lambda.gsfc.nasa.gov/product/foreground/fg_eda2_info.html)和 [Landecker 与 Wielebinski 150 MHz 数据](https://lambda.gsfc.nasa.gov/product/foreground/fg_all_sky150_mhzmap_info.html)。使用 [SIMBAD / CDS](https://simbad.cds.unistra.fr/simbad/sim-basic?Ident=Centaurus+A)的天体坐标。本文的图、算法及结论为自行处理结果。
