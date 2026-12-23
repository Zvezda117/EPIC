# 复算说明

> [实验数据与恢复步骤](../../RESULTS.md)　仓库保留代码、汇总表和论文 PDF。完整明细、FITS、PNG 与中间数组按版本单独分发。

从仓库根目录运行。实测环境为 Python 3.12、NumPy 2.4.4、SciPy 1.17.1、h5py 3.16.0、Astropy 8.0.3、astropy-healpix 2.0.1、Matplotlib 3.11.2，计算机有 Noto Sans CJK。GPU 使用单张 RTX 3080、PyTorch 2.9.1+cu128、Triton 3.5.1。重算表格和重绘论文图可在 CPU 完成。

## 只核验已保存结果

请先按[数据包说明](../../RESULTS.md)恢复明细文件，再执行下列命令。

```bash
U=experiments/power_domain
C=experiments/catalog_search
D=$(realpath ../epic-data)
Z="$D/power-domain"
mkdir -p "$Z"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python "$U/audit.py"
python "$C/audit_catalog.py" "$C/results"
python "$U/selector.py" --png "$Z/density.png"
python "$U/figures.py" "$U/results"
```

`audit.py` 用 NumPy 检查 210 项图差、两组共 42 条条件均值曲线、翻转个案、512 个新位置和逐次计时。`selector.py` 复算原四种电场实现并重写 DENSITY.md。`figures.py` 还会生成四幅图的 PNG，重写四份 PDF 及 thresholds.csv、fx_selector.csv。用于仅重绘的 tail-12.npz 和 flip-178.npz 是已处理的像素数组。

## 观测文件

按[南天快照](../sky_validation/REPRODUCE.md)、[有界窗数据](../bounded_window/REPRODUCE.md)和[北天采样](../lwa_sky/REPRODUCE.md)建立 D 下的 sky、inputs、archive-search 目录。包括 EDA2 原始 HDF5 和相关矩阵、AAVS2 首窗及后窗 32 道、公开参考、两张巡天图、三段 LWA1 TBN 及台站数据。新增原件见[来源与解码](eda23/EXTENSION.md)。下列括号内代理设置只影响本次下载子进程。

```bash
E="$U/eda23"
A="$D/independent-search"
M="$D/sky/maps"
(
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
  export NO_PROXY='*' no_proxy='*'
  python "$E/acquire_eda23.py" "$A/eda"
)
python "$E/eda23.py" "$A/eda" "$M" "$A"
python "$E/plate_eda23.py" "$A/eda23.npz" "$M" "$Z"
```

新快照取自固定提交，17 个源件逐一核对指纹，完成后可用 `--check` 离线检查。新旧数据根目录必须区分。`independent-search/eda23.npz` 保存三维位置、校准前后平行手矩阵、有效掩膜、逐天线复数增益和时间频率元数据。额外使用 FITS 中的逐像素坐标时应保留圆外 NaN。

## 计算顺序

用 `Z` 作为输出目录，避免写入仓库内的原始结果表。计时阶段分别单独占用 GPU。默认设备为 `cuda:0`，可给下列 GPU 命令追加 `--device cuda:1` 选择其他已授权设备。

```bash
python "$U/physical_study.py" "$D" "$Z"
python "$U/physical_study.py" "$D" "$Z" --style bounded
python "$U/field_check.py" "$D" "$Z"
python "$U/reweight.py" "$D" "$Z"
python "$U/height.py" "$D" "$Z"
python "$U/transfer.py" "$D" "$Z"
python "$U/transfer.py" "$D" "$Z" --fine
python "$U/replay.py" "$D" "$Z"
python "$U/diagnose.py" "$D" "$Z"
python "$U/height_trials.py" "$D" "$Z"
python "$U/density.py" "$D" "$Z"
python "$U/fx_trial.py" "$D" "$Z"
python "$U/height_cost.py" "$D" "$Z"
```

`field_check.py` 读取同目录先前生成的 physical_exact.csv。`replay.py` 和 `height_trials.py` 读取 transfer.py 在 Z 中保存的 AAVS2-22-sources.npz。`diagnose.py` 只重建命中翻转样本，因此依赖 replay.csv 和原始随机数顺序。第一批 256 个合格方向固定，档间共享同一源波形。第二批采用新种子，位置与波形都重新抽取。当前图版使用实测的第 178 个索引，编号从 0 起。

多源场景用[原版复算](../catalog_search/REPRODUCE.md)和[五权重扩展](../catalog_search/GAUSSIAN.md)。两组表要在同一目录。重画时 figures.py 从仓库内 catalog_search/results 读取已归档的扩展表。

```bash
python "$C/catalog_plate.py" "$C/results" "$Z"
python "$U/selector.py" --png "$Z/density.png"
python "$U/figures.py" "$Z"
python "$U/export.py" "$D" "$Z"
```

以上生成七张 PNG、离线 HTML 和两份 FITS。`selector.py` 默认读取仓库 results 中四条电场路径的归档计时。使用新计时生成新图时先把 Z 的 density、repetitions、accuracy、reuse、reuse_samples 五个 CSV 和 device.json 放到该脚本旁的 results 目录。三路径和高度耗时直接由 figures.py 读取 Z 的结果。

`aavs2-ch12.fits` 的 18 个 HDU 包括公共窗校正、等权、精确三维、同核逐对、直接网格五种方法的均图和两手，另有 SEARCH、RA_ICRS、DEC_ICRS。全部图都扣了太阳，单位为相对全阵太阳交叉功率，方向余弦图北上东左。第 12 道中心为 159.259259 MHz，后窗中心为 2022-11-30 04:47:40.065 UTC。逐像素天球坐标相对 SIN WCS 的最大偏差为 0.00323° 以内。`eda23.fits` 的 11 个 HDU 定义见[快照说明](eda23/EXTENSION.md)。

## 测试

```bash
EPIC_FX_TEST_GPU=1 EPIC_FX_TEST_DEVICE=0 EPIC_FIELD_TEST_DEVICE=cuda:0 \
  python -m unittest discover -s tests -p 'test_*.py' -v
```

本机发现 158 项，153 项通过，另有 4 项双卡和 1 项昇腾测试跳过。新增测试包括抽头自相关恒等式、分数位置插值、64 格折叠、规则与旋转方向的四平面结果、理想格点公共窗可分性、零对角权重界和候选评分检查。
