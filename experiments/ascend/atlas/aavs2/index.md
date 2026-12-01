# AAVS2 全频段外部对照

[按页阅读全部 192 页图册](books/index.md) · [原册与阅读卷页码表](books/pages.csv)

同一次 0.141696 秒太阳观测中，Ascend NPU:0 用 256 副双线偏振天线的电压重建了全部 32 个细频道。发布者从这些电压独立制成的 UVFITS 包含 4,210,688 个频道、基线、偏振组合。逐项对齐后，3,595,072 个正权交叉可见度中，各频道、各手的最大复数相对 L2 为 **4.46 × 10⁻⁷**。原始相位约定、旗标、采样率和校准来源均可从发布文件复查。[公开观测及增益](https://zenodo.org/records/10039078) · [原单频道测试与站方源码](../../AAVS2.md)

## 图与数字

| 查什么 | 文件与读法 |
|---|---|
| 面向太阳和全视场的四平面 | [校准后第 17 道 EPIC](ch17_solar_epic.png)、[未校准第 17 道双线性](ch17_flagged_bilinear.png)、[未校准第 1 道 EPIC](ch01_flagged_epic.png)。每行按 XX、YY、Re XY、Im XY 排列。同一行的参考和设备图共用色标，每格残差标有自身的正负极限。东向右、北向上。 |
| 可见度与射频轴 | [四手基线幅相矩阵](ch17_visibility.png)、[全频复数误差与相位约定控制](visibility.png)。矩阵行、列对应接收机 i、j。相位差是 `arg(Vdevice × conj(Vpublic))`，幅度差是 `abs(Vdevice) − abs(Vpublic)`。 |
| 太阳定标 | [增益振幅与相位在阵列上的分布](published_gains.png)、[全频峰位与图像响应](solar_models.png)。每条峰位曲线使用对应频道的物理频率。 |
| 全量图册 | 完整包中 `all_channels.pdf` 共 160 页。对显示频道 k（1 至 32），第 `5(k−1)+1…5` 页依次为原电压 FX、掩码双线性、掩码 EPIC、太阳双线性、太阳 EPIC。`all_visibilities.pdf` 共 32 页，第 k 页包含第 k 道每一有效基线、四手的公开与设备幅相、残差及全部权重。 |
| 可机器读取的统计 | [汇总 JSON](summary.json)、[逐频道可见度统计，1,024 行](visibility_metrics.csv.gz)、[逐频道/方法/平面/窗口图像统计，6,912 行](image_metrics.csv.gz)、[太阳每频道两手、两个独立相关器来源，128 行](solar_peaks.csv.gz)。CSV 的 `ch` 和 HDF5 数组下标从 0 开始。 |
| 完整数组 | `full_comparison.h5` 共 94 个数据集、957,796,837 字节。另存 32 个原生设备频道 NPZ 与既有中心频道产品。可查[数组名称、形状与类型](arrays.tsv)及[逐文件字节数与 SHA-256](manifest.tsv)。 |

## 匹配的是哪一段电压

HDF5 粗频道 204 中每个采样有 256 个站号的 X、Y 复数有符号八位 IQ。首样本 UTC 是 2022-11-30 04:47:39.852110。完整输入共有 262,144 个采样，发布者软件将首 131,200 个样本做成一个积分。每组 32 个连续样本做无窗正向 FFT、除以 √32 并移频至中心；批大小 25 使名义 4,096 帧积满到 4,100 帧。剩余 4,092 帧不足一组完整输出。UVFITS 时标 04:47:39.070 UTC 采用取整起始秒加名义半积分。太阳星历取真实采样中点 04:47:39.922958 UTC。站方把原位号、XY、天线位置一一对齐；准备脚本检查全部 256 个站名和上三角的唯一完整性。[站方转换](https://github.com/ska-sci-ops/aavs-calibration/blob/d2da2453087dda8ddaeb27cea0c4319b044580b9/volt2uv.sh) · [独立相关器](https://github.com/MWATelescope/corr_GPU/blob/6f0beba805c49987fc36431cfe7d3524fe9470ff/corr_gpu_complex.cu)

采样间隔 1.08 μs 给出物理 FFT 间距 28,935.185185 Hz，物理频道中心覆盖 **158.912037–159.809028 MHz**。UVFITS 头给出 24,414.06 Hz 间距，标签覆盖 **158.984375–159.741211 MHz**。两个频率轴只在第 17 道 159.375 MHz 相交。归档路线以频道序号匹配复电压，基线转至发布相位中心时用 `exp(−2πi f_archive WW)`；波长和天球指向用物理 RF。对 XX 交叉项省略相位因子的相对 L2 为 0.487–0.492，错取接收电压共轭为 1.401–1.408，错用物理频率作归档相位因子在第 1 道达 2.31 × 10⁻⁴。[UVFITS 生成脚本](https://github.com/ska-sci-ops/aavs-calibration/blob/d2da2453087dda8ddaeb27cea0c4319b044580b9/Lfile2uvfits_eda.sh)

## 基线、权重与参考

每道有 32,896 个上三角组，含 256 个同站组。权重原值为 +0.14、−0.14 或 0 的单精度近似数，32 道中正权组合共 3,617,600 个，负权 584,896 个，零权 8,192 个。每道 X、Y 可用馈源分别为 244、231，两手共同有效的站为 229。YX 自项的 256 个槽权重均为零。全量保存发布者原值、权重、NPU 原始相关、相位对齐后的 NPU 可见度。外部残差在非正权槽填 NaN，公开参考与设备对照的 3,617,600 个相位差均有定义。

| 手 | 每道有效交叉 / 自项 | 32 道最大交叉相对 L2 | 32 道最大自项相对 L2 |
|---|---:|---:|---:|
| XX | 29,646 / 244 | 3.88005 × 10⁻⁷ | 4.54130 × 10⁻⁷ |
| YY | 26,565 / 231 | 3.89280 × 10⁻⁷ | 5.57886 × 10⁻⁷ |
| XY | 28,174 / 229 | 4.45705 × 10⁻⁷ | 4.35852 × 10⁻⁷ |
| YX | 27,961 / 0 | 4.45955 × 10⁻⁷ | 无正权自项 |

`R[p,q,i,j] = mean(E[i,p] × conj(E[j,q]))`。设备保留 XX、YY、XY 三个完整 256² 协方差矩阵，YX 由 XY 的共轭转置取得。公开参考按每手实际权重填阵，跨站 XY 的反向槽来自发布的 YX。原电压使用全部馈源，含发布者标负权的测量；该路另用双精度 CPU FFT 与全阵列协方差独立重算。原电压、按归档旗标清零及太阳增益三路全矩阵的最差频道相对 L2 分别为 2.09、3.96、4.36 × 10⁻⁷，后两项相对公开相关器产品计算。

## 四平面和太阳方向

所有图使用 64 × 64、0.5 波长间距、自然权重并剔除每一对同站馈源项。每道每平面保存整个方格。地平线窗口含 3,207 个有效像素，天顶 10° 窗口含 97 个；表内给出 32 道 × 4 实平面的最大 `||device − reference||₂ / ||reference||₂`。精确 FX 采用三维 `w(n−1)` 方向响应。两种格点成像使用平面孔径。双线性参考由四个网格顶点的可分解析响应独立组成。EPIC 参考以独立 UVFITS 相干矩阵投影，复用了设备路线的球状核足迹及视场增益修正。由这些同响应对照可核查电压/可见度两条实现及设备算术；与理想方向响应的差异另列，包含格点及平面近似。

| NPU / 参考 | 掩码全视场 | 太阳校准全视场 | 掩码天顶 10° | 太阳校准天顶 10° |
|---|---:|---:|---:|---:|
| 精确 FX / 公开理想 | 4.57 × 10⁻⁷ | 4.88 × 10⁻⁷ | 5.33 × 10⁻⁷ | 4.74 × 10⁻⁷ |
| 双线性 MOFF / 公开同响应 | 4.46 × 10⁻⁷ | 5.05 × 10⁻⁷ | 4.80 × 10⁻⁷ | 6.20 × 10⁻⁷ |
| EPIC MOFF / 公开同响应 | 4.81 × 10⁻⁷ | 5.53 × 10⁻⁷ | 5.50 × 10⁻⁷ | 4.83 × 10⁻⁷ |
| 双线性 MOFF / 公开理想 | 0.6363 | 0.6497 | 0.04484 | 0.04419 |
| EPIC MOFF / 公开理想 | 0.9628 | 0.9752 | 0.2079 | 0.1719 |

掩码与太阳两状态、双线性与 EPIC 两种孔径的 dense、compact MOFF 图，在全部 32 道和四平面所有 4,096 个格点上逐元素相等。所用计算路径是 Ascend 的 FP32 实数矩阵乘与 ASDSIP 复数 FFT，时间块 32 帧，最后一块 4 帧。通道化在主机上进行，设备承担协方差、波束图、格网上的电压→功率积分。这里的 dense / compact 指天线搬运到规则网格的实现方式。

站方 MIRIAD 增益取自相同积分的第 32 道，`uvaver line=channel,1,32,1,1`，参考天线 3，太阳模型通量取 1。经逐手增益中值 0.1–10 倍筛选再与公开旗标相交，保留 X 239 个、Y 226 个。采用 `conj(Eraw) × gain × exp(+2πi f_physical up/c)` 后，先全视场求最大格，再用每手 FX 协方差在连续方向上局部优化。全 32 道的设备原生图像最大格皆距星历 0.807703°。连续最大值距星历，XX 为 **0.000570–0.038358°**，YY 为 **0.001503–0.044589°**；求解增益的第 32 道分别为 0.002855° 和 0.003074°。两相关器重建峰位彼此最多相差 0.001183 角秒。此处独立来源是发布者的相关计算，太阳、积分、校准模型均共享。中心道既有分段实验的峰位离散约 0.014–0.015°。本观测只检验了同目标同积分的频道转移；绝对天测和通量需要另外的观测与标准源。[已发布增益和笔记本](https://zenodo.org/records/10039078) · [中心道控制实验](../../results/aavs2-solar-device.json)

## 完整文件与重建

本工作区完整包位于 `/home/developer/EPIC_Ascend/完整对照数据/aavs2/`，内含 70 个文件和 `SHA256SUMS`。当前 `full_comparison.h5` 的 SHA-256 为 `dadd01ecf0a994cb6e4f8f9e9a7394ad2c9110eb170eafce0b40f335e4f962ed`。四个发布方原始文件另存于输入目录。`legacy/` 保存前一轮 10 个中心频道 NPZ 及 22 个既有报告、图和配置结果。基准命令与设备版本见[实验总说明](../../RESULTS.md)。

| HDF5 组 | 第一维以后及单位 |
|---|---|
| `axes` | 两个 32 道频率轴，单位 Hz；i、j 为 0 起始接收机下标；UU、VV、WW 为归档的秒；ENU 以米计；每手通断/增益；时标；4 平面、4 手名字；64 点 l 或 m 轴及有效区域。`gain_valid & feed_mask` 给太阳实际有效馈源。 |
| `visibility` | `(频道, 32896 个上三角组, XX/YY/XY/YX)`，归档值、设备值、原权重、复残差、幅度残差、弧度相位残差各自存储。`fringe_phasor` 每频道每基线一值。 |
| `cpu`、`reference`、`device` | 协方差 `(频道, XX/YY/XY, 接收机 i, 接收机 j)` 包含自项。图为 `(频道, m, l, XX/YY/ReXY/ImXY)`。`raw` 全馈源，`flagged` 带发布掩码，`solar` 再加发布增益。`matched_fx` 对协方差施加同孔径响应。功率为数字化原生单位，太阳采用站方单位通量标度。 |
| `covariance_difference`、`image_difference` | 带符号的设备减参考数组，保留完整复杂协方差或四个实平面。`minus_ideal` 用精确方向参考，`minus_bilinear/epic` 用对应孔径。 |
| `implementation_difference` | 完整方格上的 dense 减 compact，每种孔径和输入状态各一组。 |

从仓库根目录运行下列命令。主机需要 NumPy、SciPy、h5py、Astropy、Matplotlib 和 Pillow，设备机需要本仓库的 torch_npu 和 ASDSIP 环境。两台主机之间只需传输生成的 `transport.npz`、设备脚本与 `src/ascend/`，再将 `device_channels/` 取回分析机。原始公开文件的固定 MD5 在下载函数中校验。`--out` 指向新目录可确保重新执行设备计算。

```bash
D=/tmp/epic-public/aavs2
A=experiments/ascend/atlas
O=/tmp/aavs2-full-atlas
mkdir -p "$D" "$O"
PYTHONPATH=experiments/ascend python - "$D" <<'PY'
from pathlib import Path
from sys import argv
from prepare_aavs2 import CALIBRATION, RAW, POSITIONS, UVFITS, download_inputs
download_inputs(Path(argv[1]), (RAW, POSITIONS, UVFITS, CALIBRATION))
PY
python "$A/aavs2_prepare.py" --source "$D" --output "$O/transport.npz"
# 在设备机的仓库与 NPU 环境中执行
python "$A/aavs2_device.py" --input "$O/transport.npz" --out "$O/device_channels" --block 32
# 取回 device_channels 后在分析机执行
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python "$A/aavs2_compare.py" --source "$D" --device-dir "$O/device_channels" --out "$O/full_comparison.h5" --tables "$O"
python "$A/aavs2_plots.py" --data "$O" --figures "$O/figures"
python "$A/aavs2_visibility_plots.py" --data "$O" --figures "$O/figures"
OPENBLAS_NUM_THREADS=4 python "$A/aavs2_inventory.py" --data "$O" --index "$O/figures"
```

在分发的完整包目录内运行 `sha256sum -c SHA256SUMS` 可核对本次归档。自建目录按实际生成的内容出本地清单；旧数字产品保存在 `legacy/`，库存脚本可用 `--legacy-inputs` 显式归集。[设备逐道执行](../aavs2_device.py) · [公开产品独立核验](../aavs2_compare.py) · [完整性与哈希](../aavs2_inventory.py)
