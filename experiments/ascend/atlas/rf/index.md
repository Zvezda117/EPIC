# ATA 与 RDV70 高频实测图集

ATA 展示 240.49 m 基线在 X 波段的双天线干涉条纹，以及在同一批观测电压上分别运行 FX、EPIC 的结果。RDV70 展示三站 RR 相关与公开 DiFX SWIN 文件的逐频道比较。以下“全部”指表中界定的公开观测切片。设备结果来自 910C 逻辑设备 1 的实际数值运算，本组实验没有计时。

| 数据 | 本次保留和计算的范围 | 可直接打开的结果 |
|---|---|---|
| ATA / Psyche | 2023-10-13 15:51:27.13827279 UTC 起 16.384 s；1a、5c 的 X/Y；2,048 个不重叠 FFT，1,024 频道 | [逐频道成像浏览器](ata_channels.html) · [图像逐频逐平面对照](ata_image_metrics.csv) |
| DiFX RDV70 | 2008-07-09 20:50:16–18、18–20 UTC；KK、NY、ON；X/S 两个 USB，各 32 频道 | [全部 384 项复数交叉谱](rdv_all_spectra.csv) · [128 项频道闭合相位](rdv_all_closure.csv) |
| 本次计算归档 | 输入电压、各独立参考、设备结果、逐元素差值和有效性掩码 | [摘要](metrics.json) · [数组 SHA-256 清单](arrays.sha256) |

## 打印版和逐页目录

GitHub 可直接阅读[全部 32 份无损 PDF 分册](books/index.md)，对应原册全部 144 页。本机打印册位于 `/home/developer/EPIC_Ascend/完整对照数据/rf/ATA_RDV70_full_channels_144p.pdf`。册中保留原生 16×16 像素，用无损 RGB 图块记录交互查看器的配色。色标、频道标签与页码是可选择的 PDF 文本。查询任一页的标题、对应输入、图面、频道范围及首末射频，请打开[逐页目录，共 144 行](print_pages.csv)。文件传输后可用[打印册 SHA-256](print.sha256)校验。

| 打印页 | 内容 | 对应电子资料 |
|---|---|---|
| 1 | 图例、单位与查页方法 | 本页 |
| 2、3 | 未停条纹、已停条纹的四手时频相干幅度，含 CPU、NPU、差值 | [原始时频](ata_waterfall_voltage.png) · [跟踪时频](ata_waterfall_tracked.png) |
| 4、5 | 两种状态全积分复相干的实部、虚部及误差 | [原始频谱](ata_spectrum_voltage.png) · [跟踪频谱](ata_spectrum_tracked.png) |
| 6、7 | 分别展示未停条纹、已停条纹的 4×4 原始协方差。对全部 128 个积分和 1,024 个频点等权，分别画 CPU、设备及带符号差的实部和虚部 | 完整复矩阵见下文的协方差数组 |
| 8、9、10 | 固定载频的 FX、MOFF 及两者模型差 | [FX](ata_carrier_fx_3d.png) · [MOFF](ata_carrier_epic_bilinear.png) · [模型差](ata_carrier_epic_vs_fx.png) |
| 11、12 | 全频道图像误差与离散孔径、w 项的分量 | [相对误差](ata_image_error_frequency.png) · [分量](ata_model_components.png) |
| 13、14 | RDV70 首个两秒窗的 X、S 带三条复谱与闭合 | [X](rdv_X_w0.png) · [S](rdv_S_w0.png) |
| 15、16 | RDV70 第二个两秒窗的 X、S 带三条复谱与闭合 | [X](rdv_X_w1.png) · [S](rdv_S_w1.png) |
| 17–48、49–80、81–112、113–144 | 依次为 XX、YY、ReXY、ImXY，每个图面各 32 页，每页连续 32 频道 | [同一批图块的交互查看器](ata_channels.html) |

交互频道号记作 c（0–1023），图面序号 h 依上表为 0–3，打印页码等于 **17 + 32h + ⌊c/32⌋**。每行从左至右依次为 FX 参考、FX 设备、FX 设备减参考、MOFF 参考、MOFF 设备、MOFF 设备减参考、MOFF 设备减 FX 设备。在第三种交互视图中重复出现的两幅设备图，可在本行第二列、第五列找到相同原始数值。每幅图下方标注其带符号对称色标上限，单位 ADU²。版面取四位有效数字，网页采用五位有效数字，NPY/NPZ 保存完整数值。

可用既有图块和两组协方差重建此册。独立 PDF 解码已逐一比对 28,672 幅原生图块，合计 22,020,096 个 RGB 分量均与电子查看器一致。可安装 pypdf 后重复检查。本机已安装的 pypdf 位于 `/tmp/epic-atlas-render`。打印册校验和标识交付时生成的副本，PDF 创建时间会影响重新生成的文件校验和。

```bash
export RF_DATA=/home/developer/EPIC_Ascend/完整对照数据/rf
export RF_ATLAS="$PWD/experiments/ascend/atlas/rf"
(cd "$RF_DATA" && sha256sum -c "$RF_ATLAS/print.sha256")
python experiments/ascend/atlas/rf_print.py --atlas "$RF_ATLAS" --root "$RF_DATA"
PYTHONPATH="/tmp/epic-atlas-render:${PYTHONPATH:-}" python experiments/ascend/atlas/rf_verify_print.py --pdf "$RF_DATA/ATA_RDV70_full_channels_144p.pdf" --atlas "$RF_ATLAS"
```

## ATA 的两种误差

以 8,417.541 MHz 固定频道为例，下面的三列分别是 910C 的三维 FX、双线性 EPIC、EPIC 减 FX。可在浏览器查看从 8,417.461000 MHz 到 8,417.588875 MHz 的每个频道。每幅图的前两列共享色标，差值另有自己的带符号色标。

![ATA 实际基线 FX 与 EPIC 干涉响应](ata_carrier_epic_vs_fx.png)

| 同一实测输入上的比较 | 全量相对 L2 | 解释 |
|---|---:|---|
| 未停条纹 / 已停条纹的 NPU 协方差与 CPU | 3.96×10⁻⁸ / 3.92×10⁻⁸ | 128 个子积分 × 1,024 频道 × 4×4 复矩阵 |
| 910C 三维 FX 图与双精度电场直接求和 | 2.16×10⁻⁷ | 每个频道 16×16 像素、4 个极化实平面 |
| 910C 双线性 EPIC 图与同一离散孔径的双精度直接求和 | 1.90×10⁻⁷ | CPU 逐天线、逐像素直接计算含四个插值落点的电场 |
| 910C 双线性 EPIC 图与 910C 三维 FX 图 | 0.79984 | 本次粗孔径与相位中心外响应存在显著模型差别 |
| CPU 精确平面图减精确三维图 | 0.01308 | 除以精确三维图的范数，量化本视场省略 w 项的影响 |
| CPU 双线性孔径图减精确平面图 | 0.79984 | 同一分母，量化离散孔径对这次结果的影响 |

实际两站在此次快照的切平面坐标差约为 129.61、54.30、−195.17 m。取边长 16、孔径格距 512 波长，方向余弦像素间隔 1/8,192。整个视场内的最大基线 w 相位为 0.03284 rad。双线性落点在相位中心的权重和为 1，两个双精度计算在该像素一致。全频道中心像素的 NPU 两种算法相对差为 2.75×10⁻⁷。离开中心，离散孔径响应的误差占主导。这个幅度对应给定了阵型、格距、视场与权重的一个配置，可用于研究孔径加密及核函数的精度代价。[误差随频率](ata_image_error_frequency.png) · [逐项模型分解图](ata_model_components.png) · [模型分解数表](ata_model_components.csv)

每个 1,024 点 FFT 的采样率为 128,000 个复采样/s，频宽 125 Hz，沿绝对 RF 升序。先按记录的 I+iQ 解码，使用正交归一化的矩形窗 FFT。停条纹按照公开的 ATA ENU 坐标和 JPL Horizons 的逐秒视方向在每帧中点修正各天线相位。16 帧合为一个 0.128 s 子积分。四路顺序为 1aX、1aY、5cX、5cY，协方差采用第一路乘第二路共轭。图像扣除各天线的自项，给出 XX、YY、Re(XY)、Im(XY)，单位为 ADC 数字量平方。双精度 CPU 对同一份 complex64 输入直接合成电场，每个频道和像素都独立计算。这两站的条纹与飞船星历可检验相位跟踪。绝对流量、独立星图和仪器增益校准仍需额外观测。

| ATA 图表 | 原始未跟踪 | 已按星历跟踪 |
|---|---|---|
| 四个交叉手的时频相干幅度，CPU、NPU、绝对差 | [原始时频图](ata_waterfall_voltage.png) | [跟踪时频图](ata_waterfall_tracked.png) |
| 全积分交叉相干的实部、虚部、复数差模 | [原始频谱](ata_spectrum_voltage.png) · [逐频道数值](ata_frequency_voltage.csv) | [停条纹频谱](ata_spectrum_tracked.png) · [逐频道数值](ata_frequency_tracked.csv) |
| 8,417.541 MHz 图像，CPU 参考、NPU、带符号差 | [三维 FX 图](ata_carrier_fx_3d.png) | [双线性 EPIC 图](ata_carrier_epic_bilinear.png) |

最后一行的两种图像均使用停条纹电压。固定频道的图像使用全部 16.384 s。载频在窗口内从中心偏移 +16.0 kHz 漂至 +15.5 kHz，逐秒追峰得到另一项有物理参照的验证。跟踪后的 XX/XY/YX/YY 相干幅度为 0.855/0.644/0.963/0.839，偏离载频 100 个频道的四手均低于 0.03。[公开观测记录](https://zenodo.org/records/10003647) · [星历、接收机数据哈希、直接 DFT 和跟踪对照](../../results/ata_psyche.json)

## RDV70 三站双频复谱与闭合相位

每窗使用 500,000 个 64 点 FFT，频率间隔 250 kHz，S 带 2,232.99–2,240.74 MHz，X 带 8,405.99–8,413.74 MHz。按照公开 VEX 的 Mark4 轨道映射解码 1-bit 电压，将模型时延、站钟、整/分样点和 LO 相位应用于三个站。设备对每个窗的所有帧和频道计算 3×3 复矩阵。CPU 使用独立双精度复数逐样本求积。外部基准直接从对应 UTC、频带和正权重的同一 SWIN 文件解析独立发布的自相关和复数交叉谱。三方分别用自身对角自功率归一化为复相干系数 ρ。闭合取 KK·NYᴴ、NY·ONᴴ、ON·KKᴴ 的乘积相位，所有相位差先计算复数比相位，再折回 ±180°。[MPIfR 原始归档](https://ftp.mpifr-bonn.mpg.de/vlbiarchive/DiFX_testdata/rdv70.tar) · [轨道、时延和边带处理](../../rdv70_sx.py) · [切片及闭合回放记录](../../results/rdv70_closure.json)

| UTC 窗口 | 频带 | KK–NY / NY–ON / ON–KK 相对 DiFX 的复谱整体相位差 | 逐频道闭合绝对残差中位数 / P90 | 三条基线与闭合图 |
|---|---|---|---|---|
| 20:50:16–18 | X | +15.57° / +3.63° / −21.85° | 16.37° / 59.70° | [X 首窗](rdv_X_w0.png) |
| 20:50:16–18 | S | +3.81° / +0.85° / −5.70° | 4.09° / 11.27° | [S 首窗](rdv_S_w0.png) |
| 20:50:18–20 | X | +16.76° / +4.29° / −22.29° | 18.14° / 53.69° | [X 次窗](rdv_X_w1.png) |
| 20:50:18–20 | S | +4.33° / +0.90° / −6.12° | 4.54° / 11.31° | [S 次窗](rdv_S_w1.png) |

整体相位差取 32 个频道的复内积相位。中位数与 P90 使用全部频道，包含交叉相干很低、相位敏感的频道。384/384 个有向交叉谱项有正外部权重，128/128 个闭合项有定义。设备相对 CPU 的原始相关矩阵 L2 为 4.70×10⁻⁸，归一化全矩阵为 1.31×10⁻⁹。两种实现的最大频道闭合相位差为 0.00109°。设备相对外部 DiFX 交叉谱的全量复 L2 为 0.22765。该张量包含对照所需整数/分样点及转动模型约定的残差。共同对 LO 模型平移一个 4 μs FFT 周期可作诊断，主结果保留原相位约定，未拟合逐站或逐频的补偿。三个站、单个极化和两段短窗能检验基线与闭合；这一记录缺少经独立相位校准验证的天空图。

## 逐元素数组和掩码

本机大数组位于 `/home/developer/EPIC_Ascend/完整对照数据/rf/`。路径名可通过下文的 `RF_DATA` 重设。图像浏览器可从磁盘离线打开，保留同目录的 PNG 图块。颜色用于浏览，查数请读取下表中的 NPY/NPZ 或 CSV。

| 文件 | 数组意义与轴顺序 |
|---|---|
| `ata_voltage.npy`、`ata_tracked.npy` | 每帧复电压 [2,048, 1,024, 2 站, 2 手]，complex64。对应 `ata_axes.npz` 的 RF、帧中点、各站延迟、ENU 与快照切平面基 |
| `ata_cov_{voltage,tracked}_{cpu,npu}.npy` | [128 子积分, 1,024 频道, 4 路, 4 路] 完整复自/交协方差。`ata_cov_difference_{voltage,tracked}.npy` 是逐元素 NPU 减 CPU |
| `ata_coherence_{voltage,tracked}_{cpu,npu}.npy` | 同样时频 × [2,2]，四个站间复相干系数。`ata_valid_{voltage,tracked}.npy` 为各时频单元四路参考功率均大于零的布尔掩码 |
| `ata_images_{cpu,npu}.npz`、`ata_image_difference.npz` | 每种模型 [1,024 频道, 16 m, 16 l, 4 平面]。差文件包含两种设备减各自 CPU 参考，以及设备 EPIC 减设备 FX；均有方向余弦轴、频率轴、单位球内掩码 |
| `ata_physical_components.npz` | 同轴的精确平面图、平面减三维、双线性减平面；该分解在相同停条纹电压和权重下计算 |
| `rdv_voltage_{0,1}.npy` | 每窗 [500,000 帧, 64 频道, 3 站]，频道前 32 为 X，后 32 为 S，站顺序 KK/NY/ON |
| `rdv_cov_{cpu,npu}.npy` 与 `rdv_external.npz` | [2 时间窗, 2 带, 32 频道, 3 站, 3 站] 原始复相关；外部另含 SWIN 原始权重、中心时间和绝对 RF。各方的原始幅度标度应通过归一化统一 |
| `rdv_comparison.npz` | 三方 ρ 及三对复数差、折回相位差、三方复闭合与闭合相位差。包含正权重有限数掩码、三方非零相位掩码、三基线闭合掩码以及基线方向 |

## 重建

在仓库根目录运行。CPU 需要 Python 3.12、NumPy、Matplotlib、Pillow、Astropy、baseband。当原始切片已缓存时，下载步骤只检查缓存。ATA 和 RDV70 的下载器均优先直连，并核对原始字节切片；JPL 服务返回文本可能更新。原始坐标和数值用法见前述记录。本机的 baseband 和 Astropy 位于 `/tmp/epic-public/rdv-py`。

```bash
export RF_RAW=/tmp/epic-public
export RF_DATA=/home/developer/EPIC_Ascend/完整对照数据/rf
export PYTHONPATH="experiments/ascend:/tmp/epic-public/rdv-py:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
python -c 'import os; from pathlib import Path; from ata_psyche import fetch; from rdv70_closure import load_extended; r=Path(os.environ["RF_RAW"]); fetch(r/"ata"); load_extended(r/"rdv70", True)'
python experiments/ascend/atlas/rf_prepare.py --raw "$RF_RAW" --out "$RF_DATA"
python experiments/ascend/atlas/rf_compute.py --root "$RF_DATA" --src src/ascend --device cpu
```

在 NPU 容器中，将 `ata_axes.npz`、`ata_voltage.npy`、`ata_tracked.npy`、`rdv_voltage_0.npy`、`rdv_voltage_1.npy` 放入可读写的 `RF_DATA`。以下命令假设 NPU 侧也有本仓库；使用独立目录时，`--src` 指向含 `dual_imager.py` 的目录即可。本环境的 3.12.9 解释器需要优先链接自己的 libpython。

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="/opt/buildtools/python-3.12.9/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
/mnt/workspace/.venv-vllm/bin/python experiments/ascend/atlas/rf_compute.py --root "$RF_DATA" --src src/ascend --device npu:1
```

将设备产生的 `ata_cov_voltage_npu.npy`、`ata_cov_tracked_npu.npy`、`ata_images_npu.npz`、`rdv_cov_npu.npy` 复制回 CPU 的同一数据目录。设备节点只执行相关与成像，FFT、Mark4 解码及模型准备均在 CPU 上。RDV 每 5,000 帧使用 FP32 NPU 矩阵乘，块间在主机以双精度累加。已归档数组可直接执行以下最后一步。原交付件可用冻结的清单核对，重新运算时应比较科学残差，库版本或浮点归约次序可能改变文件字节。

```bash
RF_ATLAS="$PWD/experiments/ascend/atlas/rf"
(cd "$RF_DATA" && sha256sum -c "$RF_ATLAS/arrays.sha256")
python experiments/ascend/atlas/rf_figures.py --root "$RF_DATA" --out "$RF_ATLAS"
```
