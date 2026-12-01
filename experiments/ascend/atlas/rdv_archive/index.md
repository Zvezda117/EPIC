# RDV70 六站全频带对照

昇腾 910C 设备 1 对全部六站、11 个积分和 8 个粗频带完成了复相关。在 42,240 个独立交叉谱频道值上，设备相对双精度 CPU 的复相干 L2 为 **1.6250×10⁻⁷**，设备相对发布方 DiFX 的复相干 L2 为 **0.167750034**。十个完整窗的设备／DiFX 结果在 X、S 两带分别为 0.18857 和 0.06823。六站同时涵盖 Mark4 与 VLBA 记录格式。共享时延模型下，独立相关实现的外部相位残差随台站组合和频带而变。[设备逐域摘要](device_summary.json) · [全部设备矩阵、逐帧掩码](npu_all_cells.npz) · [CPU 与发布方的完整数组](all_cells.npz)

![六站设备算术、外部复相干和闭合残差](npu_six_station.png)

![六站、15条基线、8 IF、十个完整积分的逐组复数误差和相位偏移](six_station_summary.png)

| 可直接阅读的结果 | 范围与读法 |
|---|---|
| [六站 910C／CPU／DiFX 对照册，48 页](npu_all_comparisons.pdf) | 每 IF 六页，全矩阵数字功率，交叉相干实部／虚部／幅度，三组复数残差，交叉相位，自谱形状，以及三角形闭合。算法和参考共享色标，约 10⁻⁷ 量级的设备与 CPU 差单设色标 |
| [设备原始便携数组](npu_all_cells.npz) · [逐条谱汇总 CSV](device_spectra_summary.csv) | 11×8×32×6×6 的原始设备复数积和，11×6×6 的有效 FFT 数，每窗 500,000 项 6 位台站掩码；CSV 的 1,848 行覆盖所有已发布谱 |
| [发布方的原始 SWIN 参考册，8 页](swin_all_reference.pdf) | 每粗频带一页。显示 11 个实存中心 × 21 个上三角天线对 × 32 个细频点的实部、虚部、幅度和相位。原生数值单位 |
| [六站 CPU／DiFX 对照册，24 页](all_station_comparison.pdf) | 每粗频带三页。第一张给出复相干实虚部与带符号差，第二张给出幅相与相位残差，第三张给出自谱形状、20 个三角形的闭合相位和折回残差。每对天线或每个三角形内的行按时间递增 |
| [全部单元，压缩 NPZ](all_cells.npz) | 20 个申请中心的 SWIN 可用性、原生复数值、逐谱权重和 UVW；11 个实存中心的 CPU 双精度未归一化复数积和、逐对 FFT 计数。自带站名、配对索引、MJD、绝对 RF 和极化 |
| [全档案盘点](inventory.json) · [六站原始成员的字节数和 SHA-256](station_members.json) · [六站帧头检查](frame_headers.json) | 台站顺序 KK、KP、LA、NL、NY、ON。前四个粗带覆盖 X，后四个粗带覆盖 S，每带 8 MHz USB，FFT 频点间距 250 kHz |

## 可进行外部对照的时间和产品

观测日期为 MJD 54656，即 2008-07-09 UTC。发布方的相关作业申请从 20:49:56 到 20:50:36，积分宽度 2 s。SWIN 含 1,848 条正权重、32 频道的 RR 谱。6 个自谱有 16,896 个频道值，15 个独立交叉谱有 42,240 个频道值。档案单元中的实部和虚部全部有限。20 个不同三角形的 56,320 项闭合相位由这些基线计算，具有共享基线的统计相关性。[归档原件](https://ftp.mpifr-bonn.mpg.de/vlbiarchive/DiFX_testdata/rdv70.tar)

| UTC 区间 | 原始记录、相关输出与处理 |
|---|---|
| 20:49:56–20:50:14 | 前 9 个申请积分早于本包六站的电压起点。SWIN 没有这些中心的记录；NPZ 保存 NaN 和布尔可用性掩码 |
| 20:50:14–16 | 中心 20:50:15，原始记录约重叠 1 s。校正站延迟后，每天线对接纳 244,718–247,976 个完整 64 样点 FFT。发布方逐谱权重为 0.485516–0.491974 |
| 20:50:16–36 | 中心 :17、:19、:21、:23、:25、:27、:29、:31、:33、:35。各中心、各天线对均接纳 500,000 帧。发布方权重范围约 0.984–1 |
| 20:50:36 至约 20:50:55 | 后段仍有记录电压，超出该 SWIN 作业终点。公开原始片段每站 40 s，最后的物理帧头在 :54.995。这里的原始时间为站端记录时标，参考积分使用地心时标 |

KK、NY、ON 是 Mark4；KP、LA、NL 是 VLBA。已逐一检查各站全部 8,000 个帧头的同步标志、所有 32 轨的 BCD 日期时间和 5 ms 步长，同时检查 Mark4 的 USB 和错误标志。Mark4 帧头遮盖每 80,000 个样点中的前 640 个，在相关前置零；VLBA 的辅助区和帧头位于数据区外，使用 VLBA 格式规定的调制序列解码。原始 VEX 定义了全部八路的 1:4 轨道分派。相关器使用归档的几何延迟多项式和一次站钟模型，在每个 64 样点 FFT 上应用整／分样点延迟和条纹旋转。发布文件内的权重是每条 32 点谱的标量，每个细频点沿用该谱权重。[VLBA 解调格式实现](https://raw.githubusercontent.com/difx/difx/main/libraries/mark5access/mark5access/mark5_format_vlba.c)

原始相关量的标度因程序而异。对于站对 $i,j$，CPU 的 $C_{ij}$ 是有效共同 FFT 的 $E_i E_j^*$ 平均，各站自谱使用该站自身有效 FFT。两方分别用各自对角功率计算 $\rho_{ij}=C_{ij}/\sqrt{C_{ii}C_{jj}}$。首窗各站和各站对起始的有效样本数有差别。自谱另按单站、单积分、单 IF 的 32 频道均值归一化比较形状。闭合相位取 $\arg(\rho_{ij}\rho_{jk}\rho_{ik}^{*})$。表内 L2 均为所有选中单元的差向量范数除以对应 DiFX 参考范数；正权重确定可用性，聚合时不额外按权重加权。

| 完整十窗，全部 32 频道 | 交叉复 L2 | 交叉幅度 L2 | 自谱形状 L2 | 闭合绝对残差中位数 / P90 |
|---|---:|---:|---:|---:|
| 4 个 X 带 IF | 0.18857 | 0.05081 | 0.000174 | 6.65° / 29.66° |
| 4 个 S 带 IF | 0.06823 | 0.01930 | 0.000176 | 2.13° / 9.44° |
| 全部 8 个 IF | 0.16533 | 0.04465 | 0.000175 | 3.62° / 20.34° |

完整窗按 DiFX 三重积幅度排序，最高十分位的闭合绝对残差中位数 / P90 为 0.56° / 5.21°。低相干单元会提高相位残差。全体单元、首个部分积分、完整积分，以及分频带分位数均可核查。[逐域数值](comparison.json)

此前在三站数据上检查过把条纹模型向前移一个 FFT（+4 μs）。固定这一选择应用于完整十窗，三条 Mark4–Mark4 基线的复 L2 从 0.18200 降至 0.10669，三条 VLBA–VLBA 从 0.03066 降至 0.01626，九条跨格式基线从 0.31590 升至 0.32966。合并十五条基线后由 0.16533 升至 0.16873。单一的公共模型时间偏移无法解释全阵列差异。记录格式与台站身份在本档案中绑定，因此分组差异本身也无法确定故障原因。主结果使用原始未调参模型。[逐组汇总](epoch_sensitivity.json) · [全部 1,320 个窗×基线×IF 的诊断](epoch_sensitivity.csv)

原发布 README 将输入文件集标称为 DiFX 2.1.1，同包作业日志在 2012-09-27 自报 mpifxcorr 2.2。2021 年 DiFX 开发者另行用 2.6.2 生成两套对照，并说明历史版本的 Mark4 处理有过修复。本实验的外部数值来自指定 SHA 的原始 SWIN。它能检验已知观测几何下的基线复数与闭合，但没有单独的天空图真值、绝对增益真值或独立站钟标定。伴随的相校数据 PCAL 是另一种档案产品。本文的全量计数限定于这份 SWIN 的 RR 谱。[开发者对重跑和时延处理的说明](https://listmgr.nrao.edu/pipermail/difx-users/2021-August/000543.html)

## 设备相关、掩码与独立交叉检查

六站电压原件全部传至设备节点并再次按 SHA-256 校验。主机以双精度对每个物理 FFT 解码、停条纹、变换、修正分样点延迟，随后给出一份 FP32 实部、虚部和各站可用性。每块 5,000 个时间帧，256 个独立谱频点和 6 站。910C 在每个频点执行四个实数批量矩阵乘来计算 $E_i E_j^{*}$；对 0/1 的站点可用性矩阵另做一次设备矩阵乘。缺席站的电压在该帧为零，每站对使用两站同时可用的帧数归一化，每站自项只使用自己的可用帧。每块设备的 36 项计数均与主机整数布尔内积逐项核过。1,100 个块的复数积和在主机以 FP64 相加。实机记录为 `npu:1 / Ascend910_9362`，HF32 关闭，PyTorch 2.10.0、torch_npu 2.10.0.post4。未测本流程的设备吞吐量。[实际运行清单](device_run.json) · [六站原始字节摘要](station_members.json)

部分首窗的单站有效 FFT 数依 KK、KP、LA、NL、NY、ON 顺序为 246,879、244,813、244,723、244,718、247,000、247,976。其余每窗、每个天线对的计数均为 500,000。完整设备输出含 101,376 个复数矩阵元素，其中 59,136 个位于含对角线的上三角。全档案设备相对 CPU 的原始交叉复数 L2 为 1.5844×10⁻⁷，自谱为 4.0413×10⁻⁸。56,320 项闭合中，设备与 CPU 的绝对残差中位数、P90、最大值分别是 0.00001473°、0.00005764°、0.002381°；设备相对 DiFX 的对应中位数和 P90 为 3.6875° 与 20.6026°。[所有三方误差、频带与首窗分项](device_summary.json)

此前另一实现使用三台 Mark4、两个窗、每带一个 IF。与先前全部 768 个独立上三角元素比，本次六站 CPU 相对独立 Python CPU 的最大逐基线交叉复数 L2 为 6.10×10⁻⁸；本次六站 NPU 相对先前三站 NPU 的最大逐基线交叉复数 L2 为 2.62×10⁻⁷。[独立三站测例及原始数据](../rf/index.md)

## 重算与提取数据

Linux、小端架构、Python 3.11+、NumPy、Matplotlib、支持 OpenMP 的 C++17 编译器。原始站文件共 3,855,360,000 字节，分段缓存和完整文件各占一份。运行命令时在仓库根目录设置路径。默认使用 8 个 HTTP 读取线程；完整文件已通过发布物中的 SHA-256 后可直接复用。两次独立运行（先使用已收齐的相应前缀，再使用六站完整成员）在 11 个窗的复数和与帧数均逐字节一致。

```bash
ATLAS="$PWD/experiments/ascend/atlas/rdv_archive"
RAW=/tmp/epic-rdv-whole
REF=/tmp/epic-public/rdv70
DATA=/home/developer/EPIC_Ascend/完整对照数据/rdv_archive
mkdir -p "$RAW/full" "$REF" "$DATA"
python "$ATLAS/fetch_stations.py" "$RAW" --reference-dir "$REF"
python "$ATLAS/swin_inventory.py" "$REF" "$DATA" --charts "$ATLAS"
python "$ATLAS/prepare_windows.py" "$REF" "$RAW" "$RAW/metadata" --headers "$ATLAS/frame_headers.json"
g++ -O3 -ffp-contract=off -std=c++17 -march=native -fopenmp "$ATLAS/correlate_windows.cpp" -o "$RAW/correlate"
for center in $(seq 75015 2 75035); do
    OMP_NUM_THREADS=16 "$RAW/correlate" "$RAW/metadata" "$center" "$RAW/full/cor_$center"
done
python "$ATLAS/compare_full.py" "$DATA" "$RAW/full" "$ATLAS" --overlap "$(dirname "$DATA")/rf/rdv_cov_cpu.npy"
python "$ATLAS/epoch_sensitivity.py" "$REF" "$DATA/six_station_comparison.npz" "$ATLAS"
```

独立运行六站流程时可省略 `--overlap`。本机数据目录中的 `swin_cells.csv` 有全部 59,136 项的原始复数、RF、基线、权重、UVW；`six_station_comparison.csv.gz` 逐行给出外部值、CPU 值、归一化和残差；`six_station_closure.csv.gz` 有 56,320 项三角形闭合；`six_station_comparison.npz` 含可直接绘图的全部派生数组。[数值文件 SHA-256](arrays.sha256)

从仓库的便携文件读取 KK–NY 在首个完整窗、第一路 X 带第 12 个频道的源数值，可直接定位各天线对和有效帧数。

```python
import numpy as np

z = np.load("experiments/ascend/atlas/rdv_archive/all_cells.npz")
pair = np.flatnonzero((z["pairs"] == [0, 4]).all(axis=1)).item()
swin = np.flatnonzero(z["requested_centers_sod"] == 75017).item()
cpu = np.flatnonzero(z["cpu_centers_sod"] == 75017).item()
print(z["rf_hz"][0, 11], z["difx_visibility"][swin, pair, 0, 11],
      z["cpu_raw_sum"][cpu, pair, 0, 11] / z["cpu_valid_ffts"][cpu, pair])
```


### 设备重算

在设备节点使用同版本仓库、上述六个原始文件和散列核验后的 VEX／模型／输入文件。以下变量在设备节点设置，`RAW`、`REF` 指向该节点实际存放地点。先就地生成含该机绝对文件名的元数据，再运行相关。每一批解码结果直接进入设备矩阵乘，磁盘保留各窗数值和压缩掩码。

```bash
ATLAS="$PWD/experiments/ascend/atlas/rdv_archive"
RAW=/tmp/epic-rdv-six-1201
REF=/tmp/epic-public/rdv70
source ~/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="/opt/buildtools/python-3.12.9/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
PY=/mnt/workspace/.venv-vllm/bin/python
"$PY" "$ATLAS/prepare_windows.py" "$REF" "$RAW" "$RAW/npu_meta"
g++ -O3 -ffp-contract=off -march=native -std=c++17 -fopenmp -shared -fPIC "$ATLAS/correlate_windows.cpp" -o "$RAW/rdv_decode.so"
OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 "$PY" "$ATLAS/device_correlate.py" "$RAW/npu_meta" "$ATLAS/station_members.json" "$RAW/rdv_decode.so" "$ATLAS/all_cells.npz" "$RAW/device1" --device npu:1 --block 5000
```

将 `device1` 目录取回 CPU 的 `DATA` 下，可重新生成三方数表和图册。若未重算三站设备参考，可省略 `--three-station-npu`。

```bash
python "$ATLAS/device_compare.py" "$DATA" "$DATA/device1" "$ATLAS" --three-station-npu "$(dirname "$DATA")/rf/rdv_cov_npu.npy"
python "$ATLAS/device_figures.py" "$DATA/six_station_device_comparison.npz" "$ATLAS"
```

`six_station_device_comparison.npz` 含设备原始矩阵、逐对计数、逐帧掩码、各方复相干、三对复数差、自谱形状与闭合。两份压缩 CSV 分别逐行给出 59,136 个数值单元的设备、CPU、DiFX 和差值，以及 56,320 个三角形频道单元的三方闭合。仓库便携文件 `npu_all_cells.npz` 的 `npu_raw_sum` 轴为 [中心、IF、细频道、左站、右站]。`station_active_bitset[t,f]` 的低 6 位对应同一 FFT 的 KK、KP、LA、NL、NY、ON。按位与后求和即可独立复算任意站对的分母。[本机全部数值文件的 SHA-256](arrays.sha256)
