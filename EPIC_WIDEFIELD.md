# EPIC 宽视场直接成像与跨平台验证

本项目研究非规则射电阵列的电场直接成像。在 **64×64 网格、天顶半径 45°** 的实验中，我们用每根天线 5×5 个网格点，同时校正天线落在格点之间产生的插值误差和天线高度不同引起的相位误差。在 TART 与 AAVS2 公开观测上，相对三维精确 FX 参考图的最差相对 L2 均低于 1%。

[研究分支](https://github.com/Zvezda117/EPIC/tree/ascend/dual-imaging-public-benchmarks) · [实验报告](experiments/epic_widefield/README.md) · [逐道结果](experiments/epic_widefield/results/channels.csv) · [复现说明](experiments/epic_widefield/REPRODUCE.md)

## 研究问题

EPIC 将天线电压铺到规则网格，经二维 FFT 得到各方向的电场，再形成极化乘积并积分。视场扩大后，天线在格内的位置和偏离阵列平面的高度都会影响成像。以 AAVS2 首个积分窗为例，即使用精确二维投影消除网格插值误差，忽略高度时的最差图差仍达 5.824%。

[官方 LWA_EPIC 的 phoenix 版本](https://github.com/epic-astronomy/LWA_EPIC/blob/670d6da986a271fa13b07c2e6da3e9b266a729da/src/python/epic_geometry.py) 已支持拟合阵列平面、按实际网格响应补偿以及可选的 w 投影。本项目沿用其 5×5 局部网格范围，研究限定输出视场后，能否直接求得更适合这片天空的复数权重。

## 方法与实现

- **按目标视场求解权重。** 根据阵列坐标、频率和视场，以带中心增益约束的最小二乘法联合拟合亚格位置和高度相位。权重计算不使用天空亮度。
- **统一极化与自项处理。** 每个时间样本、每个极化执行一次二维 FFT。根据每根天线的实际复数响应扣除同站项，输出 XX、YY、Re(XY*) 和 Im(XY*)，支持缺失馈源。
- **共用同一成像定义。** CPU、昇腾 ASDSIP 和 CUDA cuFFT 路径共享权重。以同响应 FP64 计算检查实现误差，再以精确三维 FX 参考检查成像模型误差。

## 公开观测结果

表中两种方案均在昇腾 910C 上使用 64×64 网格和相同的 1605 个天空方向。每个频点先取有效极化实平面中最大的相对 L2，再跨频点取最大值。5% 为本实验设定的工程阈值。

| 观测 | 前一轮三次插值加补偿 | 本轮 5×5 联合核 | 本轮通过阈值的频点 |
|---|---:|---:|---:|
| TART，1024 帧，单极化 | 9.620% | **0.918%** | 513/513 |
| AAVS2，首窗 4100 帧，双极化 | 10.625% | **0.846%** | 32/32 |
| AAVS2，后窗 4092 帧，双极化 | 9.796% | **0.826%** | 32/32 |

![TART、AAVS2 逐道图差与离轴点源功率偏差](experiments/epic_widefield/results/bands.png)

AAVS2 首窗采用[发布方 UVFITS](https://zenodo.org/records/10039078)构造三维参考，后窗采用同电压的独立双精度相关。两个窗来自同一次观测，样本不重叠。整图误差与边缘点源功率偏差需分别评价。在中心道的模拟中，45° 边缘的最大 XX 功率偏差为 TART 1.723%、AAVS2 1.922%。

## 验证范围与计算代价

| 路径 | 当前证据 |
|---|---|
| CPU 与昇腾 910C | 各完成 580 个成像案例，包括 577 个实测频点与积分窗组合，以及 3 个合成案例 |
| 项目 CUDA 分支 | 在 [c5a1bc5](https://github.com/Zvezda117/EPIC/tree/c5a1bc5bb65a9005d9e8477c666946f869ad8359) 干净副本上应用移植补丁，CPU 通过 5 个样例。已提供 cuFFT 与原生 cuBLAS FX 交叉验证入口，待 RTX 4090 实测 |
| 官方 LWA-SV 与 9178 | 分别使用官方测试几何与实测站址生成合成电压，验证相位约定、权重布局及不完整双极化输入 |

新核把每根天线的落点数从最多 16 个增加到 25 个，并使用复数权重。当前优势体现在有限网格内的成像精度。四组 910C 计时中精确 FX 均更快。处理 AAVS2 单道 4100 帧时，FX 与联合核的中位调用耗时分别为 13.60 ms 和 670.63 ms，均含主机与设备间传输。[计时数据](experiments/epic_widefield/results/times.csv)

## 在 CPU 上快速验证

使用 Python 3.11 或更新版本、NumPy 和 PyTorch。仓库附带一个 9178 合成样例，采用测绘几何、5 路 H 和 7 路 V 输入。该样例验证成像数值，不能据此推断真实天体检出结果。

```bash
git clone --single-branch --branch ascend/dual-imaging-public-benchmarks https://github.com/Zvezda117/EPIC.git
cd EPIC
python3 tests/test_epic_widefield.py -v
X=experiments/epic_widefield
OUT=$(mktemp -d)
python3 "$X/portable.py" "$X/examples" "$OUT" --device cpu
cat "$OUT/check.json"
```

在本次 CPU 环境中，该样例的 `matched_l2` 约为 2.14×10⁻⁷，`total_l2` 约为 9.96×10⁻⁵。两项均以比例记录。完整观测电压和设备输出单独归档，仓库内提供源码、测试、数表和论文图件。

## 代码与实验入口

| 文件 | 用途 |
|---|---|
| [field_kernel.py](src/python/field_kernel.py) | 视场采样、复数核求解与方向响应 |
| [field_imager.py](src/python/field_imager.py) | CPU、CUDA 与昇腾电场成像 |
| [field_phoenix.py](src/python/field_phoenix.py) | 官方 phoenix 布局的权重与补偿表导出 |
| [前一轮视场实验](experiments/ascend/field_study/README.md) | 公开观测复核、三次插值、功率补偿及 25° 基线 |
| [本轮实验约定](experiments/epic_widefield/PROTOCOL.md) | 固定参数、对照方法和验收标准 |
