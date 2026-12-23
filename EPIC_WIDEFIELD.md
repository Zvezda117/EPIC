# EPIC 宽视场直接成像与跨平台验证

## 910C 一次积分，多尺度成图与新源检索

[多尺度研究](experiments/ascend_bank/README.md) · [论文稿](experiments/ascend_bank/THESIS.md) · [峰序与校正阶数](experiments/ascend_scale/README.md) · [候选注入实验](experiments/ascend_candidates/README.md) · [数据恢复](RESULTS.md)

在 AAVS2 的 2,048 帧电压上，同时输出四档 512² 基线高通图时，循环采样二阶法由逐档重算的 101.39 ms 缩短至 32.47 ms，共享相关的精确 FX 为 39.41 ms。只输出 5λ 或将四尺度积分延至 4,100 帧时，精确 FX 快于循环二阶。四尺度下的峰值变化还有物理来源。在后窗第 12 道 XX 的两个固定方向上，精确图的胜差在约 2.251λ 和 5.047λ 两处过零。

在四组实测电压背景的 256 幅五源注入图中，每图取前五名。等权法在 1,251 个可评价源中找回 414 个，八场高通找回 501 个。先减去相邻前窗后，分别找回 943 和 904 个。前窗差分改变了两者的排序。EDA2 2023 的观测是协方差快照，另列 64 幅条件均值场景。

## 910C 上的高度矩、真实天图与循环采样

[昇腾研究报告](experiments/ascend_power/README.md) · [论文推导](experiments/ascend_power/THESIS.md) · [EDA2 2023 成图](experiments/ascend_power/results/eda23.pdf) · [LWA1 北天 FITS（结果包）](RESULTS.md) · [设备计时](experiments/ascend_power/results/timing.pdf)

三场二阶校正把 AAVS2 后窗 5λ 均图相对同核逐对参考的误差中位数从 0.02693% 降至 0.01358%。利用孔径的实际差值集合，将每帧每手的投影从 16,384 点缩至 9,000 点，在 910C 上对首窗 4,100 帧作 512² 二阶成图，耗时从 69.27 ms 降至 45.76 ms。EDA2 2023 的三维参考更支持一阶。两站的误差分解、北天实测和近等高峰复核均可独立查阅。

> [实验数据与恢复步骤](RESULTS.md)　仓库保留代码、汇总表和论文 PDF。完整明细、FITS、PNG 与中间数组按版本单独分发。

本项目研究非规则射电阵列的电场直接成像。在 **64×64 网格、天顶半径 45°** 的实验中，我们用每根天线 5×5 个网格点，同时校正天线落在格点之间产生的插值误差和天线高度不同引起的相位误差。在 TART 与 AAVS2 公开观测上，相对三维精确 FX 参考图的最差相对 L2 均低于 1%。

[研究分支](https://github.com/Zvezda117/EPIC/tree/ascend/dual-imaging-public-benchmarks) · [实验报告](experiments/epic_widefield/README.md) · [逐道结果](experiments/epic_widefield/results/channels.csv) · [复现说明](experiments/epic_widefield/REPRODUCE.md)

## 积分后加权、独立天图和多源搜索

[最新研究报告](experiments/power_domain/README.md) · [推导与论文稿](experiments/power_domain/THESIS.md) · [2023 EDA2 实测天图](experiments/power_domain/results/eda23.pdf) · [多源场景](experiments/catalog_search/GAUSSIAN.md) · [CUDA 三路径比较](experiments/power_domain/results/compute.pdf) · [复算](experiments/power_domain/REPRODUCE.md)

将积分功率的自项压缩到 9×9 个网格差值，先校正阵元公共窗，再改变基线权重。以 5λ 逐对物理高通图为参考，AAVS2 后窗 32 道均图相对同核参考的误差中位数从 10.915% 降到 0.137%，增加一阶高度导数后降至 **0.0269%**。[一次最高峰位置的翻转](experiments/power_domain/results/height.pdf)说明这个修正如何影响近乎等强的点源。

在 EDA2、AAVS2 和 LWA1 的五个实测背景中，每图叠加五个随机电压源，按局部得分复核五名。在共同可评价的 1555 个源中，等权、跨象限、5λ 逐对和零对角八场分别找回 542、745、832 和 848 个。增加 CUDA FX 对照后，256² 单图在三站均呈现逐帧直接求和、积分后出图、先相关 FX 随积分长度依次领先的区间。

## 70° 北天成像与南天点源恢复

[论文主线与实验取舍](experiments/lwa_sky/THESIS.md) · [LWA1 观测和算法](experiments/lwa_sky/README.md) · [强太阳背景下的点源恢复](experiments/sunbeam/README.md) · [下载、FITS 与复算](experiments/lwa_sky/REPRODUCE.md)

同一份 LWA1 夜间电压同时给出两条恒星时轨迹和一次带电视行频指纹的回波。将成像坐标旋转到拟合阵面，再用原 5×5 足迹校正剩余高度，积分后还原到当地水平像素。70° 视场六个样本中，双手均图最大相对 L2 从 0.427% 降到 **0.0207%**。RTX 3080 上输出 25,741 个方向，3125 帧时中位耗时为 9.72 ms，32 帧时直接电压 DFT 更快。三个阵列的[交点实验](experiments/lwa_sky/results/paths.pdf)显示，在本次硬件和输出尺寸下，实测排序在 128 与 192 帧之间改变。

AAVS2 后窗 XX 的八次离带搜索失误主要与短基线上的边缘结构有关。分四个地理象限、仅合成不同象限间的互相关后，命中从 24/32 提高到 **32/32**。固定白噪声假设下的标准差增加约 15%。两站的电压注入表明，优劣随源强和背景改变。后窗 32 道新波形验证支持从背景图估计不同源强下的恢复比例。

## 双阵列实测天空图与太阳旁瓣

[实测成图报告](experiments/sky_validation/README.md) · [实验方案](experiments/sky_validation/PROTOCOL.md) · [FITS 与复现](experiments/sky_validation/REPRODUCE.md)

从 Curtin EDA2 和 Zenodo AAVS2 两次双极化录波恢复太阳和银河平面。将视场从 45° 扩展到 55°，重求站高响应，并用半人马座 A 的目录方向检验强源旁瓣影响。AAVS2 首次全场离带搜索未达到预期。在事后加入太阳模板扣除后，双手均图在相邻后窗的 32 道都通过了原 3° 门槛。单手仍有失败，完整正反例见报告。

## 续研进展 · RTX 3080 与有界补偿窗

[新实验报告](experiments/bounded_window/README.md) · [复现与核验](experiments/bounded_window/REPRODUCE.md) · [逐组数据](experiments/bounded_window/results/summary.csv)

在原有 5×5 足迹上，把固定高斯窗改为有功率补偿上限的公共电场窗。6 倍上限下，TART 加纳 8 月与 AAVS2 首窗的最差整图相对 L2 分别降至 **0.239% 和 0.296%**。另以加纳 5 月、孟加拉国及毛里求斯录波检查迁移。补偿上限放宽到约 21.7 倍，AAVS2 上新窗与三维 Kaiser–Bessel 拟合的最差误差均约 0.053%。[混合精度对照](experiments/bounded_window/results/mixed_summary.csv)表明，半精度 FFT 下放宽上限仍能减小总图差。短积分还应比较精确电压 DFT。下文保留 427f822 的原始 910C 结果，新增单卡实验单独列出。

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
