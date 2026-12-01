# 驻留计时、内核、选型及其对应的完整图像

[性能统计图册](performance.pdf) 汇集每次计时、每种形状、核分组、冷启动及所有留出决策。[20 个工作量的 80 页图像册](books/index.md) 来自另一次独立数值回放，含图、复协方差、独立参考与带符号残差。数值回放沿用原输入、频率、阵元顺序、积分长度、方向网格和去自项规则。计时仍取自上一轮随机交替的原始记录。[对应工作量与数组索引](timing_image_pages.csv)

| 实验 | 图 | 完整数表 |
|---|---|---|
| 每个设备调用 | [TART 双线性](tart-timing.png) · [TART 原孔径](ghana-sip.png) · [AAVS2 双线性](aavs2-timing.png) · [AAVS2 原孔径](aavs2_small-sip.png) | [5,040 个单次耗时](resident_samples.csv) · [每进程分位数](resident_percentiles.csv) |
| 几何、传输及 FX 阶段 | [TART](stages-tart.png) · [AAVS2](stages-aavs2.png) | [逐配置分阶段](stages.csv) · [阵元顺序、初始化与各视场误差](workloads.csv) |
| FFT、占用格优化和冷启动 | [FFT 与冷启动](fft-cold.png) · [占用格优化](compact-pairs.png) | [40 个 FFT 配对调用](fft_pairs.csv) · [160 个网格化调用](compact_pairs.csv) · [4 个文件到图像计时](cold_cli.csv) |
| CANN 归因 | [原 GCF/SiP](cann-cann-moff_epic_asdsip.png) · [FX](cann-cann-fx_3d.png) · [FFT 单独调用](cann-cann-native_fft_only_control.png) · [普通网格](cann-compact-dense.png) · [压缩网格](cann-compact-compact.png) | [59 个实际设备核分组，含调用数、设备类型与耗时](kernel_groups.csv) |
| 冻结的后端预测 | [48 条留出选择与误差](holdout.png) | [各配置的事前预测](frozen_predictions.csv) · [实际选择、合格性与损失](holdout_decisions.csv) |
| 计时对应的设备输出 | [AAVS2 四平面样图](timing-images-example.png) · [全部配置图册](books/index.md) | [832 行全格与地平线像素指标](timing_image_metrics.csv)；完整数据包的 `performance/*.npz` 含逐像素值及全部复基线。 |

![原孔径两类响应及残差](timing-images-example.png)

两个阵列各包括子阵 8 台和全阵随机排列、两个积分长度、两种孔径。另按原生阵元次序重做原孔径占用格实验，因此共有 20 个工作量。每个配置给出精确 FX 和匹配 FX、缓存与未缓存蝶形 MOFF。原 GCF 配置还给出密集与压缩 SiP。报告逐进程 P50/P95 的跨进程中位数，图点保留调度长尾。CANN 的设备任务累计时长和含同步的墙钟时间分别记录。

## 重算

```bash
A=experiments/ascend/atlas
python "$A/performance_charts.py" experiments/ascend/results "$OUTPUT/figures"
python "$A/timing_products.py" "$TART" "$AAVS2" "$OUTPUT/arrays" --device npu:0
python "$A/timing_product_charts.py" "$OUTPUT/arrays" "$OUTPUT/figures"
```

`TART` 与 `AAVS2` 分别为上轮的 `ghana.npz`、`aavs2_small.npz`。每套 NPZ 内保存实机各图、每种方法减参考的图、两种 CPU 参考、未掩码设备/参考/残差协方差、原样本、天线 ID、实际 ENU、RF、功率校正与天区掩码。
