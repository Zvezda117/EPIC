# TART Ghana 全记录、全频点、全图对照

同一份已校验的 Ghana 单手实电压记录，24 个接收机，每个接收机 1,048,576 个一位采样。采用不重叠的 1,024 点矩形窗，从原先的 64 帧、中心单道扩到完整 **1,024 帧 × 513 个非负频率格**，覆盖 64.06256 ms。RF 依工程约定取记录 LO 加正 IF，频轴从 1571.328 到 1579.512 MHz。包括 DC、Nyquist 和中心频道。频谱能量已按实输入的 Parseval 恒等式逐天线逐窗核对。邻近可见度文件仅提供 ENU 坐标，独立同窗相关由原始位采样计算。[原始数据与 SHA-256](../../prepare_tart.py)

| 可查看的内容 | 图、表及范围 |
|---|---|
| 全带谱及误差 | [513 个频点的数值](spectral_summary.csv) · [谱图](spectrum.png) |
| 各频点天空图 | [逐卷阅读，258 页](books/index.md) · [频点与原始 PDF 页码对照](page_index.csv) · [中心区域示例](images-near-center.png) · [匹配 FX 的 513 幅设备 XX 图](matched-fx-all.pdf)。第一册系列为 3D FX、匹配响应 MOFF、参考及差值。 |
| 同窗协方差 | [相关矩阵示例](covariances-near-center.png)。第二册系列逐频道显示所有 24×24 台站对的实部、虚部及差值，含对角自项。 |
| 功率校正、掩码与缺手 | [校正示例](corrections-near-center.png)。第三册系列逐频道显示功率校正、参考、残差、地平线与缺手平面。 |
| 历史回归 | [64 帧全像素及相关回归 PDF](historical-replays.pdf)。保留首次设备结果、上一版、当前双线性结果、原 EPIC 孔径的 CPU 与 NPU；同输入直接作差。 |
| 机器可读 | [13,986 行按图层/区域的统计](metrics.csv) · [原输出键、形状与 dtype](output_inventory.csv)。本机全精度文件为数据包中的 `tart/tart-comparisons.h5` 和 `tart/device-513.npz`。 |

![TART 全带谱与两种误差](spectrum.png)

完整输入使用原 EPIC GCF、25 m² 有效面积、64² 网格、SiP 和 `--compact-grid`，每 64 帧一块，去自项。主观测量为 XX，YY、ReXY、ImXY 在全部像素均恰为零。CPU 以复 FP64 独立累加全矩阵，去掉对角项后用天空方向或同一孔径的复响应投影。中心和两端频点另与逐帧直接电场求和交叉核对。原始参考与带符号残差保存在全 4,096 像素上；地平线科学指标另用 3,207 像素。

设备相对各自参考的最大逐道地平线 XX 相对 L2 为 3D FX **1.461×10⁻⁷**、MOFF **2.426×10⁻⁶**。对未掩码完整协方差 XX，上限为 **9.363×10⁻⁸**。在这个固定 25 m² 的移植孔径下，MOFF 相对理想 FX 的地平线 XX 模型差中位数 **116.14%**，范围 **91.80%–126.75%**。这里既没有为 TART 天线拟合物理孔径，也没有独立绝对通量标定。数值误差与模型误差使用不同参考，二者的量级不可互换。

## 重算

从仓库根目录执行。指定新的输出目录，准备和比较在 CPU 进行，成像在已加载 SiP 与 torch_npu 的设备节点进行。旧回归所用五份输出随附于[历史设备与 CPU 产物](previous_outputs.zip)。若 CPU 和 NPU 使用不同文件系统，应在两处传送相同输入、产物并校验。

```bash
A=experiments/ascend/atlas
D=/tmp/epic-public/tart
mkdir -p "$D"
unzip -n "$A/tart/previous_outputs.zip" -d "$D"
python experiments/ascend/prepare_tart.py --output "$D/ghana.npz"
python "$A/tart_spectrum.py" "$D/tart-all-513.npz"
python src/ascend/dual_imager.py --device npu:0 --backend both --input "$D/tart-all-513.npz" \
  --size 64 --spacing 0.5 --time-block 64 --aperture epic --fft asdsip --compact-grid \
  --save-vis --remove-auto --skip-oracle --output "$D/device-513.npz"
python "$A/tart_compare.py" --raw-dir "$D" --prior-image "$D/tart_910c.npz" \
  --device-all "$D/device-513.npz" --export "$D" --tables "$D/tables"
python "$A/tart_charts.py" "$D/tart-comparisons.h5" "$D/tables" "$D"
```

`tart-comparisons.h5` 按实验分组，每组的 `device` 保存全部输出键，`reference` 和 `residual` 保留数值参考及设备减参考，`moff_minus_ideal` 保存两种实机模型之差。三个历史比较组给出直接相减后的数组。相对 L2 的分母为零时，CSV 留空，可查看同一行绝对误差。
