# 12 月 2 日 TART 重启复验

同一份 Ghana 实测电压包含 24 台站、64 帧、一个 1,575.42 MHz 频道。Y 路输入全部为零。每次运行保存全 64×64 图、四个极化实平面和去除自项前的复协方差。本次三套输出分别有 10、12、13 个实际键，共 134 条逐键、逐手、逐参考比较，0 条未达到判据。输入 NPZ 的 SHA-256 为 `89331260427320e8d4a1b0e5b74f96272a78bed37b40614b28260c2634015632`。

[两页科学图册](reboot_comparison.pdf)分别展示原生 EPIC 孔径的 MOFF 全四平面图，以及 FX 的 XX、YY、XY 三组复矩阵实部与虚部。每行共享前两列色标，后两列分别显示设备减 FP64、设备减 12 月 1 日留档的实际带符号差，色标在每幅下方。图像纳入地平线内外全部像素。此输入只填充 X 手，YY、ReXY、ImXY 的全零输出是本次数据可检验的结果。

[逐键数表](key_metrics.csv)覆盖三种回放。historical 使用同一历史程序和单块 64 帧，对照原始 `tart_910c.npz`；published 使用发布版双线性孔径和蝶形 FFT，以 17+17+17+13 帧运行，对照 `archive-current-bilinear.npz`；epic_native 使用原生 GCF、SiP 和占用格压缩，对照 `archive-npu-epic.npz`。归档已有同名键逐值一致的回放为 historical、published。历史比较中有差异的项目为 epic_native / moff / XX（3353 个值）。原生 GCF 的旧运行 T16，本次 T64 且开启占用格压缩。其 MOFF XX 与旧设备图相对 L2 为 2.83e-07、最大绝对差 4.58e-05 数字功率单位。三套共 36 个图像平面相对 FP64 的最大绝对差为 0.000179，单行精度见数表。

FP64 图像来自相应孔径的独立双精度参考，复相关来自同一输入的双精度逐样本积。科学量按整个图面或复矩阵手计算。设 P 为该参考平面的最大绝对值，设备相对 FP64 每个元素要求 |差| ≤ 4×10⁻⁵(max(1,P)+|参考|)，相对历史输出每个元素要求 |差| ≤ 4×10⁻⁵(P+|参考|)。全零参考要求逐值严格为零，参考范数为零时留空相对 L2。方向轴、频率、天区掩码、校正图和运行设置逐值检查。程序从主机写入的功率校正图按保存的校正参考核验；数表的 input_or_setting 行将几何或配置字段与输入及运行参数核对。CSV 的 mismatched 统计逐值不等的元素数，max_allowed_fraction 给出占容差的最大比例。几何与配置字段无需重复绘图。

下载[输入、设备与参考的九个数组文件](replay_arrays.zip)，置于脚本所在目录，解包到 replay_arrays 子目录后即可复算。依赖为 Python、NumPy 和 Matplotlib。[设备环境与运行参数](run-manifest.json)

```bash
unzip -q replay_arrays.zip -d replay_arrays
python render_reboot.py --run replay_arrays --historical replay_arrays/tart_910c.npz --out .
```
