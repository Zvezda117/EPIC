# 四尺度实验复算说明

[研究报告](README.md) · [实验约定](PROTOCOL.md) · [参考数据摘要](results/reference_hashes.json)

从仓库根目录运行。主机使用 Python 3.12.9、NumPy 1.26.4、SciPy 1.15.3、Astropy 7.0.2、h5py 3.14.0、astropy-healpix 1.1.2 和 Matplotlib 3.10.9。这里的 CPU 过程只读第一轮归档，代码和 CSV 无需访问 NPU。

## 核验归档结果

先按[下载与恢复](../../RESULTS.md)补齐 910C 结果包。

离线核验和单测只依赖 NumPy。审计核对 2448 条图差、与首轮重叠的 1224 条 CPU 记录、272 组残差分解、1384 组读出与阶数选择。还核对两个固定像素、各尺度峰值和基线分段求和。小型合成测试直接按方向求和，独立检验二阶相位符号与幅度。绘图用 Matplotlib 和 Noto Sans CJK 字体。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
X=experiments/ascend_scale
python tests/test_ascend_scale.py -v
python "$X/audit_scale.py"
O=$(mktemp -d)
python "$X/figures.py" "$X/results" "$O" --font /path/to/NotoSansCJK-Regular.ttc
```

## 重建四尺度双精度图

先按[主机准备步骤](../ascend_power/REPRODUCE.md)生成 D 下的 eda23.npz、kit/data 和 oracle。第一轮校准和参考重建不依赖昇腾设备。这里沿用二阶矩、原始电压、馈源掩膜与太阳模型。EDA2 直接读校准的原始相关矩阵，沿用长基线太阳幅度。以下为本机目录，可更换为独立的重建文件夹。新图写入 D/scale/oracle，重复运行会覆盖此目录的同名派生图，不改原 D/oracle。仅核对设备三组输入可加 `--anchors`。完整分析须跑全部 34 组。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=/home/developer/EPIC_Ascend/power-910c-1223
X=experiments/ascend_scale
export PYTHONPATH="$D/lib:/tmp/epic-1223/lib:${PYTHONPATH:-}"
O=$(mktemp -d)
python "$X/scale_oracle.py" "$D"
python "$X/scale_study.py" "$D" "$O"
python "$X/peak_pair.py" "$D" "$O"
python "$X/audit_scale.py" "$O" --selection "$O/selection.csv"
python "$X/audit_scale.py" "$O"
python "$X/figures.py" "$O" "$O" --font "$D/fonts/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
```

每个 NPZ 保留首轮字段。新尺度为 1.25λ 和 10λ，原 2.5λ 和 5λ 复用原计算结果。扩展脚本对原尺度从周期矩重做全图平滑，另由本次重算协方差按每 101 个方向取 1 个，共抽查 255 个点的逐对目标。数据包有独立 SHA-256 清单，`reference_hashes.json` 是本机这次运行的记录，`input`、`original` 和 `result` 分别对应每个样本的上传包、原双精度图和扩展双精度图。跨平台复算用逐图指标检验，不要求浮点重建产物逐字节相同。

文件名为 `first.npz`、`tail00.npz` 到 `tail31.npz`、`eda23.npz`。后缀取 `1.25`、`2.5`、`5`、`10`。比如 `first_1.25` 与 `second_1.25` 分别为一阶和完整二阶读出，`vertical_1.25` 为只加垂直距离项，`phase_1.25` 为只加相位曲率，`goal_1.25` 为同核逐对图，`exact_1.25` 为三维逐对图。以上数组为 25741×2，列顺序为 XX、YY，按手乘 `gain_1.25` 后取均图。周期矩为 3×2×128×128。设备对照使用每个平面各自的相对 L2，并保留归一化先后顺序。

## 数表字段

- `accuracy.csv` 的 `same_kernel`、`exact` 是全场相对 L2，`off_kernel`、`off_exact` 是离带相对 L2。`same_pixel` 与逐对三维图在相同离带掩膜内比较，`peak_deg` 为距 Cen A 的角度。EDA2 2023 不评价 Cen A。
- `changes.csv` 将初值 `start` 更新到完整二阶。`filter_delta` 和 `interaction` 之和为 `total_delta`，三者均按三维目标能量归一，是相对误差平方的差量。
- `selection.csv` 按首窗选项后在后窗评价。`optimal` 为与各道最小三维误差一致的次数，`max_excess` 为最大的绝对误差差值。CSV 中相对误差为比例，报告以百分数列示。
- `geometry.csv` 给出真实逐对目标的峰距和归一化峰差。XX、YY 另给出短基线份额和理论白噪声标准差比。
- `pair.csv` 的 `anchor=1` 对应四项实际全图搜索，`crossing=1` 标记在固定两个方向间找到的交点。贡献列为左闭右开区间。`tail12.npz` 仅存离带方向坐标、四组精确 XX 图及两个峰方向。
- `readout.csv` 中 `original` 以独立计算的平均响应窗和滤波实现复核 128² 周期结果，`fine` 和 `finer` 在平滑前将输入加密到 256² 或 512²。后者仅取三组代表输入。`inside`、`outside` 和 `all` 测试几何相位修正的适用区域。`change` 为相对原 128² 读出的结果差异。
