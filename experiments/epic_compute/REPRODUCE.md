# 复算 EPIC 计算效率实验

从包含本目录的仓库根路径运行。上一轮代码基线为 `427f822`。本轮增加独立计算入口，原始宽视场实验及其源码哈希保持不变。脚本使用 Python 3.12、NumPy、PyTorch 2.8，图件另需 Matplotlib。910C 使用 torch_npu 2.8.0.post4、ACL、ASDSIP 和 SciPy。计算前禁用 HF32 或 TF32。输入沿用[前一轮校准后的复电压](../epic_widefield/REPRODUCE.md)。

## 1　调用与单元测试

`src/python/field_compute.py` 提供 FFTImager、ElectricImager、CorrelationImager 和 SplitFXImager。下例从单道输入返回 128 张不重叠的四平面图像。若不传 frames，返回整段的一张图。非整除输入会报错，调用者可单独处理末段，不会丢帧。单图可传 block 限制内存。NPU 计划绑定设备和当前流，用上下文管理器显式释放，单个实例不要在多个线程或流间共享。CPU 和 CUDA 使用 torch.fft。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
X=experiments/epic_compute
python3 tests/test_epic_compute.py -v
python3 -m unittest discover -s tests -v
```

```python
# PYTHONPATH 加入 src/python，D 换成本次实验数据目录
import numpy as np
from field_kernel import C, design, exact_field
from field_imager import configure
from field_compute import FFTImager, ElectricImager

device = "cpu"
configure(device)
with np.load("D/inputs/aavs2.npz") as z:
    v = z["v"][:512]
    xyz = (z["enu"] - z["enu"].mean(0)) * (z["hz"].item() / C)
with FFTImager(design(xyz), device, grid="dense") as fft:
    cube = fft.image(v, frames=4)
    direct = ElectricImager(exact_field(xyz, fft.lm), device).image(v, frames=4)
assert cube.shape == direct.shape == (128, 1605, 4)
```

`image` 检查有限值、传输并返回主机数组。`compute` 只接受已经通过 `upload` 整理好的当前设备电压，返回设备张量。稠密网格内存按 16NG 字节增长，精确电场投影的实算子按 16NP 字节增长，均另有中间量和自项表。批量 FX 中间量随 W 和 N 增加，显存不足时可以按整张图的时间段拆批，参考 `holdout.py`。本轮计时设置不可在不注明修改的情况下更改。

## 2　只读现有结果

本地原始数据和运行记录位于工作区的 `/home/developer/EPIC_Ascend/计算效率实验_20261223`。只需查看表图可直接使用仓库的 `results/`。交互页 `cadence.html` 可离线打开。重新核对每帧组的图像、哈希和计时可用以下命令。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
X=experiments/epic_compute
D=/home/developer/EPIC_Ascend/计算效率实验_20261223
R=$(mktemp -d)
python3 "$X/score.py" "$D" "$R"
python3 "$X/score_holdout.py" "$D" "$R"
python3 "$X/figures.py" "$R"
python3 "$X/reader.py" "$R"
```

`score.py` 和 `score_holdout.py` 会拒绝缺失的方法、轮次或图像，校验输入摘要、运行源码哈希、输出摘要、跨进程一致性并逐图逐平面核对 FP64。更新了计时代码时，请保留旧归档并另建目录重跑。短窗参考先用每 4 帧的完整有序站对协方差形成 FP64 图，再利用线性对相邻等长图求均值。它独立于单精度电场和 FX 实现。小规模单元测试还直接枚举各有序站对。

## 3　用原始归档重新运行

下列命令中的 D 是新目录。分设容器时，将相同版本的源文件和 `inputs/`、`tail/` 复制到加速器节点。计时结束把 `run0..2/`、`tail0..2/`、`profile/` 回传到同一 D。设备运行时保持独占，计时和剖析按顺序执行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
B=/home/developer/EPIC_Ascend/视场实验_20261223/inputs
X=experiments/epic_compute
D=$(mktemp -d)
python3 "$X/prepare.py" "$B" "$D/inputs"
python3 "$X/holdout_inputs.py" "$B/aavs2-tail.npz" "$D"
python3 "$X/oracle.py" "$D/inputs" "$D/oracle"
python3 "$X/benchmark.py" "$D/inputs" "$D/cpu" --check
```

下面的环境初始化适用于本次 910C 容器。在其他安装位置请使用对应的 CANN 和 ASDSIP 环境。

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
source ~/Ascend/nnal/asdsip/set_env.sh
export LD_LIBRARY_PATH="/opt/buildtools/python-3.12.9/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
X=experiments/epic_compute
DEVICE=npu:0
EPIC_COMPUTE_DEVICE="$DEVICE" python tests/test_epic_compute.py -v
mkdir -p "$D/profile"
python "$X/batch_probe.py" "$D/profile/guarded.json" --device "$DEVICE"
python "$X/boundary.py" "$D/profile/bounded.json" --guarded --device "$DEVICE"
for i in 0 1 2; do
    python "$X/benchmark.py" "$D/inputs" "$D/run$i" --rep "$i" --device "$DEVICE"
done
for i in 0 1 2; do
    python "$X/holdout.py" "$D/tail" "$D/tail$i" --rep "$i" --device "$DEVICE"
done
python "$X/profile_stages.py" "$D/inputs" "$D/profile" --cann --device "$DEVICE"
python "$X/profile_final.py" "$D/inputs" "$D/profile" --device "$DEVICE"
```

检查两组受保护脉冲报告的 failures 列表均为空。若需要单独复现未保护现象，运行 `boundary.py` 时去掉 `--guarded` 并改用新文件名。原始调用仅用于诊断。间歇错误可能不会在短试验中出现。CANN 统计为预热后额外采集的一次调用，分段墙钟检查增加了同步点，不能与正常计时拼接。

CUDA 可在配置好 PyTorch、cuFFT 和项目原生 FX 后，将 DEVICE 设为 `cuda:0`，运行单元测试、benchmark.py 与 holdout.py。先按[原生 FX 构建步骤](../epic_widefield/REPRODUCE.md)编译对应架构，跳过 ASDSIP 和 CANN 的诊断命令。CPU 及 910C 已运行，CUDA 入口本轮未在 NVIDIA 设备验证。不同硬件的测试表请分别保存。

## 4　小型复现包

配套压缩包 `EPIC-compute-910C.zip` 是在 `427f822` 基础上的增量包。将其中的 `epic-compute.patch` 应用到该提交的干净副本即可得到代码、原始计时表和文档。当前开发目录已含新文件，无需重复应用。包内 `data/inputs/` 与 `data/tail/` 是已校准的五份电压切片，D 可直接指向解压后的 `data`。快速检查可以运行以下命令，切换到本地 CUDA 项目分支前请确认具备上一轮宽视场实现。

```bash
# U 为压缩包解压目录，仅在 427f822 的干净副本上执行两条 git apply
git apply --check "$U/epic-compute.patch"
git apply "$U/epic-compute.patch"
D="$U/data"
X=experiments/epic_compute
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tests/test_epic_compute.py -v
python3 "$X/oracle.py" "$D/inputs" "$D/oracle"
python3 "$X/benchmark.py" "$D/inputs" "$D/cpu" --check
```

包内另含 `data/tail_oracle` 的 FP64 参考，故复验后窗无需原始大文件。接着按第 3 节执行设备测量，再按第 2 节复算。完整机器归档中的每次主机输出、剖析原始日志及失败试跑不重复打包。仓库内仅保留统计表与处理程序。
