# 复现与移植

**从 GitHub 克隆研究分支后**，可先按仓库根目录的 `EPIC_WIDEFIELD.md`直接回放仓库内的 9178 合成样例。当前分支已含代码，无需应用补丁。下文的 P、B、D 是独立实验归档路径。仓库提供算法、测试、数表、图件和单个样例，五样例移植包及完整电压归档单独保存。

本轮日期为 2026-12-23。完整源码工作区为 `/home/developer/EPIC`。以下命令从对应仓库根目录执行。变量 P 指本次实验目录或其解压目录，B 和 D 指上轮电压及早期完整观测归档。当前工作区已含全部修改，仅在另外的干净副本应用补丁。两个补丁供不同基线使用，不要叠加。

## 1　快速验证与 CUDA 独立移植

CPU 验收使用 Python 3.12.9、NumPy 1.26.4、PyTorch 2.8.0。哈希函数需 Python 3.11 或更新版本。CUDA 设备需安装支持 CUDA 的 PyTorch、nvcc、cuBLAS。下列五个样例只需上面的 Python 依赖和本轮 examples，独立于 Ascend 和旧观测归档。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/home/developer/EPIC_Ascend/跨平台宽视场_20261223
X=experiments/epic_widefield
O=$(mktemp -d)
# 仅在干净的 CUDA 分支副本 c5a1bc5bb65a9005d9e8477c666946f869ad8359 使用
git apply --check "$P/cuda-c5a1bc5.patch"
git apply "$P/cuda-c5a1bc5.patch"
python3 tests/test_epic_widefield.py -v
python3 "$X/portable.py" "$P/examples" "$O/cpu" --device cpu
```

CUDA 实测入口如下。仅在 NVIDIA 环境运行。单次调用绑定一张卡，可显式指定另一张。旧分支的双卡分道调度与本次单卡回放分别报告。

```bash
CUDA_ARCH=sm_89 bash src/fx/build.sh
EPIC_FIELD_TEST_DEVICE=cuda:0 python3 tests/test_epic_widefield.py -v
python3 "$X/portable.py" "$P/examples" "$O/cuda" --device cuda:0
```

此命令运行 PyTorch 复权重网格化加 cuFFT，并在同一输入上调用项目原生 `lband_fx.FXImager`。验收读取每个案例全部方向，独立构造逐天线 FP64 孔径阵列逆变换及三维参考。逐有效实平面同响应差和原生 FX 差须低于 1e-4，三维图差须不高于 5%。每份样例只含一个频道。TART 第 126 道和 AAVS2 首窗第 21 道在看完结果后按本次最差道选择，供回归。其余三个是 LWA 两种几何和 9178 的第一组模拟。另存有当前基线实测的 `cuda-branch-cpu.json`。本轮 CUDA 路径只验证分支上的 CPU 回放。

## 2　完整源码、原始输入及重算

在干净的昇腾基线 `fa8bbdcde492bcd644d31b275c1ef62746552fa3` 上使用 `git apply --check "$P/epic-fa8bbdc.patch"` 和 `git apply "$P/epic-fa8bbdc.patch"`。这个补丁含上轮网格实验改动和本轮工作。完整复算另需 h5py 3.14、SciPy 1.15.3、Astropy 7.0.2、PyYAML、Matplotlib 3.10.9、pandas 2.2.3。绘制离线 HTML 使用 markdown-it-py 4.2。CPU 归档回算不需启动设备。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/home/developer/EPIC_Ascend/跨平台宽视场_20261223
B=/home/developer/EPIC_Ascend/视场实验_20261223
D=/home/developer/EPIC_Ascend/完整对照数据
X=experiments/epic_widefield
O=$(mktemp -d)
mkdir -p "$O/results" "$O/transfer"
python3 "$X/synthetic.py" "$P/upstream" "$O/results" "$O/synthetic"
python3 "$X/score.py" "$D" "$B" "$P" "$O/results"
python3 "$X/check_timing.py" "$B/inputs" "$P/times" "$O/results"
ln -s "$P/upstream" "$O/transfer/upstream"
ln -s "$P/inputs" "$O/transfer/inputs"
python3 "$X/transfer.py" "$B/inputs" "$O/transfer" "$O/results"
python3 "$X/figures.py" "$O/results"
for file in "$X"/results/*.csv; do cmp "$file" "$O/results/$(basename "$file")"; done
```

若数值库或指令集不同，CSV 的尾位可能有差异，优先检查科学量和逐平面误差。原始数据来源和 AAVS2 校准流程保留在[前轮复现说明](../ascend/field_study/REPRODUCE.md)。本轮复现包不重复存入旧的大型观测文件。合成输入、CPU 和 NPU 的原始图像及独立运行清单均已保存。score.py 校验代码、输入和所有回传图像的 SHA-256，核实上轮 HDF5、方向、频道、频率和缺手零值。请用对应源码核算历史结果。

## 3　全带设备回放

CPU 与 NPU 使用分开的文件系统。设备侧按仓库相对路径复制 `src/python/field_kernel.py`、`src/python/field_imager.py`、`src/ascend/asdsip_fft.py`、`src/ascend/dual_imager.py`、本目录的 `replay.py`、`timing.py` 和新测试。输入目录设为 I，放入 B/inputs 中 tart-all-513.npz、aavs2-all-32.npz 和 aavs2-tail.npz 以及 P/inputs 中的 3 个合成样例。NPU 侧为 torch_npu 2.8.0.post4、CANN 与 ASDSIP 9.1.0，关闭 HF32。先加载节点的 toolkit 与 nnal/asdsip 环境。全量原始运行命令见交付目录的 jobs.sh 和 benchmark.sh，原运行采用两个逻辑设备分工成图，计时阶段单独在 0 上执行。

```bash
X=experiments/epic_widefield
I=inputs
O=$(mktemp -d)
for name in tart-all-513 aavs2-all-32 aavs2-tail LWAPlane LWAZenith 9178; do
  python "$X/replay.py" "$I/$name.npz" "$O/npu/$name" --device npu:0
done
EPIC_FIELD_TEST_DEVICE=npu:0 python tests/test_epic_widefield.py -v
for r in 0 1 2; do
  python "$X/timing.py" "$I" "$O/times" --device npu:0 --rep "$r"
done
```

设备运行日志中的 empty_like 基础格式提示已保留。CPU 全带复验将回放命令的设备改为 cpu、输出根改为 cpu。新生成的带内结果与 P/inputs 一起放在新的实验根目录下，用 score.py 的 `--devices cpu`、`--devices npu` 或 `--devices cpu npu cuda` 指定已有回放分支。check_timing.py 专门验收本次 NPU 口径。

## 4　上游对照与文件语义

- 固定上游 [670d6da](https://github.com/epic-astronomy/LWA_EPIC/tree/670d6da986a271fa13b07c2e6da3e9b266a729da) 的 tests/gpu/include/lwasv_fixture.h 和 src/python/epic_geometry.py，随包保留 MIT 许可。合成脚本先检查固定哈希，再仅提取两个指定的上游数值函数。站高直接读取测试件。CUDA 纹理按未归一化坐标、边界夹取、8 位小数线性插值、无符号整数距离和每维 5 个中点建模。
- field_phoenix.py 的 phoenix_tables 以官方 ResetAntpos 的网格坐标和 array_frame 的米制残余站高为输入。交付的两个 phoenix-*.npz 对应第 2000 道。复权重取共轭，按官方轴方向反射，功率表保留 (128×4)⁴ 的中心比例，视场外置零。若之后接入官方生产代码，复权、对应补偿和自项核必须使用同一套系数，避免再次施加官方原补偿。目前尚未替换官方二进制内部权重。
- results/channels.csv 是逐平面记录，matched_l2 只对有运行输出的方法填写。summary.csv 在每个频点先取有效平面最大值，再求分位数和最差道。comparison.csv 将前一轮相同像素的 910C 对照一并列出。数表中为原比例，正文和图中为百分数。point.csv 与 synthetic.csv 的边缘增益只对 XX 单位源评价。
- 可在 EPIC 根目录用 `python3 "$X/reader.py" "$P/跨平台成像研究报告.html"` 重新渲染阅读版。页面内嵌图表和筛选数据，外链 CSV 与 PDF 放在页面旁的 epic_widefield/results。
