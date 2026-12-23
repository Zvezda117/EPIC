# 从公开输入复算

> [实验数据与恢复步骤](../../RESULTS.md)　仓库保留代码、汇总表和论文 PDF。完整明细、FITS、PNG 与中间数组按版本单独分发。

本地代码在 `/home/zhoudj/code/EPIC`，归档在相邻的 `epic-data`，另有 `LWA_EPIC-upstream`。以下命令都从研究分支的仓库根目录执行。原始录波、派生电压、逐道 CUDA 图和设备库未入 Git。全量重跑用新的 D，保留旧目录。复核已有表只需 Python 3.11+ 与 NumPy。

```bash
R=experiments/bounded_window
python "$R/audit.py"
# 本次运行的文件系统上还能逐组核对电压、图像和回放清单
../epic-data/venv/bin/python "$R/audit.py" --archive ../epic-data
```

审计对照 run.json 中本次主实验源码 SHA-256，并核对 mixed.json 的输入、源码和全部混合精度分位数。源码更改后应使用记录该轮实验的提交，或使用新运行生成的表与清单。它还检查逐平面记录、主表分位数、两个计时系列的轮换与中位数。审计不替代对仪器和星空的验证。

## 环境和测试

Ubuntu 主机，Ryzen 9 5950X，单 RTX 3080 10 GiB，驱动 580.95.05，nvcc 12.9，PyTorch 2.9.1+cu128，Triton 3.5.1。Python 3.12.13、NumPy 2.4.4、SciPy 1.17.1、Astropy 8.0.3、h5py 3.16.0、PyYAML 6.0.1、Matplotlib 3.11.2。复用了 kt 环境里的 CUDA PyTorch，附加包装在独立的 venv 内。其他机器请先安装匹配设备的 CUDA PyTorch 和 Triton，再安装上述数值库。cuFFT 和电压 DFT 走 PyTorch，原生 FX 用系统 nvcc 构建。所有路径关闭 TF32。Triton 用于性能、高预算和混合精度补充实验。

```bash
# 本机复用已准备的环境
export PATH="$(realpath ../epic-data/venv/bin):/home/zhoudj/miniconda3/envs/kt/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
git submodule update --init src/extern/cxxopts
CUDA_ARCH=sm_86 bash src/fx/build.sh
export EPIC_FIELD_TEST_DEVICE=cuda:0 EPIC_FX_TEST_GPU=1 EPIC_FX_TEST_DEVICE=0
python -m unittest discover -s tests -p 'test_*.py' -v
```

4090 需改成 sm_89。原生 FX 单卡测试默认仍选 GPU 1，单卡机器显式设置 0。双卡和 NPU 测试保留原有开关。不要在没有目标设备时开启。

## 数据、校准和主回放

```bash
set -e
R=experiments/bounded_window
X=experiments/epic_widefield
D=$(mktemp -d)
O="$D/report"
mkdir -p "$D"/{raw,inputs,baseline} "$O"
echo "$D"
for f in antenna_locations_aavs2.txt chan_204_20221130T04473900.uv_aver_phc.zip \
         chan_204_20221130T04473900.uvfits channel_cont_20221130_17259_0.hdf5; do
    curl -fSL --retry 3 "https://zenodo.org/records/10039078/files/$f" -o "$D/raw/$f"
done
python "$R/prepare.py" "$D/raw" "$D/inputs"
python "$R/tart.py" "$D/raw" "$D/inputs"
cp "$D/inputs/reference.json" "$O/"
for f in tart-all-513 aavs2-all-32 aavs2-tail ghana bd-iub mu-udm; do
    dst="$f"
    if [ "$f" = tart-all-513 ]; then dst=tart; fi
    python "$X/replay.py" "$D/inputs/$f.npz" "$D/baseline/$dst" --device cuda:0
done
python "$R/study.py" "$D" "$O"
python "$R/probes.py" "$D/inputs" "$O"
python "$R/mixed.py" "$D/inputs" "$O"
OPENBLAS_NUM_THREADS=4 python "$R/scatter.py" "$D/inputs" "$O"
```

TART 下载器优先检查本地文件，缺文件时从清单 URL 下载并校验。AAVS2 原件检查沿用仓库固定 MD5。TART 使用 HDF 配置推导通道，原始位流按最高位在前解包，1024 点正交归一化实 FFT。不使用几何文件内的可见度。AAVS2 用 32 点矩形 FFT，变换后先转 complex64，按站方符号取共轭并乘增益、有效掩码和天顶相位。首窗以 UVFITS 归档频率撤销 WW 相位，YX 还原反向 XY。每个频点必须和电压协方差的三个复数手分别在 1e-6 以内，包含同站项。成图时去除同站项。

已有输入可省略下载与重建。首次基线回放目录必须不存在。主实验新核图为 `D/images/<tag>.npy`，维度是频道、方法、1605 像素、4 平面，方法顺序见 run.json。基线图同时含原生 FX。每道同响应误差取实际输入的 FP64 相关，首窗总图差取发布者 UVFITS，二者分开。旧 910C 表在 `experiments/epic_widefield/results`。

## 性能与补充实验

保持设备空闲。三个进程顺序启动。性能测量会在每个进程中重新预热。

```bash
mkdir -p "$D/perf"
for job in measure resident followup; do
    for r in 0 1 2; do
        python "$R/$job.py" "$D/inputs" "$D/perf" --rep "$r"
    done
    python "$R/$job.py" "$D/inputs" "$D/perf"
done
cp "$D/perf/"{samples.csv,times.csv,benchmark.json,resident.csv,resident_samples.csv,density.csv,equal_budget.csv} "$O/"
PYTHONPATH="$R" python -c 'import audit,sys,pathlib; print(audit.verify(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2])))' "$O" "$D"
PYTHONPATH="$R" python -c 'import figures,sys,pathlib; figures.RESULTS=pathlib.Path(sys.argv[1]); figures.accuracy(); figures.timing(); figures.precision()' "$O"
```

可单独用 `python "$R/figures.py"` 从随库数表重画三幅图。计时样本原始单位为 ms，图中驻留计时用 µs。CUDA Graph 重放使用同一缓冲地址，返回的图像会被后一次重放改写。只在独立于其他 GPU 工作的进程构图。

## 历史合成回归

```bash
U=../LWA_EPIC-upstream
git -C "$U" rev-parse HEAD  # 670d6da986a271fa13b07c2e6da3e9b266a729da
python "$X/synthetic.py" "$U" "$D/results" "$D/synthetic"
python "$X/portable.py" "$D/synthetic" "$D/baseline/array-cuda" --device cuda:0
cp "$D/results/synthetic.csv" "$O/legacy_synthetic.csv"
cp "$D/baseline/array-cuda/check.json" "$O/legacy_cuda.json"
```

若缺少 U，先从 [LWA_EPIC](https://github.com/epic-astronomy/LWA_EPIC) 获取上述提交。对应测试件和 Python 文件还会在 synthetic.py 中逐一校验。此对照不编译官方 cuFFTDx 生产核。

## 复核记录

保存了首轮计时对应的源码版本 fbbd89d 和原始计时清单。该轮使用仓库内默认 FX 库，benchmark.json 的 sources 包含其摘要。后续版本用 cuda_library_sha256 单独记录库文件，设置 EPIC_FX_LIBRARY 时核对实际选用路径。用一个与默认文件摘要不同的去调试信息副本跑完 720 条额外样本，确认记录一致。这批计时未混入报告。其余两项修正为直接请求窗值时也检查视场，以及计时审计拒绝缺项和重复项。

本机首轮数表和图像另存于 ../epic-data/first-run。保留基线和输入，在 ../epic-data/recheck 重新执行 study.py 后，8 个 CSV 和 6 个图像文件与首次试验逐字节相同。两次 run.json 仅有 study.py 与 bounded_window.py 的源码摘要不同，随库保存复核后的清单。混合精度试验使用单独的 mixed.json。重新运行时所有目录均可自定。

## 生成单文件离线报告

使用 markdown-it-py 4.0.0 与 latex2mathml 3.81.1。在仓库根目录运行以下命令。输出内嵌三幅图、MathML 公式与可下载的数表和图件压缩包，外部论文链接仍需联网。

```bash
python experiments/bounded_window/offline.py ../epic-data/EPIC研究报告.html
```
