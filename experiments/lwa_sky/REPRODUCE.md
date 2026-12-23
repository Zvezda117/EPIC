# 北天和南天实验的复现

> [实验数据与恢复步骤](../../RESULTS.md)　仓库保留代码、汇总表和论文 PDF。完整明细、FITS、PNG 与中间数组按版本单独分发。

从 EPIC 仓库根目录执行。本机使用 Python 3.12、NumPy 2.4.4、Astropy 8.0.3、SciPy、h5py、astropy-healpix、Matplotlib、PyTorch 2.9.1+cu128、Triton 3.5.1 和一张 RTX 3080。制图用 Noto Sans CJK。以下各节沿用同一个 shell。

```bash
set -e
export PATH="$(realpath ../epic-data/venv/bin):/home/zhoudj/miniconda3/envs/kt/bin:$PATH"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
W=experiments/lwa_sky
N=experiments/sunbeam
D=$(realpath ../epic-data)
L="$D/archive-search"
O=$(mktemp -d "$D/replay-lwa.XXXXXXXX")
B=$(mktemp -d "$D/replay-south.XXXXXXXX")
```

## 直接查验已入库产品

```bash
python "$W/summarize.py"
gzip -dc "$N/results/injection.csv.gz" | sha256sum
```

第一条核验四份 FITS 校验和，从 CSV 重算[汇总数字](results/summary.json)。第二条给出解压后的 20,480 行注入表的 SHA-256，可和 [运行清单](../sunbeam/results/injection.json) 的 outputs 对照。独立阅图可直接打开 [11:02（数据包）](../../RESULTS.md)、[11:30（数据包）](../../RESULTS.md)、[11:59（数据包）](../../RESULTS.md) 和[回波与九条谱线（数据包）](../../RESULTS.md)。前三份的 TILT 扩展为旋转后校正，EXACT 是 FP64 参考。事件文件以局地方向余弦为坐标，另附像素方向表和谱线表。

## LWA1 原始电压到图像

[档案说明](archive.md)列出精确字节区间。获取脚本只在下载子进程清空代理变量，显式禁止 curl 代理，校验 HTTP 状态、长度和哈希。数据已齐时只查验，不额外发出下载。空间不足时仍可直接从已入库的图和表读取结果。

```bash
python "$W/acquire_lwa.py" "$L"
python "$W/acquire_lwa.py" "$L" --check
python "$W/check_lwa.py" "$L"
python "$W/check_follow.py" "$L"
python "$W/drift.py" "$L" "$O"
python "$W/tilt.py" "$L" "$O"
python "$W/echo.py" "$L" "$O"
python "$W/follow.py" "$L" "$O"
python "$W/signature.py" "$L" "$O"
python "$W/timing.py" "$L" "$O"
python "$W/skyfits.py" "$O" "$O/fits"
python "$W/plates.py" "$O" "$O"
```

默认设备为 cuda:0，GPU 脚本支持 `--device cuda:1`。先独立执行计时，再运行其他 GPU 实验。时延有波动。整秒时间标签按 196 MHz 计数，界面上显示 5.12 ms 窗中心。初选的 12 s、后续连续 8 s、相隔半小时的 1 s 片段都来自同一场。脚本每次读取有限窗口，正式计算不依赖调试用单频道样例。

## 已有南天输入到恢复率

沿用[上一轮的复现说明](../sky_validation/REPRODUCE.md)准备 `$D/inputs` 的 AAVS2 两窗和发布矩阵，以及 `$D/sky` 中的 EDA2、巡天参考和早先的 55° 结果。本机均已存在。南天实验本身不需联网。

```bash
OPENBLAS_NUM_THREADS=4 python "$W/schedule.py" "$L" "$D/sky" "$O"
python "$W/path_plot.py" "$O"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python "$N/edge_scan.py" "$D" "$B"
python "$N/edge_context.py" "$D" "$B"
python "$N/weight_study.py" "$D" "$B"
python "$N/grouping_check.py" "$D" "$B"
python "$N/replay.py" "$D" "$B"
python "$N/injection.py" "$D/sky" "$B"
python "$N/background.py" "$D/sky" "$B"
python "$N/predict.py" "$D" "$B"
python "$N/sunplots.py" "$B" "$B"
```

前两条是三阵列的计时与制图，建议在 GPU 空闲时执行。随后四条为 CPU 诊断。replay 只在参考分支建矩阵，实际成图路径使用 [quad_cuda.py](../sunbeam/quad_cuda.py) 的四场 FFT。injection 和 background 使用双精度 CPU 更新与显式波形复核。predict 使用 CUDA 背景图，按道用新波形与直接三维电场验证。蒙特卡洛重抽样只对固定背景下的位置和波形抽样不确定性有意义。

## 合并材料和测试

```bash
python "$W/atlas.py" "$O" "$O/epic-atlas.html" --north "$O" --south "$B"
pdfunite "$O/pulse.pdf" "$O/lines.pdf" "$O/north.pdf" "$O/tilt.pdf" "$O/paths.pdf" \
  "$B/centrala.pdf" "$B/recovery.pdf" "$O/epic-figures.pdf"
EPIC_FX_TEST_GPU=1 EPIC_FX_TEST_DEVICE=0 EPIC_FIELD_TEST_DEVICE=cuda:0 \
  python -m unittest discover -s tests -p 'test_*.py' -v
```

已有本机中间结果时，可以直接运行 `python experiments/lwa_sky/atlas.py ../epic-data/lwa ../epic-data/epic-atlas.html`。此时交互帧取自本地 follow.npz，七幅静态图使用随库版本。离线页把选取的 293 帧按固定色阶编码成 8 位显示值。科学分析用 NPZ 或 FITS 的原数值。
