# 从原始观测到 910C 图像

[研究报告](README.md) · [预先约定](PROTOCOL.md) · [方法](THESIS.md)

代码基于 `8ff8722`，包括 `427f822`，本机历史计算代码收录在 [epic_compute](../epic_compute/README.md)。所有命令从此工作树根目录启动。以下示例使用 Bash。新输出写到仓库外，便于与已提交的表格比对。

## 1　核验已归档的结果

需要 Python 3.12、NumPy、Astropy。绘图还需要 Matplotlib 和 Noto Sans CJK。先按[下载与恢复](../../RESULTS.md)补齐 910C 结果包，随后可在 CPU 离线复核。

```bash
X=experiments/ascend_power
python "$X/audit.py"
# 独立重画论文图，避免覆盖已提交的图版
O=$(mktemp -d)
cp "$X"/results/{accuracy.csv,timing.csv,decoder.csv,tail12.npz} "$O/"
python "$X/figures.py" "$O"
# 切换两站天图和九幅实验图版
python "$X/atlas.py" "$X/results" "$O/EPIC-910C-atlas.html"
```

核验覆盖样本配置、随机轮次、时间中位数、198 组跨平台指标、二阶变化、双参考恒等式、第 12 道像素、低秩候选、FITS 校验和与掩膜相关性。CSV 中图差是比值，报告乘以 100 后写成百分数。时间单位为毫秒。加 `--font /path/to/NotoSansCJK-Regular.ttc` 可注册本地字体。

## 2　数据和环境

主机实测 Python 3.12.9、NumPy 1.26.4、SciPy 1.15.3、h5py 3.14.0、Astropy 7.0.2、astropy-healpix 1.1.2、Matplotlib 3.10.9 和 PyTorch 2.8.0+cpu。设备侧还需 torch_npu 2.8.0.post4、CANN / ASDSIP 9.1.0、驱动环境。本次用 npu:0，SoC 为 Ascend910_9362，HF32 关闭。矩阵和 FFT 的原始输出摘要见 [matrix.json](results/matrix.json) 和 [fft.json](results/fft.json)。其中 fft 字段记录环境能力，backend 字段标识实际路径。

本机数据根目录为 `/home/developer/EPIC_Ascend/power-910c-1223`。旧原件位于 `/home/developer/EPIC_Ascend/视场实验_20261223/inputs`。本机主机附加依赖位于数据根目录的 lib 和 `/tmp/epic-1223/lib`，可用同版本安装替代。公开原件只在下列子进程中关闭代理。需要复用本机文件时，将 B 指向已有的四个发布文件，省去 curl 循环。

```bash
set -e
D=$(mktemp -d)
B="$D/raw"
O="$D/report"
X=experiments/ascend_power
E=experiments/power_domain/eda23
L=experiments/ascend_lwa
M="$D/sky/maps"
mkdir -p "$B" "$O" "$M" "$D/inputs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="src/python:experiments/sky_validation:experiments/power_domain:$E:${PYTHONPATH:-}"
(
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ftp_proxy FTP_PROXY
  export NO_PROXY='*' no_proxy='*'
  for f in antenna_locations_aavs2.txt chan_204_20221130T04473900.uv_aver_phc.zip \
           chan_204_20221130T04473900.uvfits channel_cont_20221130_17259_0.hdf5; do
    curl -fLsS --retry 3 "https://zenodo.org/records/10039078/files/$f" -o "$B/$f"
  done
  python "$E/acquire_eda23.py" "$D/eda"
  URL=https://lambda.gsfc.nasa.gov/data/foregrounds
  for path in EDA2/EDA2_159MHz_I_noPrior_HPXbin.fits \
              landecker_150/lambda_landecker_wielebinski_150MHz_hpx_r8.fits; do
    curl -fLsS --retry 3 "$URL/$path" -o "$M/${path##*/}"
  done
  python "$L/fetch.py" "$D/lwa" --workers 8
)
python experiments/bounded_window/prepare.py "$B" "$D/inputs"
python "$E/acquire_eda23.py" "$D/eda" --check
python "$E/eda23.py" "$D/eda" "$M" "$D"
python "$L/fetch.py" "$D/lwa" --check
python "$L/check_inputs.py" "$D/lwa" "$D/lwa/report"
python "$L/replay.py" "$D/lwa" "$D/lwa/product" "$D/lwa/report"
```

[AAVS2 原件](https://zenodo.org/records/10039078) 在 prepare.py 中按固定 MD5 检查，首窗对发布 UVFITS 的逐道逐手协方差最大相对 L2 为 4.07324×10⁻⁷。[本次输入清单](results/inputs.json)记录重新校准的 NPZ 和上传数据摘要。后窗 NPZ 的 SHA-256 前缀为 7829253e，和以前机器上生成的派生文件不同。与本机原先保存的后窗逐复数比较，67,043,328 个值中 1 个不同，绝对差 4.656613×10⁻¹⁰。低秩 CPU 研究使用原先的后窗，设备复核用重建的后窗。复算时应核验发布原件及相对误差，区分派生文件打包和数值变化。

[BLINK 原件清单](../power_domain/eda23/eda_sources.json)逐一保存 URL、大小与摘要。巡天指纹见 [sky.json](results/sky.json)。[LWA1 清单](../lwa_sky/lwa_sources.json)给出录波偏移、站表、观测计划与状态包。LWA1 的一秒片段共 120,000,000 字节，SHA-256 为 49bef2cae5bca5daf8b4074567e9819af800f677b1b77a9d5bbe8f3c4dd353cc。主机抽取两个通道并保留精确图、水平拟合图和旋转拟合图。低秩系数的 CPU 对照按[相对误差实验](../ascend_rank/README.md)生成，设备复核另行拟合。

## 3　生成主机真值与独立设备输入

```bash
python "$X/prepare.py" "$D"
python "$X/oracle.py" "$D" --workers 4
python "$X/anchor.py" "$D" "$O"
python "$X/rank_device.py" "$D/kit/data"
python "$X/hybrid.py" "$D/kit/data" "$D/lwa" --prepare
bash "$X/pack.sh" "$D/kit"
```

prepare.py 生成 34 组南天输入，每个文件含坐标、复电压或协方差因子、太阳模型、抽头和逆窗。oracle.py 重新拟合孔径，用逐对高斯权重和 FP64 二维谱零填充独立计算全部图像，同时输出两个二阶分量的消融。anchor.py 用 CUDA 的全阵估计代替 5λ 以上的太阳估计，控制 EDA2 两种实验的预处理差异。rank_device.py 只用几何生成带符号系数。hybrid.py 另备北天两道实测电压。可单独将 kit 目录复制到设备，设备无需外部观测原件。

## 4　设备运行顺序

在设备主机上设 K 为 kit 的绝对路径，R 为新的输出目录。run.sh 中 CANN、ASDSIP 和驱动路径对应本机，其他机器按安装位置调整。以下进程顺序执行，保留每次输出目录。先检查设备空闲。run.sh 切换目录后才调用 Python，故输出必须给绝对路径。

```bash
K="$D/kit"
R="$D"
bash "$K/run.sh" device "$R/matrix" --device npu:0 --backend matrix
bash "$K/run.sh" device "$R/fft" --device npu:0 --backend fft
bash "$K/run.sh" benchmark "$R/timing" --device npu:0 --seed 223910
bash "$K/run.sh" benchmark "$R/confirm/run1" --device npu:0 --seed 223911
bash "$K/run.sh" benchmark "$R/confirm/run2" --device npu:0 --seed 223912
bash "$K/run.sh" rank_device "$R/rank" --device npu:0
bash "$K/run.sh" hybrid "$R/hybrid" --device npu:0
for i in 0 1 2; do
  bash "$K/run.sh" hybrid "$R/decode/run$i" --device npu:0 --compare --seed "$((230207+i))"
done
```

本次在独立临时目录部署 kit，主机取回 matrix、fft、timing、confirm、rank、hybrid、decode 七个目录，完成后设备恢复原先的停止状态。设备原始文件保留在本机数据根目录。重放时 device.py 校验每一路输入，score.py 核对每一份输出与该次运行清单。计时前对所有方法预热并比较同一任务的四个平面，计时后再算差异。比较 FX 时取 CorrelationImager 与 SplitFXImager 中较快者。重复试验按进程分组，q10、q90 为 27 次观测合并的分位数。

## 5　回传、成图与复核

```bash
cp "$D/kit/data/inputs.json" "$O/"
for k in matrix fft; do cp "$D/$k/device.json" "$O/$k.json"; done
python "$X/score.py" "$D" "$O"
python "$X/residuals.py" "$D" "$O"
python "$X/decoder_report.py" "$D" "$O"
python "$X/sky_check.py" "$D" "$O"
cp "$D/sky_products/matrix"/eda23.{fits,pdf,png} "$O/"
cp "$D/sky_products/eda23.json" "$O/visibility.json"
python "$X/figures.py" "$O" --root "$D"
python "$X/audit.py" "$O"
python "$X/atlas.py" "$O" "$O/EPIC-910C.html"
```

sky_check.py 重新解码可见度，与上一步矩阵逐项比较，重建两频巡天投影并检查 FITS 横轴。该脚本同样支持 `--font`。完整的 FP64、矩阵与 FFT 图保存在 sky_products 各子目录。LWA1 保存了第一进程分块 512 的 TILT 结果，其他进程与分块在 north_device.csv 逐项列出。AAVS2 的 tail12.npz 包括 lm、idx、goal、exact、first、second，均图按每手的物理权重总和配平，未按图像峰值归一。

## 6　自动测试与运行记录

```bash
python tests/test_ascend_power.py -v
python tests/test_ascend_rank.py -v
python experiments/ascend_lwa/test_lattice.py -v
python -X faulthandler -m unittest discover -s tests -v
```

仓库全量测试还依赖 cxxopts 子模块、C++ 编译器和 CUDA 主机侧头文件。此次在隔离目录提供 CUDA 12.8 runtime、nvcc 和 CCCL 头文件。首次多线程测试在旧目录搜索测试中异常退出，另外缺少 CUDA 头文件。补齐头文件、限制 BLAS 和 OpenMP 为单线程后，首轮的 171 项中 144 项通过，跳过 21 项 CUDA/Triton、1 项需显式 NPU 环境、5 项需旧归档。另有 2 项独立格点测试通过。设备验证由上述远端回放完成，单元测试中的设备开关未启用。全量日志为数据目录下 test-serial.log。

## 7　本次实验的归档与复验

[本机归档指纹](results/RUN.sha256)记录 242 个文件，包括发布源件、派生输入、最后一版设备运行包、设备输出、计时样本和主机参考数组。它对应本次实测文件。到本机数据根目录后可直接运行 `sha256sum -c RUN.sha256`。Git 分支保存指纹、主要数表和 PDF。FITS、画图数组、详细数表、原始录波与两轮设备返回值的网盘归档使用[独立清单](../ascend_archive.json)。大批量中间图和运行环境保留在本机。

从已返回的设备文件再次以单线程运行第 5 节，重新计算全部错误指标、天球投影和图版。与初次多线程汇总相比，accuracy.csv 的比值最大绝对差为 6.67×10⁻¹⁶ 以内，UVW 最大残差的变化为 1.63×10⁻¹³ m 以内。LWA1 的五个 FITS 层逐像素相同，文件头校验记录可随写出时间改变。两个 EDA2 文件层面的校验步骤分别为核对原始可见度和在 FITS 内重算巡天相关。两次生成的离线图册字节相同。
