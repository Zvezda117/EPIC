# 复现指南

在 EPIC 根目录执行。基础版本为 `fa8bbdc`，本轮代码、参数与数表在同一工作树。旧数据包保持原样。本机新增交付目录为 `/home/developer/EPIC_Ascend/视场实验_20261223`。其 `inputs` 保存四份 AAVS2 发布文件、两段定标电压、后半窗 FP64 复协方差、TART 全带电压和两个中心道样例。`device` 保存原始图像、时间、版本和哈希。CPU 与设备容器使用不同的文件系统，不能假设同一路径自动同步。

## 环境与原始文件

CPU 使用 Python 3.12.9、NumPy 1.26.4、SciPy 1.15.3、h5py 3.14.0、Astropy 7.0.2、pyerfa 2.0.1.5、astropy-iers-data 0.2026.11.30.0.36.9、Matplotlib 3.10.9、pandas 2.2.3。设备使用同版 Python 和 NumPy、torch 2.8.0+cpu、torch_npu 2.8.0.post4、CANN 和 ASDSIP 9.1.0。设备实际执行由 torch_npu 完成。编译版本字符串里的 +cpu 不能用来判断调用在哪个设备执行。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
A=experiments/ascend/atlas
S=experiments/ascend/field_study
D=/home/developer/EPIC_Ascend/完整对照数据
B=/home/developer/EPIC_Ascend/视场实验_20261223
O=$(mktemp -d)
python3 "$A/package_data.py" verify --source "$D" --zip "$D.zip"
python3 "$S/study.py" "$D" --out "$O"
python3 "$S/compensation.py" "$D" --out "$O"
python3 "$S/score_device.py" "$B" --archive "$D" --out "$O"
python3 "$S/figures.py" "$O" "$B/device"
```

这组命令直接利用归档复核，不调用 NPU。预先按各次运行的 `run.json` 检查输入与代码哈希。若在归档之后继续修改代码，复查历史输出时应配套使用当时的源码。设备对照脚本检查全部相同响应的相对 L2、极化缺手零值、像素、频率、输入与输出 SHA-256。时间样本按 6 个方法平衡顺序，最后一次计时输出必须与同进程计时前输出逐元素相同。

## 从原始观测重建

```bash
mkdir -p "$O/inputs"
python3 "$A/aavs2_prepare.py" --source "$B/inputs" --output "$O/transport.npz"
python3 "$S/prepare_voltage.py" "$O/transport.npz" "$D" "$O/inputs/aavs2-all-32.npz"
python3 "$S/adjacent.py" "$B/inputs" "$D" "$O/inputs" --out "$O"
python3 "$A/aavs2_compare.py" --source "$B/inputs" --device-dir "$D/aavs2/device_channels" \
  --out "$O/rebuilt.h5" --tables "$O/rebuilt"
python3 "$S/check_rebuild.py" "$D/aavs2/full_comparison.h5" "$O/rebuilt.h5" "$O/rebuild.csv"
# TART 全带输入可直接从 B/inputs 取得，也可用下面一行联网从原始位流重做
python3 "$A/tart_spectrum.py" "$O/inputs/tart-all-513.npz"
```

AAVS2 公开源及原站转换流程见[首轮说明](../atlas/aavs2/index.md)。首窗使用实际 4100 帧，天文时标取实采样中点。归档相位和物理 RF 使用不同的频率轴。前后两窗共用第一窗校准与旗标，后窗没有对应的发布方积分。TART 的原始 HDF 和几何来源及校验值见[读取器](../prepare_tart.py)。原始 TART 位流未随本轮包重复存放。

## 在设备容器重放

运行前把本次 `src/ascend/*.py`、`src/python/imaging_math.py`、`tests/test_ascend_aperture.py`、本目录 `models.py` 与 `replay.py` 按仓库相对路径复制到节点。将本轮 `inputs` 中的五个电压文件放在工作目录下的 `inputs`，文件名见下。平台本次以 `remote_tool.sh config` 核实配对状态，并用 `remote_tool.sh exec --no-sync` 启用节点。地址会变动。远端使用 `python`，先确认能加载 NumPy、torch_npu 与 SiP。输出请使用新目录。

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
source ~/Ascend/nnal/asdsip/set_env.sh
export LD_LIBRARY_PATH="/opt/buildtools/python-3.12.9/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
S=experiments/ascend/field_study
mkdir -p device
EPIC_ASDSIP_TEST_DEVICE=npu:0 python tests/test_ascend_aperture.py -v
for r in 0 1 2; do
  python "$S/replay.py" inputs/tart.npz device/tart-$r --benchmark --replicate "$r"
  python "$S/replay.py" inputs/aavs2.npz device/aavs2-$r --benchmark --frames 8 64 4100 --replicate "$r"
done
python "$S/replay.py" inputs/tart-all-513.npz device/tart-full
python "$S/replay.py" inputs/aavs2-tail.npz device/aavs2-tail --device npu:1
python "$S/replay.py" inputs/aavs2-all-32.npz device/aavs2-full --device npu:1
python src/ascend/dual_imager.py --device npu:1 --input inputs/tart.npz \
  --output device/cli.npz --metrics device/cli.json --aperture cubic \
  --correct-interpolation --fft asdsip --compact-grid --time-block 31 \
  --size 64 --spacing 0.5 --remove-auto
```

最后一条单独测了 31 + 31 + 2 帧的尾块。设备日志含 torch_npu 的 `empty_like` 使用基础格式提示，SiP 逆变换独立自检已执行。主性能计时都在设备 0，频段成像与计时分开。实际采集时两个逻辑设备的全带成像有重叠。驻留时间不含文件载入、主机准备、H2D、D2H 或写盘，包含每次调用中 SiP 计划的创建、同步与释放。FX 直接输出 577 个方向，MOFF 做完整变换再选 577 个方向。首窗分块 64 × 64 + 4，后窗 63 × 64 + 60 帧，按帧数加权。

## 表的读法

- `channels.csv` 与 `summary.csv` 为原始四配置的 FP64 投影，`corrected_*.csv` 为统一补偿投影，`tail_*.csv` 同列后半窗补偿前后。TART64 是先前的 64 帧短样例，TART 为完整 1024 帧。
- `device_channels.csv` 与 `device_summary.csv` 是本轮硬件结果。列 `matched_l2` 对同响应，`total_l2` 对理想三维。每行中的 `ch` 是从零开始的输入下标。汇总行 `all` 对每个频道先取全部有效实平面最大值，再跨频道统计。5% 是工程判据。
- `point_azimuth.csv` 为中心道模拟单位 XX 源真方向偏差，方位角由北偏东，每度一向。模拟仅检验传递函数，未加接收噪声。实际图上没有精确落在每个方位的 25° 边界像素。
- `samples.csv` 含原始计时，`timings.csv` 按进程列 P50 和 P95，`joint_setup_ms` 是所有方法共同准备一次的时间，在同一进程和帧数下重复显示，不能逐行相加。计时质量表的 `ch=0` 指单道输入，对应原始 TART 的 256 或 AAVS2 的 16。
- `audit.json` 与 `rebuild.csv` 用于核对旧数据。数值相同是指数组值，HDF5 压缩字节布局可以不同。CSV 使用原生比例，绘图与正文换算为百分数。

## 离线阅读版

如需重新生成 HTML，安装 `markdown-it-py`（本次为 4.2.0），在 EPIC 根目录执行 `python3 "$S/reader.py" "$B/论文复核与新实验.html"`。网页内嵌正文、三幅图和设备汇总表，数据取自脚本旁的 `results`。外链 CSV、PDF 和 JSON 需要将这份目录放在 HTML 旁的 `field_study/results`。命令行复算的临时输出目录与这里的归档结果相互独立。
