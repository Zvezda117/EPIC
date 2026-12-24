# 复算与数据位置

> [本轮实验数据与图版的恢复步骤](../../RESULTS.md#cuda-20261224)。文中的结果文件路径对应 `EPIC-results-bf9332a.zip`，恢复后可在本地查看。

本次在 `research/cuda-widefield` 的 e57afb8 上扩展。归档比较锁定 [42ecc65](https://github.com/Zvezda117/EPIC/tree/42ecc65)。环境为 Linux、Python 3.12、NumPy 2.4.4、PyTorch 2.9.1+cu128、Triton 3.5.1、RTX 3080 10 GB，TF32 关闭。绘图使用 Matplotlib 和 Noto Sans CJK，坐标变换使用 Astropy。归档字节重建使用系统 Python 及 NumPy 1.26.4。

## 不占用加速器

以下均从仓库根目录执行。先激活 EPIC 实验环境。`D` 是仓库外的数据目录，`T` 存放逐轮记录和回放文件。只核对所附表格只需 NumPy。

```bash
set -e
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
D=$(realpath ../epic-data)
V=experiments/cuda_cadence
T=$D/cuda-cadence
mkdir -p "$T"
python "$V/verify.py"
python experiments/transient_search/audit.py experiments/transient_search/results
python "$V/figures.py"
```

本次原始输出清单（`results/archive.json`）列出外置包 `EPIC-CUDA-cadence-20261224.zip` 的 26 项摘要。包内只有设备和软件信息、逐轮时间、误差、候选与小型派生数组。本地生成的 `event.html` 在 Drive 中名为 `EPIC-LWA1-20261224.html`。如已有该包，可将下面的 `O` 指向新目录重建计时表、逐脉冲记录与配对差，无需重新下载原始观测。重建脚本会覆盖本目录中对应汇总表。

```bash
Z="$T/EPIC-CUDA-cadence-20261224.zip"
python "$V/verify.py" --check "$Z"
O=$(mktemp -d "$D/replay.XXXXXXXX")
python -m zipfile -e "$Z" "$O/cuda-cadence"
for job in measure delivery stream pace
do
  python "$V/$job.py" "$O" summary
done
python "$V/stream.py" "$O" summary --rolling
python "$V/pace.py" "$O" summary --long
python "$V/search.py" "$O" --score-only
python "$V/operating.py" "$O"
```

线上 32 帧分批实验的逐例判定为 `online.csv`，完全重放需要电压。`results/event.npz` 为可独立重绘的三幅图和三道时间序列。

## 昇腾归档

将共享盘 `EPIC-910C-20261223` 中的 `EPIC-910C-results-20261223.zip` 放在 `$D/ascend24`，SHA-256 为 `b1e88cf1d33feb38e2320028d2c2b2b9f49486c50c0f5c01c05941500854b321`。本轮只取了这一份结果包。AAVS2、TART、EDA2 和 LWA1 的输入已在本地。按需从 Git 导出独立目录，避免覆盖 CUDA 开发树。

```bash
A=$D/ascend24
mkdir -p "$A"
if ! git cat-file -e '42ecc65f937ab325ea7cee4f373cf4c62a51a43e^{commit}' 2>/dev/null
then
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY git fetch origin research/ascend-910c-power
fi
if [ ! -f "$A/experiments/restore_910c.py" ]
then
  git archive 42ecc65f937ab325ea7cee4f373cf4c62a51a43e experiments src tests | tar -x -C "$A"
fi
python "$A/experiments/restore_910c.py" "$A/EPIC-910C-results-20261223.zip"
python "$A/experiments/restore_910c.py" --check
/usr/bin/python3 -BI "$V/ascend/audit.py" --data "$D" --out "$T/recap"
python "$A/experiments/ascend_power/audit.py"
python "$A/experiments/ascend_scale/audit_scale.py"
python "$A/experiments/ascend_bank/audit.py" --require-raw
```

[独立重建脚本](ascend/audit.py)还用 `$D/raw` 及 `$D/inputs` 的原始 IQ、增益和有效掩膜。输入路径及摘要见详细记录（`ascend/audit.json`）。没有 NPU 依赖。三场分析和长窗起亮还分别使用[高度实验](../height_support/README.md)及[候选实验](../transient_search/REPRODUCE.md)列出的输入。

## 真实 CUDA 运行

[南天观测准备](../sky_validation/REPRODUCE.md)生成 `$D/inputs/aavs2-all-32.npz` 与 `aavs2-tail.npz`。[LWA1 准备](../lwa_sky/REPRODUCE.md)提供 `$D/archive-search/lwa_continuous.tbn` 与同目录站表。所有 CUDA 任务使用可见的第一张卡。逐进程运行，不要让两组计时互相竞争。`search.py` 先生成三区间标定与测试数据，后续读同一份 `trials.npz`。

```bash
for job in measure delivery
do
  for rep in 0 1 2 summary
  do
    python "$V/$job.py" "$D" "$rep"
  done
done
python "$V/search.py" "$D"
python "$V/operating.py" "$D"
python "$V/online.py" "$D"
for rep in 0 1 2 summary
do
  python "$V/stream.py" "$D" "$rep"
  python "$V/stream.py" "$D" "$rep" --rolling
  python "$V/pace.py" "$D" "$rep"
  python "$V/pace.py" "$D" "$rep" --long --rounds 4096
done
python "$V/event.py" "$D"
cp "$T/event.npz" "$V/results/"
python "$V/viewer.py" "$D"
python "$V/early_lwa/check.py" "$D/archive-search"
python "$V/figures.py"
python "$V/verify.py"
EPIC_FX_TEST_GPU=1 EPIC_FX_TEST_DEVICE=0 EPIC_FIELD_TEST_DEVICE=cuda:0 python -m unittest discover -s tests -p 'test_*.py' -v
```

[长积分 GPU 比较](../height_support/CUDA.md)另行运行。需要产生新测量包时执行 `python "$V/verify.py" --package "$D"`，会重写包和清单。归档包与新测量请放在不同数据目录。

## 计时字段

- `measure` 每组预热 4 轮，再随机交错 12 轮，三独立进程取中位数的中位数。缓存几何和 FFT 计划。`fx` 用完整协方差，`split` 分算三个相关，数字后缀为每次处理的图数。主机侧含数值检查、往返、输出四平面和同步。FP64 逐帧电场与方向自项求和提供同核及三维参考，单元测试另用显式复协方差。
- `delivery` 每个配置每进程连续 256 次。`stable` 表示三个进程各自的平均服务时间均小于到达周期。`first95_ms` 来自串行 FIFO 模拟，积压时它依赖实验持续时间。
- `stream` 测试设备已驻留和页锁定主机上传两种口径，每进程每档 60 次。`resident` 重用同一块输入，`pinned` 循环输入。`--rolling` 为短块融合实现。两者在 32 道独立逐道参考上核对 13、32、64、128、256、512 帧分块。
- `pace` 根据单调时钟发放整批输入，用 CUDA 事件保护缓冲区和同步结果，CPU 轮询结束事件，记录到可读主机内存的实际用时。`end95_ms` 从理想批末发放时刻计，`first95_ms` 再加本批第一帧结束到批末的采集时间。`pending2` 统计超过两个到达周期才返回的批数。计时包括输入有限性检查、上传、成像、搜索和回传。数据已校准并存于页锁定内存，未模拟射电前端、网络或写盘。
- `online` 的 `collect_ms` 指从注入开始到首个正确候选所需批次采集完毕的时长，未加设备服务时间。`any` 为允许全部批次上报时至少匹配一次的次数。`first`、`update1` 至 `update3` 为首次过阈值后分别允许 0 至 3 个批次替换，使用其中最高分。`top` 为整段最强候选。
