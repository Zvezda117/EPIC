# 复算多尺度实验

[研究报告](README.md) · [分阶段记录](PROTOCOL.md) · [源码](../../src/python/ascend_bank.py) · [下载与恢复](../../RESULTS.md)

### 只检查数表

Python 3.12 与 NumPy 即可核对主表。补齐网盘归档后，增加 --require-raw 检查所有交错次序、逐次值、进程中位数和分位数。绘图需 Matplotlib、Noto Sans CJK，可通过 --font 指定字体文件。

```bash
Y=experiments/ascend_bank
python "$Y/audit.py"
python "$Y/audit.py" --require-raw
python "$Y/figure.py" "$Y/results"
```

### 生成相同输入

环境、原始数据与主机双精度核验见[首轮复算](../ascend_power/REPRODUCE.md)。沿用其中的绝对数据路径 D、PYTHONPATH、CANN 环境和 BLAS 单线程设置。主机依赖 NumPy、SciPy、Astropy、PyTorch。下列命令使用首轮已经生成的 kit/data、oracle、rank。rank 目录的 tail12.npz 与 tail16.npz 需要先取得首轮设备输出，包含真实的前两名索引及复核得分。可直接利用已归档的首轮设备输出。主机需运行 scale_oracle 核验所有通道。

```bash
Y=experiments/ascend_bank
V="$D/bank"
K="$V/kit"
O="$V/report"
python experiments/ascend_scale/scale_oracle.py "$D"
bash "$Y/pack.sh" "$D" "$K"
python tests/test_ascend_bank.py -v
```

### 设备端

仅需同步 K。设备端环境还需安装 SciPy，循环采样模块会导入 scipy.signal。设备上改用实际 K 路径和一个新建的绝对输出路径 V，依次运行以下命令。bank.sh 使用本机 CANN 和 ASDSIP 的环境脚本路径。先调用 configure 设置单设备和 FP32。三轮依次使用不同的随机种子。第一轮 sky 科学成图独立于计时。不对 EDA2 的协方差分解做逐帧时间测量。

```bash
set -e
bash "$K/bank.sh" trial "$V/sky" --sky
for i in 0 1 2; do
  bash "$K/bank.sh" trial "$V/times/run$i" --seed "$((231290+i))"
done
for i in 0 1 2; do
  bash "$K/bank.sh" subtract "$V/subtract/run$i" --seed "$((231300+i))"
done
for i in 0 1 2; do
  bash "$K/bank.sh" revisit "$V/revisit/run$i" --seed "$((231310+i))"
done
```

### 主机评分

将 sky、times、subtract、revisit 四个目录带回主机 D/bank 下，也可直接解压网盘的 EPIC-910C-device-2 数据包到 D。不要将首轮 sky/maps 和本轮 bank/sky 合并。

```bash
python "$Y/summary.py" "$D" "$O"
python "$Y/audit.py" "$O" --require-raw
python "$Y/figure.py" "$O"
```

[设备指纹](results/device.json)对应上述返回文件。原始采样表按三进程合并。times 为 11 组 × 10 路 × 27 次，共 2,970 条。subtract 为 3 组 × 5 路 × 27 次，共 405 条。revisit 为 2 组 × (4+4+3+3+3) 路 × 27 次，共 918 条。结果库中 accuracy 每个值均为相对 L2 比值。时延为毫秒，p10 和 p90 是合并 27 次测量的分位数。图层为第一个进程的输出，另外两次保留在设备归档中。候选参考独立地用原始电压逐对求和，再以首轮完整高通图的相同像素核验。

### 2026 年 12 月 23 日发布复核

从空白工作树分别在恢复 910C 结果包前后运行全量主机测试。两次均为 193 项，166 项通过，27 项跳过。跳过项含 21 项 CUDA 或 Triton、1 项显式启用的 NPU 测试和 5 项依赖历史 CUDA 归档的测试。另行运行的两项循环采样格点测试通过。主机依赖、C++ 子模块、CUDA 头文件和 BLAS 单线程设置见[首轮复算](../ascend_power/REPRODUCE.md)。设备回放与上述主机单测分别执行。

恢复前已核对三张主计时表的进程中位数。恢复后复核全部 32 件归档结果，从候选目录重建八张数表和相应的 PDF 与 PNG，再由两站 FITS 及实验图版生成 18 项离线图集，均与原件逐字节一致。另将第二轮设备包解压到空目录，配合主机参考重新评分，得到相同的数表和设备清单。
