# EPIC 研究结果与数据同步

## 910C 成图、计时和多源实验

[实测天图](experiments/ascend_power/README.md) · [校正阶数](experiments/ascend_scale/README.md) · [多尺度计时](experiments/ascend_bank/README.md) · [多源检索](experiments/ascend_candidates/README.md) · [文件与分卷摘要](experiments/ascend_archive.json)

Git 保存可执行源码、测试、论文稿、关键 CSV 和 PDF。只核对多尺度汇总表可运行 `python experiments/ascend_bank/audit.py`。项目网盘的「EPIC-910C-20261223」目录保留详细结果与输入。下载 `EPIC-910C-atlas.html` 并用浏览器离线打开，可切换 18 张天图和图版。`EPIC-910C.html` 是首轮图集。

### 恢复 32 个结果文件

使用 Python 3.11 或更高版本，从仓库根目录运行。结果包 `EPIC-910C-results-20261223.zip` 共 7,805,201 字节，SHA-256 为 `b1e88cf1d33feb38e2320028d2c2b2b9f49486c50c0f5c01c05941500854b321`。恢复脚本只需要标准库，检查压缩包和各文件摘要，遇到内容不同的已有文件会保留原件。审计依赖见[首轮复算](experiments/ascend_power/REPRODUCE.md)。

```bash
python experiments/restore_910c.py ~/Downloads/EPIC-910C-results-20261223.zip
python experiments/restore_910c.py --check
python experiments/ascend_power/audit.py
python experiments/ascend_scale/audit_scale.py
python experiments/ascend_bank/audit.py --require-raw
```

包内包括 EDA2 2023 与 LWA1 FITS、PNG、逐次计时、逐道误差、峰值数组和候选目录。用[候选复算第 1 节](experiments/ascend_candidates/REPRODUCE.md)可从目录重建各表。逐场景成图的中间数组可按第 2 节另建。无需连接加速卡即可核对上述结果。

### 重新处理观测和设备返回值

可选择性下载「观测与设备数据」中的任一完整分卷组。把同组的所有 `.zip.001` 起的连续分卷放在同一目录，保留原名。EDA2 单包直接在上层目录下载，可一并放入。以下命令按清单合并、校验，不解压。解压时选用新的数据目录 D，保留压缩包内的目录结构。

```bash
python experiments/restore_910c.py --join ~/Downloads/EPIC-data
```

| 数据包 | 分卷数 | 解压到 D 后的内容 |
|---|---:|---|
| `EPIC-AAVS2-2022.zip` | 16 | `raw/` 下的站表、HDF5、UVFITS 与校准文件 |
| `EPIC-LWA1-2014.zip` | 6 | `lwa/` 下的 1 秒原始片段、站表和观测元数据 |
| `EPIC-EDA2-2023.zip` | 单包 | `eda/`、`sky/maps/` 和 `eda23.npz` |
| `EPIC-910C-device-1.zip` | 11 | `matrix/`、`fft/`、`hybrid/`、`rank/`、`timing/`、`confirm/`、`decode/` |
| `EPIC-910C-device-2.zip` | 4 | `bank/` 下的 `sky/`、`times/`、`subtract/`、`revisit/` |

使用前三包时，按[主机准备](experiments/ascend_power/REPRODUCE.md)设置 D 和环境变量，跳过其中的网络下载，继续校准和生成双精度参考。设备包支持跳过两轮设备回放，直接进入[首轮评分](experiments/ascend_power/REPRODUCE.md)和[四尺度评分](experiments/ascend_bank/REPRODUCE.md)。原始观测也可按各节的发布方链接取得。下述 CUDA 历史归档有自己的清单与恢复脚本，独立于上述 910C 实验。

## CUDA 历史归档

[论文与实验入口](EPIC_WIDEFIELD.md) · [CUDA 研究报告](experiments/power_domain/README.md) · [逐文件校验清单](experiments/result_archive.json)

本研究分支在 GitHub 保存源码、测试、论文材料、关键结果表与 PDF 图版。FITS、绘图数组、原尺寸 PNG 和较大的逐次实验记录用版本化 ZIP 单独分发。以下说明针对从 `427f822` 以来新增的实验，早期分支的文件和历史保持原样。

## 补齐实验数据

在项目的 Google Drive 文件夹「EPIC 研究数据」中下载 `EPIC-results-e57afb8.zip`。归档名对应研究快照，文件夹默认不公开。协作者可向项目维护者索取该版本或按各实验的复算说明从公开观测重新生成。只需阅读报告和关键图表时无需下载。

使用 Python 3 从仓库根目录执行下列命令，将示例路径换成已下载的文件位置。

```bash
python experiments/restore_results.py ~/Downloads/EPIC-results-e57afb8.zip
python experiments/restore_results.py --check
```

完整包为 20,889,576 字节，SHA-256 为 `2dfd99f790c96c0286af0765a70f83e86db85320364b54cc6c6a8a66b04bd5ba`。脚本核对 ZIP 和清单中的各文件，按原路径补齐 47 个文件。已有相同内容时会跳过，遇到不一致的本地结果会保留原件并报告路径。版本控制已忽略清单中的归档文件。

另有 `EPIC-atlas-e57afb8.zip`，包含两份离线交互图集、新的 EDA2 2023 与 AAVS2 后窗 FITS、前期合订图版。`epic-power-figures.pdf` 是本轮七张论文图版合订本。这两个文件用于浏览，恢复脚本只读取 results 包。

## 测试与复算

完整核验有界窗逐道误差、天空产品、候选峰与功率加权，先恢复数据包。若没有对应归档材料，四项逐道表测试和一项 FITS 产品测试会标记为跳过。脚本和归档不包含 CUDA 编译产物。使用 CLI 和 GPU 测试前还需初始化 cxxopts 子模块，并在本机构建 FX 库。以下示例使用 RTX 3080。

```bash
git submodule update --init src/extern/cxxopts
CUDA_ARCH=sm_86 bash src/fx/build.sh
EPIC_FX_TEST_GPU=1 EPIC_FX_TEST_DEVICE=0 EPIC_FIELD_TEST_DEVICE=cuda:0 python -m unittest discover -s tests -p 'test_*.py'
python experiments/power_domain/audit.py
python experiments/catalog_search/audit_catalog.py experiments/catalog_search/results
```

重新处理天线原始录波时，按[南天公开观测](experiments/sky_validation/REPRODUCE.md)、[LWA1](experiments/lwa_sky/REPRODUCE.md)、[新增 EDA2 快照](experiments/power_domain/eda23/EXTENSION.md)和[功率域实验](experiments/power_domain/REPRODUCE.md)获取输入与所需依赖。原始录波沿用数据发布者的下载地址。
