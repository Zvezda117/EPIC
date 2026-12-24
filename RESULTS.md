# EPIC 研究结果与数据同步

[论文与实验入口](EPIC_WIDEFIELD.md) · [积分功率报告](experiments/power_domain/README.md) · [逐文件校验清单](experiments/result_archive.json)

本页按研究快照列出各版归档。GitHub 上已有的早期实验材料和提交历史保持原样。

## CUDA 20261224

[研究报告](experiments/cuda_cadence/README.md) · [复现实验](experiments/cuda_cadence/REPRODUCE.md) · [文件与 SHA-256 清单](experiments/cuda_archive.json)

本轮对应研究快照 `bf9332a`。GitHub 保存代码、测试、研究文档与校验清单。Google Drive 的「EPIC 研究数据 / EPIC-CUDA-20261224」保存以下文件。沿用项目现有访问权限。原始观测沿用公开数据源。

| 文件 | 用途 |
|---|---|
| `EPIC-results-bf9332a.zip` | 56 个文件，包含汇总表、逐例排名、PDF、PNG、绘图数组及设备归档复核信息 |
| `EPIC-CUDA-cadence-20261224.zip` | 26 项记录，包含逐轮计时和逐脉冲结果，供独立复算 |
| `EPIC-20261224.pdf` | 六页图集，可直接浏览 |
| `EPIC-LWA1-20261224.html` | 三道同步天图，下载后在浏览器离线打开 |

在项目根目录执行下列命令。先补齐图表与校验数据，再按需验证计时包。恢复工具保留已有文件，若内容不同则报告冲突。

```bash
python experiments/restore_cuda.py ~/Downloads/EPIC-results-bf9332a.zip
python experiments/restore_cuda.py --check
python experiments/cuda_cadence/verify.py
python experiments/transient_search/audit.py experiments/transient_search/results
python experiments/cuda_cadence/verify.py --check ~/Downloads/EPIC-CUDA-cadence-20261224.zip
```

前一版的 47 项归档与本轮独立。要复算早期完整实验，请继续执行下节步骤。昇腾原始归档使用单独的 [910C 复核流程](experiments/cuda_cadence/REPRODUCE.md#昇腾归档)。

## 补齐前一版实验数据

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
