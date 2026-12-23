# EPIC 研究结果与数据同步

[论文与实验入口](EPIC_WIDEFIELD.md) · [本轮研究报告](experiments/power_domain/README.md) · [逐文件校验清单](experiments/result_archive.json)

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
