# 多源搜索复算和表格说明

> [实验数据与恢复步骤](../../RESULTS.md)　仓库保留代码、汇总表和论文 PDF。完整明细、FITS、PNG 与中间数组按版本单独分发。

## 读取已发布结果并绘图

从 EPIC 仓库根目录执行。实验仅用 CPU。复算环境使用 Python 3.12、NumPy 2.4.4、SciPy、Astropy、h5py 和 Matplotlib，沿用 [LWA1 的依赖环境](../lwa_sky/REPRODUCE.md)。北天解码依赖的公用模块还会导入 PyTorch。绘图使用 DejaVu Sans 和 Noto Sans CJK JP。

```bash
set -e
export PATH="$(realpath ../epic-data/venv/bin):/home/zhoudj/miniconda3/envs/kt/bin:$PATH"
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=""
S=experiments/catalog_search
D=$(realpath ../epic-data)
python -m unittest discover -s tests -p 'test_catalog_search.py' -v
python "$S/audit_catalog.py" "$S/results"
python "$S/catalog_plate.py" "$S/results" "$D/power-domain"
```

[单元测试](../../tests/test_catalog_search.py) 可以在没有实测电压时运行。[审计程序](audit_catalog.py) 默认校验文件指纹、汇总和候选匹配。[图版程序](catalog_plate.py) 读取 `catalog_example.npz` 和 `catalog_summary.csv`，把 PDF 写到首个参数目录，把 PNG 写到第二个参数目录。上面命令会重绘 [catalog.pdf](results/catalog.pdf) 和 `../epic-data/power-domain/catalog.png`。

## 从实测电压重建

沿用上面的环境变量。[南天数据](../sky_validation/REPRODUCE.md) 需要 `$D/sky` 中的 EDA2 原始 HDF5、`eda.npz` 及 `$D/inputs` 中的 `aavs2-all-32.npz`、`published.npy`。[LWA1 数据](../lwa_sky/REPRODUCE.md) 需要 `$D/archive-search` 下的 `lwa_120.tbn`、`lwa_1800.tbn`、`lwa_3540.tbn` 和 `SSMIF_131031.txt`。下面的命令读取本地文件，以新目录保存结果。

```bash
O=$(mktemp -d "$D/catalog-replay.XXXXXXXX")
python "$S/catalog_study.py" "$D" "$O"
python "$S/audit_catalog.py" "$O" --root "$D"
python "$S/catalog_plate.py" "$O" "$O"
```

完整审计还会按场景 2 的实际五个波形直接重建 AAVS2 含源电压，计算全相关矩阵，按完整基线权重矩阵投影。相对于主程序的全基线和跨象限图，实测相对 L2 分别为 6.68×10⁻¹⁶ 与 2.99×10⁻¹⁵。8 项单元测试均通过。主程序本机 34.58 秒，最大常驻内存约 1.83 GiB，包含生成波形、投影、峰表、统计和文件写出。

## 电压计算

对单手单道记 X 为时间×阵元的校准电压，S 为时间×五源的复高斯波形。B 的列含每个源的导向共轭、有效阵元掩膜和注入功率平方根。令 X′=X+SBᵀ。用时间分块计算 C=XᵀX*/T、U=XᵀS*/T、Q=SᵀS*/T。若 D=U+BQ/2，则

    C′ = C + BDᴴ + DBᴴ

保留 Q 的非对角元素，故包括五个源之间的瞬时相关。主程序直接算任意导向行 a 的增量 2 Re[(aB)(aD)ᴴ] 并去掉物理自项。计算跨象限时，从整站功率中减去四个象限各自的功率，再乘全有效有序交叉对数与跨象限对数之比。南天同时在太阳方向计算全基线 C′ 的去自项波束，重新估计非负尺度，各方法扣除自身的太阳单位图。示例审计用等效的四组符号系数显式生成完整跨象限矩阵。这与主程序的计算组织不同。

## 输出

- [catalog.json](results/catalog.json) 存固定种子、源文件与结果摘要、时间、掩膜中心、输入尺寸和各帧 S。每站校准和时间约定沿用先前的天空验证。主程序见 [catalog_study.py](catalog_study.py)，电压更新及峰值选择见 [peak_search.py](peak_search.py)。
- `catalog_summary.csv` 有 90 行。分组键为 `snapshot,weight,score,k`。主预算 k=5。新源恢复率 `rate=recovered/eligible`，复核名额利用率 `new_fraction=recovered/candidates`。每一行满足 `candidates=recovered+coincident+recurrent+other`。后三类依次代表匹配原峰重合的注入、未匹配注入却重现同一算法原前 k 峰、其余候选。
- `catalog_levels.csv` 按场内 S 倍数分层。每个场景五档同时存在。`catalog_paired.csv` 的 `reference` 是对照方法。gain 和 loss 为新增与损失数，delta、lo、hi 是恢复率差及其配对重采样分位数，百分数需乘 100。
- `catalog_truth.csv` 有 9600 行，每个注入方向对应六种处理。rank=0 表示未进前十。offset 为命中者球面角距，单位度。`catalog_peaks.csv` 有 19500 行，scene=−1 为未注入图，0 至 63 为多源场景。source=−1 表示没匹配到注入，baseline_rank=0 表示未重合于该处理原前十之一。height、median、mad 为图上原始单位，value 为实际排名分数。
- `catalog_example.npz` 是按协议选定的 AAVS2 场景。位置存为本地东、北方向余弦。图像只存有效域，idx 可将场恢复到完整网格。横轴东向右，若需东向左应同时翻转图像与标记。peak_ix 索引一维有效点列表 lm，非原 256² 扁平索引。

```python
import numpy as np
with np.load("experiments/catalog_search/results/catalog_example.npz") as data:
    # w=0 全基线，1 跨象限。s=0 高度，1 减中位数，2 标准化。
    w, s = 0, 2
    image = np.full(256**2, np.nan)
    image[data["idx"]] = data["image"][w]
    image = image.reshape(256, 256)
    top = data["lm"][data["peak_ix"][w, s, :5]]
    actual = data["source"]
    levels = data["levels"]
```
