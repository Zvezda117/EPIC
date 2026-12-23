# 复算候选、图版与时间记录

[实验结果](README.md) · [主协议](PROTOCOL.md) · [补充协议](TRIGGER.md) · [事后探索](SPARSE.md) · [参考文件摘要](results/checks.json)

从仓库根目录使用 Bash。本机为 Linux AArch64，Python 3.12.9、NumPy 1.26.4、SciPy 1.15.3、Astropy 7.0.2、Matplotlib 3.10.9。原始数据准备与公用依赖见[三站输入记录](../ascend_power/REPRODUCE.md)。全程在 CPU 运行，不调用设备运行时。所有脚本使用同一工作树的配套函数。按如下方式导出变量，已有相应 Python 环境时可略过 PYTHONPATH。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="/tmp/epic-1223/lib${PYTHONPATH:+:$PYTHONPATH}"
X=experiments/ascend_candidates
BASE="$HOME/EPIC_Ascend/power-910c-1223"
FONT="$BASE/fonts/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
R="$X/results"
```

## 1　只用候选文件复算

按[下载与恢复](../../RESULTS.md)将 910C 结果包中的候选文件还原到 `$R`，也可把 `R` 指向解包后的目录。第一步仅需 NumPy，核验五份 NPZ 的 SHA-256 后重建七张表。稀疏试验另需 SciPy。重画图版时替换为本地可用的中文字体路径。

```bash
O=$(mktemp -d)
python "$X/metrics.py" "$R" "$O"
cp "$R"/{A16,A12,A31,LWA1,EDA23,sparse,example}.npz "$O/"
python "$X/sparse.py" "$O"
for f in summary truth paired levels trigger costs transitions sparse; do
    cmp "$R/$f.csv" "$O/$f.csv"
done
python "$X/plate.py" "$O" --font "$FONT"
python tests/test_ascend_candidates.py -v
```

本机已在新目录复算，八张表和 PDF、PNG 均与原件逐字节一致。十项单测包含球面匹配、候选池约束、分差触发、整幅重采样、常量环残差、显式电场功率与候选投影等价性，以及各组证据表的边界关系。数据表测试取仓库内的 `results` 路径，缺少相应汇总表时跳过对应测试。缺少 Astropy 时跳过物理投影测试。

## 2　重新生成含源图

主协议摘要为 `4f3858c6a0d3f6aa447c69be318ac74acdd4fb8610ea3c11312874b2b58d98ac`。程序逐一检查两份 AAVS2 电压、EDA2 快照、LWA1 录波和站表的摘要。另由 `inputs/reference.json` 读取 AAVS2 起始时刻，本次为 1669783659.85211 Unix 秒。输入摘要对应本次派生文件，重打包引起字节变化时应先核对数组和校准信息。以下命令将约 446 MiB 的中间图写入全新目录，保留原始实验。

```bash
D=$(mktemp -d)
for item in inputs lwa eda23.npz; do
    ln -s "$BASE/$item" "$D/$item"
done
echo "61ece09752a4f4a4fdca599fc4150dfb661d0af170c31d9f33e0e6a7c430f3c1  $D/inputs/reference.json" | sha256sum -c -
O="$D/results"
python "$X/scenes.py" "$D"
python "$X/search.py" "$D" "$O"
python "$X/metrics.py" "$O" "$O"
python "$X/latency.py" "$D" "$O"
python "$X/sparse.py" "$O" --root "$D"
python "$X/plate.py" "$O" --root "$D" --font "$FONT"
```

已有五份中间图时，将 `D` 指向其父目录，令 `O=$(mktemp -d)`，从 search.py 开始。场景生成约 269 秒。重新计时会改变候选文件中的时间字段及其摘要，比较时先查排名与命中，再独立看计时分布。

每个背景首幅带源图另用逐样本电压叠加再相关，EDA2 另用逐源外积。按四套权重分别在每隔 97 个方向上比较投影，最大相对 L2 为 1.18×10⁻¹⁵ 以内。全部低秩候选中心复算与全图对应像素的最大绝对差除以该图最大绝对值不超过 7.51×10⁻¹⁵。相关回放的 32 个独立计时及数值检查见 [latency.csv](results/latency.csv)。

## 3　核查单一决策

- 五份小型 NPZ 的 `src[64,5,2]` 为真位置方向余弦，`levels[64,5]` 以各背景的 S 为单位。模式前缀 `static` 对应本窗，`diff` 对应本窗减前窗。EDA23 无差分。
- 各模式的 `ix[4,65,10]` 存掩膜后方向表的下标，`lm` 多一维存两个方向余弦。权重顺序是等权、全秩 5λ、八场、十六场。第 0 行为未注入对照，其后第 j+1 行是场景 j 的前十名。大型中间文件 `images` 还在未注入图和第一幅含源图之间保留前窗位置，因此场景 j 取 j+2。
- `scores` 末维依次是初选、中心复核、中心加环复核分数。仅低秩路径计算复核分数。取原始前 2k，对指定分数做稳定降序并截到 k，即得到该幅图的名单。`usec` 和 `union` 末维按二选一、十选五记录中心复核微秒和完整复核方向并集大小。
- [truth.csv（结果包）](../../RESULTS.md) 逐源列出是否可评价、强度与每种方法的最终名次。0 为未命中。空格表示无此模式。[summary.csv](results/summary.csv) 中 `hits` 与 `ceiling` 使用共同可评价子集，`all_hits` 保留重合源。`unmatched` 包括所有未匹配注入源的名额，`recurrent` 是其中还匹配同方法无注入榜单的名额。`exact_set` 和 `exact_set_in_pool` 以整幅图计数。
- [paired.csv](results/paired.csv) 按图为单位成对抽样。差值和区间单位均为比例，乘 100 得百分点。与等权的额外对照为事后分析。[sparse.csv](results/sparse.csv) 中 `points` 与 `ring_points` 分别累计 64 幅稀疏与完整复核方向数，`median_centers` 为含中心的稀疏方向数中位数。

- [transitions.csv](results/transitions.csv) 按源统计初选排名从本窗到差分的变化。两列 static 和 diff 使用 0 表示十名外，1 表示第六至十名，2 表示前五名。每个背景、每种方法均列出全部九格，只统计共同可评价源。
