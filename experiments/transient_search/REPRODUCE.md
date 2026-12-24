# 复算时间差分与候选负担

> [本轮实验数据与图版的恢复步骤](../../RESULTS.md#cuda-20261224)。文中的结果文件路径对应 `EPIC-results-bf9332a.zip`，恢复后可在本地查看。

从 EPIC 仓库根目录执行。盲搜初选参照 [research/ascend-910c-power 的 42ecc65](https://github.com/Zvezda117/EPIC/tree/42ecc65/experiments/ascend_candidates)。本机用 Python 3.12、NumPy 2.4.4、SciPy、Astropy、Matplotlib、Noto Sans CJK JP。全程 CPU。南北天的公用读取模块会导入 h5py 和 PyTorch。

## 只查验已保存结果

只需要 NumPy。脚本按逐源排名重新统计配对差和五档命中，核对原分支差值、门限校准量和逐幅汇总。

```bash
set -e
export PATH="$(realpath ../epic-data/venv/bin):/home/zhoudj/miniconda3/envs/kt/bin:$PATH"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=""
S=experiments/transient_search
D=$(realpath ../epic-data)
python "$S/audit.py" "$S/results"
```

[图版脚本](plate.py) 只读 CSV，按场景重算时效差值区间并输出 `lag_paired.csv`、`transients.pdf`、`transients.png`。不需要电压或昇腾安装包。

```bash
O=$(mktemp -d "$D/transient-check.XXXXXXXX")
cp "$S"/results/*.csv "$O/"
python "$S/plate.py" "$O"
```

## 从候选位置和得分复算

只需将昇腾提交的 [ascend_rank/fit.py](https://github.com/Zvezda117/EPIC/blob/42ecc65/experiments/ascend_rank/fit.py) 和 [ascend_candidates/results](https://github.com/Zvezda117/EPIC/tree/42ecc65/experiments/ascend_candidates/results) 中的 checks.json、summary.csv、levels.csv 按仓库相对路径置于 `$D/ascend24`。本地已有该提交对象时可按下列命令导出。候选复算只会读取其中两份 CSV。生成全套电压场景时才调用八场和十六场拟合。

```bash
A="$D/ascend24"
R="$A/experiments/ascend_candidates/results"
if [ ! -f "$A/experiments/ascend_rank/fit.py" ] || [ ! -f "$R/checks.json" ] || [ ! -f "$R/summary.csv" ] || [ ! -f "$R/levels.csv" ]; then
  mkdir -p "$A"
  git archive 42ecc65 experiments/ascend_rank/fit.py \
    experiments/ascend_candidates/results/{checks.json,summary.csv,levels.csv} | tar -x -C "$A"
fi
cp "$S"/results/*.npz "$O/"
python "$S/score.py" "$O" "$R"
python "$S/audit.py" "$O"
```

[计分程序](score.py) 独立读取四份 NPZ，按球面点积和真位置匹配，构造混合五名并统计。候选的 `static_*` 前缀为本窗，`diff_*` 为本窗减前窗，后接权重和条件编号。`null` 是未注入图，`score` 对应有序分数。候选索引指向各自 NPZ 中的有效方向表 lm，每行十名。八场用相对误差拟合，和 [catalog_search 的八场直接截断](../catalog_search/GAUSSIAN.md) 所用系数不同。

## 从电压重建

- [AAVS2 两个校准窗口](../sky_validation/REPRODUCE.md) 对应 `$D/inputs/aavs2-all-32.npz`、`aavs2-tail.npz` 和 `reference.json`。本机起始戳为 1669783659.85211 Unix 秒，帧宽 32×1.08 µs，前后两窗长 141.696 和 141.41952 ms。
- [LWA1 档案](../lwa_sky/REPRODUCE.md) 放在 `$D/archive-search`。主实验需要 lwa_1800.tbn 与 SSMIF_131031.txt。时效实验另需 lwa_continuous.tbn、lwa_follow.tbn、lwa_3540.tbn。解码后两道各 3125 帧每秒，前后窗为 499.84、500.16 ms。前后窗时间中心相隔 0.5 s。第 120 至 139 秒严格按 UTC 整秒截取，重叠文件只用一次。

```bash
B=$(mktemp -d "$D/transient-run.XXXXXXXX")
python "$S/windows.py" "$D" "$B" --ascend "$A"
python "$S/score.py" "$B" "$R"
python "$S/lags.py" "$D" "$B" --ascend "$A"
python "$S/plate.py" "$B"
python "$S/audit.py" "$B"
```

[时间门控程序](windows.py) 导入 CUDA 分支的 [峰搜索](../catalog_search/peak_search.py)、[物理权重](../power_domain/physical_weights.py)、[天空投影](../sky_validation/sky.py) 和 [北天解码接口](../lwa_sky/north.py)。固定实测电压 X、注入波形 Y 和包含相位与功率的天线响应 B，直接对 Y 的未开启样本置零。每个窗都按完整帧数 N 归一，按时域样本计算 $C=X^T X^*/N$、$U=X^T Y^*/N$、$Q=Y^T Y^*/N$。定义 $D=U+BQ/2$，则含源协方差为 $C+BD^H+DB^H$。实际按已开启的连续尾段求和。各窗波形独立，各占空比嵌套取同一段波形的尾部。AAVS2 在各窗太阳方向重新估计非负功率并扣模板，LWA1 只作亮源掩膜。基线权重按有效有序对数归一，利用厄米矩阵严格上三角和共轭对称性分块投影。逐个条件另外用第一组场景逐样本叠加电压，在每隔 97 个方向上直接用完整复矩阵检查，最大相对 L2 为 9.85×10⁻¹⁶ 以内。

[时效程序](lags.py) 复用原始注入设置，对第 1800 秒本窗、相邻差分的两种权重逐项核对前五名的像素序号。它以 20 秒无注入资料拟定各模式门限。先截到五名，再保留分数大于门限的峰。门限测的是候选数量，不对单峰分数作正态分布假设。

本机四线程运行 windows.py 用时 213.67 秒、峰值常驻内存 2.34 GiB，lags.py 用时 67.07 秒、峰值 3.11 GiB。这些是离线实验的执行成本。

## 数据一致性与统计口径

本机 LWA1 原始文件和站表与昇腾记录的 SHA-256 相同。AAVS2 派生 NPZ 的 SHA-256 不同，本机首尾两窗分别为 `60c4a744fa88edfe26b9fd1395b466384d29ce2fe6e87f614f7c6a096c63c24e` 和 `bddeddd7b1fcb1a4e0897cfa4908e667c3b7827a4b6e585ae42328301be91f4d`。程序接受本地或原提交的两组文件摘要，核对阵元坐标、频率表、有效阵元、帧数和各自强度标尺。相较原提交，三道 AAVS2 的 S 相对差均小于 2×10⁻¹³，LWA1 相对差约 6.0×10⁻⁸。复核结论针对明列的统计项（`results/replay.csv`）。

- `summary.csv` 的 gate=0 代表本窗全亮、前窗无源。1、2、3 代表本窗亮 25%、50%、75% 且前窗无源。4、5、6、7 代表本窗全亮、前窗亮 25% 至 100%。ref 和 test 为标称比例，实际帧数按最接近整数取值。hits 为有效匹配，all_hits 含原峰重合，recurrent 是未匹配且重现未注入前五者，属于 unmatched 的子集。
- `levels.csv` 依开启后的功率分层。ranks.csv 的 0 代表未入榜，混合名单只存前五。paired.csv 的增减均相对 reference 与 reference_gate，delta、lo、hi 是比例。all 行在各背景内分别抽取 64 幅场景，再用各组计数之和除以分母之和。
- `scale.csv` 的 mad_over_S 是典型环离散度相对于 S 的比例，fifth_score 为未注入图第五名分数。二者的乘积用于描述典型尺度，真实选峰仍逐峰计算。
- `lags.csv` 的 lag_s 为两窗中心间隔，reference=0 表示本窗。flagged 为五名中超过门限的个数，flag_hits 只统计有效注入，flag_unmatched 为其中完全没匹配注入的个数。null_slots 是同方法未注入的单张测试图上超过门限的名额数。场景级结果见 lag_scenes.csv。lag_paired.csv 对同一批场景配对抽样。
