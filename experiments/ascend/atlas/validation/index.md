# NPU 1 逐像素验证图册

[按页阅读全部 439 页图册](books/index.md) · [原册与阅读卷页码表](books/pages.csv)

本目录的七张审查图分别覆盖一个实验组。完整数据目录包含各组的 PNG 图页、可打印 PDF、全部 NPZ 数组、逐文件 SHA-256 与目录页。固定 CUDA 输入基准已在 `Ascend910_9362` 的逻辑设备 1 上重放全部 1000 帧、128 个频点、每频点 4096 个方向像素与四个产品。历史 CUDA 运行仅留下采样误差与时延汇总；历史设备逐像素输出无法从仓库恢复。因此固定基准的参考图来自当前独立 NumPy 复数协方差投影。两端相同的抽样位置还使用原 CUDA 测试中的 FP64 电场直算函数核对。

完整数据包中的离线入口为 `validation/index.html` · [覆盖清单](coverage.json) · [全部文件校验值](data-checksums.sha256)

| 实验 | 可审查的全量结果 | Git 精选图 |
|---|---|---|
| 固定 CUDA 基准 | 128 个频道的 NPU/CPU complex128/CPU complex64 四产品、两类差图、16×16 三种复协方差的实部与虚部。0、127 频道还保存原测试指定的 16 个采样像素及直接电场解。完整 NumPy 固定输入位于 `inputs/upstream-fixed-fixture.npz` | [频道 0](cuda-fixed.png) |
| 9178 弱源 | 实测 ITRF 阵型、合成电压，T=16/128；每个后端和视场均保留正负注入、背景、单边差、对称恢复、FP64 源响应与误差。含单站纯自项边界。绝对极化泄漏和定位均可从全图复核 | [远离轴 MOFF](weak-9178.png) |
| 阵型与波长 | 所有 23 个准入的后端×阵型×频率配置，包括 10°、25° 视场掩码和全 FFT 面；每个像素的物理 PSF 参考、四产品、总强度 I 与偏差。高频保留米制几何时，铺开和随机子阵的两种 MOFF 均触及边界；这四项只有拒绝记录 | [铺开子阵、保持 D/λ](layout.png) |
| RF 轴与尾块 | 六个不等间隔频率；每种后端在降序轴按 7+7+5 帧积分，也在反序轴一次积分 19 帧。36 套完整设备与参考图，另列对齐后的两种积分差图及完整复协方差。数值轴及真实 Hz 均在文件内 | [尾块与反序差图](rf-axis.png) |
| 解析点源 | 五天线、已知方向、已知复极化；三种后端与闭式点源波束逐像素对照。峰位在 `[y,x]=[7,10]`，峰上四产品为 `[20,20,0,-20]` | [MOFF 点源](point.png) |
| 自项边界 | 单站功率全消；交错馈源场景中 XX/YY 消失而跨站 XY 保留，同时记录成像前的协方差。在网格外的物理天线按入口约定拒绝，并记明原因 | [保留的跨站复 XY](self.png) |
| 原始 CUDA GCF | 源码抽取上游回归的 C++ 直接 DFT，在 CPU 编译运行；保存原始排列与尺度、统一到居中坐标的参考、NPU 1 原生 ASDSIP MOFF、独立 NumPy 结果及全量差值，分别含/去自项 | [去自项对照](gcf-cuda.png) |

每份常规 NPZ 的 `device`、`reference`、`difference` 为 `[m,l,产品]`，其中 `difference = device − reference`。`products` 给出 XX、YY、Re(XY*)、Im(XY*)，`axis_l` 与 `axis_m` 为方向余弦，`valid` 划定各实验的科学比较区域。保留网格所有像素，掩码外显示灰色。原生 CUDA 排列另存，阵型的 10° 与 25° 掩码分别保存。图中每一行的信号图共享颜色范围，差图使用以零为中心的色标。PDF 每册最多 16 页，HTML 链接到每张无损 PNG 及对应数组。

全 CUDA 固定基准 NPU 对 FP64 参考的最大绝对误差为 `4.35234e-6`，逐频道峰值归一化误差最大 `2.88940e-7`。CPU complex64 相对 complex128 的最大绝对差为 `9.38543e-6`。降序尾块与反序单块在四个产品中的最大绝对差为 `2.30968e-6`。9178 与阵型组同时包含模型差异；例如较远离轴 9178 点源的 MOFF 通量偏差接近 +25%，不能以同响应算法的浮点误差解释。物理坐标缩放、时间窗与门槛详见各实验组的 summary.json。

## 重建

在实验分支仓库根目录运行下列命令。数值计算需要同系列 NPU、torch_npu、CANN/ASDSIP、NumPy、SciPy 及 C++ 编译器。9178 几何准备使用 Astropy 与 PyYAML。制图使用 Pillow 和 Matplotlib。将公共 AAVS2 坐标文件放入当前目录；其公开 MD5 为 `f31ba56129ad3706e59b9b7f8a6076a2`。[AAVS2 公开数据](https://zenodo.org/records/10039078)

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
source ~/Ascend/nnal/asdsip/set_env.sh
export LD_LIBRARY_PATH="/opt/buildtools/python-3.12.9/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=2
out=validation-rebuild
mkdir -p "$out/weak-9178" "$out/layout"
python experiments/ascend/atlas/validation_cases.py "$out" --device npu:1
python experiments/ascend/atlas/validation_edges.py "$out" --device npu:1
python experiments/ascend/weak_source_9178.py prepare "$out/inputs/9178-geometry.npz"
python experiments/ascend/weak_source_9178.py measure "$out/inputs/9178-geometry.npz" \
  --device npu:1 --atlas-dir "$out" > "$out/weak-9178/summary.json"
python experiments/ascend/layout_wavelength.py antenna_locations_aavs2.txt \
  --device npu:1 --atlas-dir "$out" > "$out/layout/summary.json"
python experiments/ascend/atlas/render_validation.py "$out" "$out-review"
```

原始归档的文件完整性可在完整数据目录执行 `sha256sum -c SHA256SUMS` 核验。跨环境重建时，PDF 元数据、压缩及浮点库版本可以改变文件散列；数值检查以各测试阈值及数组为准。
