# 昇腾 910C 上的 EPIC 与 FX 离线成像实验

后续全量实测已扩展到 AAVS2 全 32 道、TART 全记录、ATA 的 1,024 个频道和 RDV70 六站，含逐像素差图、可见度和计时。下文保留首轮结果与复现命令。[最新完整对照](atlas/README.md)

2026-12-01。代码起点为 `lband/dual-rtx4090-fx-moff-repair@c5a1bc5`。审计的公开基线有离线 CUDA MOFF 和后续的 CUDA/cuBLAS FX，未找到可运行的昇腾双后端或相应的设备验收。本分支在同一份逐天线电压上实现了可独立运行的昇腾 EPIC/MOFF 和三维 FX。AAVS2 的真实电压提供了最完整的验收链：同一积分有原始电压、发布方 UVFITS、阵元坐标和增益解，因此既能测实现误差，也能量化两种成像响应在天空上的差别。[AAVS2 复现与归属](AAVS2.md)

**实测决定**：在已测 64² 单频道的配对基准中，三维 FX 用时最短，且按本轮相对理想三维图的 XX 场误差 5% 门槛通过全部留出项。该门槛检验成像模型近似；RDV70 的外部绝对相位另行验收。EPIC 的权重匹配与去自项数值已在设备上验证，但其天顶附近和全天视场的图像误差相差很大。浓缩到一条可以验证的研究结论：**相同电压、频率、阵元数和网格尺寸，还不足以保证两条路径在指定视场内等价；实际孔径照明、阵型和天空方向都进入误差判定。**

## 1. 已实现的范围

- EPIC 对复电压按天线孔径足迹累加，执行二维空间 FFT，再生成并积分 XX、YY、Re(XY)、Im(XY)。可选上游球面长椭球函数 GCF、有限支持、过采样和功率校正，亦可复现双线性基线。支持 CANN SiP 原生 C2C 和张量蝶形。非共面阵列的高度项在精确 FX 方向响应中建模。
- FX 先在设备以实数 FP32 GEMM 求复协方差，再以三维逐方向算子合成脏图。另有匹配 MOFF 足迹的 FX 作为诊断，还有供 VLBI 使用的纯相关入口。两个后端都能单独从文件运行。CPU 以复 FP64 逐样本电场直接求和提供参考。
- 文件契约为已对齐且具共同有效时间窗的 `voltage[T,C,N,2]`、`enu_m[N,3]` 和显式 `freq_hz[C]`。频道可不等距、倒序。已知坏接收机在输入端置零。方向余弦轴、有效天区、极化顺序、频率及去自项状态随图保存。长电压可用 `.npy` 内存映射及独立几何文件。台站解包、F-engine、时钟/星历处理与增益应用由各数据适配器承担。[成像](../../src/ascend/dual_imager.py) · [单独相关](../../src/ascend/correlate.py) · [原 EPIC 约定](../../src/ascend/EPIC_APERTURE.md)

## 2. 公开观测与外部基准

| 数据与范围 | 比较对象 | 结果与解释 |
|---|---|---|
| AAVS2，159.375 MHz，256 路双线极化，整个发布积分 | 同一批 4,100 个细频谱，0.141696 s。按发布方正权重基线和 WW 相位转换，比较设备相关与 UVFITS | 112,346 个有效交叉基线极化积。XX、YY、XY、YX 的复相对 L2 分别为 5.21、5.07、5.18、5.33 × 10⁻⁸。省略 WW 时约为 0.48–0.49。自动检查另覆盖 91 条 XX 基线的 32 个频道。[相关对照](results/aavs2-external-npu.json) · [全频轴检查](results/aavs2-external-cpu.json) |
| 同一 AAVS2 积分形成 64² 脏图，扣除物理自项，3,207 个地平线内像素 | 从外部 UVFITS 分别按理想三维方向响应及相同双线性孔径成图，坏天线掩码逐手匹配 | FX 四平面相对 L2 最大 1.61×10⁻⁷。MOFF 对匹配孔径最大 2.48×10⁻⁷。MOFF 对理想 FX 的 XX、YY、ReXY、ImXY 全天误差为 19.62%、19.71%、62.58%、60.43%，天顶 10° 内为 4.44%、4.41%、2.94%、3.47%。[逐平面结果](results/aavs2-external-dirty-images.json) |
| 同一 AAVS2 太阳观测，发布方在细频道 32 的增益应用到频道 17 | 比较实际 HDF5 积分时刻的太阳星历、全天脏图盲搜的最大像素及设备 FX 协方差的连续波束峰 | XX/YY 连续峰角距从同阵元、未定标时的 0.20489°/0.18538° 降至 0.00497°/0.00765°。两种设备图的原生像素角距均为 0.80770°。八个子积分的峰位 RMS 波动为 0.01522°/0.01426°。这次同一校准源的频间迁移验证了约定与增益应用，绝对定位和通量精度仍需独立天体检验。[设备对照](results/aavs2-solar-device.json) |
| TART Ghana，1575.420 MHz，24 路单手真实电压 | 64 个 1,024 样取样窗，共 4.004 ms。基带 FFT 与直接 DFT 对同一组位采样核对，同版本间相同电压逐图回归 | 同上次 910C 存档输入 SHA-256 相同，三维 FX、匹配 FX 和相关矩阵逐元素相同，MOFF 相对峰值最大差约 2.23×10⁻⁷。邻近时刻的公开文件仅提供几何，未将它当作同窗可见度。Y 槽未观测。[准备与原始链接](prepare_tart.py) · [旧产物回放](results/tart-previous-replay.json) |
| ATA Psyche，接收中心 8.417525 GHz，2 天线 × 2 手，16.384 s | 四份 SigMF 原始切片。整窗分段由 1a X 跟踪载波偏移（+16.0→+15.5 kHz），使用 JPL Horizons 几何消条纹。另取 2.048 s、帧 [125,381)，固定 +16 kHz，以同窗未跟踪电压、CPU 直接单频 DFT 对照设备相关 | 载波 XX 相干系数 0.855，偏离载波 12.5 kHz 时为 0.029。设备四手相关与独立 CPU 最大相对差 1.13×10⁻⁷。一个基线可做相干检查，无法据此唯一定位。[原始数据](https://zenodo.org/records/10003647) · [星历与相干](results/ata_psyche.json) · [设备相关](results/rdv_ata_device.json) |
| RDV70，真实同一扫描、同站对的 S/X 波段（RR） | 读 Mark4 采样、台站时钟、公开时延多项式与 DiFX SWIN。CPU 为两段 2 s、三站 KK/NY/ON 检查闭合；设备为首窗选定细道 2.23599/8.40899 GHz 各积分 500,000 谱 | 设备对 CPU 复相关相对差最大 2.85×10⁻⁷。CPU 首窗 KK–NY 的 32 道对外部谱相似度 S/X 为 0.9981/0.9756，汇总相位偏差 +3.81°/+15.57°。X 未通过 5° 门槛。保持假设的 4 µs 历元偏移至第二窗，X 从 +16.76° 降至 +2.32°。逐道和闭合残差尚在，源代码未确证该偏移。[公开数据](https://ftp.mpifr-bonn.mpg.de/vlbiarchive/DiFX_testdata/rdv70.tar) · [复谱](results/rdv70_sx.json) · [闭合与留出窗](results/rdv70_closure.json) |

AAVS2 的参考文件有两个可复现的元数据细节。上游请求每积分 4,096 谱，但以每 25 谱为一批检查停止条件，首批完整积分实际为 4,100 谱。UVFITS 时间由截整到秒的起始时刻生成，频道标签间隔为 24.41406 kHz，1.08 µs 电压采样实得细道间隔为 28.935185 kHz。本实验核对两套轴及旋相所用的标签，主外部对照选用共同的中心频率。跳过这些步骤会使参考本身引入可见的相位差。[站端脚本、出处与重跑说明](AAVS2.md)

![AAVS2 实机太阳脏图和连续波束峰的相对位置](results/aavs2-solar.png)

## 3. 高频上限来自哪里

1. **旧离线格式的整数上限。** `aiyuan/offline@93aab8c` 的低频路径用 25 kHz 频道，本身已有低频离线先例。后继分支的主机缩放、设备 GCF 等表达式先在有符号 32 位整数域完成乘法，才转浮点。85899 × 25000 = 2147475000 Hz 为最后一个安全中心。85900 × 25000 = 2147500000 Hz，超过 INT32_MAX=2147483647。读取器在整块末频道越线时主动拒绝。旧通道也无法精确表示 1575.420 MHz 等非整倍数。此分支给昇腾两个后端使用显式 FP64 频率表，保留历史 CUDA 入口的保护。[旧读取器](../../src/python/offline_io.py) · [旧 GCF](../../src/ex/cu_helpers.cuh) · [低频分支](https://github.com/Zvezda117/EPIC/tree/93aab8c88a756e0c0a3c145ff9e8980611e4d400)
2. **频率表示与设备运算。** 同一 910C 正常入口一次读取 159.375 MHz 至 8.417525 GHz 的六个倒序、不等距频道，含边界两侧。19 帧按 7+7+5 处理，与倒序翻转后单块 19 帧的输出对齐。三条路径对各自 FP64 参考的最大峰值缩放误差 2.13×10⁻⁶。这里用的是合成电压；上表另列实测的 GHz 天线电压。[六道测试](results/rf-axis.json)
3. **固定网格的物理上限。** 在同一 AAVS2 测绘坐标上，各取 8 台紧凑、铺开和随机子阵，合成同一个离轴点源。64²、1λ 格距下，保留米制几何从 159.375 升至 1575.420 MHz，紧凑阵仍可入网，另两阵的最大基线达 198.95λ、173.20λ，孔径超界。按频率比缩短阵元位置以保持 D/λ，双线性 MOFF 的 10°/25° PSF 误差与原阵重合至 1.81×10⁻¹⁶。但固定有效面积 25 m² 的 EPIC GCF 在铺开阵的 25° 场误差从 50.52% 升至 69.34%。固定 D/λ 未同时固定物理孔径的电尺寸和离散采样。18 个 FX 组合均恢复正确峰位，最大场相对 L2 为 7.57×10⁻⁸。[阵元、掩码、各组 PSF 与误差](results/aavs2-layout-wavelength-npu1.json)
4. **真实相位模型的精度。** 固定时延误差的旋相为 2πνδτ。RDV70 是同阵同窗两带的实际反例：设备已通过频率与算术检查，外部 X 波段相位仍超出容差。S/X 观测仅有有限台站、时间窗和发布的积分中心，本轮未给出通用的最高工作频率。[DiFX 对照](results/rdv70_sx.json)

历史 LWA `virtransit` 原始 NPZ 未随公开仓库发布，本次也未在可访问的本地及共享目录找到。替代回归使用两条既有基准。其一，从上游 MOFF GPU 测试取未经改写的 C++ 直接 DFT 参考函数，在 CPU 编译，使用相同足迹核对归一化和去自项，最大相对峰值差 3.41×10⁻¹²。其二，按原 CUDA 脚本的固定种子生成 1,000×128×16×2 全电压，对相同 2 个频道和 16 个抽样方向比较 910C FX 与历史直接算子，最大相对峰值差 1.57×10⁻⁷。历史文件保存抽样误差统计，缺少逐像素 CUDA 输出，因此未做 NVIDIA 与昇腾的逐位或计时比较。[原 GCF 与 C++ 检查](../../src/ascend/EPIC_APERTURE.md) · [CUDA 同样本回归](results/cuda-fx-replay-npu1.json)

在 9178 测绘几何上另以合成电压注入 1% 功率的弱源，使用已知缺手映射。以 5% 为全场 PSF/通量等组合要求，FX 在 6 组中全部达标，原 GCF 的 MOFF 在 6 组中全部超阈。配对正负注入隔离出已知源响应，同一份噪声下的单边差另存。这组数据支持误差归因，独立真实弱源检出率尚未测量。[9178 各视场结果](results/9178-weak-source-npu1.json)

## 4. 设备性能与有针对性的优化

CPU 容器准备数据，NPU 节点执行 `torch_npu 2.8.0.post4`、PyTorch 2.8.0、CANN/SiP 9.1.0。设备识别为 `Ascend910_9362`，分别在逻辑设备 0 和 1 执行，未把同一卡的两个芯片当两块独立卡。FX 在 CPU 以 FP64 计算几何和相位；原 EPIC GCF 则保留上游 FP32 坐标、整数分米采样与纹理插值约定。FP32 张量在设备运行，HF32 矩阵乘关闭。同步驻留耗时从输入和权重已上设备起算，包含本次相关/成像与同步。独立进程计时另计读盘、初始化、几何构建、传输和落盘。

| 全阵，64²，单频道，扣除自项 | 原 EPIC GCF + 缓存蝶形 P50/P95 (ms) | 原 EPIC GCF + SiP P50/P95 (ms) | 三维 FX P50/P95 (ms) |
|---|---:|---:|---:|
| TART，24 台，8 帧 | 3.515 / 3.566 | 2.534 / 2.568 | 0.862 / 0.911 |
| TART，24 台，64 帧 | 14.534 / 14.556 | 13.027 / 13.076 | 0.912 / 0.983 |
| AAVS2，256 台，8 帧 | 3.522 / 3.669 | 2.688 / 2.781 | 0.987 / 1.016 |
| AAVS2，256 台，64 帧 | 6.310 / 6.329 | 4.789 / 4.855 | 1.005 / 1.029 |

各形状用三个新进程，每进程每方法预热 5 次、计时 30 次，步内随机交错顺序。表为每进程 P50/P95 再取三者中位数。阵元减少可能改变驻留、补齐后的张量形状和硬件调度，不能用不同行的耗时推断随阵元数单调变化。独立的单进程 20 对 FFT 消融中，TART 的 MOFF 从 3.223 ms 降至 2.477 ms。[基准脚本](benchmark.py) · [逐次计时](results/) · [双 FFT 消融](results/tart-epic-fft-ablation.json)

**按 CANN 采样结果修改网格化。** TART 24 台、8 帧时，原路径先为全部 4,096 个孔径格 gather 电压。CANN 记录两次设备 GatherV3 合计 1,461 µs，占该次 MOFF 任务时间之和的 73.6%。新增 `--compact-grid`，逐频道只为非空行 gather 和处理同格碰撞，再将结果写回原尺寸 FFT 网格。该改动保留天线权重、方向响应、精度和 FFT 分辨率。使用同一原生 SiP FFT、同一逻辑设备，预热 5 次、交替 20 对，四种工作量的四平面输出均逐元素相等。[CANN 内核清单](results/tart-cann-kernels-npu1.json) · [压缩实现](../../src/ascend/compact_grid.py) · [逐次消融](results/full-array-compact-grid-npu1.json)

| 阵列、时间长度 | 非空行 / 总格 | 密集 → 压缩 P50 (ms) | MOFF 内部加速 |
|---|---:|---:|---:|
| TART，8 帧 | 96 / 4,096 | 2.474 → 1.266 | 1.95× |
| TART，64 帧 | 96 / 4,096 | 13.003 → 1.602 | 8.12× |
| AAVS2，8 帧 | 938 / 4,096 | 2.670 → 1.657 | 1.61× |
| AAVS2，64 帧 | 938 / 4,096 | 4.761 → 2.383 | 2.00× |

随后用压缩入口在设备 0 回放 AAVS2 全部 4,100 帧。原始和压缩路径的 MOFF、三维 FX、匹配 FX、复协方差及孔径校正均逐元素相同。[全积分逐数组对照](results/aavs2-compact-equivalence.json)

TART 8 帧的专门复测中，压缩前后 GatherV3 累计从 1460.512 µs 降至 17.740 µs，新增的两次 ScatterUpdate 合计 22.420 µs，设备任务时间之和从 1995.239 降至 658.387 µs。[改动前后 CANN 跟踪](results/tart-compact-grid-cann-npu1.json)

FX 采样中确有 24 次 AI_CORE MatMulV2，另有设备侧 AI_CPU ViewCopy。单独的原生 FFT 也记录了设备任务。这些设备任务耗时之和用于归因，墙钟数值见上表。在共享设备上各取一轮全新进程、使用原始 GCF/SiP，TART 文件到图像耗时 MOFF 7.91 s、FX 8.24 s；AAVS2 全积分相应为 9.07 s、8.08 s。后者每秒墙钟处理约 0.0156/0.0175 秒所选细道的观测。输入已信道化，一次冷启动受文件缓存与初始化影响。当前数据不足以声称全带宽实时、板卡能效或相对 CUDA 的速度。[TART 冷路径](results/tart-cli.json) · [AAVS2 冷路径](results/aavs2-cli.json)

## 5. 既有工作、留出检验与研究取舍

Morales 已推导 MOFF 的填充率和计算量边界，Thyagarajan 等已针对非规则阵比较 MOFF/FX、自项和离散孔径。BEST-2 已在同一次观测中并行比较空间 FFT 与 FX，Thyagarajan 的分层架构分析已给出多类后端成本交叉区。GPU EPIC、VGrid/XGrid 和 BLINK 已经实现电压或可见度成像并评估特定硬件。由此，双后端、矩阵相关、网格 FFT、以及存在最优架构交叉区，都有直接先例。[Morales](https://arxiv.org/abs/0812.3669) · [EPIC 原理及验证](https://arxiv.org/abs/1510.08318) · [BEST-2](https://arxiv.org/abs/1401.6753) · [分层架构成本](https://doi.org/10.1017/pasa.2024.121) · [GPU EPIC](https://arxiv.org/abs/1904.11422) · [VGrid/XGrid](https://arxiv.org/abs/2301.09662) · [BLINK](https://doi.org/10.1017/pasa.2025.10043)

另外两个近邻限制了主张的范围。Romein 用张量核心加速射电 X 阶段，已有明确的矩阵相关先例；Ye 等与 Arras 等已在可见度 gridding / w-gridding 中根据误差容差选核与过采样参数。Sokolowski 等也对过真实仪器的 GPU 脏图与 MIRIAD/CASA。这里可以检验的差异位于电场孔径提前叠加及其自项如何改变实际视场，以及在同一批电压上如何用观测方的独立相关产物给该差异定量。[张量核心相关](https://doi.org/10.1051/0004-6361/202141896) · [least-misfit 网格核](https://doi.org/10.1093/mnras/stz2970) · [w-gridding](https://doi.org/10.1051/0004-6361/202039723) · [GPU 脏图外部对照](https://doi.org/10.1017/pasa.2024.46)

本项目检验的增量设想是：在计算前利用天线实际足迹拟合图像误差，把误差与设备成本合并后，能否获得优于固定后端或仅按设备时间选择的决策。只用 TART 训练，在查看 AAVS2 配对时间和质量之前冻结选择。训练与测试使用相同的双线性模型。留出集为同一 AAVS2 观测的 8/256 台、8/64 帧、10°/90° 圆形视场组合，共 8 项；两个视场不改变 FFT 计算面积。判断指标为 XX 相对理想三维图的 L2 ≤5%，性能损失为所选耗时除以该项最快合格后端耗时。以上是本次实验操作顺序，未做第三方预注册时间戳。冻结文件 SHA-256 为 `87808b8930c53222240e70aaa89bcd5fc5e76d5341a800d103dec20a3348373b`。这些组合共享一个站、一份快照，不能当作八个独立阵列。[冻结预测](results/aavs2-frozen.json) · [打分代码](select_backend.py)

| 事先确定的规则 | 选择超阈后端 | 合格项的 P95 驻留耗时比 |
|---|---:|---:|
| 始终 FX | 0 / 8 | 1.00 |
| 始终 MOFF | 4 / 8 | 13.63 |
| 本实验的简化操作数模型 | 3 / 8 | 5.79 |
| 只用设备时间 | 0 / 8 | 1.00 |
| 廉价几何近似 + 时间 / 实际足迹 + 时间 | 各 0 / 8 | 均为 1.00 |

**撤回本轮“足迹选择器有新增优势”的论断。** 合格项的热运行损失与始终 FX 相同。计入本实现无条件构造方向响应的首次开销后，足迹规则该指标的 P95 达 205.56 倍；此处只计量昂贵方向响应的增量准备成本，其他规则的实现开销未逐项测全。优化后的 GCF/SiP 路径另作消融，未用它事后重算或替换这一冻结结果。简化操作数模型也未涵盖已发表架构模型的全部因素。[全部留出结果](results/aavs2-heldout.json)

**可保留的贡献。** 给出有公开电压、独立复能见度、实际波束方向及设备内核证据的昇腾双后端，并在相同输入上把算术误差、方向响应误差和台站相位误差分别测出。由设备 trace 定位后实现的稀疏网格读取得到了有边界的加速；固定 D/λ 实验还揭示了保留米制孔径时的残余 PSF 变化。这支持一篇可复现的仪器软件与观测验证报告。后续若要重启选型方法主张，应先找到优化后 MOFF 在相同科学容差下实测领先的工作量，再在独立阵列和多次真实观测上盲验。

## 6. 在另一台机器复现

运行目录为仓库根。CPU 数据准备使用 NumPy、h5py、Astropy 和 SciPy。RDV70 另需 Python 的 `baseband` 包。设备端需要与驱动匹配的 torch/torch_npu 及 CANN；原 GCF 还调用 SciPy，原生 FFT 另需加载 SiP。几何与输入可在 CPU 生成后复制到 NPU。数据脚本优先直连，遇到连接失败或特定 HTTP 错误时才使用已有代理设置。公开原始文件和大数组各自存放在指定数据目录，仓库保存核验记录与一张自制图。[设备环境与运行样例](../../src/ascend/EPIC_APERTURE.md)

```bash
E=experiments/ascend
D=/tmp/epic-public
mkdir -p "$D/tart" "$D/aavs2" "$D/ata" "$D/rdv70"
python "$E/prepare_tart.py" --output "$D/tart/ghana.npz"
python "$E/prepare_aavs2.py" --download --data-dir "$D/aavs2" --output "$D/aavs2/aavs2_full.npz"

# 公共台站电压，两种实机后端，保留可与发布方比较的协方差
python src/ascend/dual_imager.py --device npu:0 --backend both \
  --input "$D/aavs2/aavs2_full.npz" --output "$D/aavs2/replay.npz" --size 64 --spacing 0.5 \
  --time-block 32 --remove-auto --save-vis --fft asdsip --aperture epic --compact-grid
python "$E/compare_aavs2.py" --data-dir "$D/aavs2" --input "$D/aavs2/aavs2_full.npz" \
  --npu "$D/aavs2/replay.npz" --output "$D/aavs2/baselines.json"
python "$E/benchmark_compact_grid.py" "$D/tart/ghana.npz" "$D/aavs2/aavs2_full.npz" \
  --device npu:1 --output "$D/compact.json"

# GHz 真电压，ATA 细道对照和 DiFX S/X 与闭合回放
python "$E/ata_psyche.py" --fetch --raw "$D/ata" --output "$D/ata/replay.npz" --report "$D/ata/host.json"
python "$E/rdv70_sx.py" --fetch --raw "$D/rdv70" --output "$D/rdv70/replay.npz" --report "$D/rdv70/host.json"
python "$E/rdv70_closure.py" --fetch --raw "$D/rdv70" --report "$D/rdv70/closure.json"
python src/ascend/correlate.py "$D/rdv70/replay.npz" "$D/rdv70/device.npz" --device npu:0
python src/ascend/dual_imager.py --input "$D/ata/replay.npz" --output "$D/ata/device.npz" \
  --backend fx --size 16 --spacing 0.5 --time-block 31 --remove-auto --save-vis --device npu:0
python "$E/rdv_ata_verify_device.py" --rdv-replay "$D/rdv70/replay.npz" --rdv-device "$D/rdv70/device.npz" \
  --ata-replay "$D/ata/replay.npz" --ata-device "$D/ata/device.npz" --report "$D/ghz-devices.json"
```

完整的 AAVS2 脏图和太阳方向对照需要另行应用参考权重和发布方增益，逐步命令见专项说明。本次常规套件收集 82 项，69 项通过，13 项按设备或依赖条件跳过。原生 SiP FFT、设备成像与 CANN 跟踪另在 910C 上实际执行。单天线扣自项保留原始协方差、缺手时保留有效 XY、完全出网拒绝这三个 CLI 回归也在 NPU 0 实测通过，可用 `EPIC_ASCEND_TEST_DEVICE=npu:0 python tests/test_ascend_self_terms.py -v` 重跑。独立复核从公开 UVFITS 与设备产物重算 132 个浮点指标，和记录的最大差 4.95×10⁻¹⁵。DiFX 的两份 CPU 对照 JSON 从已校验切片重跑，结果逐字节相同。代码回归使用 `python -m unittest discover -s tests -v`。原仓的 C++ 头文件测试需要初始化 cxxopts 等子模块并提供 CUDA 头文件；GPU/NPU 专项按相应环境变量启用。对于需复查的历史测量，命令优先写入新的输出文件。[AAVS2 权重、定标与脏图复现](AAVS2.md) · [上游 CUDA 测试说明](../../tests/gpu/README.md)

数据及归属：AAVS2 数据由 Jishnu N. Thekkeppattu、Randall B. Wayth、Marcin Sokolowski 发布。TART Ghana 来自 TART 网络／Electronics Research Foundation。ATA 记录由 Daniel Estévez（SETI Institute）按 CC BY 4.0 发布，本研究对其切片、信道化、相关并重算相干度。RDV70 来自 DiFX 测试数据与 MPIfR 归档，使用 KK、NY、ON 的台站记录。各源数据的权利说明见发布记录。[AAVS2](https://doi.org/10.5281/zenodo.10039078) · [TART](https://tart.elec.ac.nz/docs/advanced/image-from-raw/) · [ATA](https://doi.org/10.5281/zenodo.10003647) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [DiFX 软件及归属](https://arxiv.org/abs/1101.0885)
