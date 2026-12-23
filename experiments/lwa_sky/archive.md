# LWA1 夜间逐天线电压与其他公开档案

2026-12-23

## 可直接成像的 LWA1 观测

已取到美国新墨西哥州 LWA1 的 2014-04-14 凌晨观测。它为此前澳大利亚 EDA2 和 AAVS2 的白天观测补上了北半球夜空、另一套接收机和较低频段。原项目为 Joseph Helmboldt 主持的 LH011 第 36 场，利用模拟电视信号的流星余迹散射开展全天观测。将 55.25 MHz 附近的窄带信号用于差分成像，可以另选带内其他频道检查持续天体。

- [旧版 LWA 低频数据处理教程第 5 节，第 12–13 页](https://lda10g.alliance.unm.edu/tutorial/low-frequency-tutorial.pdf#page=12)记载文件名、目的和跳过前 120 秒的示范。[原始目录](https://lda10g.alliance.unm.edu/tutorial/Meteors/)及[完整录波](https://lda10g.alliance.unm.edu/tutorial/Meteors/056761_000099453)仍可直连，完整文件 382,751,737,952 字节。使用 HTTP Range 即可。
- [观测计划 SDF](https://lda10g.alliance.unm.edu/metadata/lwa1/observation/140414_done/LH011_140414_1100_0036_TBN.sdf)记载 UTC 11:00 起连续 1 小时，TBN 增益 20，带宽 100 kHz。[同场观测元数据包](https://lda10g.alliance.unm.edu/metadata/lwa1/observation/140414_done/LH011_0036.tgz)中 LH011_0036_metadata.txt 直接标明录波文件 056761_000099453。
- [历史站表索引](https://lda10g.alliance.unm.edu/metadata/lwa1/ssmif/)显示，与 2014 年 4 月对应的最近前版是 [SSMIF_131031.txt](https://lda10g.alliance.unm.edu/metadata/lwa1/ssmif/SSMIF_131031.txt)。站址 34.070° N、107.628° W，海拔 2133.6 米。表中 520 路天线、260 个前端的状态逐项匹配本场观测包的 dynamic/sdm.dat。静态站表提供历史电缆校准参数，未见这 20 秒的独立复增益解或同窗外部相关矩阵。

| 本地文件 | 取用 UTC | 从零起始字节 | 获取字节 |
|---|---|---:|---:|
| lwa_continuous.tbn | 11:02:00 至 11:02:12，含边缘余量 | 12,666,062,500 | 1,490,125,000 |
| lwa_follow.tbn | 11:02:12 至 11:02:20，含前一秒重叠和边缘余量 | 13,943,312,500 | 984,546,875 |
| lwa_120.tbn | 11:02:00 开始的 1 秒，交叉核验重复窗 | 12,772,500,000 | 120,000,000 |
| lwa_1800.tbn | 11:30:00 开始的 1 秒 | 191,587,500,000 | 120,000,000 |
| lwa_3540.tbn | 11:59:00 开始的 1 秒 | 376,788,750,000 | 120,000,000 |

五份正式电压片段和三份元数据共 2,835,301,090 字节，下载清单与 SHA-256 在 [lwa_sources.json](lwa_sources.json)。另有文件头及时间探针 1,058,008 字节。首次探针读到了 10:47:26.953920 UTC 的 37.8 MHz 旧数据，五份正式切片的所有完整包都属于 55.25 MHz 这一档。三处天文比对窗相隔约半小时，均出自同一小时的同场记录。

## 解码和校准

采用 [LSL 3.0.7 的 TBN 格式](https://lsl.readthedocs.io/en/v3.0.7/data-formats.html)、[原始读包代码](https://github.com/lwa-project/lsl/blob/v3.0.7/lsl/reader/tbn.cpp)、[站表和电缆模型](https://github.com/lwa-project/lsl/blob/v3.0.7/lsl/common/stations.py)、[FX 延迟定义](https://github.com/lwa-project/lsl/blob/v3.0.7/lsl/correlator/fx.py)和[相位旋转](https://github.com/lwa-project/lsl/blob/v3.0.7/lsl/correlator/core.cpp)。通过 [MCS 结构](https://github.com/lwa-project/lsl/blob/v3.0.7/lsl/common/mcs.py)读取同期动态状态。

每 1048 字节一包，包头 24 字节，载荷为 512 个有符号 8 位 I、Q 对。按 196 MHz 时钟标签和数字化器 ID 重排，利用 DP1_ANT 将编号反查到物理站。每样本 1960 个时钟，按整数时钟截取整秒。记录中调谐字 1210698752 对应 55,250,002.86102295 Hz，SDF 中 1210698689 对应 55,249,999.9860 Hz，二者差约 2.875 Hz。采用录波头值。首秒标签为 273904770720000000。

按水平半径小于 100 米保留 255 架，排除几何坐标显示的外伸站 35、257–260。按天线与前端状态都等于 3 的条件保留 NS 242 路、EW 241 路。按原始 I+iQ 顺序进行无重叠 FFT32，除以 √32 后将零频移至第 16 道，频道间隔 3125 Hz。每路电缆有效长度为记录长度乘拉伸因子，时延包含传播和色散两项。每道乘 exp(+2πifτ)，坏路置零。输出保留原生相位。接入 EPIC 的正指向和天顶相对高度约定时，取电压共轭后乘 exp(+2πiz)，其中 z 是归心后以波长为单位的站高。尚未应用主波束、偏振轴偏差或绝对流量校正。

连续切片有 1,421,160 个组成完整同步帧的包，舍去首尾不完整帧中的 714 包，覆盖 12 秒连续观测。每秒 100,000 个样本，分频道后每道 3,125 帧。首秒与重复下载片段的 32 道结果逐元素相同。物理站 173 的 NS 首帧以独立读包和直接傅里叶计算核对，相对 L2 为 7.64×10⁻⁸。[自检结果](check_lwa.json)

补充下载覆盖第 132–139 秒。第 131 秒末段的突发信号位于初始分析边界，因此将观测延长了 8 秒。与初始片段重叠的 212,875,000 字节逐字节一致，11:02:11 UTC 起整秒的 32 道、3125 帧复电压也逐元素一致。[接缝核验](check_follow.json)

## 复现

Python 3.11 以上、NumPy 和 curl。获取脚本仅清理 curl 子进程的代理环境，使用 curl -q 和显式直连参数。已有文件的离线核验可直接执行后四条命令。

```bash
python acquire_lwa.py .
python acquire_lwa.py . --check
python check_lwa.py .
python check_follow.py .
python decode_lwa.py lwa_120.tbn lwa_1800.tbn lwa_3540.tbn
```

单秒 NPZ 仅保存频道 24 作为样例，v[0] 对应 hz[24]。JSON 保留 32 道的平均功率。完整数据用下列接口逐块读取，避免将数十秒复数电压全部展开到磁盘。

```python
from pathlib import Path
from decode_lwa import index, read

for name, span in (("continuous", range(120, 132)), ("follow", range(132, 140))):
    p = Path(f"lwa_{name}.tbn")
    ix = index(p)
    for second in span:
        meta, blocks = read(p, second=second, indexed=ix)
        for block in blocks:
            # block.shape == (32, 本块帧数, 255, 2)
            # meta 包含 enu、valid、stand、digitizer、hz、utc、tag、delay
            pass
```

## 其他候选与下一步

| 候选 | 可获取产品与用途 |
|---|---|
| [LWA1 Low Frequency Sky Survey](https://lda10g.alliance.unm.edu/LWA1LowFrequencySkySurvey/) | [50 MHz](https://lda10g.alliance.unm.edu/LWA1LowFrequencySkySurvey/healpix-all-sky-rav-rsclean-map-50.fits)与 [60 MHz](https://lda10g.alliance.unm.edu/LWA1LowFrequencySkySurvey/healpix-all-sky-rav-rsclean-map-60.fits)的 HEALPix 赤道坐标 RING 图，可核对银河方向与亮源。NSIDE 256，波束 3.3° 和 2.7°，与录波共用仪器。 |
| [LOFAR TBB](https://science.astron.nl/telescopes/lofar/lofar-system-overview/observing-modes/direct-storage-mode-transient/) | 每偶极子的触发式原始电压，5 ns 时间分辨率。[已有可定位的 2017、2018 年闪电观测文件名](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021EA001958)，常规路径需 LTA 账号与暂存，适合后续研究瞬变。 |
| [OVRO-LWA](https://www.solar.ovro.caltech.edu/ovro-lwa.html) | [太阳数据门户](https://ovsa.njit.edu/lwa/)提供频谱和成像产品，适合作为太阳成像的辅助参考。本轮未定位到可匿名取样的逐天线夜间电压与配套校准。 |
| [LWA-SV、TBF 与 Orville](https://lda10g.alliance.unm.edu/tutorial/) | 新教程列出 Orville 图像。若做 TBF 原始电压验证，还需找到单独的录波文件和对应元数据。 |
| [MWA VCS](https://github.com/MWATelescope/mwalib) | 有可解析电压与元数据的官方库。现阶段未取得可配齐校准的公开夜空录波。 |
| [AAVS2](https://zenodo.org/records/10039078) 与 [EDA2](https://doi.org/10.25917/5f35032844ed8) | 既有两个南半球白天样本，[AAVS2 早期发布版](https://zenodo.org/records/8237886)为同一时段。 |

优先把 11:02 的 20 秒用于逐秒差分，对照第 16 道和临近频点。把 11:02、11:30、11:59 的带内非载波频道转到天球坐标，验证亮区随恒星时移动。频谱边缘存在明显滤波衰减，11:59 的第 13 道也有功率增强，分析时可并列展示选道依据与原始频谱。
