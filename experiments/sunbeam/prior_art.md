# 单站直接成像中的太阳扣除与短基线抑制

### 相关工作

天线数较多的低频阵列可先形成每个方向的复电场，再积累功率。[Morales 的 MOFF 方案](https://arxiv.org/abs/0812.3669)给出了这一成像架构。[Thyagarajan 等（2017）](https://arxiv.org/abs/1510.08318)在 EPIC 中实现不规则孔径网格化，并在第 4.2 节讨论自相关对图像与合成波束的影响。[Beardsley 等（2017），式 15](https://arxiv.org/abs/1603.02126)把未平方的单个像素同各天线电压相关，以线性于天线数的开销估计增益。[Ord 等（2019），式 40–44](https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/mwa-tiedarray-processing-i-calibration-and-beamformation/E9A7A9981AE9A935C9E08500CA6A1C1E)说明从相干波束功率减去各阵元自功率可恢复干涉仪单像素的交叉项。本文沿用已标定的电压，通过星历方向的一束交叉功率估计太阳表观强度。

**分组和基线选择。** [Thyagarajan（2025），第 5 节及第 6.2 节](https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/comparison-of-fast-hybrid-imaging-architectures-for-multiscale-hierarchical-aperture-arrays/E683FDA08C18CA79685880F4B6A683B3)明确提出将各站 BF 或 EPIC 输出的多方向复电场送入第二级相干合成。把同一站拆成若干子阵，同样可以逐方向组合复电场。[Price（2024），式 16–19 及相邻讨论](https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/reducedresolution-beamforming-lowering-the-computational-cost-for-pulsar-and-technosignature-surveys/75E7F6E4B6C49051B396077EAABD4ED8)从功率束和可见度两种写法出发，讨论长基线截断与灵敏度的取舍。单次加权电压求和只能直接给出可分离的天线对权重。本文针对近距离阵元对引入的宽角结构，设计可由少数功率图线性组合精确实现的权重。具体做法是在同一物理孔径内按东西、南北坐标划成四个子阵，保留子阵间的六组互相关。这样既能利用已有的 EPIC 栅格，还能在估计太阳尺度之后单独改变成像基线权重。

**同站观测与太阳处理。** [Sokolowski 等（2021），第 4.2 节](https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/southernhemisphere-allsky-radio-transient-monitor-for-skalow-prototype-stations/E921D04E346E3C745C0E4D9D59096A3C)在 EDA2 和 AAVS2 用过中天太阳标定时排除投影长度小于 \(5\lambda\) 的基线，减轻银河弥散辐射的影响。该文也讨论了大天顶距处嵌入式阵元方向图的差异。[Thekkeppattu 等（2024），第 4–6 节](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023RS007847)在本次 AAVS2 观测时段使用太阳做自全息和跨站全息，讨论短基线和自相关对解的偏差。本研究的硬截对照在已有增益和太阳尺度下，按三维物理基线长度改变成像权重。另一个时间尺度上，[Kriele 等（2022），图 11](https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/imaging-the-southern-sky-at-159-mhz-using-spherical-harmonics-with-the-engineering-development-array-2/03F3540B073AFB13A1DB53A844839B17)通过合并相隔数月的 EDA2 巡天去太阳。这里的目标是一次亚秒快照。

**剥离和解混。** [Prasad 等（2014），表 2、图 7](https://pure.uva.nl/ws/files/2381974/158658_Real_time_calibration_of_the_AARTFAAC.pdf)用包括太阳的多源模型标定 AARTFAAC，展示了最亮源扣除前后的全天图。[Eastwood 等（2018），第 3.5 节](https://researchbank.swinburne.edu.au/file/fb026984-feea-4e2d-814d-aebcb1727277/1/2018-eastwood-the_radio_sky.pdf)在 OVRO-LWA 处理已分辨的太阳，低于 55 MHz 时在可见度空间拟合形状基函数，高于 55 MHz 时结合方向依赖增益逐积分剥离。[van der Tol（2009），第 3.4.5、3.5.4 节](https://sps.ewi.tudelft.nl/pubs/tol_phdthesis.pdf)给出了不同相位中心的块平均量间的混合矩阵，并分析其条件数对解混噪声的影响。当前数据在短时窄带内可用的条纹变化有限，采用已知几何方向和每手一个实尺度，没有求逐源方向增益。

**太阳子空间和天文信号损失。** [Phan 等（2022）的 AlgoSCR，图 20–24](https://lss.fnal.gov/archive/2021/pub/fermilab-pub-21-219-t.pdf)对天籁阵列的可见度矩阵取主特征模式，利用时间平滑估计太阳分量，并以合成源测试恢复情况。[Leshem 与 van der Veen（2000），第 V 节](https://sps.ewi.tudelft.nl/pubs/it99.pdf)推导了空间滤波后的方向相关点扩散函数及有色噪声。[Mouri Sardarabadi 与 Koopmans 的分析](https://arxiv.org/abs/1809.03755)进一步说明，拟合方向依赖增益可能吸收未建模的天空结构。[Smallwood 等（2026 预印本），第 4–5 节](https://arxiv.org/abs/2612.00423)在 LAMBDA 上压制卫星时保护太阳和银河，随后将太阳特征模收缩到估计噪声附近以降低旁瓣。本文用固定星历和显式的交叉功率模型，可逐方向求出微弱天体进入太阳尺度估计的比例。

### 电压投影与单束功率扣除的传递函数

以下按单手、单频道书写，并去掉无效馈源。设 \(x_t\in\mathbb C^N\)，\(R=\langle x_tx_t^H\rangle_t\)，\(b\) 为已知太阳入射矢量，\(|b_i|=1\)，而 \(\mathcal O(R)=R-\mathrm{diag}(\mathrm{diag}\,R)\)。令 \(a_p\) 表示第 \(p\) 个复电场响应行，已包含高程和实际孔径核。对实对称基线权 \(W\) 令 \(W_{ii}=0\)，\(M_W=\sum_{ij}W_{ij}\)，定义

\[
D_W(p;R)=\frac{a_p(W\odot R)a_p^H}{M_W},\qquad
K_W(p,s)=D_W(p;s s^H).
\]

对精确相位波束，若 \(a_p=s^H\) 且 \(|s_i|=1\)，则 \(K_W(p,s)=1\)。只要各手分别乘回 \(N(N-1)\)，即可恢复现有图像的功率约定。令 \(U_{ij}=1-\delta_{ij}\)，太阳尺度为

\[
\widehat\alpha=\max\left[0,\frac{\langle|b^Hx_t|^2-\sum_i|x_{ti}|^2\rangle_t}{N(N-1)}\right].
\]

截断未生效时，这等于在全部有序交叉对上用 \(bb^H\) 拟合 \(R\) 的实数最小二乘解。对于额外的、与原天空不相关的单位功率入射矢量 \(s\)，尺度估计增加

\[
c_U(s)=\frac{|b^Hs|^2-\sum_i|s_i|^2}{N(N-1)}.
\]

先按全基线估算太阳，再在加权图中减去 \(\widehat\alpha K_W(p,b)\)，因此单位注入源对整图的传递为

\[
H_W(p,s)=K_W(p,s)-c_U(s)K_W(p,b).
\]

对精确相位波束且 \(|s_i|=1\)，在源方向 \(H_W(s,s)=1-c_U(s)c_W(s)\)，其中 \(c_W(s)=K_W(s,b)\)。等权时为 \(1-c_U^2\)。若采用不同的拟合和成像权重，两个系数可以异号，个别方向的峰值会略升高。太阳方向本身传递为零。在有限样本上可对同一组电压做 \(x_t\pm\sqrt f\,s z_t\) 成对注入，令 \(\langle |z_t|^2\rangle=1\)，两图平均后减原图再除以 \(f\)。只要三次估计都处在正尺度支路，混合交叉项精确相消。若固定原有太阳尺度再注入，测得的只有 \(K_W\)，会漏掉太阳估计对注入源的吸收。上述关系以标定解固定为条件。

另一个可实现的对照是在成图前取 \(P=I-bb^H/N\)，对电压实施零陷。投影后去自项的响应是 \(K_W(p,Ps)\)。在等权精确源方向，令 \(\rho=|b^Hs|^2/N^2\)，则其源峰值为

\[
H_{\rm null}(s,s)=\frac{(1-\rho)[N(1-\rho)-1]}{N-1}.
\]

这是从 \(|s^HPs|^2-\Vert Ps\Vert^2\) 得出的有符号交叉功率。投影还把原来独立的白噪声协方差 \(\sigma^2I\) 变成 \(\sigma^2P\)，去自项后会留下 \(-\sigma^2 K_W(p,b)/N\)。功率扣除和电压零陷在抑制同向源时都能给出零响应，离轴转移和噪声却不同。实现零陷只需逐帧形成一个波束。等权情况下也可从 \(r=Rb=\langle x_t(b^Hx_t)^*\rangle\) 和 \(h=b^Hr\) 得到

\[
PRP=R-\frac{br^H+rb^H}{N}+\frac{h\,bb^H}{N^2}.
\]

利用原图加上右侧后三项的图像即可复用已有结果，三项都须按相同约定去自项。新增统计量的存储和逐帧累加均为 \(O(N)\)。

### 在直接成像器中选择基线

把阵列中所有物理站点的算术中心作为原点，按东、北坐标的符号划分四组。对某一手，\(N_q\) 是第 \(q\) 组有效馈源数，\(F_q(p,t)=\sum_{i\in q} a_{pi}x_{ti}\)。各组须共享相位原点。对同一方向、同一帧，

\[
\left|\sum_{q=1}^4F_q\right|^2-\sum_{q=1}^4 |F_q|^2
=2\,\mathrm{Re}\sum_{q<r}F_qF_r^*
=\sum_{i,j:\,g_i\ne g_j}a_{pi}x_{ti}x_{tj}^*a_{pj}^* .
\]

组内自项和互项同时抵消。有效有序对数为 \(M_Q=N^2-\sum_qN_q^2\)。矩阵 \(W_Q=Z(\mathbf 1\mathbf 1^T-I_4)Z^T\)，其中 \(Z\) 是单热分组矩阵，四组非空时秩为 4。每个阵元只向自己所在的网格分发一次，再对四个网格分别做 FFT 和功率合成。该权重降低短基线的占比，也会舍弃部分组内长基线，并保留横跨边界的短基线。太阳模板以同一分组、同一核和同一权重成像。若仅能调用功率成像接口，令 \(e_i,n_i\in\{-1,+1\}\) 为两坐标符号，以 \(D(x)\) 表示未归一化功率图，则等价实现为

\[
D_Q(x)=\tfrac34D(x)-\tfrac14[D(e x)+D(n x)+D(en x)].
\]

一般地，任何实权矩阵 \(W=\sum_k s_k c_k c_k^T\) 的有符号展开都能用 \(K\) 路实乘子 \(c_k\) 和功率积累精确实现。低秩平方距离矩阵的代数基础见 [Dokmanić 等（2015）](https://arxiv.org/abs/1502.07541)。取三维归心坐标除以全站均方根半径得 \(u_i\)，\(p_i=\|u_i\|^2\)。将五个实乘子排成列向量 \(c_i=(1+p_i,1-p_i,2u_i^T)^T\)，令 \(J=\mathrm{diag}(1,-1,-1,-1,-1)/2\)，则

\[
c_i^TJc_j=\|u_i-u_j\|^2.
\]

若各列再除以 \(1+p_i\)，则得到软权 \(\|u_i-u_j\|^2/[(1+p_i)(1+p_j)]\)，抑制远离孔径中心阵元的过大系数。这两个五场方案与跨象限方法共享同一太阳尺度，便于分离基线选择和太阳拟合的作用。

对独立、等方差、圆对称复高斯接收机噪声，理想匹配方向上归一化加权脏图在扣太阳前的标准差相对于等权图为

\[
\eta_W=\frac{\sqrt{N(N-1)\sum_{i\ne j}W_{ij}^2}}{\sum_{i\ne j}W_{ij}} .
\]

该式来自二次型的方差，适用于纯白噪声灵敏度预算。真实天空的自噪声、弥散背景、方向相关增益和太阳尺度误差另有贡献。四象限方法通过改变角尺度选择提高目标与全场竞争峰的对比，代价为舍弃部分独立基线及增加电场变换次数。
