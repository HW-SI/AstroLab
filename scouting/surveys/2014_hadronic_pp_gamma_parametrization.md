# Stage 1 Survey — Kafexhiu et al. (2014) | Hadronic \(pp\rightarrow\gamma\) Parametrization

> **建议保存路径** `scouting/surveys/2014_hadronic_pp_gamma_parametrization.md`  
> **调研阶段** Stage 1 — Deep Survey  
> **调研日期** 2026-12-16  
> **建议优先级** High  
> **建议复现目标** L4，覆盖解析参数化、物理边界、跨模型比较及质子谱卷积  
> **操作状态** Read-only。共执行 5 条本地只读命令，未修改任何文件。

---

## 1. Executive assessment

**建议进入 Stage 2。** 这篇论文非常适合作为 AstroLab 的首个通用 hadronic radiation benchmark。它可以补齐现有 `cr_kinematics`、`cr_transport` 与辐射计算之间缺少的强子相互作用环节，核心计算仅依赖 NumPy、SciPy 和已有物理常数，无需安装大型 Monte Carlo 软件。

本次已逐行检查本地 `draft.tex` 的全部有效正文、29 个编号公式、8 张表格和 15 幅图的图注，检查了 56 个 EPS 文件的组成，并独立计算了主要分段、谱积分和核增强基准。

### 1.1 最重要的调研结论

| 项目 | 结论 |
|---|---|
| 核心解析模型 | 完整给出，可以独立实现 |
| 四种高能模型 | Geant4 4.10.0、Pythia 8.18、SIBYLL 2.1、QGSJET-I |
| 公共有效范围 | 从 \(pp\) 运动学阈值到约 \(10^6\) GeV，Geant4 原生上限为 \(10^5\) GeV |
| 天体物理应用 | 明确包含质子动量谱卷积、核增强、低能 bump、截止形状及 \(\delta\)-approximation |
| 原始 MC 事件 | 本地源码包没有提供 |
| 可数字化参考数据 | 有。56 个 EPS，其中 53 个是 MATLAB 输出，包含可解析绘图路径 |
| 原始实验数据 | 提供文献、部分数值和范围，未提供完整机器可读数据集 |
| 最大版本差异 | arXiv 与 PRD 表 V 对 \(T_p=1\) GeV 的归属不同 |
| 最大分段风险 | QGSJET-I 在 100 GeV 接管时 \(A_{\max}\) 跳升约 70.33% |
| 最大物理风险 | 极近阈值的独立经验拟合互不自洽，直接应用核增强会导致发散 |
| 统计复现能力 | 可以做独立曲线和回归检验，缺少原始统计信息，无法完整重建作者的拟合推断 |

### 1.2 本次发现的关键问题

1. **Table I 存在可由原实验论文证实的数值错误。** `draft.tex:202` 给出的 397 MeV 单 \(\pi^0\) 截面为 0.9 mb，原实验给出 \(0.100\pm0.007\) mb。
2. **Table V 的 1 GeV 分界在版本之间发生变化。** 本地 EPS 独立支持 PRD 的选择。
3. **独立的 \(\sigma_{\rm inel}\)、\(\sigma_\pi\)、\(A_{\max}\) 和 \(F\) 拟合没有强制满足精确积分归一性。** 不能把解析参数化视作逐事件能量守恒的完整生成器。
4. **Figure 15 可以高精度重建。** 在明确采用 \(dp/dT_p\) Jacobian 后，本次对 11 个能量点的独立计算与黑色 EPS 曲线相差约 0.44% 以内，使用论文未规定的有效归一化约定，详见第 10 节。
5. **核增强的低能行为没有完整可执行的处方。** 必须单独记录低能限制与任何人为延拓选择。
6. **论文没有给出独立的 \(\eta\) 介子产生与衰变参数化，也没有给出中微子产生核。** 后续方法卡不宜把中微子预测标为已验证能力。

---

## 2. Citation, provenance and access

### 2.1 论文信息

**Title**  
*Parametrization of gamma-ray production cross-sections for pp interactions in a broad proton energy range from the kinematic threshold to PeV energies*

**Authors**

- Ervin Kafexhiu
- Felix Aharonian
- Andrew M. Taylor
- Gabriela S. Vila

**Publication**

- Physical Review D **90**, 123014 (2014)
- DOI [10.1103/PhysRevD.90.123014](https://doi.org/10.1103/PhysRevD.90.123014)
- arXiv [1406.7369v2](https://arxiv.org/abs/1406.7369)
- arXiv v2 日期 2014-07-05
- [PRD 排版版本，CONICET institutional repository](https://ri.conicet.gov.ar/server/api/core/bitstreams/a72a0646-ecb3-4bd9-a3a6-53f6ea801fc1/content)

### 2.2 本地输入与校验

仓库根目录为 `/Users/sss/Projects/AstroLab`。

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `.cache/1406.7369/src/draft.tex` | 86,641 B | `aa8990fb753637d08c9e803f4208bfcca17c26691f20b86a9f76829399f07940` |
| `.cache/1406.7369/1406.7369.pdf` | 857,514 B | `fbada2198b86fe28676c52b51cdc2e054e283c71748f149f01773515a4c39ea7` |
| `.cache/1406.7369/1406.7369_src.tar.gz` | 495,428 B | `357e43219e251ea0ba68e57994adbc667cb6f0e912235039017a875499eaa9c7` |

本地 PDF 内容流中确认有 `arXiv:1406.7369v2 [astro-ph.HE] 5 Jul 2014` 标记。


本报告以 `draft.tex` 为逐式提取主依据。行号均对应上述 SHA-256 的本地文件。PRD 差异通过线上排版版本的可检索正文核查，未能逐页取得 PRD 页面截图，因此版本差异以文中明确列举的核查结果为限。

### 2.3 作者配套代码与许可

已找到第一作者维护的 [LibppGam](https://github.com/ervinkafex/LibppGam)，提供 Python、C/C++、Fortran 和 MATLAB 实现。

- 许可为 **GPL-3.0**。
- 作者将 Geant4 有效上限明确列为 100 TeV。
- 可作为后续独立数值交叉检验来源。
- AstroLab 使用 Apache-2.0，应采用论文公式独立实现，避免直接复制 GPL 实现。
- 本次未下载、执行或逐行审计该仓库代码。

另有 [Naima 的 PionDecay 实现](https://naima.readthedocs.io/en/latest/_modules/naima/radiative.html)，适合作为第二个独立软件比较对象。需要对齐质量、能量变量、核增强和分段约定后再比较。

### 2.4 本次计算环境

| 项目 | 版本 |
|---|---|
| Python | 仓库 `./.conda/bin/python` |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Astropy | 8.0.3 |
| 精度 | Float64 |
| 随机性 | 无，全部为确定性计算 |
| 新依赖 | 无 |

本次没有创建环境、安装软件、写入缓存或生成复现输出。

---

## 3. Scientific motivation and methodological positioning

### 3.1 核心科学问题

给定实验室系静止氢靶和入射质子动能 \(T_p\)，求产生能量为 \(E_\gamma\) 的光子的包容微分截面

\[
\boxed{
\frac{d\sigma_\gamma}{dE_\gamma}(T_p,E_\gamma)
}
\]

进而对任意非热质子谱积分，计算 hadronic gamma-ray emissivity。

主要物理过程为

\[
p+p\rightarrow \pi^0+X,
\]

\[
\pi^0\rightarrow\gamma+\gamma.
\]

其他轻介子和重粒子级联也贡献光子，但本文的解析结构主要围绕中性 pion 的产生与二体衰变建立。

### 3.2 方法上的贡献

论文把计算拆为四个层次：

1. 低能实验约束的单 pion、双 pion 产生截面。
2. 中高能相互作用模型给出的平均中性 pion 多重数。
3. 具有严格运动学支持域和对数对称性的光子谱形。
4. 对入射质子谱卷积，并允许用核增强因子近似处理重核贡献。

这使不同强子模型可以共享运动学、积分和谱诊断程序。

### 3.3 作者实际使用的 MC 和数据

依据 `draft.tex:136–147, 738`。

| 模型 | 作者的实际计算方式 | 适用性 |
|---|---|---|
| 实验数据 | 汇编并拟合公开实验结果 | 主要用于 \(T_p<2\) GeV |
| Geant4 4.10.0 | 作者运行 `FTFP_BERT` | 低能 Bertini cascade 与中高能 FRITIOF |
| Pythia 8.18 | 作者运行默认 tune，选择 `SoftQCD` | 高于 50 GeV |
| SIBYLL 2.1 | 使用 Kelner et al. (2006) 已发表的 \(\pi^0,\eta\) 谱参数化 | 高于 100 GeV |
| QGSJET-I | 同样使用 Kelner et al. (2006) 参数化 | 高于 100 GeV |

**没有直接运行 SIBYLL、QGSJET 或 CORSIKA。**

Geant4 的 `FTFP_BERT` 描述中，Bertini 适用至约 5 GeV，FRITIOF 从约 4 GeV 开始，两者有重叠。

论文没有提供完整 MC event count、随机种子、全部生成器配置、逐事件记录或拟合协方差。

---

## 4. Physical constants, units and conventions

### 4.1 单位约定

依据 `draft.tex:124`，采用自然单位制

\[
\hbar=c=k_B=1.
\]

| 量 | 含义 | 推荐内部单位 |
|---|---|---|
| \(T_p\) | 入射质子 LAB 动能 | GeV |
| \(E_p\) | 入射质子 LAB 总能量 | GeV |
| \(p_p\) | 入射质子 LAB 动量 | GeV/\(c\) |
| \(E_\pi\) | pion 总能量 | GeV |
| \(T_\pi\) | pion 动能 | GeV |
| \(E_\gamma\) | 光子能量 | GeV |
| \(\sigma\) | 截面 | mb |
| \(d\sigma/dE_\gamma\) | 微分截面 | mb GeV\(^{-1}\) |
| 核反应 \(T_p\) | 入射核每核子动能 | GeV/nucleon |

\[
1\ {\rm mb}=10^{-27}\ {\rm cm^2},
\qquad
1\ {\rm fm^2}=10\ {\rm mb}.
\]

\[
1\ {\rm GeV}=10^3\ {\rm MeV}
=1.602176634\times10^{-3}\ {\rm erg}.
\]

### 4.2 质量及常数来源

**原文没有明确列出 \(m_p,m_{\pi^0},m_\eta\) 的精确数值。**

因此必须区分论文给出的参数与复现时选用的外部物理常数。

| 常数 | 本次使用值 | 来源及性质 |
|---|---:|---|
| \(m_p\) | 0.93827208816 GeV | 已有 `astrolab.cr_kinematics.M_PROTON_GEV` |
| \(m_{\pi^0}\) | 0.1349768 GeV | [PDG neutral pion mass](https://pdglive.lbl.gov/DataBlock.action?home=MXXX005&node=S009M) |
| \(m_\eta\) | 0.547862 GeV | [PDG eta mass](https://pdglive.lbl.gov/DataBlock.action?node=S014M)，仅供扩展参考 |
| \(m_{\pi^0}/2\) | 0.0674884 GeV | 二体衰变对称中心 |
| \(M_{\rm res}\) | 1.1883 GeV | 原文 L173 |
| \(\Gamma_{\rm res}\) | 0.2264 GeV | 原文 L173 |
| \(\sigma_0\) | \(7.66\times10^{-3}\) mb | 原文 L158 |
| \(r_0\) | 1.36 fm | 原文 L616 |
| \(r_p\) | 1 fm | 原文 L648 |
| \(K_\delta\) | 0.17 | 原文 L706 |

现行 [PDG proton mass](https://pdglive.lbl.gov/Particle.action?init=0&node=S016) 为 0.93827208943 GeV，与仓库已有定义相差约 \(1.35\times10^{-9}\) 的相对量。本次选择保持仓库常数一致。

注意原式中的 \(\eta\) 也是无量纲 pion 动量变量，不能与 \(\eta\) 介子质量混淆。

### 4.3 质子运动学

\[
E_p=T_p+m_p,
\]

\[
p_p=\sqrt{T_p(T_p+2m_p)},
\]

\[
\beta_p=\frac{p_p}{T_p+m_p}.
\]

固定靶系统的 Mandelstam 变量为

\[
\boxed{s=2m_p(T_p+2m_p)}.
\]

这是整个参数化使用的碰撞能量约定。

### 4.4 单 pion 阈值

依据 `draft.tex:124`。

\[
\sqrt{s_{\rm th}}=2m_p+m_\pi,
\]

\[
\boxed{
T_p^{\rm th}=2m_\pi+\frac{m_\pi^2}{2m_p}
}
\]

论文写作

\[
T_p^{\rm th}\simeq0.2797\ {\rm GeV}.
\]

本次常数给出

\[
\boxed{
T_p^{\rm th}=0.2796622638130566\ {\rm GeV}.
}
\]

实现中应使用质量推导的阈值。

若直接使用 0.2797 GeV，会引入约 37.74 keV 的阈值位移。对于极近阈值的幂律行为，这个差异足以显著改变结果。

---

## 5. Inclusive pion production model

## 5.1 总非弹性截面 — Eq. (1)

**源码位置** `draft.tex:115–126`

定义

\[
L=\ln\left(\frac{T_p}{T_p^{\rm th}}\right).
\]

则

\[
\boxed{
\sigma_{\rm inel}(T_p)
=
\left(30.7-0.96L+0.18L^2\right)
\left[
1-\left(\frac{T_p^{\rm th}}{T_p}\right)^{1.9}
\right]^3
\ {\rm mb}
}
\tag{1}
\]

适用区间

\[
T_p\ge T_p^{\rm th}.
\]

强子光子产生计算中，对 \(T_p<T_p^{\rm th}\) 直接返回零。

原式写为 `\log`，应采用自然对数。该结论同时受到论文高能截面和核增强增长幅度的支持。

### 数值基准

| \(T_p\) [GeV] | \(\sigma_{\rm inel}\) [mb] |
|---:|---:|
| 0.28 | \(3.689215899\times10^{-7}\) |
| 0.30 | 0.05964053893 |
| 0.40 | 3.648382049 |
| 0.60 | 13.49033463 |
| 1 | 22.51903667 |
| 2 | 27.45058205 |
| 5 | 29.06149682 |
| 10 | 29.46998690 |
| 100 | 31.27651066 |
| \(10^3\) | 34.89524058 |
| \(10^4\) | 40.42136950 |
| \(10^5\) | 47.85616372 |
| \(10^6\) | 57.19964099 |

---

## 5.2 单 \(\pi^0\) 产生 — Eqs. (2)–(4)

**源码位置** `draft.tex:152–181`

主通道为

\[
pp\rightarrow pp\pi^0.
\]

原文给出

\[
\boxed{
\sigma_{1\pi}
=
\sigma_0
\eta^{1.95}
(1+\eta+\eta^5)
[f_{\rm BW}(\sqrt{s})]^{1.86}
}
\tag{2}
\]

其中

\[
\sigma_0=7.66\times10^{-3}\ {\rm mb}.
\]

无量纲动量变量

\[
\eta=\frac{P_\pi^*}{m_\pi},
\]

\[
\boxed{
\eta=
\frac{
\sqrt{
(s-m_\pi^2-4m_p^2)^2
-16m_\pi^2m_p^2
}
}
{2m_\pi\sqrt{s}}
}
\tag{3}
\]

Breit–Wigner 函数为

\[
\boxed{
f_{\rm BW}(\sqrt{s})=
\frac{m_pK_{\rm BW}}
{
[(\sqrt{s}-m_p)^2-M_{\rm res}^2]^2
+M_{\rm res}^2\Gamma_{\rm res}^2
}
}
\tag{4a}
\]

\[
K_{\rm BW}
=
\frac{\sqrt{8}M_{\rm res}\Gamma_{\rm res}\gamma_{\rm BW}}
{\pi\sqrt{M_{\rm res}^2+\gamma_{\rm BW}}},
\tag{4b}
\]

\[
\gamma_{\rm BW}
=
\sqrt{
M_{\rm res}^2(M_{\rm res}^2+\Gamma_{\rm res}^2)
}.
\tag{4c}
\]

参数逐项核对如下。

| 参数 | 数值 |
|---|---:|
| \(\sigma_0\) | \(7.66\times10^{-3}\) mb |
| \(\eta\) 外部指数 | 1.95 |
| 括号内部高阶幂 | 5 |
| \(f_{\rm BW}\) 指数 | 1.86 |
| \(M_{\rm res}\) | 1.1883 GeV |
| \(\Gamma_{\rm res}\) | 0.2264 GeV |
| \(\gamma_{\rm BW}\)，推导 | 1.4374569225284375 GeV² |
| \(K_{\rm BW}\)，推导 | 0.2062562397562096 GeV³ |

这里采用 \(K_{\rm BW}\)、\(\gamma_{\rm BW}\) 记号以消除与其他章节的符号冲突。

### 适用性

原文称式 (2) 可描述阈值到数 GeV 的单 pion 截面。最终包容截面在 \(T_p<2\) GeV 时采用此式。

---

## 5.3 双 pion 通道 — Eq. (5)

**源码位置** `draft.tex:218–235`

主要通道为

\[
pp\rightarrow pp\,2\pi^0,
\]

\[
pp\rightarrow pn\pi^+\pi^0,
\]

\[
pp\rightarrow D\pi^+\pi^0.
\]

论文将双 pion 通道的包容中性 pion 贡献拟合为

\[
\boxed{
\sigma_{2\pi}(T_p)
=
\frac{5.7}
{1+\exp[-9.3(T_p-1.4)]}
\ {\rm mb}
}
\tag{5}
\]

分段定义

\[
\sigma_{2\pi}=
\begin{cases}
0,&T_p<0.56\ {\rm GeV},\\[3pt]
\dfrac{5.7}{1+\exp[-9.3(T_p-1.4)]}\ {\rm mb},
&0.56\le T_p\le2\ {\rm GeV}.
\end{cases}
\]

\(T_p\) 在指数中必须取 GeV 数值。

**式 (5) 已经包含中性 pion multiplicity 权重。**

不能再次对整个 \(\sigma_{2\pi}\) 乘以 2。

### Figure 3 图注中的额外独立拟合

`draft.tex:233–234` 还给出两个排他通道的拟合，容易在只读取 equation 环境时遗漏。

\[
\sigma(T_p)
=
\sum_{i=1}^{2}
a_i
\left[
1+\exp(-b_i(T_p-c_i))
\right]^{-1}.
\]

| 通道 | \(a_1\) [mb] | \(a_2\) [mb] | \(b_1\) [GeV\(^{-1}\)] | \(b_2\) [GeV\(^{-1}\)] | \(c_1\) [GeV] | \(c_2\) [GeV] |
|---|---:|---:|---:|---:|---:|---:|
| \(pp\rightarrow pp2\pi^0\) | 0.88 | 0.023 | 15 | 15 | 1.46 | 0.95 |
| \(pp\rightarrow X\pi^+\pi^0\) | 3.8 | **−0.0075** | 9.6 | 2 | 1.35 | 0.8 |

其中 \(X=\{pn,D\}\)。

对应的包容量为

\[
\sigma^{\rm sum}_{2\pi}
=
2\sigma(pp\rightarrow pp2\pi^0)
+
\sigma(pp\rightarrow X\pi^+\pi^0).
\]

该加权和与式 (5) 是分别拟合的函数。

独立计算得到

| \(T_p\) [GeV] | 排他拟合加权和 [mb] | Eq. (5) [mb] |
|---:|---:|---:|
| 0.65 | 0.00190235 | 0.00532433 |
| 0.73 | 0.00803602 | 0.01119263 |
| 1.00 | 0.15608703 | 0.13486530 |
| 1.20 | 0.80255950 | 0.76780740 |
| 1.48 | 4.00345756 | 3.86385858 |
| 2.00 | 5.59119469 | 5.67857720 |

不能要求两者达到机器精度一致。

---

## 5.4 低能实验数据表完整转录

以下保留 `draft.tex` 的原始引用键，包括已发现的疑似错误。

### Table I — \(pp\rightarrow pp\pi^0\)

源码 L183–213。

| \(T_p\) [GeV] | \(\sigma\) [mb] | 原文 citation key |
|---|---:|---|
| 0.28–0.31 | \((0.007–5)\times10^{-3}\) | `Bondar1995` |
| 0.28–0.33 | \((0.3–8)\times10^{-3}\) | `Meyer1990` |
| 0.29–0.33 | \((0.6–8)\times10^{-3}\) | `Meyer1992` |
| 0.31–0.43 | 0.005–0.155 | `Bilger2001` |
| 0.33–1.26 | 0.03–4.87 | `Shimizu1982` |
| 0.33–1.01 | 0.08–4.6 | `Rappenecker1995` |
| 0.397 | **0.9** | `ElSamad2006` |
| 0.6–0.86 | 2.1–4.2 | `Andree1988` |
| 0.94 | 4.48 | `Ermakov2011` |
| 0.97 | 3.7 | `Bugg1964` |
| 1.25, 2.2 | 3.74, 4.15 | `Agakishiev2012` |

其中 0.397 GeV 项的勘误见第 11 节。

### Table II — \(pp\rightarrow pp2\pi^0\)

源码 L238–260。

| \(T_p\) [GeV] | \(\sigma\) [mb] | 原文 citation key |
|---|---:|---|
| 0.65–0.78 | \((0.05–1.68)\times10^{-3}\) | `Johanson2002` |
| 0.78–1.36 | 0.002–0.2 | `Skorodko2009` |
| 0.99–1.26 | 0.02–0.12 | `Shimizu1982` |
| 1.3–1.45 | 0.16–0.35 | `Pauly2007` |
| 1.4 | 0.32 | `Adlarson2012` |
| 1.48 | 0.41 | `Eisner1965` |
| 2.0 | 0.92 | `Pickup1962` |

### Table III — \(pp\rightarrow\{pn,D\}\pi^+\pi^0\)

源码 L263–289。

| 通道 | \(T_p\) [GeV] | \(\sigma\) [mb] | 原文 citation key |
|---|---|---:|---|
| \(pn\pi^+\pi^0\) | 0.73–0.78 | \((0.83–2.29)\times10^{-3}\) | `Johanson2002` |
| 同上 | 1.1 | 0.284 | `Skorodko2009` |
| 同上 | 0.86–1.26 | 0.02–0.66 | `Shimizu1982` |
| 同上 | 1.48 | 2.37 | `Eisner1965` |
| 同上 | 2.0 | 4.07 | `Pickup1962` |
| \(D\pi^+\pi^0\) | 0.86–1.26 | 0.02–0.33 | `Shimizu1982` |
| 同上 | 1.48 | 0.43 | `Eisner1965` |

这些表格主要是数据来源清单。区间不能直接当作完整离散观测样本，更不能假设区间两端逐一对应。

---

## 5.5 Geant4 中能平均多重数 — Eq. (6)

**源码位置** `draft.tex:294–303`

定义

\[
Q_p=\frac{T_p-T_p^{\rm th}}{m_p}.
\]

则

\[
\boxed{
\left\langle n_{\pi^0}\right\rangle_{\rm G4}
=
-6\times10^{-3}
+0.237Q_p
-0.023Q_p^2
}
\tag{6}
\]

原文拟合区间

\[
1\le T_p<5\ {\rm GeV}.
\]

最终包容截面实际使用区间

\[
2\le T_p<5\ {\rm GeV}.
\]

必须区分这两个范围。

Figure 4 可以从 1 GeV 起绘制 Geant4 原生多重数；最终 \(\sigma_\pi\) 则在 2 GeV 才切换到 Geant4。

---

## 5.6 四模型高能平均多重数 — Eq. (7), Table IV

**源码位置** `draft.tex:305–341`

定义

\[
\xi_p=\frac{T_p-3\ {\rm GeV}}{m_p}.
\]

\[
\boxed{
\begin{aligned}
\left\langle n_{\pi^0}\right\rangle
={}&
a_1\xi_p^{a_4}
\left[1+\exp(-a_2\xi_p^{a_5})\right]\\
&\times
\left[1-\exp(-a_3\xi_p^{1/4})\right].
\end{aligned}
}
\tag{7}
\]

### Table IV — 逐项核对后的完整系数

源码 L322–330。

| Model | \(T_p\) [GeV] | \(a_1\) | \(a_2\) | \(a_3\) | \(a_4\) | \(a_5\) |
|---|---:|---:|---:|---:|---:|---:|
| Geant4 4.10.0 | \(\ge5\) | 0.728 | 0.596 | 0.491 | 0.2503 | 0.117 |
| Pythia 8.18 | \(>50\) | 0.652 | 0.0016 | 0.488 | 0.1928 | 0.483 |
| SIBYLL 2.1 | \(>100\) | 5.436 | 0.254 | 0.072 | 0.075 | 0.166 |
| QGSJET-I | \(>100\) | 0.908 | 0.0009 | 6.089 | 0.176 | 0.448 |

[PRD Table IV](https://ri.conicet.gov.ar/server/api/core/bitstreams/a72a0646-ecb3-4bd9-a3a6-53f6ea801fc1/content#page=5) 的可检索系数与本地源码一致。

特别注意：

- 第一指数项是 \(+\,\exp\)。
- 第二指数项是 \(-\,\exp\)。
- 第二指数内部固定为 \(\xi_p^{1/4}\)。
- 外部幂为 \(a_4\)。
- 第一指数内部幂为 \(a_5\)。
- QGSJET-I 的 \(a_3=6.089\)。
- SIBYLL 的 \(a_1=5.436\)。

原文报告 \(T_p\ge2\) GeV 时多重数拟合精度优于约 3%。

### 高能渐近行为

当两个指数项分别趋于其渐近值时，

\[
\langle n_{\pi^0}\rangle
\sim a_1\xi_p^{a_4}.
\]

理论渐近幂指数分别为

\[
0.2503,\quad0.1928,\quad0.075,\quad0.176.
\]

这些是拟合函数的数学渐近值。有限 PeV 区间内，指数修正仍可能重要。

---

## 5.7 最终包容 \(\pi^0\) 截面

**源码位置** `draft.tex:346–357`

记选定的高能模型为 \(M\)，其切换动能为 \(T_{\rm tran}\)。

| 高能选择 | \(T_{\rm tran}\) [GeV] | 解释 |
|---|---:|---|
| Geant4 | \(10^5\) | 原生有效上限 |
| Pythia | 50 | 超过该值使用 Pythia |
| SIBYLL | 100 | 超过该值使用 SIBYLL |
| QGSJET | 100 | 超过该值使用 QGSJET |

完整定义为

\[
\boxed{
\sigma_\pi(T_p)=
\begin{cases}
0,&T_p<T_p^{\rm th},\\
\sigma_{1\pi}+\sigma_{2\pi},
&T_p^{\rm th}\le T_p<2,\\
\sigma_{\rm inel}\langle n_{\pi^0}\rangle_{\rm G4,6},
&2\le T_p<5,\\
\sigma_{\rm inel}\langle n_{\pi^0}\rangle_{\rm G4,7},
&5\le T_p\le T_{\rm tran},\\
\sigma_{\rm inel}\langle n_{\pi^0}\rangle_{M,7},
&T_p>T_{\rm tran}.
\end{cases}
}
\]

所有分界数字以 GeV 为单位。

Geant4 路径没有其他模型自动接管。超过 \(10^5\) GeV 时必须表明属于外推。

Figure 5 明确将 Geant4 多重数外推至 \(10^6\) GeV，以便和其他模型比较。

### 独立数值锚点

| \(T_p\) [GeV] | \(\sigma_\pi\) [mb] | 使用的分段 |
|---:|---:|---|
| 0.3 | 0.003131646 | 单 pion |
| 0.4 | 0.075448620 | 单 pion |
| 0.56 | 1.310230963 | 单 + 双 pion |
| 0.6 | 1.957615659 | 单 + 双 pion |
| 1.0 | 4.368820900 | 单 + 双 pion |
| 1.25 | 5.228541327 | 单 + 双 pion |
| 2.0 | 9.641261205 | Geant4 Eq. (6) |
| 2.2 | 10.625580100 | Geant4 Eq. (6) |
| 3.5 | 15.399383880 | Geant4 Eq. (6) |
| 5.0 | 17.408195080 | Geant4 Eq. (7) |
| 10 | 28.996349320 | Geant4 Eq. (7) |
| 100 | 78.138208090 | Geant4 Eq. (7) |

---

## 6. Gamma-ray differential cross section

## 6.1 Factorization — Eq. (8)

**源码位置** `draft.tex:364–370`

\[
\boxed{
\frac{d\sigma_\gamma}{dE_\gamma}
(T_p,E_\gamma)
=
A_{\max}(T_p) F(T_p,E_\gamma)
}
\tag{8}
\]

其中

\[
A_{\max}(T_p)=
\max_{E_\gamma}
\frac{d\sigma_\gamma}{dE_\gamma},
\]

单位为 mb GeV\(^{-1}\)。

谱形函数无量纲，并满足

\[
0\le F\le1.
\]

---

## 6.2 运动学变量 — Eqs. (9)–(10)

**源码位置** `draft.tex:371–392`

定义

\[
Y_\gamma=
E_\gamma+\frac{m_\pi^2}{4E_\gamma},
\]

\[
Y_\gamma^{\max}
=
E_\gamma^{\max}
+
\frac{m_\pi^2}{4E_\gamma^{\max}},
\]

\[
\boxed{
X_\gamma=
\frac{Y_\gamma-m_\pi}
{Y_\gamma^{\max}-m_\pi}
}
\tag{9}
\]

### CM 系最大 pion 总能量

\[
\boxed{
E_\pi^{\max,\rm CM}
=
\frac{s-4m_p^2+m_\pi^2}{2\sqrt{s}}
}
\]

\[
P_\pi^{\max,\rm CM}
=
\sqrt{(E_\pi^{\max,\rm CM})^2-m_\pi^2}.
\]

### CM 系相对 LAB 的速度

\[
\boxed{
\gamma_{\rm CM}=
\frac{T_p+2m_p}{\sqrt{s}}
}
\]

\[
\beta_{\rm CM}
=
\sqrt{1-\gamma_{\rm CM}^{-2}}
=
\sqrt{\frac{T_p}{T_p+2m_p}}.
\]

### LAB 系最大 pion 总能量

\[
\boxed{
E_\pi^{\max,\rm LAB}
=
\gamma_{\rm CM}
\left(
E_\pi^{\max,\rm CM}
+
\beta_{\rm CM}P_\pi^{\max,\rm CM}
\right)
}
\]

\[
\gamma_\pi^{\rm LAB}
=
\frac{E_\pi^{\max,\rm LAB}}{m_\pi},
\]

\[
\beta_\pi^{\rm LAB}
=
\sqrt{1-(\gamma_\pi^{\rm LAB})^{-2}}.
\]

### 光子能量范围

\[
\boxed{
E_\gamma^{\max/\min}
=
\frac{m_\pi}{2}
\gamma_\pi^{\rm LAB}
(1\pm\beta_\pi^{\rm LAB})
}
\tag{10}
\]

### 可严格验证的恒等式

\[
\boxed{
E_\gamma^{\min}E_\gamma^{\max}
=\frac{m_\pi^2}{4}
}
\]

\[
\boxed{
Y_\gamma^{\max}=E_\pi^{\max,\rm LAB}
}
\]

\[
E_\gamma^{\max}+E_\gamma^{\min}
=E_\pi^{\max,\rm LAB}.
\]

因此可以直接使用

\[
E_\gamma^{\max}
=
\frac{
E_\pi^{\max}+
\sqrt{(E_\pi^{\max})^2-m_\pi^2}
}{2},
\]

\[
\boxed{
E_\gamma^{\min}
=
\frac{m_\pi^2}{4E_\gamma^{\max}}
}.
\]

后一表达式应作为数值实现的首选低能端点。

### 数值基准

| \(T_p\) [GeV] | \(E_\pi^{\max,\rm LAB}\) [GeV] | \(E_\gamma^{\min}\) [GeV] | \(E_\gamma^{\max}\) [GeV] |
|---:|---:|---:|---:|
| \(T_{\rm th}\) | 0.14468546 | 0.04628920 | 0.09839627 |
| 0.30 | 0.17466902 | 0.03190318 | 0.14276584 |
| 0.40 | 0.26393092 | 0.01856264 | 0.24536828 |
| 1 | 0.78574030 | 0.00584009 | 0.77990021 |
| 2 | 1.71304018 | 0.00266297 | 1.71037721 |
| 10 | 9.58674268 | \(4.75125914\times10^{-4}\) | 9.58626755 |
| 100 | 99.53722943 | \(4.57586197\times10^{-5}\) | 99.53718367 |
| \(10^6\) | 999999.5309 | \(4.55468627\times10^{-9}\) | 999999.5309 |

阈值时 CM pion 动量为零，但 LAB 中质心仍有速度。因此阈值对应的 LAB 光子窗口具有有限宽度，截面振幅趋于零。

---

## 6.3 光子谱形函数 — Eq. (11)

**源码位置** `draft.tex:394–428`

\[
\boxed{
F(T_p,E_\gamma)=
\frac{
(1-X_\gamma^{\alpha(T_p)})^{\beta(T_p)}
}{
(1+X_\gamma/C)^{\gamma(T_p)}
}
}
\tag{11}
\]

其中

\[
\boxed{
C=\frac{\lambda m_\pi}{Y_\gamma^{\max}}
}.
\]

物理支持域为

\[
E_\gamma^{\min}\le E_\gamma\le E_\gamma^{\max}.
\]

域外规定

\[
F=0.
\]

### Table V — 完整谱形参数

下表严格保留本地 arXiv v2 `draft.tex:406–422` 的分段。

| Model | \(T_p\) [GeV] | \(\lambda\) | \(\alpha(T_p)\) | \(\beta(T_p)\) | \(\gamma(T_p)\) |
|---|---|---:|---:|---:|---:|
| Exp. Data | \(T_{\rm th}\le T_p\le1\) | — | 1.0 | \(\kappa\) | 0 |
| Geant4 | \(1<T_p\le4\) | 3.00 | 1.0 | \(\mu+2.45\) | \(\mu+1.45\) |
| Geant4 | \(4<T_p\le20\) | 3.00 | 1.0 | \(\frac32\mu+4.95\) | \(\mu+1.50\) |
| Geant4 | \(20<T_p\le100\) | 3.00 | 0.5 | 4.2 | 1 |
| Geant4 | \(T_p>100\) | 3.00 | 0.5 | 4.9 | 1 |
| Pythia 8 | \(T_p>50\) | 3.50 | 0.5 | 4.0 | 1 |
| SIBYLL 2.1 | \(T_p>100\) | 3.55 | 0.5 | 3.6 | 1 |
| QGSJET-I | \(T_p>100\) | 3.55 | 0.5 | 4.5 | 1 |

**PRD 的前两行分界有所不同，详见第 11.1 节。**

### 低能 \(\kappa(T_p)\) — Eq. (14)

源码 L492–495。

\[
\theta_p=\frac{T_p}{m_p},
\]

\[
\boxed{
\kappa(T_p)=3.29-\frac15\theta_p^{-3/2}
}
\tag{14}
\]

因此低能段直接简化为

\[
\boxed{
F_{\rm low}=(1-X_\gamma)^{\kappa(T_p)}
}
\]

此时无需计算 \(\lambda\) 或 \(C\)。

### 中能 \(\mu(T_p)\) — Eq. (15)

源码 L515–519。

\[
q=\frac{T_p-1\ {\rm GeV}}{m_p},
\]

\[
\boxed{
\mu(T_p)=
\frac54 q^{5/4}\exp\left(-\frac54q\right)
}
\tag{15}
\]

可直接推导

\[
\mu(1\ {\rm GeV})=0.
\]

极大值在 \(q=1\)，即

\[
T_p=1\ {\rm GeV}+m_p
\simeq1.9382721\ {\rm GeV},
\]

\[
\mu_{\max}=\frac54e^{-5/4}
\simeq0.35813.
\]

这是一个独立、低成本的函数单元测试。

---

## 6.4 峰值函数 — Eq. (12), Table VII

**源码位置** `draft.tex:430–439, 492–495, 521–542`

\[
\boxed{
A_{\max}(T_p)=
\begin{cases}
b_0\dfrac{\sigma_\pi(T_p)}{E_\pi^{\max,\rm LAB}},
&T_{\rm th}\le T_p<1\ {\rm GeV},\\[10pt]
b_1\theta_p^{-b_2}
\exp\left[b_3\ln^2(\theta_p)\right]
\dfrac{\sigma_\pi(T_p)}{m_p},
&T_p\ge1\ {\rm GeV}.
\end{cases}
}
\tag{12}
\]

低能常数

\[
\boxed{b_0=5.9}.
\]

### Table VII — 完整峰值系数

源码 L527–537。

| Model | \(T_p\) [GeV] | \(b_1\) | \(b_2\) | \(b_3\) |
|---|---|---:|---:|---:|
| Geant4 | \(1\le T_p<5\) | 9.53 | 0.52 | 0.054 |
| Geant4 | \(T_p\ge5\) | 9.13 | 0.35 | **\(9.7\times10^{-3}\)** |
| Pythia 8 | \(T_p>50\) | 9.06 | 0.3795 | 0.01105 |
| SIBYLL | \(T_p>100\) | 10.77 | 0.412 | 0.01264 |
| QGSJET | \(T_p>100\) | 13.16 | 0.4419 | 0.01439 |

[PRD Table VII](https://ri.conicet.gov.ar/server/api/core/bitstreams/a72a0646-ecb3-4bd9-a3a6-53f6ea801fc1/content#page=10) 的可检索参数与本地源码一致。

特别容易误写的结构为

\[
\exp\left(+b_3[\ln\theta_p]^2\right).
\]

指数前为正号，外部幂 \(\theta_p^{-b_2}\) 的指数为负号。

### 展开后的 Geant4 分段

\[
A_{\max}^{\rm G4}=
\begin{cases}
5.9\,\sigma_\pi/E_\pi^{\max},&T_p<1,\\
9.53\,\theta_p^{-0.52}
e^{0.054\ln^2\theta_p}\sigma_\pi/m_p,
&1\le T_p<5,\\
9.13\,\theta_p^{-0.35}
e^{0.0097\ln^2\theta_p}\sigma_\pi/m_p,
&T_p\ge5.
\end{cases}
\]

### 数值基准

| \(T_p\) [GeV] | \(A_{\max}\) [mb GeV\(^{-1}\)] | \(A_{\max}/\sigma_{\rm inel}\) [GeV\(^{-1}\)] |
|---:|---:|---:|
| 0.3 | 0.10578128 | 1.77364730 |
| 0.4 | 1.68660365 | 0.46228811 |
| 0.6 | 26.60986871 | 1.97251361 |
| 1 | 42.93727963 | 1.90671032 |
| 2 | 68.14084832 | 2.48230978 |
| 5 | 96.90906174 | 3.33462046 |
| 10 | 130.1333580 | 4.41579287 |
| 20 | 149.6125835 | 5.01117146 |
| 50 | 169.3890325 | 5.54322901 |
| 100 | 183.2947661 | 5.86046085 |
| \(10^3\) | 233.7917201 | 6.69981683 |
| \(10^5\) | 431.1124471 | 9.00850410 |

---

## 7. Low-energy pion spectra and exact decay integral

## 7.1 Table VI — Differential cross-section data

源码 L446–469。

| \(T_p\) [GeV] | 原文 citation key |
|---:|---|
| 0.293 | `El-Samad2003pi0Spec` |
| 0.3 | `Bondar1995` |
| 0.31–0.425 | `Zloma2000pi0Spec` |
| 0.4 | `ElSamad2006` |
| 0.6–0.86 | `Andreev1994pi0Spec` |
| 0.8 | `Comptour1994pi0Spec` |
| 0.97 | `Bugg1964pi0Spec` |
| 0.989 | `Sarantsev2004pi0Spec` |

### 7.2 Figure 6 图注中的 pion 谱拟合

**源码位置** `draft.tex:479`

定义

\[
T_{\pi,\max}^{\rm CM}
=
E_\pi^{\max,\rm CM}-m_\pi,
\]

\[
x=\frac{T_\pi^{\rm CM}}{T_{\pi,\max}^{\rm CM}},
\qquad 0\le x\le1.
\]

原文使用 partial-wave expansion 与 final-state interaction 启发的三项拟合：

\[
f_1(x)=A_1x^4
\frac{\sqrt{1-x}}{1-x+B},
\]

\[
B=\frac{1\ {\rm MeV}}{T_{\pi,\max}^{\rm CM}},
\]

\[
f_2(x)=A_2x(1-x),
\]

\[
f_3(x)=A_3x^3(1-x)^{3/2}.
\]

最后

\[
\boxed{
\frac{d\sigma_\pi}{dT_\pi}
=
\frac{\sigma_\pi(T_p)}{T_{\pi,\max}^{\rm CM}}
(f_1+f_2+f_3)
}
\]

等价地

\[
\frac{d\sigma_\pi}{dx}
=
\sigma_\pi(T_p)(f_1+f_2+f_3).
\]

**关键缺失输入** \(A_1,A_2,A_3\) 的各能量拟合数值没有给出。

因此 Figure 6 不能单凭源码公式进行无偏差重建。可以数字化红色曲线或实验点重新拟合，但该过程是独立再分析。

如果要求上述谱严格积分为 \(\sigma_\pi\)，应额外检查

\[
\int_0^1(f_1+f_2+f_3)\,dx=1.
\]

论文未明确说明拟合时是否强制执行了此约束。

### 7.3 CM 到 LAB 的各向同性转换

源码 L483 明确说明，对于 \(T_p<1\) GeV，假设 CM 系中 pion 产生各向同性。

对给定的 CM pion 总能量 \(E_\pi^*\)，

\[
E_\pi^{\rm LAB}
=
\gamma_{\rm CM}
(E_\pi^*+\beta_{\rm CM}p_\pi^*\cos\theta^*).
\]

由于

\[
\frac{dP}{d\cos\theta^*}=\frac12,
\]

可以得到条件分布

\[
\frac{dP}{dE_\pi^{\rm LAB}}
=
\frac{
\mathbf 1_{[E_-,E_+]}(E_\pi^{\rm LAB})
}
{2\gamma_{\rm CM}\beta_{\rm CM}p_\pi^*},
\]

\[
E_\pm=\gamma_{\rm CM}
(E_\pi^*\pm\beta_{\rm CM}p_\pi^*).
\]

这是根据论文各向同性假设推导的可实现表达式。

### 7.4 Exact \(\pi^0\rightarrow2\gamma\) decay — Eq. (13)

**源码位置** `draft.tex:483–488`

\[
\boxed{
\frac{d\sigma_\gamma}{dE_\gamma}
=
2\int_{Y_\gamma}^{E_\pi^{\max}}
\frac{d\sigma_\pi}{dE_\pi}
\frac{dE_\pi}
{\sqrt{E_\pi^2-m_\pi^2}}
}
\tag{13}
\]

其中

\[
Y_\gamma=E_\gamma+\frac{m_\pi^2}{4E_\gamma}.
\]

因子 2 来自每个 pion 产生两个光子。论文此处采用单位分支比的近似。

#### 推荐的稳定积分变量

令

\[
E_\pi=m_\pi\cosh u,
\]

则

\[
\frac{dE_\pi}{\sqrt{E_\pi^2-m_\pi^2}}=du.
\]

因此

\[
\frac{d\sigma_\gamma}{dE_\gamma}
=
2\int_{\operatorname{arcosh}(Y_\gamma/m_\pi)}
^{\operatorname{arcosh}(E_\pi^{\max}/m_\pi)}
\left.
\frac{d\sigma_\pi}{dE_\pi}
\right|_{E_\pi=m_\pi\cosh u}
du.
\]

该形式消除了积分下端的平方根奇性，十分适合抽取为通用二体衰变 toolkit。

---

## 8. Nuclear enhancement factor

**源码位置** `draft.tex:598–669`

## 8.1 Wounded nucleon model — Eq. (16)

定义

\[
\langle n_{AB\pi^0}\rangle
=
\frac12 w_{AB}\langle n_{\pi^0}\rangle.
\]

其中

\[
\boxed{
w_{AB}
=
\frac{A\sigma_{pB}+B\sigma_{pA}}{\sigma_{AB}}
}
\tag{16}
\]

\(A,B\) 为质量数，截面均为相应的非弹性截面。

因此

\[
\frac{\sigma_\pi^{AB}}{\sigma_\pi^{pp}}
=
\frac{
A\sigma_{pB}+B\sigma_{pA}
}
{2\sigma_{\rm inel}^{pp}}.
\]

在这个组合中，\(\sigma_{AB}\) 消去。

---

## 8.2 Sihver reaction cross section — Eq. (17)

源码 L611–616。

\[
\boxed{
\sigma_R(A_p,A_t)
=
\sigma_{R0}
\left[
A_p^{1/3}+A_t^{1/3}
-\beta_0(A_p^{-1/3}+A_t^{-1/3})
\right]^2
}
\tag{17}
\]

\[
\sigma_{R0}=\pi r_0^2\simeq58.1\ {\rm mb},
\qquad r_0=1.36\ {\rm fm}.
\]

完整参数为

\[
\boxed{
\beta_0=
\begin{cases}
2.247-0.915(1+A_t^{-1/3}),
&A_p=1,\\
1.581-0.876(A_p^{-1/3}+A_t^{-1/3}),
&A_p\ne1.
\end{cases}
}
\]

适用范围：

- proton projectile，\(T_p\ge0.2\) GeV。
- nucleus projectile，\(T_p\ge0.1\) GeV/nucleon。

这些范围属于核反应截面的拟合有效性，不能直接用于证明整个增强因子在对应能量处有效。

---

## 8.3 高能核反应截面修正 — Eqs. (18)–(19)

源码 L618–628。

\[
\boxed{
\sigma_{\rm inel}(A_p,A_t,T_p)
=
\sigma_R(A_p,A_t)\mathcal G(T_p)
}
\tag{18}
\]

\[
\boxed{
\mathcal G(T_p)
=
1+\ln\left(
\max\left[
1,
\frac{\sigma_{\rm inel}^{pp}(T_p)}
{\sigma_{\rm inel}^{pp}(T_p^0)}
\right]
\right)
}
\tag{19}
\]

\[
T_p^0=10^3\ {\rm GeV/nucleon}.
\]

在本文主要能区，

\[
\mathcal G(T_p)=1
\]

一直保持到约 \(10^3\) GeV/nucleon。

本次计算在 1 PeV/nucleon 得到

\[
\mathcal G(10^6)=1.494197175.
\]

即核反应截面增加约 49.42%，与原文的约 50% 一致。

---

## 8.4 核增强因子的一般表达 — Eq. (20)

定义 projectile 与 target 的相对数丰度

\[
Y_p^i=\left(\frac{n_i}{n_p}\right)_{\rm proj},
\qquad
Y_t^j=\left(\frac{n_j}{n_H}\right)_{\rm targ}.
\]

\[
\boxed{
\epsilon(T_p)=
\sum_{i,j}Y_p^iY_t^j
\frac{
A_i\sigma(p,A_j,T_p)
+
A_j\sigma(p,A_i,T_p)
}
{2\sigma_{\rm inel}^{pp}(T_p)}
}
\tag{20}
\]

当其中一个质量数为 1 时，该 \(pp\) 截面必须使用式 (1)。

---

## 8.5 分解形式 — Eqs. (21)–(24)

源码 L635–655。

\[
\boxed{
\epsilon_c=
1+\frac12\sum_{i>p}A_iY_p^i
+\frac12\sum_{j>H}A_jY_t^j
}
\tag{21}
\]

\[
\boxed{
\epsilon_1=
\frac12\sum_{i>p}Y_p^i
\frac{\sigma_R(p,A_i)}{\sigma_R^{pp}}
+
\frac12\sum_{j>H}Y_t^j
\frac{\sigma_R(p,A_j)}{\sigma_R^{pp}}
}
\tag{22}
\]

\[
\boxed{
\epsilon_2=
\sum_{\substack{i>p\\j>H}}
Y_p^iY_t^j
\frac{
A_i\sigma_R(p,A_j)+A_j\sigma_R(p,A_i)
}
{2\sigma_R^{pp}}
}
\tag{23}
\]

这里

\[
\sigma_R^{pp}=\pi r_p^2
=10\pi\ {\rm mb}
\simeq31.4\ {\rm mb}.
\]

最终

\[
\boxed{
\epsilon(T_p)=
\epsilon_c+
(\epsilon_1+\epsilon_2)
\frac{\sigma_R^{pp}\mathcal G(T_p)}
{\sigma_{\rm inel}^{pp}(T_p)}
}
\tag{24}
\]

论文采用的光子谱缩放为

\[
A_{\max}\rightarrow\epsilon A_{\max}.
\]

因此

\[
\frac{d\sigma_\gamma^{\rm enhanced}}{dE_\gamma}
=
\epsilon(T_p)
\frac{d\sigma_\gamma^{pp}}{dE_\gamma}.
\]

该模型忽略核相互作用导致的实际光子谱形变化。

---

## 8.6 Cosmic-ray projectile abundances

**源码位置** `draft.tex:657`

参考能量 \(10\) GeV/nucleon，来源为 `Gaisser2002`。

| Projectile | \(A\) | \(Y_p\) |
|---|---:|---:|
| H | 1 | 1 |
| He | 4 | \(5.51\times10^{-2}\) |
| CNO | 14 | \(3.25\times10^{-3}\) |
| Mg–Si | 25 | \(1.61\times10^{-3}\) |
| Fe | 56 | \(3.68\times10^{-4}\) |

## 8.7 Local Galactic ISM abundances

来源为 `Meyer1985`。

| Target | \(A\) | \(Y_t\) |
|---|---:|---:|
| H | 1 | 1 |
| He | 4 | \(9.59\times10^{-2}\) |
| C | 12 | \(4.65\times10^{-4}\) |
| N | 14 | \(8.3\times10^{-5}\) |
| O | 16 | \(8.3\times10^{-4}\) |
| Ne | 20 | \(1.2\times10^{-4}\) |
| Mg | 24 | \(3.87\times10^{-5}\) |
| Si | 28 | \(3.69\times10^{-5}\) |
| S | 32 | \(1.59\times10^{-5}\) |
| Fe | 56 | \(3.25\times10^{-5}\) |

这些为相对氢或质子的数丰度，不能先归一化成总和为 1 的质量分数。

---

## 8.8 核增强独立计算基准

利用原始丰度、\(r_0=1.36\) fm 和 \(r_p=1\) fm 重新计算。

| 参数 | 论文近似值 | 独立计算 |
|---|---:|---:|
| \(\epsilon_c\) | 1.37 | 1.3685354000 |
| \(\epsilon_1\) | 0.29 | 0.2903871799 |
| \(\epsilon_2\) | 0.1 | 0.1049324541 |
| \(\epsilon(10\,{\rm GeV/n})\) | 1.79 | **1.7899584778** |

进一步得到

| \(T_p\) [GeV/n] | \(\mathcal G\) | \(\epsilon\) |
|---:|---:|---:|
| 1 | 1 | 1.920039124 |
| 2 | 1 | 1.820960509 |
| 10 | 1 | 1.789958478 |
| 100 | 1 | 1.765617182 |
| \(10^3\) | 1 | 1.724438737 |
| \(10^4\) | 1.147008146 | 1.720949873 |
| \(10^5\) | 1.315849476 | 1.710016434 |
| \(10^6\) | 1.494197175 | 1.692959318 |

从 Figure 14 的 `NucEnhancTp10GeV.eps` 黑色路径独立读取：

| \(T_p\) | EPS 估计 | 解析计算 |
|---:|---:|---:|
| 1 | 1.92048 | 1.92004 |
| 10 | 1.79034 | 1.78996 |
| 100 | 1.76603 | 1.76562 |
| \(10^4\) | 1.72132 | 1.72095 |
| \(10^6\) | 1.69332 | 1.69296 |

偏差在所列位置均小于 \(5\times10^{-4}\)，可以作为非常强的独立参考曲线。

原文给出其他核模型在 10 GeV/nucleon 的比较：

| 方法 | \(\epsilon\) |
|---|---:|
| Sihver (1993) | 1.79 |
| Letaw (1983) | 1.84 |
| Tripathi (1999) | 1.81 |
| Mori (2009), DPMJET-3 | 1.84 |

Letaw 与 Tripathi 的完整截面公式没有在本文中提供。

---

## 9. Astrophysical applications and spectral parametrization

## 9.1 Proton spectrum convolution — Eq. (25)

**源码位置** `draft.tex:673–679`

论文明确包含天体物理质子谱积分：

\[
\boxed{
\Phi_\gamma(E_\gamma)
=
4\pi n_H
\int
\frac{d\sigma_\gamma}{dE_\gamma}(T_p,E_\gamma)
J(T_p)\,dT_p
}
\tag{25}
\]

其中 \(n_H\) 是靶氢数密度。

若

\[
J(T_p)
\quad
[{\rm cm^{-2}\ s^{-1}\ sr^{-1}\ GeV^{-1}}],
\]

则

\[
\Phi_\gamma(E_\gamma)
\quad
[{\rm cm^{-3}\ s^{-1}\ GeV^{-1}}].
\]

使用 mb 时必须显式乘 \(10^{-27}\)。

### 对于质子数密度谱的等价形式

如果输入为

\[
N_p(T_p)=\frac{dn_p}{dT_p},
\]

单位为 \({\rm cm^{-3}\ GeV^{-1}}\)，则

\[
J(T_p)=\frac{\beta_pc}{4\pi}N_p(T_p).
\]

于是

\[
\boxed{
q_\gamma(E_\gamma)
=
n_Hc
\int \beta_pN_p(T_p)
\frac{d\sigma_\gamma}{dE_\gamma}
\,dT_p
}.
\]

这两个接口必须明确区分，避免重复乘以 \(4\pi\) 或 \(c\)。

若输入已经是源的总粒子谱 \(dN_p/dT_p\)，输出将是每秒每能量的 photon production rate，需要另外指定体积或几何信息才能转换为其他观测量。

---

## 9.2 Proton momentum distribution — Eq. (26)

源码 L681–685。

\[
\boxed{
J_p(p_p)
=
\frac{A}{p_p^{\alpha_p}}
\exp\left[
-\left(\frac{p_p}{p_p^{\max}}\right)^{\beta_p^{\rm cut}}
\right]
}
\tag{26}
\]

这里采用 \(\alpha_p,\beta_p^{\rm cut}\) 区分光子谱核中的同名参数。

由

\[
p_p=\sqrt{T_p(T_p+2m_p)}
\]

得到

\[
\boxed{
\frac{dp_p}{dT_p}
=
\frac{T_p+m_p}{p_p}
=
\frac{1}{\beta_p}
}.
\]

如果式 (26) 是每单位动量的微分强度，应使用

\[
J(T_p)=J_p[p_p(T_p)]\frac{dp_p}{dT_p}.
\]

原文没有显式写出这个 Jacobian。本次 Figure 15 的 EPS 对照支持加入它。

尤其在低能区，

\[
\frac{dp_p}{dT_p}\ne1.
\]

不能因为高能近似 \(p_p\simeq T_p\) 而在整个区间省略它。

---

## 9.3 低能 photon spectrum — Eq. (27)

源码 L693–697。

\[
\boxed{
\Phi_\gamma(E_\gamma)
=
B E_\gamma^{\eta_s}
\left(
1+\frac{2E_\gamma}{m_\pi}
\right)^{-\delta_s}
}
\tag{27}
\]

经验关系为

\[
\boxed{\eta_s\simeq0.1+0.9\alpha_p}
\]

\[
\boxed{\delta_s\simeq2\eta_s}.
\]

论文报告，在定义的低能拟合范围内，各高能模型均可达到优于约 5% 的拟合精度。

若严格取

\[
\delta_s=2\eta_s,
\]

令

\[
z=\frac{2E_\gamma}{m_\pi},
\]

则

\[
\Phi_\gamma\propto
\left[\frac{z}{(1+z)^2}\right]^{\eta_s}.
\]

该表达式在 \(z\rightarrow z^{-1}\) 下严格不变。

因此谱的两侧斜率分别为

\[
\Phi_\gamma\propto
\begin{cases}
E_\gamma^{+\eta_s},&E_\gamma\ll m_\pi/2,\\
E_\gamma^{-\eta_s},&E_\gamma\gg m_\pi/2.
\end{cases}
\]

应注意这种低能拟合的有效范围。不能把此式任意延拓到高能截止区。

---

## 9.4 高能截止 — Eq. (28)

源码 L700–704。

\[
\boxed{
\Phi_\gamma(E_\gamma)
=
\frac{A'}{E_\gamma^{\alpha'}}
\exp\left[
-\left(\frac{E_\gamma}{E_{\gamma,\rm cut}}\right)^{\beta'}
\right]
}
\tag{28}
\]

原文使用 \(E_\gamma^{\max}\) 表示这里的拟合截止尺度。建议在实现中改名为 `egamma_cut_gev`，避免与式 (10) 的运动学上限混淆。

经验关系为

\[
\boxed{
\beta'=\frac{a\beta}{\beta+b}
}
\]

其中 \(\beta\) 为入射质子谱的截止指数。

因此

\[
\lim_{\beta\rightarrow\infty}\beta'=a.
\]

### Table VIII — 完整截止系数

源码 L712–729。

| \(\alpha_p\) | Geant \(a\) | Geant \(b\) | Pythia \(a\) | Pythia \(b\) | SIBYLL \(a\) | SIBYLL \(b\) | QGSJET \(a\) | QGSJET \(b\) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 1.0 | 1.0 | 1.1 | 1.2 | 1.2 | 1.2 | 1.1 | 1.1 |
| 1.75 | 1.1 | 1.1 | 1.2 | 1.3 | 1.3 | 1.3 | 1.2 | 1.2 |
| 2.0 | 1.3 | 1.1 | 1.4 | 1.4 | 1.5 | 1.4 | 1.3 | 1.3 |
| 2.25 | 1.4 | 1.2 | 1.5 | 1.5 | 1.6 | 1.4 | 1.4 | 1.3 |
| 2.5 | 1.5 | 1.1 | 1.7 | 1.7 | 1.7 | 1.5 | 1.5 | 1.4 |

对于 Figure 15 的参数 \(\alpha_p=2,\ \beta=1\)：

| 模型 | 预测 \(\beta'\) |
|---|---:|
| Geant4 | 0.61904762 |
| Pythia | 0.58333333 |
| SIBYLL | 0.62500000 |
| QGSJET | 0.56521739 |

原文报告截止区拟合精度优于约 20%。

需要注意，表中没有提供每个组合的 \(A'\)、\(\alpha'\)、\(E_{\gamma,\rm cut}\)、拟合权重及协方差，因此只能精确计算给定经验关系，无法逐项重建原始统计拟合。

---

## 9.5 \(\delta\)-function approximation — Eq. (29)

源码 L706–710。

作者取

\[
E_\pi=K_\delta T_p,
\qquad K_\delta=0.17.
\]

\[
\boxed{
\frac{d\sigma_\pi}{dE_\pi}
=
\sigma_{\rm inel}(T_p)
\delta(E_\pi-K_\delta T_p)
}
\tag{29}
\]

将式 (29) 代入式 (13)：

\[
\boxed{
\frac{d\sigma_{\gamma,\delta}}{dE_\gamma}
=
\frac{2\sigma_{\rm inel}(T_p)}
{\sqrt{(K_\delta T_p)^2-m_\pi^2}}
\mathbf 1_{Y_\gamma\le K_\delta T_p}
}
\]

只有在

\[
K_\delta T_p\ge m_\pi
\]

时才存在物理实数解。

故此近似的有效起点是

\[
\boxed{
T_p\ge\frac{m_\pi}{0.17}
=0.79398117647\ {\rm GeV}.
}
\]

它高于真实 \(pp\) pion 阈值。

对于固定 \(T_p\)，光子谱为 top-hat，端点是

\[
E_{\gamma,\pm}^{\delta}
=
\frac{
K_\delta T_p\pm
\sqrt{(K_\delta T_p)^2-m_\pi^2}
}{2}.
\]

对应严格积分关系为

\[
\int
\frac{d\sigma_{\gamma,\delta}}{dE_\gamma}
dE_\gamma
=
2\sigma_{\rm inel},
\]

\[
\int E_\gamma
\frac{d\sigma_{\gamma,\delta}}{dE_\gamma}
dE_\gamma
=
K_\delta T_p\sigma_{\rm inel}.
\]

这些关系非常适合作为积分代码的独立解析测试。

---

## 10. Independent numerical survey

本节数值来自本次独立计算。除明确标注为 EPS 的值外，均为从论文公式推导得到的回归锚点，不应标为作者发表的原始数据。

## 10.1 四模型的包容 pion 截面

单位 mb。

| \(T_p\) [GeV] | Geant4 | Pythia | SIBYLL | QGSJET |
|---:|---:|---:|---:|---:|
| \(100^+\) | 78.13821 | 78.11342 | 77.92364 | 128.03175 |
| \(10^3\) | 172.04064 | 159.93585 | 155.91188 | 213.85087 |
| \(10^4\) | 348.78915 | 292.26931 | 298.47986 | 365.00421 |
| \(10^5\) | 694.31913 | 479.99765 | 530.61071 | 617.13583 |
| \(10^6\) | 1408.88863* | 688.67633 | 855.78897 | 977.94443 |

\* Geant4 外推。

\(100^+\) 表示从高能侧评价对应分支。

### 平均多重数

| \(T_p\) [GeV] | Geant4 | Pythia | SIBYLL | QGSJET |
|---:|---:|---:|---:|---:|
| \(100^+\) | 2.49830 | 2.49751 | 2.49144 | 4.09354 |
| \(10^3\) | 4.93020 | 4.58331 | 4.46800 | 6.12837 |
| \(10^4\) | 8.62883 | 7.23056 | 7.38421 | 9.02998 |
| \(10^5\) | 14.50846 | 10.03001 | 11.08761 | 12.89564 |
| \(10^6\) | 24.63107* | 12.03987 | 14.96144 | 17.09704 |

在 100 GeV 高能侧

\[
\frac{n_{\rm QGSJET}}{n_{\rm Geant4}}
\simeq1.63853.
\]

与论文约 1.7 的描述一致。

原文 L352 还提到高能模型差异小于约 30%。这一结论依赖模型选择及相对差异的分母。例如在 \(10^5\) GeV，以 Pythia 为分母时 Geant4 高约 44.65%。不能把 30% 设为所有模型配对、所有能量的硬上限。

---

## 10.2 四模型光子截面

### 峰值 \(A_{\max}\)

单位 mb GeV\(^{-1}\)。

| \(T_p\) [GeV] | Geant4 | Pythia | SIBYLL | QGSJET |
|---:|---:|---:|---:|---:|
| \(100^+\) | 183.29477 | 163.16756 | 172.11472 | 312.20976 |
| \(10^3\) | 233.79172 | 187.49077 | 187.13805 | 277.23276 |
| \(10^4\) | 304.32851 | 216.18738 | 222.60832 | 293.02490 |
| \(10^5\) | 431.11245 | 251.87580 | 281.16106 | 357.37892 |
| \(10^6\) | 689.96967* | 288.23706 | 368.39014 | 475.85241 |

### 固定 \(E_\gamma/T_p=0.1\) 的微分截面

单位 mb GeV\(^{-1}\)。

| \(T_p\) [GeV] | Geant4 | Pythia | SIBYLL | QGSJET |
|---:|---:|---:|---:|---:|
| \(10^3\) | 0.14669440 | 0.19307727 | 0.22753588 | 0.23945290 |
| \(10^4\) | 0.01912946 | 0.02231932 | 0.02713825 | 0.02537301 |
| \(10^5\) | 0.00271037 | 0.00260104 | 0.00342855 | 0.00309532 |
| \(10^6\) | 0.00043379* | 0.00029766 | 0.00044924 | 0.00041215 |

这说明高能模型的差异同时来自归一化和谱形。仅比较 \(\sigma_\pi\) 无法覆盖全部模型不确定性。

---

## 10.3 光子数和能量矩检验

定义

\[
M_k(T_p)
=
\int_{E_{\min}}^{E_{\max}}
E_\gamma^k
\frac{d\sigma_\gamma}{dE_\gamma}\,dE_\gamma.
\]

定义两个诊断量

\[
R_N=\frac{M_0}{2\sigma_\pi},
\]

\[
K_\gamma=\frac{M_1}{T_p\sigma_{\rm inel}}.
\]

\(R_N\) 测量相对于纯 \(\pi^0\rightarrow2\gamma\) 近似的光子数归一性。\(K_\gamma\) 是拟合核推导出的有效光子能量分数。

计算使用 \(\ln E_\gamma\) 变量，在 \(m_\pi/2\) 处分割，由独立自适应积分完成。

| \(T_p\) [GeV] | 模型 | \(R_N\) | \(K_\gamma\) |
|---:|---|---:|---:|
| 0.28 | Low | 0.614721 | **31.054430** |
| 0.30 | Low | 0.929464 | 0.024611 |
| 0.40 | Low | 1.097138 | 0.010419 |
| 0.60 | Low | 1.046968 | 0.061257 |
| 1.00 | arXiv 等号 | 1.229322 | 0.086786 |
| 2 | Geant4 | 0.952314 | 0.078170 |
| 5 | Geant4 | 1.013976 | 0.085869 |
| 10 | Geant4 | 1.060815 | 0.114826 |
| 100 | Geant4 | 1.039806 | 0.133968 |
| \(10^3\) | Geant4 | 1.052454 | 0.130603 |
| \(10^3\) | Pythia | 1.099757 | 0.165913 |
| \(10^3\) | SIBYLL | 1.184408 | 0.195946 |
| \(10^3\) | QGSJET | 1.172276 | 0.208199 |
| \(10^6\) | Pythia | 1.052246 | 0.158697 |
| \(10^6\) | SIBYLL | 1.114968 | 0.239588 |
| \(10^6\) | QGSJET | 1.214452 | 0.222994 |

### 物理解读

对于严格归一的 pion 谱和精确两光子衰变积分，有

\[
M_0=2\sigma_\pi,
\]

\[
M_1=
\int E_\pi
\frac{d\sigma_\pi}{dE_\pi}dE_\pi
=
\sigma_\pi\langle E_\pi\rangle.
\]

若进一步满足

\[
\sigma_\pi
=
\langle n_{\pi^0}\rangle\sigma_{\rm inel},
\]

则

\[
M_1=
\sigma_{\rm inel}
\langle n_{\pi^0}\rangle
\langle E_{\pi^0}\rangle.
\]

上述严格关系应在独立 decay toolkit 中验证。

论文式 (8)–(12) 是独立经验拟合，且高能光子包含其他次级产生贡献，因此 \(R_N=1\) 并非其强制约束。

尤其不能通过重新归一化 \(A_{\max}\) 来人为消除这些偏差，否则将改变论文参数化。

---

## 10.4 Figure 15 独立卷积试算

### 论文指定参数

`draft.tex:731–734`

\[
\alpha_p=2,\qquad
\beta_p^{\rm cut}=1,
\qquad
p_p^{\max}=10^4\ {\rm GeV}/c.
\]

EPS 图例及文件名表明采用 Geant4。

### 本次额外声明的数值选择

- 使用 Geant4 组合参数化。
- 将动量谱转换为每单位动能的谱，包含 \(dp/dT_p\)。
- 质子动能积分上限 \(10^5\) GeV。
- `float64`。
- 在 0.56、1、2、4、5、20、50、100 GeV 处分段。
- 每段对 \(\ln T_p\) 做 64 点 Gauss–Legendre 积分。
- 使用 128 点进行独立加密。
- 有效归一化取 \(4\pi n_HA\,10^{-27}=1\)，能量以 GeV 数值计算。

论文没有单独给出 \(A\) 与 \(n_H\)。最后一项用于重建图中数值尺度，无法唯一确定其物理源参数。

### 黑色曲线对照

| \(E_\gamma\) [GeV] | EPS 读出 \(E_\gamma^2\Phi_\gamma\) | 本次计算 | 相对差异 |
|---:|---:|---:|---:|
| 0.01 | 0.00133695 | 0.00133428 | −0.20% |
| 0.02 | 0.01333604 | 0.01327830 | −0.43% |
| 0.0674884 | 0.28422725 | 0.28307745 | −0.40% |
| 0.1 | 0.58224762 | 0.58050066 | −0.30% |
| 0.2 | 1.51252670 | 1.50937821 | −0.21% |
| 0.5 | 2.89484281 | 2.88936989 | −0.19% |
| 1 | 3.60155253 | 3.59564134 | −0.16% |
| 10 | 4.05496760 | 4.04887623 | −0.15% |
| 100 | 3.44387015 | 3.44190886 | −0.06% |
| 1000 | 1.37839940 | 1.37946229 | +0.08% |
| 10000 | 0.03161002 | 0.03161070 | +0.002% |

EPS 数值来自 MATLAB `MP stroke` 相对坐标路径的重新累计及对数坐标轴标定。图形坐标具有量化和插值误差。

**11 个测试点的最大绝对相对差异约 0.433%。**

将积分节点从 64 增加至 128，上述测试点中的最大相对变化约为

\[
2.7\times10^{-11}.
\]

将质子上限从 \(10^5\) 外推至 \(10^6\) GeV，影响最大的列出测试点为 \(E_\gamma=10^4\) GeV，相对变化约 0.0364%。

### Jacobian 的独立辨别

| \(E_\gamma\) [GeV] | EPS | 包含 Jacobian | 忽略 Jacobian |
|---:|---:|---:|---:|
| 0.02 | 0.0133360 | 0.0132783 | 0.0127071 |
| 0.0674884 | 0.2842272 | 0.2830775 | 0.2668746 |
| 0.1 | 0.5822476 | 0.5805007 | 0.5478017 |
| 0.2 | 1.5125267 | 1.5093782 | 1.4393492 |

在对称峰处，省略 Jacobian 将使结果较图中值低约 6.1%。

### 核增强及 \(\delta\) 对照的剩余问题

直接将式 (24) 使用到阈值会产生不可积行为。因此本次试算对核增强额外采用了

\[
\epsilon_{\rm trial}(T)=\epsilon(\max[T,1\ {\rm GeV}]).
\]

这只是敏感性测试，论文没有指定该选择。

| \(E_\gamma\) [GeV] | EPS enhanced/full | 试算 enhanced/full |
|---:|---:|---:|
| 0.0674884 | 1.79178 | 1.82768 |
| 0.1 | 1.79178 | 1.82715 |
| 1 | 1.77882 | 1.78411 |
| 10 | 1.74894 | 1.75460 |
| 100 | 1.72373 | 1.72789 |
| 1000 | 1.71956 | 1.72158 |

低能存在约 2% 的系统差异，建议保留为待解释现象。

\(\delta\)-approximation 在对称峰处得到

\[
\frac{\Phi_{\gamma,\delta}}
{\Phi_{\gamma,\rm full}}
\simeq2.848,
\]

EPS 读出约为 2.33。两者支持论文所谓峰附近约三倍的差异量级，但尚未实现逐点高精度一致。

这两条曲线不应在 Stage 2 承诺零偏差复现。

---

## 11. Critical errata and continuity audit

下面按对计算结果的潜在影响排序。

### 11.1 P0 — Table V 在 1 GeV 的版本差异

**位置** `draft.tex:408,410,434–436,441`

本地 arXiv v2 规定

\[
T_{\rm th}\le T_p\le1
\quad\Rightarrow\quad
F=F_{\rm low},
\]

\[
1<T_p\le4
\quad\Rightarrow\quad
F=F_{\rm G4}.
\]

但式 (12) 的峰值在 \(T_p=1\) 时已经使用 Geant4 系数。

[PRD Table V，第 7 页](https://ri.conicet.gov.ar/server/api/core/bitstreams/a72a0646-ecb3-4bd9-a3a6-53f6ea801fc1/content#page=7) 的可检索版本将分界改为

\[
T_{\rm th}\le T_p<1,
\]

\[
1\le T_p\le4.
\]

在 \(T_p=1\) GeV、\(E_\gamma=0.2\) GeV：

| 方案 | 微分截面 [mb GeV\(^{-1}\)] |
|---|---:|
| arXiv Table V + Eq. (12) | 27.36538072 |
| PRD Table V + Eq. (12) | 21.48816646 |
| Figure 10 EPS 红线 | 约 21.26755 |

arXiv 分界给出的结果比 PRD 分界高约 27.35%。

在 \(E_\gamma=0.01\) GeV，两个分支分别为

\[
4.74020428,\qquad2.79622682.
\]

此时相差约 69.5%。

**建议** 采用 PRD 分界作为最终默认设置，同时在复现元数据中记录 arXiv 原式，并保留该等号点的版本回归测试。

---

### 11.2 P0 — 极近阈值的截面与能量预算不自洽

**位置** `draft.tex:120, 155–169, 434, 493`

令

\[
\Delta=T_p-T_p^{\rm th}.
\]

由式 (1) 得

\[
\sigma_{\rm inel}\propto\Delta^3.
\]

由式 (3) 得

\[
\eta\propto\Delta^{1/2}.
\]

因为 Breit–Wigner 在阈值附近有限，

\[
\sigma_{1\pi}\propto\Delta^{1.95/2}
=\Delta^{0.975}.
\]

因此

\[
\boxed{
\frac{\sigma_{1\pi}}{\sigma_{\rm inel}}
\propto\Delta^{-2.025}
}
\]

在数学上必然发散。

独立求根得到

\[
\sigma_{1\pi}=\sigma_{\rm inel}
\]

的近阈值交点约为

\[
\boxed{T_p=0.2832554993\ {\rm GeV}}.
\]

在真实阈值至该交点之间，单 pion 经验截面超过总非弹性经验截面。

例如

\[
T_p=0.28\ {\rm GeV}
\]

时

\[
\sigma_{\rm inel}=3.6892\times10^{-7}\ {\rm mb},
\]

\[
\sigma_\pi=3.7228\times10^{-5}\ {\rm mb},
\]

\[
\frac{\sigma_\pi}{\sigma_{\rm inel}}
\simeq100.91.
\]

且有效光子能量分数为

\[
K_\gamma\simeq31.05>1.
\]

这是经验公式组合的物理适用性问题。提高积分精度不能消除此现象。

**处理要求**

- 保留 paper-faithful 计算结果。
- 单独标出极近阈值的物理失效区。
- 不允许静默裁剪 \(\sigma_\pi\) 或重新归一化。
- 不能将整个开区间 \(T_p>T_{\rm th}\) 宣称为已经通过严格物理守恒验证。

---

### 11.3 P0 — 核增强在低能处发散

**位置** `draft.tex:650,669,758,770`

近阈值

\[
\epsilon\propto\Delta^{-3}.
\]

同时

\[
A_{\max}\propto\Delta^{0.975}.
\]

所以增强后的幅度近似为

\[
\epsilon A_{\max}\propto\Delta^{-2.025}.
\]

对于位于阈值 LAB 光子窗口内部、谱形极限非零的光子能量，该行为在质子能量积分中不可积。

数值示例：

| \(T_p\) [GeV/n] | Eq. (24) 直接计算的 \(\epsilon\) |
|---:|---:|
| 0.28 | \(3.3664\times10^7\) |
| 0.29 | 1369.73 |
| 0.30 | 209.60 |
| 0.40 | 4.77260 |
| 0.60 | 2.28915 |
| 1.00 | 1.92004 |
| 10.0 | 1.78996 |

原文作者明确认识到这一局限。

原因涉及低能 Glauber approximation 失效、核子内部运动、相干碰撞以及 subthreshold pion production。

**建议默认规则**

- `pp` 核本身保留到真实阈值。
- 核增强单独作为可选模型。
- 默认对 \(T_p<1\) GeV/nucleon 明确报告适用性风险。
- 对于源谱积分，必须显式指定低能核增强策略。
- 若要进行物理上完整的低能核反应研究，需要独立的 \(pA\)、\(AA\) 产生模型。

不应把任意常数冻结方案描述为本文正式给出的过渡公式。

---

### 11.4 P1 — Table I 的 397 MeV 数据错误

**位置** `draft.tex:202`

原文为

```latex
0.397 & & 0.9 & \cite{ElSamad2006}
```

本地 `draft.bbl` 确认该引用对应 COSY-TOF Collaboration，Eur. Phys. J. A30, 443 (2006)，arXiv:nucl-ex/0609011。

[原始实验论文 Table 1](https://arxiv.org/pdf/nucl-ex/0609011#page=4) 给出

\[
\sigma(pp\rightarrow pp\pi^0)
=
0.100(7)\ {\rm mb}.
\]

测量动能明确为 397 MeV。

| 来源 | \(\sigma\) [mb] |
|---|---:|
| Kafexhiu Table I | 0.9 |
| 原实验 | \(0.100\pm0.007\) |
| 本文 Eq. (2) 独立计算 | 0.07036269 |

原表记录是原实验中心值的 9 倍。

PRD 可检索 Table I 中仍显示 0.9，因此不能假设期刊版本已经修复。

**判定** 有原始文献支持的表格数值错误。

该错误影响数据基准与再拟合，不直接改变式 (2) 已发表的系数。

---

### 11.5 P1 — 所有分段连续性定量审计

记

\[
\Delta_{\rm rel}f
=
100\left(\frac{f(T_b^+)}{f(T_b^-)}-1\right)\%.
\]

以下为固定边界 \(T_b\) 的解析左右极限。\(F\) 在固定 \(X_\gamma=0.5\) 处比较。

| 边界 [GeV] | 切换内容 | \(\Delta\sigma_\pi\) | \(\Delta A_{\max}\) | \(\Delta F\) | \(\Delta(A_{\max}F)\) |
|---:|---|---:|---:|---:|---:|
| 0.56 | 双 pion 开启 | +0.176% | +0.176% | 0 | +0.176% |
| 1 | 低能 → Geant4 谱核 | 0 | **+30.887%** | −40.966% | −22.732% |
| 2 | 实验截面 → Geant4 多重数 | −0.700% | −0.700% | 0 | −0.700% |
| 4 | Geant4 谱形切换 | 0 | 0 | **−84.310%** | −84.310% |
| 5 | 多重数及峰值系数切换 | −0.858% | **+11.508%** | 0 | +11.508% |
| 20 | \(\alpha:1\rightarrow0.5\) | 0 | 0 | −10.757% | −10.757% |
| 50 | Geant4 → Pythia | +2.064% | −7.985% | +48.745% | +36.868% |
| 100 | Geant4 内部 \(\beta\) 切换 | 0 | 0 | −57.665% | −57.665% |
| 100 | Geant4 → SIBYLL | −0.275% | −6.099% | +146.854% | +131.797% |
| 100 | Geant4 → QGSJET | **+63.853%** | **+70.332%** | −18.252% | +39.243% |

原文相关位置：

- 0.56 GeV — L222–225
- 1 GeV — L408–410、L434–436、L529
- 2 GeV — L348
- 4 GeV — L410–412
- 5 GeV — L298–310、L529–531
- 20 GeV — L412–414
- 50 GeV — L326、L348、L418、L533
- 100 GeV — L328–330、L348、L414–422、L535–537

### 分段差异的物理解读

高 \(X_\gamma\) 处的相对跳跃很大，但部分位置的绝对光子截面已经较小。

例如 4 GeV 时，在 \(E_\gamma=0.2\) GeV 处的左右极限为

\[
60.51382\rightarrow56.15896,
\]

约下降 7.20%，明显小于固定 \(X_\gamma=0.5\) 时的相对变化。

因此需要同时报告：

- 峰值绝对变化。
- 固定 \(E_\gamma\) 变化。
- 固定 \(X_\gamma\) 变化。
- 积分矩变化。
- 对完整质子谱卷积的影响。

这些间断存在于已发表的分段处方中，不能全部归因于软件实现错误。

---

### 11.6 P1 — Figure 10 的红线并非所有能量都由最终组合公式精确生成

针对 `Geant4Tp*GeV.eps` 的主图红色绘图路径，读取 \(E_\gamma\simeq m_\pi/2\) 处的值。

| \(T_p\) [GeV] | EPS 峰值估计 | 最终组合式 | 公式相对 EPS |
|---:|---:|---:|---:|
| 1 | 42.442 | 42.937 | +1.17% |
| 2 | 76.078 | 68.141 | −10.43% |
| 5 | 105.125 | 96.909 | −7.82% |
| 20 | 156.178 | 149.613 | −4.20% |
| 100 | 181.741 | 183.295 | +0.85% |

单位为 mb GeV\(^{-1}\)。

Pythia 50 GeV 面板的 EPS 峰值约为 156.49，Pythia 原生拟合高能侧极限约为 155.86，差异约 −0.40%。

这说明：

- Figure 11 的 50 GeV 面板应作为 Pythia 单模型测试。
- 它不能直接当作最终混合模型在等号点的测试。
- Figure 10 某些面板很可能使用了单独的模型归一化或不同计算输入，但缺少作者生成脚本，不能确证原因。

**结论** 谱形和幅度必须拆开比较，不能笼统宣称所有红线可以零偏差复现。

---

### 11.7 P1 — 自然对数与常用对数

**位置** `draft.tex:120,435,625`

论文统一写作 `\log`。

将式 (1) 的对数误写为 \(\log_{10}\)：

| \(T_p\) [GeV] | 正确 \(\ln\) [mb] | 错误 \(\log_{10}\) [mb] |
|---:|---:|---:|
| 10 | 29.46999 | 29.54375 |
| 100 | 31.27651 | 29.42107 |
| \(10^3\) | 34.89524 | 29.56151 |
| \(10^5\) | 47.85616 | 30.91995 |
| \(10^6\) | 57.19964 | 32.13916 |

在 1 PeV 处，总截面低估约 43.81%。

对于 Pythia 的 \(A_{\max}\) 指数项，在 \(10^6\) GeV 单独误用 \(\log_{10}\) 会使该因子只剩正确结果的约 17.78%。

应统一使用 `np.log`、`np.log1p`。

---

### 11.8 P1 — 近阈值数值消减误差

**位置** `draft.tex:120,160,383–390`

式 (3) 应进行代数因式分解：

\[
\begin{aligned}
& (s-m_\pi^2-4m_p^2)^2-16m_\pi^2m_p^2\\
={}&
[s-(2m_p+m_\pi)^2]
[s-(2m_p-m_\pi)^2].
\end{aligned}
\]

进一步写为

\[
D=2m_p(T_p-T_{\rm th}),
\]

\[
\boxed{
P_\pi^*=
\frac{\sqrt{D(D+8m_pm_\pi)}}{2\sqrt{s}}
}
\]

对于 inelastic threshold factor，稳定表达为

\[
1-\left(\frac{T_{\rm th}}{T_p}\right)^{1.9}
=
-\operatorname{expm1}
\left[
-1.9\ln\left(1+\frac{T_p-T_{\rm th}}{T_{\rm th}}\right)
\right].
\]

这能显著减少近阈值的相减误差。

---

### 11.9 P1 — \(X_\gamma\) 在峰值及端点的稳定计算

**位置** `draft.tex:374–376,397`

直接计算 \(Y_\gamma-m_\pi\) 在峰值附近会发生数值消减。

建议使用严格等价式

\[
\boxed{
Y_\gamma-m_\pi
=
\frac{(E_\gamma-m_\pi/2)^2}{E_\gamma}
}
\]

因此

\[
X_\gamma=
\frac{(E_\gamma-m_\pi/2)^2}
{E_\gamma(E_\pi^{\max}-m_\pi)}.
\]

也可以令

\[
z=\ln\frac{2E_\gamma}{m_\pi},
\]

则

\[
Y_\gamma=m_\pi\cosh z,
\]

\[
X_\gamma=
\frac{2m_\pi\sinh^2(z/2)}
{E_\pi^{\max}-m_\pi}.
\]

对于 \(X_\gamma\rightarrow1\)：

\[
1-X_\gamma^\alpha
=
-\operatorname{expm1}(\alpha\ln X_\gamma).
\]

式 (11) 在物理端点本身没有发散，反而趋于零。

真正的风险是浮点误差导致 \(X_\gamma>1\)，使负数的非整数幂产生 NaN。

建议：

1. 先判断光子能量是否位于物理窗口。
2. 域外直接返回零。
3. 精确峰值返回 \(F=1\)。
4. 精确端点返回 \(F=0\)。
5. 仅允许在明确的浮点误差容限内修正 \(X_\gamma\) 越界。
6. 对真实输入错误与数值异常显式报告。

当 \(\alpha=0.5\) 时，\(\sqrt{X_\gamma}\) 对峰值附近的 \(|E_\gamma-m_\pi/2|\) 成正比，因此峰值允许存在 cusp。梯度算法不得假设整个谱核在峰值处可微。

---

### 11.10 P2 — 双 pion 经验开启点与物理阈值

**位置** `draft.tex:225,233`

\(pp\rightarrow pp2\pi^0\) 的精确固定靶阈值为

\[
T_{\rm th}^{2\pi^0}
=
4m_\pi+\frac{2m_\pi^2}{m_p}
=
0.5787418553\ {\rm GeV}.
\]

原文采用 0.56 GeV 经验开启点，比该阈值低约 18.74 MeV。

式 (5) 在 0.56 GeV 直接得到

\[
\sigma_{2\pi}=0.002306697\ {\rm mb}.
\]

对应总 \(\sigma_\pi\) 发生约 0.176% 跳跃。

另外，Figure 3 的混合带电通道拟合含负 \(a_2\)，在 0.56 GeV 延拓得到

\[
\sigma_{X\pi^+\pi^0}\simeq-0.00093549\ {\rm mb}.
\]

这是排他拟合超出数据覆盖范围的非物理行为。不能用该排他函数替代最终包容拟合。

---

### 11.11 P2 — 其他排版与叙述问题

| 源码行号 | 发现 | 处理 |
|---|---|---|
| L219 | `Equation~{eq:XS2pi}` 缺失 `\ref` | 指向 Eq. (5)，不影响数值 |
| L309–310 | 换行前后均有 `\times` | 只对各因子相乘一次 |
| L348 | arXiv 使用 \(T_p\le T_{\rm tran}\)，PRD 可检索正文中间区间使用 \(<\) | 使用明确的统一等号归属，避免无人覆盖的点 |
| L512、577 | Kamae 低能适用范围分别出现 0.488 GeV 与 0.448 的不同写法 | [Kamae 原文](https://arxiv.org/pdf/astro-ph/0605581) 给出 0.488 GeV 到 512 TeV |
| L630 | 核反应比值内联表达式括号不完整 | 以 Eq. (20) 或 PRD 修订的完整括号为准 |
| L687、760 | 光子谱每 decade 硬化约 0.04 与 4% 两种表述 | 将 0.04 视为近似指数变化量，单独测试 |
| L702 | \(E_\gamma^{\max}\) 同时用于 phenomenological cutoff | 与运动学端点使用不同代码变量 |
| L742 | 概括为所有截面拟合优于 3% | 保留 L314、341 的局部精度条件 |

本次没有发现 Table IV、Table VII、Table VIII 与线上 PRD 可检索版本之间的系数差异。没有足够证据将 Table V 中 \(4.95\)、\(1.50\) 或 Table VII 中 \(0.0097\) 判为印刷错误。

---

## 12. Complete figure inventory and reproducibility

以下为原图 captions 的逐图中文整理，包含图注中的物理内容、模型、比较对象和可复现边界。

### Figure 1 — Total \(pp\) inelastic cross section

**源码** L127–130  
**EPS** `Xsinel.eps`

- 横轴 \(T_p\)，约 \(10^{-1}\)–\(10^8\) GeV。
- 纵轴 \(\sigma_{\rm inel}\)，0–80 mb。
- 实验点来自 PDG 截面汇编，包括 LHC TOTEM 数据。
- 红色实线为本文式 (1) 的 \(\chi^2\) 拟合。
- 绿色虚线为 Kelner (2006)。
- 蓝色点划线为 Kamae (2006)。

**复现能力** 本文红线可直接计算，实验点及另外两条曲线需要 EPS 数字化或相应外部文献。

---

### Figure 2 — Single pion production

**源码** L175–179  
**EPS** `1pi0.eps`, `1pi0C.eps`

- 全能区面板展示 Table I 的单 pion 产生数据及式 (2)。
- 阈值放大面板覆盖约 0.28–0.40 GeV。
- 比较 Dermer (1986) 的参数化。
- 原文认为 Dermer 在约 0.3 GeV 附近可高出数据约 70%。

**复现能力** 本文单 pion 曲线可直接计算。两份 EPS 使用压缩 PostScript 表达，需专门解析或从 PDF 矢量图恢复参考点。本次未完成这两份文件的路径解码。

---

### Figure 3 — Two-pion production channels

**源码** L229–235  
**EPS**

- `XS2pi0.eps`
- `XSpippi0.eps`
- `FitXS2pi.eps`

上左为 \(pp2\pi^0\)，上右为 \(pn\pi^+\pi^0+D\pi^+\pi^0\)。两者使用图注中的双 logistic 函数。

下方面板比较

\[
2\sigma_{pp2\pi^0}+\sigma_{X\pi^+\pi^0}
\]

与式 (5)。

横轴约 0.5–2 GeV，纵轴为对数截面。

原文指出双 pion 贡献在 \(T_p>1.2\) GeV 后更重要。

**复现能力** 三个面板的解析拟合曲线全部可重建。实验散点和加权和数据仍需数字化或回到原实验。

---

### Figure 4 — Average \(\pi^0\) multiplicity

**源码** L336–342

| 面板 | EPS | 模型 |
|---|---|---|
| 上左 | `Geant4Multip.eps` | Geant4 |
| 上右 | `Pythia8Multip.eps` | Pythia |
| 下左 | `SIBYLLMultip.eps` | SIBYLL |
| 下右 | `QGSJETMultip.eps` | QGSJET |

横轴为质子动能，纵轴为 \(\langle n_{\pi^0}\rangle\)，附拟合比值小图。

Geant4 从 1 GeV 至 \(10^5\) GeV，Pythia、SIBYLL、QGSJET 主要覆盖高能区，延伸到相应模拟或参数化上限。

原文报告高于 2 GeV 的多重数拟合误差优于约 3%。Geant4 在 2 GeV 以下误差较大，因此最终组合截面使用实验数据。

**复现能力** 拟合线完全解析，模型点可由 EPS 恢复，原始生成过程无法完整重建。

---

### Figure 5 — Inclusive \(\pi^0\) cross section

**源码** L354–358  
**EPS** `XSpi0ModelsLow.eps`, `XSpi0ModelsHigh.eps`

- 左图比较本方法、Dermer 和 HADES 在 1.25、2.2、3.5 GeV 的测量。
- 右图比较四个高能模型的 \(\sigma_\pi(T_p)\)。
- 高能横轴约 \(10^1\)–\(10^6\) GeV。
- Geant4 被明确外推至 \(10^6\) GeV。

**复现能力** 右图是最适合完整解析复现的目标之一。左图本文曲线可直接生成，其余需要参考数据。

---

### Figure 6 — CM pion spectra

**源码** L472–480

六个面板依次为

\[
T_p=300,\ 310,\ 400,\ 600,\ 800,\ 989\ {\rm MeV}.
\]

文件模式为 `Pi0expDataTp{T}MeV.eps`。

横轴

\[
x=T_\pi/T_{\max}\in[0,1].
\]

纵轴 \(d\sigma/dx\) [mb]。

| \(T_p\) [MeV] | 纵轴上限约值 [mb] |
|---:|---:|
| 300 | 0.005 |
| 310 | 0.01 |
| 400 | 0.16 |
| 600 | 4 |
| 800 | 7 |
| 989 | 8 |

- 空心圆为实验数据。
- 红线为作者的部分波与 FSI 拟合。
- 蓝虚线为 Dermer isobar 计算。

**复现能力** 必须恢复 \(A_1,A_2,A_3\) 或数字化曲线。适合独立拟合扩展，不适合作为首轮完全解析目标。

---

### Figure 7 — Low-energy \(A_{\max}\)

**源码** L498–501  
**EPS** `ExpDataMAX.eps`

覆盖约 0.3–1 GeV。

数据点由实验 pion 谱计算得到，拟合函数为

\[
A_{\max}=5.9\frac{\sigma_\pi}{E_\pi^{\max}}.
\]

包含 ratio inset，原文报告精度优于约 10%。

**复现能力** 解析线可直接计算。该 EPS 中可以看到压缩字体及显式路径、圆形标记和线段命令，可进一步数字化。

---

### Figure 8 — Low-energy gamma-ray spectra

**源码** L505–513

文件模式 `ExpDataTp{T}MeV.eps`，能量与 Figure 6 相同。

- 横轴 \(E_\gamma\) [GeV]。
- 纵轴 \(d\sigma/dE_\gamma\) [mb GeV\(^{-1}\)]。
- 空心圆为实验 pion 谱推导的光子分布。
- 红线为本文低能拟合。
- 蓝虚线为 Dermer。
- 绿色点划线为 Kamae。
- 比值小图约覆盖 0.8–1.2。

原文认为部分其他参数化会违反光子运动学上限及对数对称性。

**复现能力** 红线可直接计算。实验推导点可从 EPS 恢复。精确重建作者的实验转换需要 Figure 6 的缺失拟合参数。

---

### Figure 9 — Peak divided by inelastic cross section

**源码** L544–550

文件为

- `AmaxGeant4.eps`
- `AmaxPythia8.eps`
- `AmaxSIBYLL.eps`
- `AmaxQGSJET.eps`

纵轴

\[
\frac{A_{\max}}{\sigma_{\rm inel}}
\quad[{\rm GeV^{-1}}].
\]

四个面板依次比较上述模型以及式 (12)、Table VII 的拟合。

原文报告：

- 1–5 GeV，峰值误差优于约 15%。
- 高于 5 GeV，峰值误差优于约 3%。

**复现能力** 很适合作为 \(A_{\max}\) 单独测试。要区分原生生成器的平均多重数与最终组合截面的归一化。

---

### Figure 10 — Geant4 gamma-ray differential cross sections

**源码** L554–567

11 个面板。

| 行 | \(T_p\) [GeV] |
|---|---|
| 1 | 1、2、5 |
| 2 | 10、20、50 |
| 3 | 100、500、1000 |
| 4 | 10000、100000 |

文件模式 `Geant4Tp{T}GeV.eps`。

主要绘制从 \(10^{-2}\) GeV 附近到对应运动学上限的对数光子谱。

- 空心圆 Geant4。
- 红线本文拟合。
- 蓝虚线 Dermer，出现在部分低能面板。
- 绿色点划线 Kamae。
- 附比值小图。

**复现能力** 高优先级。建议同时比较完整截面和各自除以峰值后的 \(F\)。已发现部分振幅无法由最终组合式零偏差恢复。

---

### Figure 11 — Pythia gamma-ray differential cross sections

**源码** L570–578

六个面板：

\[
T_p=50,\ 100,\ 10^3,\ 10^4,\ 10^5,\ 10^6\ {\rm GeV}.
\]

文件模式 `Pythia8Tp{T}GeV.eps`。

空心圆为 Pythia，红线为本文拟合，绿虚线为 Kamae。

原文报告精度优于约 20%。

**关键边界** 首个面板在 50 GeV，最终混合处方则在 \(T_p>50\) GeV 采用 Pythia，因此该面板需按原生 Pythia 极限单独验证。

---

### Figure 12 — SIBYLL gamma-ray spectra

**源码** L580–586

四个面板：

\[
T_p=10^3,\ 10^4,\ 10^5,\ 10^6\ {\rm GeV}.
\]

文件模式 `SIBYLLTp{T}GeV.eps`。

红线为本文拟合，空心圆为 SIBYLL 相关计算，绿色虚线为 Kelner (2006)。

原文报告误差约 20%，随着入射质子能量下降有所改善。

这里的模型点来源需按 L141 的说明标注为基于 Kelner 介子谱参数化的计算。

---

### Figure 13 — QGSJET gamma-ray spectra

**源码** L589–595

四个面板：

\[
T_p=10^3,\ 10^4,\ 10^5,\ 10^6\ {\rm GeV}.
\]

文件模式 `QGSJETTp{T}GeV.eps`。

- 空心圆 QGSJET-I 相关计算。
- 红线本文拟合。
- 绿色虚线由 `ppfrag` 提供的 QGSJET-II 对照。

**关键区别** 本文的核心模型为 QGSJET-I，不能把比较曲线的 QGSJET-II 作为对应真值。

---

### Figure 14 — Nuclear enhancement

**源码** L662–665  
**EPS** `NucEnhancTp10GeV.eps`

横轴约 \(1\)–\(10^6\) GeV/nucleon，纵轴主要刻度为 1.6–2.0。

比较三套核反应模型：

- Sihver (1993)
- Letaw (1983)
- Tripathi (1999)

每套分别比较

\[
\mathcal G(T_p)=1
\]

和式 (19) 的高能增长修正。

**复现能力** Sihver 的两条曲线可以从原文完整计算。其他四条可从 EPS 恢复，独立物理实现需要相应外部论文。

---

### Figure 15 — Astrophysical gamma-ray spectrum

**源码** L731–734  
**EPS** `data_delta_fitGEANT4_100a200_10b10_Pcut1e+04.eps`

横轴 \(E_\gamma\) [GeV]，主要刻度约 \(10^{-2}\)–\(10^4\)。

纵轴

\[
E_\gamma^2\Phi_\gamma
\quad[{\rm GeV\ cm^{-3}\ s^{-1}}]
\]

以本地 EPS 原始标签为准。

- 黑色实线 Geant4 完整卷积。
- 蓝色点划线 核增强后结果。
- 红色点线   
  低能 threshold fit。
- 绿色点线   
  高能 cutoff fit。
- 洋红虚线   
  未加核增强的 \(\delta\)-approximation。

**复现能力** 黑线非常适合高精度独立重建。其他四条需要记录缺失的拟合参数、低能核增强处理和数值积分细节。

---

## 13. EPS vector-data audit

### 13.1 本地源码包的实际内容

完整检查 `.cache/1406.7369/src/` 后确认：

- 1 个主 LaTeX 文件。
- 1 个 `draft.bbl`。
- 56 个 EPS。
- RevTeX 及辅助 LaTeX 样式文件。
- 没有原始 MC 事件文件。
- 没有 `.csv`、`.dat`、`.npy`、`.npz`、ROOT 或 HDF5 数据表。
- 没有作者用于生成论文图件的计算程序。

### 13.2 EPS 分类

| 分类 | 数量 | 数据特征 |
|---|---:|---|
| MATLAB EPS，包含 `MP stroke` 和 `FO` | 48 | 曲线与圆形标记 |
| MATLAB EPS，包含 `MP stroke` | 5 | 可恢复折线路径 |
| Ghostscript `ps2write` 压缩 EPS | 2 | Figure 2，需专门解码 |
| 其他转换输出 | 1 | Figure 7，含显式路径和圆形标记 |
| **总计** | **56** | |

`image` 或 `colorimage` 关键字也可能出现在 MATLAB 的标准 PostScript 头部，不能据此判断主图是位图。

本次已在若干主绘图区域直接确认折线路径、坐标轴、颜色定义和数据点标记。

### 13.3 推荐数字化方法

对于 MATLAB EPS：

1. 读取主图的 `mt`、`L` 刻度位置。
2. 从刻度标签确定线性或对数变换。
3. 识别 `c8`、`c9` 等颜色及线型。
4. 对 `MP stroke` 的相对坐标按 PostScript 堆栈顺序反转后累加。
5. 合并同一曲线被拆分的 100 点路径。
6. 用 `FO` 中心恢复空心圆参考点。
7. 分离主轴、legend 和 ratio inset 的裁剪区域。
8. 重新投影检查坐标标定误差。

例如 Figure 15 的主图可采用近似变换

\[
\log_{10}E_\gamma
\simeq
-2+\frac{x-954}{815.5},
\]

\[
\log_{10}(E_\gamma^2\Phi_\gamma)
\simeq
-3+\frac{4481-y}{951.5}.
\]

绘图坐标 \(x,y\) 为 EPS 中的整数坐标。

### 13.4 数据 provenance 要求

后续如果保存 digitized references，建议使用：

```text
reference/
    fig04_multiplicity_mc.csv
    fig05_inclusive_pi0.csv
    fig08_low_energy_gamma.csv
    fig09_amax_over_inelastic.csv
    fig10_geant4_spectra.csv
    fig11_pythia8_spectra.csv
    fig12_sibyll_spectra.csv
    fig13_qgsjet_spectra.csv
    fig14_nuclear_enhancement.csv
    fig15_astrophysical_sed.csv
```

每个文件必须在 `meta.yaml` 声明：

- arXiv 版本。
- 原始 EPS 文件。
- Figure 与 panel。
- 提取的曲线或标记类别。
- 坐标变换。
- 数字化误差。
- 是否经过插值或重新采样。

计算入口 `main.py` 不得读取这些参考数据。只允许 `figures.py` 和 `verify.py` 使用。

---

## 14. AstroLab toolkit architecture

## 14.1 现有组件盘点

检查已有 `astrolab/`、`methods/INDEX.md` 和 `scouting/queue.yaml` 后，当前仓库没有与本文重复的完整 hadronic gamma-ray kernel。

| 现有模块 | 可复用内容 | 使用建议 |
|---|---|---|
| `cr_kinematics.py` | \(T\leftrightarrow p\)、\(\beta\)、常数、谱 Jacobian | 直接复用 |
| `cr_composition.py` | 不同核成分谱处理 | 后续处理能量依赖丰度 |
| `cr_transport.py` | CR transport 求解结果 | 可以作为独立上游输入 |
| `leptonic_radiation.py` | 辐射接口、谱核及积分设计风格 | 遵循已有约定 |
| `transport_1d.py` | 输运计算 | 本文无需修改 |
| `multiplicity_likelihood.py` | 已有统计模型 | 与 pion multiplicity 概念不同，不直接复用 |
| `_io.py` | 复现脚本输出管理 | 使用现有入口 |

特别值得直接复用的已有函数：

```python
momentum_per_nucleon_from_kinetic(...)
kinetic_energy_per_nucleon(...)
beta_from_momentum(...)
convert_density_dp_to_de(...)
```

以及

```python
M_PROTON_GEV
MB_TO_CM2
C_CGS
GEV_TO_ERG
```

本次检查的上游接口包括 NumPy 的 `log1p`、`expm1`、`trapezoid` 以及 SciPy 的 `quad`、`quad_vec`、`simpson` 等。

不需要安装 Naima、Geant4 或其他生成器来完成解析复现。

---

## 14.2 推荐四个正交模块

建议首先形成四个具有独立概念与可独立测试的模块。文章特有的参数表、图件处理及经验拟合任务保留在 reproduction 层。

```text
astrolab/
    cr_kinematics.py           # existing
    two_body_decay.py
    hadronic_pp.py
    nuclear_enhancement.py
    hadronic_radiation.py

reproductions/
    2014_hadronic_pp_gamma_parametrization/
        main.py
        figures.py
        verify.py
        meta.yaml
        plan.md
        reference/
        outputs/
```

### Module A — `two_body_decay.py`

**职责** 相对论各向同性二体衰变运动学与谱转换。

建议接口：

```python
def two_photon_energy_bounds(
    parent_energy_gev,
    parent_mass_gev,
) -> tuple[FloatArray, FloatArray]:
    ...
```

```python
def minimum_parent_energy_two_photon(
    photon_energy_gev,
    parent_mass_gev,
) -> FloatArray:
    ...
```

```python
def isotropic_two_photon_spectrum(
    photon_energy_gev,
    parent_energy_gev,
    parent_differential_spectrum,
    *,
    parent_mass_gev,
    branching_ratio=1.0,
) -> FloatArray:
    ...
```

| 项目 | 约定 |
|---|---|
| 母粒子输入 | 总能量 GeV |
| 衰变产物 | 两个无质量光子 |
| 输入谱 | 每单位母粒子总能量 |
| 输出谱 | 每单位光子能量 |
| 单位 | 保留输入谱的物理归一化 |
| 边界 | \(E_{\rm parent}\ge m\)，\(E_\gamma>0\) |

可独立用于其他中性介子的两光子衰变。

**独立测试** 单能母粒子 top-hat、光子数守恒、能量守恒和对数对称性。

---

### Module B — `hadronic_pp.py`

**职责** 固定靶 \(pp\) 碰撞运动学、包容截面及次级光子谱核。

建议接口：

```python
def pp_pion_threshold(
    *,
    proton_mass_gev,
    pion_mass_gev,
) -> float:
    ...
```

```python
def pp_pion_max_energy(
    tp_gev,
    *,
    proton_mass_gev,
    pion_mass_gev,
) -> FloatArray:
    ...
```

```python
def pp_inelastic_cross_section(
    tp_gev,
    *,
    parametrization,
) -> FloatArray:
    ...
```

```python
def neutral_pion_multiplicity(
    tp_gev,
    *,
    model,
) -> FloatArray:
    ...
```

```python
def inclusive_neutral_pion_cross_section(
    tp_gev,
    *,
    model,
) -> FloatArray:
    ...
```

```python
def pp_gamma_peak(
    tp_gev,
    *,
    model,
) -> FloatArray:
    ...
```

```python
def pp_gamma_shape(
    tp_gev,
    egamma_gev,
    *,
    model,
) -> FloatArray:
    ...
```

```python
def pp_gamma_differential_cross_section(
    tp_gev,
    egamma_gev,
    *,
    model,
) -> FloatArray:
    ...
```

建议输出：

| 函数类别 | 单位 |
|---|---|
| 截面 | mb |
| 光子谱核 | mb GeV\(^{-1}\) |
| 多重数 | 无量纲 |
| 光子谱形 | 无量纲 |
| 峰值 | mb GeV\(^{-1}\) |

设计要求：

- 支持标量与 NumPy broadcasting。
- 质子轴和光子轴语义明确。
- 统一模型切换机制，避免 \(\sigma_\pi\)、\(A_{\max}\)、\(F\) 使用不同高能模型。
- 允许单独调用生成器原生分支，用于 Figure 4、9–13。
- 论文专用系数作为可注入参数配置或明确命名的物理处方。
- 高能外推必须由调用者显式选择。

---

### Module C — `nuclear_enhancement.py`

**职责** 核截面、相对丰度与核增强。

```python
def sihver_reaction_cross_section(
    projectile_a,
    target_a,
    *,
    radius_fm=1.36,
) -> FloatArray:
    ...
```

```python
def wounded_nucleon_multiplicity_factor(
    projectile_a,
    target_a,
    sigma_pa_mb,
    sigma_pb_mb,
    sigma_ab_mb,
) -> FloatArray:
    ...
```

```python
def nuclear_enhancement_coefficients(
    projectile_a,
    projectile_abundance,
    target_a,
    target_abundance,
    *,
    reaction_cross_section,
) -> tuple[float, float, float]:
    ...
```

```python
def nuclear_enhancement_factor(
    kinetic_energy_per_nucleon_gev,
    *,
    coefficients,
    pp_inelastic_mb,
    reference_energy_gev,
) -> FloatArray:
    ...
```

该模块不应强制使用某个固定的银河系丰度表。

论文的具体 ISM 与 CR 丰度属于 reproduction 输入。

后续如需能量依赖丰度，可直接通过 Eq. (20) 的通用计算扩展。

---

### Module D — `hadronic_radiation.py`

**职责** 任意非热粒子谱与碰撞核的卷积，支持体发射率和能量矩。

```python
def gamma_emissivity_from_intensity(
    egamma_gev,
    tp_gev,
    proton_intensity,
    *,
    hydrogen_density_cm3,
    differential_cross_section,
    enhancement=None,
) -> FloatArray:
    ...
```

```python
def gamma_emissivity_from_density(
    egamma_gev,
    tp_gev,
    proton_density_per_gev,
    *,
    hydrogen_density_cm3,
    differential_cross_section,
    enhancement=None,
) -> FloatArray:
    ...
```

```python
def secondary_spectrum_moment(
    secondary_energy_gev,
    differential_cross_section,
    *,
    order,
) -> FloatArray:
    ...
```

输出为

\[
{\rm cm^{-3}\ s^{-1}\ GeV^{-1}}
\]

或由输入归一化明确指定的等价量。

积分模块应支持：

- 非均匀能量网格。
- 明确的 \(dT\)、\(d\ln T\) Jacobian。
- 光子能量分块。
- 分段积分边界。
- 对外部传入 kernel 的依赖注入。
- 可选的核增强函数。

### 14.3 暂不建议独立成模块的内容

| 内容 | 首选位置 |
|---|---|
| Table VIII 的截止拟合 | reproduction |
| Figure 15 的专用常数选择 | reproduction |
| 各 Figure 的显示样式 | `figures.py` |
| EPS 数字化脚本 | 一次性研究辅助工具或后续通用工具 |
| 硬谱、软谱逐图比较 | `verify.py` |
| \(\pi^0\) bump 特定图形诊断 | `verify.py` |
| 本文经验式的不连续性检查 | `verify.py` |

若后续多篇论文需要局部谱指数、截止形状和 SED 峰值搜索，可以再抽取通用 `spectral_diagnostics.py`。

没有必要在第一篇论文中提前创建大量单用途模块。

---

## 15. Recommended reproduction targets and evidence levels

AstroLab 当前约定：

- L1 — 冷运行成功。
- L2 — 与论文曲线、数据表或独立实现一致。
- L3 — 数值加密收敛。
- L4 — 物理适用性、守恒、单位和解析边界。
- L5 — 统计推断、响应函数及不确定性验证。

因此本论文最合理的核心目标是 **L4，并明确报告原模型的已知物理失效区**。

解析曲线完全可算，不自动意味着已经达到 L5。

### 15.1 分图复现矩阵

| Figure | 本文解析曲线 | 非解析参考 | 建议目标 |
|---|---|---|---|
| 1 | 完整 | PDG、Kelner、Kamae | L2–L4 |
| 2 | 完整 | 实验、Dermer | L2–L4 |
| 3 | 完整，含图注系数 | 实验及通道加权点 | L2–L4 |
| 4 | 四模型完整 | MC 或外部模型点 | L2–L4 |
| 5 | 两面板本文结果完整 | HADES、Dermer | L2–L4 |
| 6 | 缺 \(A_1,A_2,A_3\) | 实验与作者拟合 | Partial |
| 7 | 完整 | 实验推导峰值 | L2–L4 |
| 8 | 完整 | 实验推导谱及竞争模型 | L2–L4 |
| 9 | 完整 | 原始模型的峰值 | L2–L4 |
| 10 | 完整处方可算 | Geant4 点，部分峰值差异 | L2–L4 |
| 11 | 完整处方可算 | Pythia 点 | L2–L4 |
| 12 | 完整处方可算 | Kelner 派生计算 | L2–L4 |
| 13 | 完整处方可算 | QGSJET-I/II 对照 | L2–L4 |
| 14 | Sihver 两条完整 | Letaw、Tripathi | L2–L4 |
| 15 | 黑线可高精度计算 | 其余处方缺失部分细节 | L2–L4 |

### 15.2 推荐首轮核心目标

按科学价值排序：

1. **Figure 5** — 全能区包容截面与四模型差异。
2. **Figure 10–13** — 运动学与参数化 spectrum kernel。
3. **Figure 15** — 完整天体物理卷积。
4. **Figure 14** — 核增强。
5. **Figure 4、9** — 独立检查 multiplicity 与 peak amplitude。
6. **Figure 1–3、7–8** — 低能截面与实验拟合验证。

Figure 6 建议作为扩展目标，除非 Stage 2 决定加入完整实验谱数字化和再拟合。

### 15.3 哪些可以严格计算至浮点精度

可严格验证的是

- 全部已发表系数。
- 选定边界约定下的 Eqs. (1)–(12)、(14)–(24)。
- 精确两体衰变的解析积分。
- Eq. (25) 的数值收敛。
- Eq. (27)–(29) 的数学性质。
- Figure 5 高能模型之间的解析差异。
- Figure 14 的 Sihver 函数本身。

EPS 数字化曲线始终带有有限图形精度。即使解析计算完全正确，也不能要求相对误差严格等于零。

---

## 16. Ten quantitative verification benchmarks

以下十项可以直接作为 Stage 2 的 `verify.py` 设计依据。

### V01 — Physical threshold and stable kinematics

**目标等级** L4

验证

\[
T_{\rm th}=0.2796622638130566\ {\rm GeV}.
\]

要求：

- 阈值以下所有 \(pp\rightarrow\pi^0\rightarrow\gamma\) 截面严格为零。
- 阈值处 \(\sigma_{1\pi}=0\)。
- \(P_\pi^{*,\max}(T_{\rm th})=0\)。
- `np.nextafter` 阈值两侧无 NaN 或非物理解。
- 在 \(T_{\rm th}+10^{-12}\) 至 \(10^6\) GeV 的样本上检查运动学有限性。

对可解析恒等式建议

\[
{\rm rtol}\le10^{-12}.
\]

另行报告 Eq. (1) 与 Eq. (2) 的极近阈值冲突，不能把该已知模型缺陷隐藏在普通通过结果中。

---

### V02 — Exact energy endpoints and support

**目标等级** L4

验证

\[
E_{\min}E_{\max}=\frac{m_\pi^2}{4},
\]

\[
E_{\min}+E_{\max}=E_\pi^{\max},
\]

\[
Y_\gamma(E_{\min})=Y_\gamma(E_{\max})=E_\pi^{\max}.
\]

硬性要求

\[
\max\left|
\frac{4E_{\min}E_{\max}}{m_\pi^2}-1
\right|<10^{-12}.
\]

对端点及外部相邻浮点数检查

\[
F(E_{\min})=F(E_{\max})=0,
\]

\[
F(E_\gamma\notin[E_{\min},E_{\max}])=0.
\]

同时确认全部模型满足

\[
0\le F\le1.
\]

---

### V03 — Exact logarithmic symmetry and peak position

**目标等级** L4

取任意 \(z\)，定义

\[
E_\pm=\frac{m_\pi}{2}e^{\pm z}.
\]

应有

\[
F(T_p,E_+)=F(T_p,E_-).
\]

以及

\[
\frac{d\sigma}{dE_\gamma}(T_p,E_+)
=
\frac{d\sigma}{dE_\gamma}(T_p,E_-).
\]

推荐检查最大归一化绝对误差

\[
\max \frac{|D(E_+)-D(E_-)|}{A_{\max}}
<10^{-12}.
\]

再验证

\[
F(T_p,m_\pi/2)=1,
\]

\[
\boxed{
E_{\rm peak}=67.4884\ {\rm MeV}
}
\]

该结论适用于 \(d\sigma/dE_\gamma\) 和 \(\Phi_\gamma\)。

对于

\[
E_\gamma^2\Phi_\gamma
\]

峰值通常位于不同位置。必须对两种表示分别测试。

---

### V04 — Exact two-photon number and energy conservation

**目标等级** L4

构造一个具有已知总数和总能量矩的非负母粒子谱 \(S_\pi(E_\pi)\)。

通过完整 Eq. (13) 验证

\[
\int S_\gamma(E_\gamma)dE_\gamma
=
2\int S_\pi(E_\pi)dE_\pi,
\]

\[
\int E_\gamma S_\gamma(E_\gamma)dE_\gamma
=
\int E_\pi S_\pi(E_\pi)dE_\pi.
\]

推荐精度：

- 解析单能 top-hat，误差 \(<10^{-10}\)。
- 数值积分光滑母谱，误差 \(<10^{-5}\)，并证明网格收敛。

此测试专门验证新建 decay primitive。

---

### V05 — Inclusive cross-section regression and channel accounting

**目标等级** L2 + L4

验证第 5 节的独立数值锚点。

至少包含

\[
\sigma_{1\pi}(0.3)=0.003131646148\ {\rm mb},
\]

\[
\sigma_{2\pi}(1)=0.1348652955\ {\rm mb},
\]

\[
\sigma_\pi(1.25)=5.228541327\ {\rm mb},
\]

\[
\sigma_\pi(2)=9.641261205\ {\rm mb},
\]

\[
\sigma_\pi(5)=17.40819508\ {\rm mb}.
\]

相同质量和分段下建议

\[
{\rm rtol}<10^{-8}.
\]

另验证

\[
\sigma_\pi=\sigma_{1\pi}+\sigma_{2\pi}
\]

与

\[
\sigma_\pi=\sigma_{\rm inel}\langle n_{\pi^0}\rangle
\]

分别在各自区间成立。

Figure 3 排他加权和与 Eq. (5) 的差异应单独记录。

---

### V06 — Piecewise boundary fingerprint

**目标等级** L2 + L4

检查

\[
T_b\in
\{0.56,1,2,4,5,20,50,100\}\ {\rm GeV}.
\]

每个边界分别评价

```python
np.nextafter(tb, -np.inf)
tb
np.nextafter(tb, np.inf)
```

记录

- \(\sigma_\pi\)
- \(A_{\max}\)
- \(F(X=0.5)\)
- \(D(E_\gamma=0.2\ {\rm GeV})\)
- \(M_0,M_1\)

核心回归值：

\[
\Delta A_{\max}(1)=+30.887237\%,
\]

\[
\Delta A_{\max}(5)=+11.508228\%,
\]

\[
\Delta A_{\max}^{\rm QGSJET}(100)=+70.332066\%.
\]

建议左右极限比值相对误差小于 \(10^{-7}\)。

检查目标是忠实恢复论文的分段结构及已知间断。不能把所有跳跃都强制压缩到 1% 以下。

---

### V07 — Four-model multiplicity and differential-spectrum comparison

**目标等级** L2 + L4

利用第 10.1、10.2 节基准。

在 \(T_p=10^3\) GeV 处检查

\[
\langle n_{\pi^0}\rangle
=
(4.93020365,\ 4.58331422,\ 4.46799838,\ 6.12836783).
\]

模型顺序为 G4、Pythia、SIBYLL、QGSJET。

在同一入射能量及 \(E_\gamma=100\) GeV 处检查

\[
D=
(0.14669440,\ 0.19307727,\ 0.22753588,\ 0.23945290)
\]

单位 mb GeV\(^{-1}\)。

建议：

- 公式回归误差 \(<10^{-7}\)。
- EPS 拟合线与公式分别报告绝对和相对残差。
- 原生 MC 点比较采用论文局部精度范围，不统一放宽为更大的容限。
- 所有超出论文精度描述的能量区间要保留为公开结果。

---

### V08 — Nuclear enhancement and abundance closure

**目标等级** L2 + L4

硬性要求：

纯氢 projectile 和 target 下

\[
\epsilon=1
\]

达到浮点精度。

一般双求和 Eq. (20) 与分解 Eq. (24) 满足

\[
\frac{|\epsilon_{\rm sum}-\epsilon_{\rm split}|}
{\epsilon_{\rm sum}}
<10^{-12}.
\]

对文中丰度检查

\[
\epsilon_c=1.3685354,
\]

\[
\epsilon_1=0.29038717987037593,
\]

\[
\epsilon_2=0.10493245410555103,
\]

\[
\epsilon(10)=1.7899584777620627.
\]

验证

\[
\mathcal G(10^3)=1,
\]

\[
\mathcal G(10^6)=1.494197175.
\]

Figure 14 的 Sihver 主曲线建议设定

\[
|\epsilon_{\rm calc}-\epsilon_{\rm EPS}|<0.002
\]

作为初始数字化验收门槛。

同时检测低能发散行为，确保调用者显式指定了适用区间。

---

### V09 — Proton convolution, Jacobian and grid convergence

**目标等级** L2 + L3 + L4

Figure 15 参数下，分别使用

\[
\int J_p(p)\,D[T(p),E_\gamma]\,dp
\]

与

\[
\int J_p[p(T)]\frac{dp}{dT}D(T,E_\gamma)\,dT
\]

计算同一光子谱。

要求

\[
\max\left|
\frac{\Phi_p}{\Phi_T}-1
\right|<10^{-6}
\]

对于精确积分目标可以进一步收紧。

对 32、64、128 个节点的分段求积进行收敛测试。

在第 10.4 节的 11 个参考能量点上：

- 64 与 128 点相对变化建议 \(<10^{-6}\)。
- 黑色 EPS 曲线形状及声明归一化下的残差建议 \(<1\%\)。
- 显式测试去掉 Jacobian 后的低能系统偏差。
- 单独量化 \(T_{p,\max}\) 的截断影响。

不要将核增强或 \(\delta\) 近似的未解决偏差混入黑线的验收结果。

---

### V10 — Hadronic spectral scaling, cutoff and bump diagnostics

**目标等级** L3 + L4

采用

\[
\alpha_p\in\{1.5,1.75,2,2.25,2.5\},
\]

以及多组 \(\beta_p^{\rm cut}\)。

定义局部或区间光子指数

\[
\Gamma_\gamma(E)
=
-\frac{d\ln\Phi_\gamma}{d\ln E_\gamma},
\]

\[
\bar\Gamma_\gamma(E_1,E_2)
=
-\frac{\ln[\Phi_\gamma(E_2)/\Phi_\gamma(E_1)]}
{\ln(E_2/E_1)}.
\]

检查：

1. \(\Phi_\gamma\) 的对数峰始终保持在 \(m_\pi/2\)。
2. 高能无截止区的谱指数接近母质子谱指数。
3. 对数增长截面导致的偏移可由能量相关斜率描述。
4. 截止关系满足 Table VIII。
5. \(\delta\) 近似对截止形状的预测与完整核不同。

本次 Geant4 无指数截止、固定 \(T_{p,\max}=10^5\) GeV 的试算得到：

| \(\alpha_p\) | \(\bar\Gamma_\gamma(10,100)\) | \(\bar\Gamma_\gamma(100,1000)\) |
|---:|---:|---:|
| 1.5 | 1.47419 | 1.61056 |
| 2.0 | 1.93854 | 1.95760 |
| 2.5 | 2.46943 | 2.40198 |

这组数值也说明有限上限对硬谱更加敏感。

不能直接强制

\[
\Gamma_\gamma=\Gamma_p
\]

或要求每 decade 恒定硬化 0.04。应在确认质子上限、模型范围与截止影响已经收敛后，再检验这条近似经验规律。

---

## 17. Computational feasibility and scale design

### 17.1 原论文计算规模

作者未给出：

- 每个质子能量的 MC 事件数。
- 全部事件选择规则。
- 质子能量扫描网格。
- 原始拟合优化器、权重及协方差。
- Figure 15 的积分实现和全部数值限制。

因此原始 MC 生产成本无法可靠量化。

本文解析复现的成本则很低。本次包含多组独立卷积和 EPS 文本分析的本地诊断脚本，在工具报告中为秒级运行。

### 17.2 建议的 AstroLab scales

以下是下一阶段的规划建议，未作为正式 reproduction benchmark 测时。

| 参数 | `test` | `default` | `paper` |
|---|---:|---:|---:|
| 模型数量 | 4 | 4 | 4 |
| 主质子网格 | 128 | 1024 | 4096 |
| 单质子光子谱网格 | 128 | 512 | 2048 |
| Emissivity 光子网格 | 64 | 256 | 1024 |
| 每段积分节点 | 16 | 64 | 128 |
| 质子谱指数数目 | 2 | 5 | 5 |
| 截止指数数目 | 1 | 3 | 5 |
| EPS 比较 | 精选锚点 | 核心面板 | 全部可解析面板 |
| 预估 CPU | 数秒 | 数秒至数十秒 | 数十秒至数分钟 |

无 GPU 需求。

一张 \(4096\times2048\) 的单精度配置为 float64 时实际占用

\[
4096\times2048\times8
=
64\ {\rm MiB}.
\]

考虑所有临时数组后，建议按光子能量或质子能量分块，避免四模型和所有辅助量同时驻留内存。

### 17.3 建议的输出策略

优先保存：

- 全能区一维截面数组。
- 论文指定的离散质子能量光子谱。
- 少量完整质子谱卷积结果。
- 分段诊断 JSON。
- 数字化参考点及来源。
- Figure 与 residual panel。

避免保存全部高分辨率二维核矩阵，以符合仓库每个 tracked output 不超过 2 MiB 的要求。

---

## 18. Proposed Stage 2 handoff

### 18.1 建议项目标识

```yaml
slug: 2014_hadronic_pp_gamma_parametrization
arxiv_id: "1406.7369"
journal: "Phys. Rev. D 90(12), 123014"
year: 2014
tags:
  - radiative-processes
  - cosmic-rays
  - numerical-methods
```

当前 `scouting/queue.yaml` 已有对应条目，状态为 `proposed`。

### 18.2 推荐方法卡

建议方法主题为

```text
Hadronic Gamma-Ray Emission
```

涵盖：

- 固定靶 \(pp\) 运动学。
- 单 pion 与多 pion 参数化。
- 对数对称的两光子衰变核。
- 四模型的系统差异。
- \(pA\)、\(AA\) 核增强。
- 非热质子谱卷积。
- 低能适用性与高能截止诊断。

现有队列的目标方法名含有 neutrino emission。本文 L104、764 明确说明中微子等次级谱未在本工作中参数化。建议将中微子计算作为后续独立论文扩展。

### 18.3 Stage 2 需要明确记录的科学决策

| 决策 | 推荐方案 |
|---|---|
| 论文基准版本 | 以 PRD 为最终边界依据，保留 arXiv 差异 |
| 质量 | 仓库 \(m_p\) 与明确标注来源的 \(m_{\pi^0}\) |
| 1 GeV 谱形 | PRD Table V 归入 Geant4 |
| 2 GeV 截面 | Geant4 Eq. (6) |
| 5 GeV 截面 | 高能式 (7)，同时切换 Table VII |
| 50/100 GeV 分界 | 混合模型保留 Geant4 等号，另测原生高能分支 |
| Geant4 超过 100 TeV | 显式外推选项，仅用于要求该外推的目标 |
| 低能核增强 | 禁止无条件延拓至阈值，需明确物理有效域 |
| 经验分段跳跃 | 原样保留，定量记录 |
| 经验核的光子数归一性 | 作为诊断量，不强制重新归一化 |
| Figure 15 质子谱 | 使用 \(dp/dT_p\) |
| Figure 15 归一化 | 声明有效归一化，不能反推唯一 \(n_H,A\) |
| 外部代码 | 仅作交叉比较，独立实现 |
| 参考数据 | 优先从本地 EPS 恢复 |

---

## 19. Final recommendation

**建议将该论文列为高优先级 L4 复现项目。**

这一判断有三项特别强的证据：

1. 核心截面、谱形、核增强及质子谱参数化全部具有明确解析形式，四个模型的主要系数已经从本地 TeX 完整提取。
2. Figure 14 的 Sihver 核增强计算及 Figure 15 的完整 Geant4 光子谱卷积，已经通过独立数值试算和 EPS 曲线对照获得高精度一致结果。
3. 原文存在实质性的物理边界、版本分界和实验数据记录问题，值得沉淀为可迁移的强子辐射方法知识。

完整复现仍需诚实保留三项限制：

- 没有原始 MC 事件和全部实验样本，无法重新生成作者完整的统计拟合。
- 低能核增强处方和 Figure 6 的拟合参数缺失，部分面板只能做数字化比较或独立再拟合。
- 极近阈值存在明确的经验公式物理冲突，完整模型不能被宣称为在整个标称能区严格满足能量守恒。

本次已完成 Stage 1 只读调研、参数提取、独立数值审计与复现规划。没有写入 `scouting/surveys/2014_hadronic_pp_gamma_parametrization.md`，也没有修改队列、toolkit 或任何其他仓库文件。
