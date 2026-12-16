# AstroLab Stage 1 独立科学调研报告

## Kantzas & Calore (2024) — Quiescent black hole X-ray binaries as multi-messenger sources

| 项目 | 内容 |
|---|---|
| 论文 | Dimitrios Kantzas & Francesca Calore (2024), A&A **690**, A87 |
| arXiv | [2406.11981v2](https://arxiv.org/abs/2406.11981) |
| DOI | [10.1051/0004-6361/202450122](https://doi.org/10.1051/0004-6361/202450122) |
| AstroLab slug | `2024_quiescent_bhxb_multimessenger` |
| 调研阶段 | Stage 1 — Independent Scientific Survey |
| 建议优先级 | **High** |
| 推荐复现目标 | 群体合成与多信使辐射预测，附独立喷流能量学及 CR 预算审计 |
| 推荐证据等级 | **L4 Physical Admissibility**，限定在通过验证的独立计算部分 |
| 执行状态 | 已完成只读调研，执行 4 条 shell 命令，未修改任何文件 |

本报告以本地受保护的 `source.tex`、`references.bib`、原始绘图文件为主要证据，并交叉核查了 [arXiv 正文](https://arxiv.org/html/2406.11981v2) 和 [发表版本](https://www.researchgate.net/publication/382681067_Quiescent_black_hole_X-ray_binaries_as_multi-messenger_sources)。

---

# 0. Executive Summary

**建议推进 Stage 2，但需要重新界定 exact reproduction 的范围。**

这篇论文最值得 AstroLab 提取的方法，是将一个观测约束的紧致天体辐射模型，通过 Galactic population synthesis、relativistic beaming、survey selection 和 sky-region integration，转化为整个银河系的弥漫辐射贡献与单源可探测性预测。

它能够直接连接 AstroLab 已有的 relativistic jets、hadronic radiation、CR transport 和统计分析工具，并填补目前缺少的星族合成与观测选择层。

独立审计发现以下关键问题。

| 优先级 | 发现 | 对复现的影响 |
|---|---|---|
| **P0** | Appendix B 的 CR 能量归一化缺少明确的谱定义和能量权重，逃逸比例未指定 | 无法独立确认 \(10^{-10}\) 的 CR 相对贡献 |
| **P0** | Table 2 的非热粒子功率超过由 Table 1 换算的喷流注入功率 | 喷流能量守恒必须独立审计 |
| **P0** | 单源谱对 \(M_{\rm BH},\theta,d\) 的完整缩放公式未发表 | 无法宣称 exact population SED reproduction |
| **P1** | Appendix B 四组归一化均存在公式、定义或数值问题 | 可建立高价值解析与数值 benchmark |
| **P1** | Uniform viewing angle 显著增加近轴源的统计权重 | CTAO、INTEGRAL 可探测源数可能系统性偏高 |
| **P1** | Appendix B 与正文采用不同空间边界、质子功率和截止能量 | 必须分开配置，保留原始差异 |
| **P2** | 多处图注、正文和结论的源数及贡献比例不一致 | 需要按图件和具体能段建立 benchmark |

**最重要的独立结论是，论文关于 CR 贡献极低的定量结论，目前不能从公开的能量预算直接推出。** 这应成为 reproduction 的主要科学检验之一。

---

# 1. 核心物理与数学模型盘点

## 1.1 整体计算结构

论文可以分解为以下三个相互连接的物理层。

```text
A0620−00 multi-wavelength observations
                │
                ▼
       BHJet / MLJet modelling
                │
      ┌─────────┴──────────┐
      ▼                    ▼
 Photon + neutrino SED    Escaping CR injection
      │                    │
      ▼                    ▼
 Galactic population      DRAGON2 propagation
      │                    │
      ▼                    ▼
 ROI-integrated emission  Local proton/electron spectra
 Point-source counts      Secondary electrons
```

其中，prompt emission 指喷流内部产生的辐射。CR propagation 部分描述逃逸粒子进入银河系后的传播。两者需要分别维护能量预算及归一化。

---

## 1.2 模块 A — A0620−00 宁静态喷流模型

### 1.2.1 观测输入与拟合方法

本地源码位置为 `source.tex:148–219`。

论文采用 2013 年 12 月 9 日的同步多波段观测。

| 物理量 | 采用值 |
|---|---:|
| BH mass | \(6.61\pm0.25\,M_\odot\) |
| Distance | \(1.06\pm0.12\ \mathrm{kpc}\) |
| Inclination | \(51^\circ\pm1^\circ\) |
| Radio | VLA |
| Optical / NIR | SMARTS |
| X-ray | Chandra |
| X-ray fitting | ISIS forward folding |
| MCMC | EMCEE |
| Iterations | \(10^4\) |
| Initial walkers | 每个自由参数 20 个 |
| Burn-in | 50% |

这里的 X-ray fitting 是 detector-space forward modelling。直接对 Fig. 1 的 unfolded flux density 做最小二乘拟合，无法恢复原始 likelihood。

### 1.2.2 BHJet

BHJet 描述一个多区、稳态、初始 Poynting-flux dominated 的相对论喷流。

主要物理关系包括

\[
r_g=\frac{GM_{\rm BH}}{c^2},
\qquad
L_{\rm Edd}=\frac{4\pi GM_{\rm BH}m_pc}{\sigma_T},
\]

\[
\beta_{\rm plasma}
=\frac{U_{\rm gas}}{U_B}=0.02,
\qquad
U_B=\frac{B^2}{8\pi},
\]

\[
\sigma=\frac{B^2}{4\pi\rho c^2}.
\]

其中 \(\beta_{\rm plasma}\) 与喷流体速度 \(\beta_{\rm bulk}=v/c\) 必须分开。

非热粒子从 \(z_{\rm diss}\) 开始加速，采用共同的幂律指数

\[
\frac{dN_i}{dE}\propto E^{-p},
\qquad i=e,p.
\]

- 电子最低能量由热 Maxwell–Jüttner 分布决定。
- 电子最高能量由加速和冷却时间尺度平衡决定。
- 质子最低能量采用 \(1\,\mathrm{GeV}\)，但总能量还是动能需要明确。
- 质子最高能量根据各喷流区的 Hillas-like 条件计算。
- 考虑 synchrotron、IC、\(pp\)、\(p\gamma\)、次级粒子及 pion decay。

论文引用了公开的基础 [BHJet repository](https://github.com/matteolucchini1/BHJet)。本次没有确认论文使用的 hadronic extension、具体 commit 和实际拟合配置，因此不应把公开基础版本直接视为论文完整实现。

### 1.2.3 MLJet

MLJet 引入 GRMHD 启发的 wind-driven baryonic mass loading。

\[
\eta=\frac{n_e}{n_p},
\qquad
z_{\rm load,start}=z_{\rm diss},
\qquad
z_{\rm load,end}\simeq10z_{\rm diss}.
\]

论文采用的动力学参数包括

\[
\sigma\simeq10,
\qquad
\Gamma_{\max}=3.
\]

高 pair multiplicity 降低喷流中的有效质子靶密度，抑制 \(pp\) 产生的高能辐射，同时可能增强 leptonic IC 分量。

这里与 AstroLab 已完成的 Kantzas et al. (2023) mass-loading 工作有直接方法联系。

### 1.2.4 Table 1 — 拟合参数

源码 `source.tex:192–197`。

| 参数 | BHJet | MLJet |
|---|---:|---:|
| \(P_{\rm jet}/L_{\rm Edd}\) | \((2.86\pm0.03)\times10^{-5}\) | \(7^{+30}_{-4}\times10^{-6}\) |
| \(r_0/r_g\) | \(6.3^{+0.1}_{-0.5}\) | \(11^{+9}_{-4}\) |
| \(z_{\rm diss}/r_g\) | \(73\pm1\) | \(4\pm1\) |
| \(k_BT_e\) [keV] | \(1800^{+40}_{-10}\) | \(2600^{+1700}_{-100}\) |
| \(p\) | \(2.070^{+0.003}_{-0.001}\) | \(2.2^{+0.2}_{-0.1}\) |
| \(\eta_e\) | 1，固定 | \(190^{+240}_{-180}\) |

独立换算得到

\[
r_g\simeq9.76\times10^5\ \mathrm{cm},
\qquad
L_{\rm Edd}\simeq8.33\times10^{38}\ \mathrm{erg\,s^{-1}}.
\]

| 物理量 | BHJet | MLJet |
|---|---:|---:|
| \(r_0\) [cm] | \(6.15\times10^6\) | \(1.07\times10^7\) |
| \(z_{\rm diss}\) [cm] | \(7.13\times10^7\) | \(3.90\times10^6\) |
| \(P_{\rm jet}\) [erg s\(^{-1}\)] | \(2.382\times10^{34}\) | \(5.830\times10^{33}\) |
| \(\Theta_e=k_BT_e/m_ec^2\) | 3.52 | 5.09 |

MLJet 的 \(z_{\rm diss}=4r_g\) 值得特别关注。它小于喷流基区半径 \(11r_g\)，也低于现有 `jet_mass_loading.solve_mass_loaded_jet_profile()` 的默认 \(z_0=6r_g\)。

径向尺度和轴向距离本身可以不同，但现有求解器的默认几何条件无法直接容纳这个参数组合。必须核对原模型的坐标原点和 nozzle geometry。

### 1.2.5 Table 2 — 非热粒子能量学

源码 `source.tex:396–405`。

| 参数 | BHJet | MLJet |
|---|---:|---:|
| \(P_p\) [erg s\(^{-1}\)] | \(3.10\times10^{35}\) | \(4.0\times10^{33}\) |
| \(P_e\) [erg s\(^{-1}\)] | \(1.70\times10^{34}\) | \(1.10\times10^{34}\) |
| \(E_{p,\max}\) [TeV] | 17 | 30 |
| \(E_{e,\max}\) [TeV] | 20 | 13 |
| \(P_p/P_e\) | 18.24 | 0.364 |

直接比较两个表得到

\[
\frac{P_p+P_e}{P_{\rm jet}}
=
\begin{cases}
13.73,&\mathrm{BHJet},\\
2.57,&\mathrm{MLJet}.
\end{cases}
\]

**这是一个需要正式列入 reproduction caveats 的能量学问题。**

可能涉及下列定义差异。

- 单侧与双侧喷流功率。
- Comoving 与 stationary-frame 功率。
- 是否包含 rest-mass energy。
- 沿多个喷流区累积计算导致同一批粒子被重复计入。
- MLJet 中额外的 wind energy flux。
- Table 2 的指数或单位问题。

目前证据不足以选择其中任何一种解释。特别是 BHJet 的 13.73 倍差异，单独使用双侧喷流约定仍无法闭合。

---

## 1.3 模块 B — Galactic qBHXB population synthesis

源码 `source.tex:228–301, 569–623`。

### 1.3.1 三组分空间星族

| Population | 源数 | 数学分布 |
|---|---:|---|
| Galactic Centre | \(10^3\) | Gaussian |
| Boxy Bulge | \(10^4\) | Cao et al. (2013), \(K_0(r_s)\) |
| Galactic Disc — lower | \(1.2\times10^4\) | Lorimer et al. (2006) |
| Galactic Disc — upper | \(1.2\times10^5\) | Lorimer et al. (2006) |

相应总数为

\[
N_{\rm total,low}=23000,
\qquad
N_{\rm total,high}=131000.
\]

正文的 prompt emission 计算明确指出 GC 贡献很小，在主要累计谱中忽略。因此主要绘图对应的 Boxy Bulge + Disc 源数为 22000 和 130000。

这个区别需要保留。

### 1.3.2 Galactic Disc

采用

\[
\rho_d(R,z)=
\left(\frac{R}{R_0}\right)^B
\exp\left[-C\frac{R-R_0}{R_0}\right]
\exp\left(-\frac{|z|}{h}\right),
\]

其中

\[
R_0=8.3\ \mathrm{kpc},\quad
B=1.9,\quad C=5,\quad h=0.18\ \mathrm{kpc}.
\]

若 \(\rho_d\) 是体积数密度，则采样所需的径向 PDF 为

\[
p(R)\propto R^{B+1}e^{-CR/R_0}.
\]

因此可以直接使用 Gamma distribution

\[
R\sim\mathrm{Gamma}
\left(B+2,\frac{R_0}{C}\right),
\]

以及

\[
\phi\sim U(0,2\pi),
\qquad
z\sim\mathrm{Laplace}(0,h).
\]

有限银河系边界可通过 truncated CDF 实现。

这个推导给出了无网格、无 rejection overhead 的高效星族生成方法，也同时提供了一个独立的解析验证标准。

**常见实现错误**是直接从 \(\rho_d(R)\) 采样，遗漏圆柱坐标 Jacobian 中的 \(R\)。

### 1.3.3 Galactic Centre

正文给出

\[
\mu_c=2\ \mathrm{pc},
\qquad
\sigma_c=20\ \mathrm{pc}.
\]

但没有明确说明 Gaussian 描述的是哪一个量。

| 可能定义 | 对应采样分布 |
|---|---|
| Radial probability density | \(p(R)\propto e^{-(R-\mu)^2/2\sigma^2}\) |
| Cylindrical volume density | \(p(R)\propto R e^{-(R-\mu)^2/2\sigma^2}\) |
| Spherical volume density | \(p(r)\propto r^2 e^{-(r-\mu)^2/2\sigma^2}\) |

三种定义产生不同的空间集中度和归一化。

由于 \(\mu_c/\sigma_c=0.1\)，直接从普通 Gaussian 抽取半径会产生大量负值。需要明确截断、折叠或三维坐标采样规则。

### 1.3.4 Boxy Bulge

Cao-like profile 为

\[
\rho_{\rm BB}(x,y,z)=K_0(r_s),
\]

\[
r_s=
\left[
\left(
\frac{x^2}{x_0^2}+
\frac{y^2}{y_0^2}
\right)^2+
\frac{z^4}{z_0^4}
\right]^{1/4},
\]

\[
(x_0,y_0,z_0)=(0.69,0.29,0.27)\ \mathrm{kpc}.
\]

\(K_0\) 在原点具有对数发散，但三维体积积分有限。计算上应使用径向变换或避开原点的 quadrature，不能通过任意 clipping 修改核心密度。

还存在一个影响 ROI 预测的缺失参数，即 Galactic bar 相对 Sun–GC 方向的旋转角。论文未明确给出该变换。

### 1.3.5 观测者坐标

建议定义 GC 为原点，太阳位置为

\[
\boldsymbol r_\odot=(R_0,0,0).
\]

对于源 \((x,y,z)\)，

\[
d=\sqrt{(R_0-x)^2+y^2+z^2},
\]

\[
l=\operatorname{atan2}(y,R_0-x),
\qquad
b=\arcsin(z/d).
\]

需要同时支持 \([-180^\circ,180^\circ]\) 和 \([0^\circ,360^\circ)\) 的经度约定，特别是 LHAASO outer region。

### 1.3.6 BH mass distribution

论文从 Olejak et al. 的 population synthesis 补充材料构造了 Gaussian KDE

\[
\hat f(M)=
\frac{1}{nh}
\sum_{j=1}^n
K\left(\frac{M-M_j}{h}\right).
\]

本地 Fig. 4 提供两个 PNG histogram，分别用于 Bulge 和 Disc。

缺失信息包括

- 原始 BH mass samples。
- KDE bandwidth。
- 边界修正和质量截断。
- 原始 binary population 的 selection criteria。
- GC mass distribution 的具体处理。

可以构建基于 Fig. 4 的 approximate empirical mass PDF，但需要记录图像提取误差及 KDE 敏感性。

另一个源码用词歧义是正文提到 Galactic halo，而图件和实际星族描述使用 Boxy Bulge。不能自动假定两者对应相同的质量样本。

### 1.3.7 Viewing angle

论文明确采用

\[
\theta\sim U(1^\circ,90^\circ).
\]

随机取向的双侧喷流应满足

\[
\cos\theta\sim U(0,1),
\]

即

\[
p_{\rm iso}(\theta)=\sin\theta,
\qquad
0\leq\theta\leq\frac{\pi}{2}.
\]

这将成为本复现最有价值的系统学实验之一。

### 1.3.8 单源 SED 的质量、距离与倾角缩放

**源码 `source.tex:301` 只说明使用这三个参数重新缩放 A0620−00 的辐射谱，没有给出完整变换公式。**

可严格建立的部分为距离平方反比和 Doppler transformation。

\[
\delta_\pm=
\frac{1}{\Gamma(1\mp\beta\cos\theta)}.
\]

对单个运动的各向同性辐射区，

\[
F_\nu(\nu)=
\frac{\delta^3}{4\pi d^2}
L'_{\nu'}(\nu/\delta).
\]

对连续稳态喷流，常用的 Doppler 指数减少一阶。具体几何和谱指数依赖见 [Urry & Padovani, Appendix B](https://ned.ipac.caltech.edu/level5/Urry1/UrryP_appenb.html)。

令

\[
S(\nu)=\nu F_\nu,
\qquad
D=\frac{\delta}{\delta_{\rm ref}},
\qquad
m=\frac{M}{M_{\rm ref}},
\]

建议建立下面的参数化独立模型

\[
\boxed{
S(\nu)=
\left(\frac{d_{\rm ref}}{d}\right)^2
m^aD^k
S_{\rm ref}\left(
\frac{\nu}{D m^b}
\right)
}
\]

其中

- \(a\) 控制 luminosity scaling。
- \(b\) 控制 characteristic frequency scaling。
- \(k=3\) 或 4 分别作为连续喷流和运动辐射区的 \(\nu F_\nu\) 基准。
- 双侧喷流需要分别处理 approaching 和 receding 分量。
- \(M_{\rm ref}=6.61M_\odot\)、\(d_{\rm ref}=1.06\ \mathrm{kpc}\)、\(\theta_{\rm ref}=51^\circ\)。

固定 Eddington ratio 时，有

\[
P_{\rm jet}\propto M,\qquad r_0\propto M.
\]

若进一步固定无量纲磁能比例和流速，可得到

\[
B\propto M^{-1/2},
\qquad
n\propto M^{-1}.
\]

因此 \(a=1\) 可以作为 bolometric scaling 的第一组独立基准，但不同辐射成分通常具有不同的频率和质量依赖。

**不建议把 \(S\propto M\delta^4/d^2\) 写成论文已经给出的公式。**

此外，Fig. 2 的 companion star、absorbed total 和 jet-only emission 不能直接共用同一个 relativistic boosting 算子。

---

## 1.4 模块 C — 多波段、Neutrino 与 Cosmic-ray 对比

### 1.4.1 群体累计辐射

对于指定观测区域 \(\mathcal R\)，

\[
S_{\mathcal R}(E)=
\sum_i
\mathbf 1_{\mathcal R}(l_i,b_i)
S_i(E).
\]

若观测量是单位立体角强度，则必须计算

\[
I_{\mathcal R}(E)
=
\frac{S_{\mathcal R}(E)}{\Delta\Omega_{\mathcal R}},
\]

其中矩形天区满足

\[
\Delta\Omega=
\Delta l(\sin b_{\max}-\sin b_{\min}).
\]

论文绘图纵轴主要采用 \(\mathrm{erg\,s^{-1}\,cm^{-2}}\)，但部分观测输入采用 \(\mathrm{sr^{-1}}\)。两者的转换必须逐个审计。

### 1.4.2 各仪器与天区

以下按源码 `source.tex:311–385, 443–481, 523–556` 整理。[论文观测比较章节](https://arxiv.org/html/2406.11981v2)

| 仪器 | Energy / ROI | 论文主要结果 |
|---|---|---|
| VLA / MeerKAT | 1.28 GHz | \(10\,\mu\mathrm{Jy}\) 灵敏度下可达数十至数百源 |
| NuSTAR | GC 附近约 \(3^\circ\) | 正文给出数个百分点至约 20%，总结采用约 10% |
| INTEGRAL/SPI | \(|l|,|b|\le47.5^\circ\) | 约 100 keV 可接近全部弥漫辐射，随后下降 |
| Fermi-LAT centre | \(|l|\le80^\circ,\ |b|\le8^\circ\) | 通常低于 0.1% |
| Fermi-LAT intermediate | \(10^\circ\le|b|\le20^\circ\) | 不超过约 0.1% |
| Fermi-LAT ridge | \(80^\circ\le|l|\le180^\circ,\ |b|\le8^\circ\) | 不超过约 0.1% |
| Fermi-LAT off-plane | \(|b|\ge8^\circ\) | 不超过约 0.1% |
| H.E.S.S. | \(|l|\le1^\circ,\ |b|\le5^\circ\) | 1–10 TeV 最高约 0.5% |
| HAWC | \(43^\circ\le l\le73^\circ,\ |b|\le2^\circ/4^\circ\) | 最高约 0.3% |
| LHAASO inner | \(15^\circ\le l\le125^\circ,\ |b|\le5^\circ\) | 10 TeV 约 0.1% |
| LHAASO outer | \(125^\circ\le l\le235^\circ,\ |b|\le5^\circ\) | 高能端下降至低于 \(10^{-4}\%\) |
| CTAO | \(|l|\le60^\circ,\ |b|\le3^\circ\) | 约 1 个潜在可探测源 |
| IceCube | Galactic diffuse neutrino emission | 1–2 TeV 低于 1%，10 TeV 低于 \(10^{-2}\%\) |

NuSTAR 的具体区域需要核对。Fig. 5 图注和正文并未给出完全一致的 ROI geometry。

HAWC 的观测输入具有明确解析形式，适合作为严格 benchmark。

\[
\frac{d\Phi}{dE\,d\Omega}
=A\left(\frac{E}{7\,\mathrm{TeV}}\right)^{-\alpha}.
\]

| ROI | \(A\) [\(10^{-12}\ \mathrm{TeV^{-1}s^{-1}cm^{-2}sr^{-1}}\)] | \(\alpha\) |
|---|---:|---:|
| Inner | 8.89 | 2.612 |
| Outer | 5.45 | 2.604 |

源码同时给出统计和系统误差。建议完整保留。

### 1.4.3 单源可探测性

可采用简化 sensitivity-crossing statistic

\[
\mathcal D_i=
\max_{E\in\mathcal B}
\frac{S_i(E)}{S_{\rm sens}(E)}.
\]

\[
N_{\rm det}=\sum_i\mathbf 1(\mathcal D_i\ge1).
\]

这是与论文图件对齐的简化判据。真正的 detection significance 仍需要 exposure、IRF、background 和 likelihood。

论文报告 250 次星族实现的结果。

| Quantity | Published prediction |
|---|---:|
| INTEGRAL detectable sources | \(0.4\pm0.5\) |
| CTAO detectable sources | \(1\pm0.5\) |
| CTAO detected-source distance | \(0.9\pm0.4\ \mathrm{kpc}\) |
| CTAO viewing angle | \(11^\circ\pm2^\circ\) |
| CTAO approximate distance limit | \(2\ \mathrm{kpc}\) |
| CTAO approximate angular limit | \(17^\circ\) |

Fig. 8 存在重要的绘图选择条件。

- H.E.S.S.、HAWC、LHAASO 展示超过 sensitivity 的 \(10^{-3}\) 的源。
- CTAO 展示超过 sensitivity 的 \(1/3\) 的源。

这些只是展示阈值。它们不能用作实际 detection threshold。

### 1.4.4 IceCube

论文比较三种 Galactic diffuse neutrino templates。

- \(\pi^0\) / GALPROP template。
- KRA\(_\gamma^5\)。
- KRA\(_\gamma^{50}\)。

只展示 BHJet 情况，原因是 MLJet 中 hadronic emission 更弱。

需要额外核查的量包括 neutrino flavour convention、oscillation treatment、全天积分与单位立体角强度，以及 IceCube 模板的能量适用范围。

当前 AstroLab 的 \(pp\to\gamma\) 工具不能自动生成完整的 charged-pion neutrino spectrum。

---

# 2. Appendix B 公式与物理严密性审计

## 2.1 数值核验方法

本次实际使用项目内环境运行独立数值积分。

| 环境 | 版本 |
|---|---|
| Python | 3.12.16 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Interpreter | `./.conda/bin/python -B` |

采用 adaptive quadrature、Gamma/Beta 函数解析计算以及最高 384 阶 Gauss–Legendre quadrature。

以下是本次核验的精简等价脚本，保留在报告中，未写入磁盘。

```python
from math import pi, exp, sqrt, erf, gamma
from scipy.integrate import quad
from scipy.special import beta, k0

R0, h, B, C = 8.3, 0.18, 1.9, 5.0
mu, sigma, rb = 0.002, 0.020, 0.5
a, b, c = 0.69, 0.29, 0.27

# B.4 — full cylindrical volume
Vd = 4*pi*R0**2*h*exp(C)*gamma(B+2)/C**(B+2)

# B.5 — printed expression
Vc = sqrt(2*pi)*h*(
    2*sigma*exp(-mu**2/(4*sigma**2))
    + sqrt(pi)*mu*(1+erf(mu/(2*sigma)))
)

# B.7 — spherical Gaussian
Vb = (2*pi)**1.5 * rb**3

# B.8 — infinite boxy bulge
I = quad(lambda s: s**2*k0(s), 0, float("inf"))[0]
Vbb = 1.5*pi*beta(0.25, 1.5)*a*b*c*I

print(120000/Vd, 1000/Vc, 10000/Vb, 10000/Vbb)
```

有限圆柱边界另行采用直接三维积分核查。

---

## 2.2 Eq. (B.4) — Lorimer Disc normalization

论文原式为

\[
N_{0,d}^{\rm paper}
=
\frac{N_d C^{B+2}e^{-C}}
{2\pi R_0^2h\Gamma(B+2)}.
\]

但在完整银河系圆柱坐标下，

\[
N_d=
2\pi N_{0,d}
\int_0^\infty R\rho_d(R)dR
\int_{-\infty}^\infty e^{-|z|/h}dz.
\]

垂直积分为

\[
\int_{-\infty}^\infty e^{-|z|/h}dz=2h.
\]

所以正确的双侧无限域归一化为

\[
\boxed{
N_{0,d}=
\frac{N_d C^{B+2}e^{-C}}
{4\pi R_0^2h\Gamma(B+2)}
}
\]

有限边界为

\[
V_d(R_{\max},H)=
\frac{4\pi R_0^2h e^C}{C^{B+2}}
\gamma\left(B+2,\frac{CR_{\max}}{R_0}\right)
(1-e^{-H/h}).
\]

这里 \(\gamma\) 为 lower incomplete gamma function。

### 实际核验结果

取 \(N_d=120000\)。

| 定义 | 有效体积 [kpc³] | \(N_{0,d}\) [kpc\(^{-3}\)] |
|---|---:|---:|
| 论文 B.4 | 115.164571 | 1041.987124 |
| 正确双侧无限域 | 230.329142 | 520.993562 |
| \(R_{\max}=12,\ H=2\) kpc | 215.477379 | 556.903006 |
| \(R_{\max}=12,\ H=4\) kpc | 215.480599 | 556.894683 |
| \(R_{\max}=20,\ H=2\) kpc | 229.881027 | 522.009153 |

**判断：B.4 遗漏双侧垂直积分的因子 2，除非其数密度只定义在银河系一侧。**

如果把印刷式直接用于完整双侧银河系，则无限域积分得到 \(2N_d\)。

另外，正文使用 20 kpc 半径，Appendix B 使用 12 kpc。对于 Lorimer profile，12 kpc 截断会排除约 6.45% 的无限域分布。

---

## 2.3 Eq. (B.5) — Galactic Centre Gaussian

论文印刷式为

\[
N_{0,c}=
\frac{N_c}{
\sqrt{2\pi}h
\left[
2\sigma_c e^{-\mu_c^2/(4\sigma_c^2)}
+\sqrt{\pi}\mu_c
\left(1+\operatorname{erf}
\frac{\mu_c}{2\sigma_c}\right)
\right]
}.
\]

直接代入

\[
\mu_c=0.002\ \mathrm{kpc},
\quad
\sigma_c=0.020\ \mathrm{kpc},
\quad
h=0.18\ \mathrm{kpc}.
\]

得到

\[
\boxed{N_{0,c}^{\rm printed}=50781.367948}
\]

论文给出

\[
N_{0,c}^{\rm quoted}=98040.
\]

将 98040 代回印刷式，对应的总源数是

\[
N_c^{\rm recovered}=1930.629362.
\]

误差达到约 93.06%。

### 更有价值的发现：可以逆向恢复 98040

考虑采用标准的一维 Gaussian radial profile

\[
g(R)=
\frac{1}{\sqrt{2\pi}\sigma_c}
\exp\left[-\frac{(R-\mu_c)^2}{2\sigma_c^2}\right],
\]

并且只积分 \(z\ge0\)。

\[
N_c=
2\pi hN_{0,c}
\int_0^\infty Rg(R)dR.
\]

该积分为

\[
\int_0^\infty Rg(R)dR
=
\sigma_c\phi(\mu_c/\sigma_c)
+\mu_c\Phi(\mu_c/\sigma_c).
\]

数值结果如下。

| Gaussian convention | \(N_{0,c}\) |
|---|---:|
| 论文 B.5 印刷式 | 50781.367948 |
| 标准归一化 Gaussian，双侧 \(z\) | 49020.007255 |
| 标准归一化 Gaussian，单侧 \(z\) | **98040.014510** |
| 论文发表值 | **98040** |

相对差异仅为

\[
1.48\times10^{-7}.
\]

**这提供了很强的证据，表明论文数值可能来自标准归一化 Gaussian 与单侧高度积分，而印刷式采用了不一致的 Gaussian 参数。**

还需要注意量纲问题。此时 \(g(R)\) 本身具有 \(\mathrm{kpc^{-1}}\) 单位，因此 \(N_{0,c}\) 为 \(\mathrm{kpc^{-2}}\)。它无法直接与采用无量纲 shape function 的其他 \(N_0\) 系数进行相同的代数操作。

这是 Eq. (B.11) 的潜在隐患。

---

## 2.4 Eq. (B.7) — Spherical Bulge

论文给出

\[
\rho_b(r)=e^{-r^2/(2r_b^2)},
\qquad r_b=0.5\ \mathrm{kpc}.
\]

其正确体积积分为

\[
V_b=4\pi\int_0^\infty
r^2e^{-r^2/(2r_b^2)}dr.
\]

令

\[
x=\frac{r}{\sqrt2r_b},
\]

则

\[
V_b=
4\pi(\sqrt2r_b)^3
\int_0^\infty x^2e^{-x^2}dx.
\]

利用

\[
\int_0^\infty x^2e^{-x^2}dx=
\frac{\sqrt{\pi}}4,
\]

得到

\[
\boxed{
N_{0,b}=\frac{N_b}{(2\pi)^{3/2}r_b^3}
}.
\]

论文 B.7 将积分写成 \(x^2e^{-x}\)，导致结果不同。

| \(N_b=10000\) | \(N_{0,b}\) [kpc\(^{-3}\)] |
|---|---:|
| 论文 B.7 | 1125.395395 |
| 正确解析解 | 5079.490875 |
| 直接数值积分 | 5079.490875 |

论文值只达到正确值的约 22.16%。

**判断：这是可以明确定位的变量替换错误。**

Spherical Bulge 是 Appendix B 的备选空间模型。正文主要采用 Boxy Bulge，因此此错误对最终 Fig. 5–8 的影响取决于作者实际使用的代码路径。

---

## 2.5 Eq. (B.8) — Boxy Bulge

这是最有价值的新解析 benchmark。

令

\[
u=x/x_0,\quad v=y/y_0,\quad w=z/z_0.
\]

则

\[
s=\left[(u^2+v^2)^2+w^4\right]^{1/4}.
\]

满足 \(s<1\) 的无量纲内部体积为

\[
V_1=
2\pi\int_0^1\sqrt{1-w^4}\,dw
=
\frac{\pi}{2}
\mathrm B\left(\frac14,\frac32\right).
\]

由于该半径函数是一阶齐次函数，

\[
V(<s)=x_0y_0z_0V_1s^3.
\]

因此

\[
\int K_0(s)dV=
3x_0y_0z_0V_1
\int_0^\infty s^2K_0(s)ds.
\]

又有

\[
\int_0^\infty s^2K_0(s)ds=\frac{\pi}{2}.
\]

最终得到

\[
\boxed{
V_{\rm BB}=
\frac{3\pi^2}{4}
\mathrm B\left(\frac14,\frac32\right)
x_0y_0z_0
}.
\]

无限域数值为

\[
V_{\rm BB}=1.398146946110\ \mathrm{kpc^3}.
\]

\[
N_{0,\rm BB}=7152.324030\ \mathrm{kpc^{-3}}.
\]

### 有限边界直接积分

| Galaxy boundary | \(V_{\rm BB}\) [kpc³] | \(N_{0,\rm BB}\) [kpc\(^{-3}\)] | 使用 7420 得到的源数 |
|---|---:|---:|---:|
| Infinite | 1.398146946 | 7152.324030 | 10374.250 |
| \(R=12,\ H=2\) kpc | 1.393944534 | 7173.886592 | 10343.068 |
| \(R=12,\ H=4\) kpc | 1.398142103 | 7152.348806 | 10374.214 |
| \(R=20,\ H=2\) kpc | 1.393944686 | 7173.885806 | 10343.070 |
| Paper | 1.347708895（反推） | **7420** | 10000（目标） |

对 \(R=12,H=2\) 的计算增加积分阶数后，

| Quadrature order | \(N_{0,\rm BB}\) |
|---:|---:|
| 96 | 7173.886592474 |
| 192 | 7173.886591564 |
| 384 | 7173.886591549 |

数值已经充分收敛。

**论文给出的 7420 比按已发表参数计算的归一化高约 3.43%–3.74%。**

这一差异远大于此次 quadrature error。可能来自不同的原始轴长、有限网格或未发表的空间截断，但当前没有证据确定具体原因。

---

## 2.6 Appendix B 归一化审计总表

| Equation | 论文结果 | 独立结果 | 判断 |
|---|---:|---:|---|
| B.4 Disc | 1041.987 | 520.994 | 双侧积分因子 2 |
| B.5 GC | 98040 | 印刷式 50781.368 | 公式与数值不符 |
| B.5 GC alternative | 98040 | 98040.0145 | 可逆向恢复数值约定 |
| B.7 spherical | 1125.395 | 5079.491 | Gaussian 变量替换错误 |
| B.8 Boxy | 7420 | 7152.324–7173.887 | 存在约 3.5% 差异 |

建议后续代码保留三类明确区分的配置。

- `printed`：直接评估论文印刷式。
- `quoted`：使用论文报告的数值。
- `normalized`：采用通过解析和数值积分验证的物理分布。

这三个分支应保留到验证结果中，避免通过隐式修正掩盖论文问题。

---

## 2.7 Eq. (B.10)–(B.12) — CR 能量归一化

源码 `source.tex:625–644`，发表版本亦保留了这些表达式和参数。[Appendix B–C](https://arxiv.org/html/2406.11981v2)

论文给出

\[
L_{\rm CR}=
\int N_0\rho\xi\,dV
\int G(p)Q_0(p)f(E,p)\,dE\,dp,
\]

\[
L_{\rm CR}=
N_{\rm total}\langle f_{\rm esc}\rangle P_p,
\]

\[
Q_0(p)=
\frac{\langle f_{\rm esc}\rangle P_p}
{\int f(E,p)dE}.
\]

同时说明

\[
f(E,p)=E^{-p}e^{-E/E_{\max}},
\qquad
p\sim\mathcal N(2,0.3^2).
\]

### 问题一：粒子数谱与能量谱定义

若 \(Q_0f(E,p)\) 表示

\[
\frac{d\dot N}{dE},
\]

那么它的单位是

\[
\mathrm{s^{-1}\,GeV^{-1}}.
\]

对能量直接积分得到粒子注入率，无法得到能量功率。

正确能量归一化需要

\[
\boxed{
Q_0(p)=
\frac{\langle f_{\rm esc}\rangle P_p}
{\int E f(E,p)\,dE}
}.
\]

若积分能量采用 GeV，而功率使用 cgs，则必须加入

\[
1\ \mathrm{GeV}
=
1.602176634\times10^{-3}\ \mathrm{erg}.
\]

对于硬截止纯幂律，

\[
\int_{E_{\min}}^{E_{\max}}E^{1-p}dE=
\begin{cases}
\dfrac{E_{\max}^{2-p}-E_{\min}^{2-p}}{2-p},
& p\ne2,\\[6pt]
\ln(E_{\max}/E_{\min}),& p=2.
\end{cases}
\]

取 \(p=2\)、\(E_{\min}=1\,\mathrm{GeV}\)、\(E_{\max}=36\,\mathrm{TeV}\)，

\[
\ln(36000)=10.491274.
\]

论文原式只有在 \(f\) 已被定义为能量分布 \(dL/dE\) 的情况下才可能成立。此时 \(E^{-p}\) 与通常的粒子加速幂律指数含义发生改变。

**Stage 2 必须明确 DRAGON2 输入究竟对应 \(d\dot N/dE\)、\(d\dot N/dp\) 还是能量加权谱。**

### 问题二：Eq. (B.11) 的混合分布归一化

论文采用

\[
N_0=N_{\rm total}
\left(
\frac{N_c}{N_{0,c}}+
\frac{N_d}{N_{0,d}}+
\frac{N_b}{N_{0,b}}
\right)^{-1}.
\]

这种形式只有在各空间分量的定义、量纲和相对权重满足特定条件时才能直接使用。

一般情况下，保持各组分源数的正确方式是

\[
\boxed{
n_{\rm src}(\boldsymbol r)=
\sum_j N_j
\frac{\rho_j(\boldsymbol r)}
{\int\rho_j(\boldsymbol r)dV}
}.
\]

这样自动满足

\[
\int n_jdV=N_j.
\]

尤其当 GC Gaussian 自身已经归一化、拥有不同量纲时，B.11 的直接相加存在问题。

### 问题三：正文与 Appendix B 参数不一致

| 物理量 | Table 2 BHJet | Table 2 MLJet | Appendix B |
|---|---:|---:|---:|
| \(P_p\) [erg s\(^{-1}\)] | \(3.10\times10^{35}\) | \(4.0\times10^{33}\) | \(8.9\times10^{34}\) |
| \(E_{p,\max}\) [TeV] | 17 | 30 | 36 |
| \(p\) | 2.070 | 2.2 | \(2.0\pm0.3\) |
| Source normalization | 单源拟合 | 单源拟合 | Galactic population |

BHJet 与 Appendix B 的 \(P_p\) 相差 3.48 倍。MLJet 与 Appendix B 相差 22.25 倍。

此外，Appendix B 先使用 exponential cutoff，随后又给出有限区间 pure power law。源码最后一句没有继续给出最终归一化数值。

这几个模型应分别评估，不能合并成一个看似确定的参数集合。

---

# 3. Viewing-angle 与 CR 预算独立物理检验

## 3.1 Uniform \(\theta\) 导致的系统性偏差

本次实际计算了两个倾角先验的小角概率。

\[
P_{\rm uni}(\theta<\theta_c)=
\frac{\theta_c-1^\circ}{89^\circ},
\]

\[
P_{\rm iso}(\theta<\theta_c)=
1-\cos\theta_c.
\]

| \(\theta_c\) | Uniform angle | Isotropic | 增强倍数 |
|---:|---:|---:|---:|
| \(10^\circ\) | 10.112% | 1.519% | 6.66 |
| \(15^\circ\) | 15.730% | 3.407% | 4.62 |
| \(17^\circ\) | 17.978% | 4.370% | 4.11 |

这意味着在相同星族规模下，论文的倾角先验会产生约 4.1 倍的 \(17^\circ\) 以内喷流。

进一步计算 approaching jet 的 Doppler moments

\[
\langle\delta^k\rangle=
\int\delta(\theta)^kp(\theta)d\theta.
\]

| \(\Gamma\) | \(k\) | Uniform mean | Isotropic mean | 比值 |
|---:|---:|---:|---:|---:|
| 1.5 | 3 | 5.502 | 2.866 | 1.92 |
| 1.5 | 4 | 11.930 | 5.262 | 2.27 |
| 2 | 3 | 10.498 | 3.949 | 2.66 |
| 2 | 4 | 32.189 | 9.980 | 3.23 |
| 3 | 3 | 24.061 | 5.986 | 4.02 |
| 3 | 4 | 114.490 | 23.330 | 4.91 |

表中的结果为独立积分值，尚未包含双侧辐射和频率平移。

### 对 CTAO 和 INTEGRAL 的影响

论文预测可被 CTAO 探测的源主要位于

\[
d\lesssim2\ \mathrm{kpc},
\qquad
\theta\lesssim17^\circ.
\]

若仅采用一个理想化的角度硬截断，同时固定其他选择条件，则

\[
\frac{N_{\rm det,iso}}
{N_{\rm det,uniform}}\simeq0.243.
\]

这意味着论文的 \(N_{\rm CTAO}\sim1\) 在该极简模型下会对应约 0.24 个源。

**0.24 只是角度选择效应的解析示例。** 实际预测必须重新计算每个源的 Doppler-shifted spectrum、距离和仪器灵敏度。

INTEGRAL 同样需要进行 paired Monte Carlo，但不能直接套用 CTAO 的缩减比例，因为 X-ray emission region 的 bulk Lorentz factor 可能不同。

---

## 3.2 Galactic CR power budget

采用银河系典型 CR 注入功率

\[
L_{\rm CR,MW}\sim10^{41}\ \mathrm{erg\,s^{-1}}.
\]

这一数量级与 [Strong et al. (2010) Galactic CR energy budget](https://iopscience.iop.org/article/10.1088/2041-8205/722/1/L58) 的传播模型结果一致。

对于固定单源功率，

\[
L_{p,\rm pop}
=N_{\rm active}P_p\langle f_{\rm esc}\rangle.
\]

本次直接计算 Disc-only 的功率上限。

| \(P_p\) 来源 | \(N_d=12000\) | \(N_d=120000\) | 对银河系 CR 功率的比例，upper |
|---|---:|---:|---:|
| Table 2 BHJet | \(3.72\times10^{39}\) | \(3.72\times10^{40}\) | \(0.372f_{\rm esc}\) |
| Appendix B | \(1.068\times10^{39}\) | \(1.068\times10^{40}\) | \(0.1068f_{\rm esc}\) |
| Table 2 MLJet | \(4.8\times10^{37}\) | \(4.8\times10^{38}\) | \(0.0048f_{\rm esc}\) |

功率单位均为 \(\mathrm{erg\,s^{-1}}\)。

如果要求其**总注入功率比例**低于 \(10^{-10}\)，以 120000 个 Disc sources 为例，需要

| 参数组 | 所需 \(\langle f_{\rm esc}\rangle\) 上限 |
|---|---:|
| BHJet | \(2.69\times10^{-10}\) |
| Appendix B | \(9.36\times10^{-10}\) |
| MLJet | \(2.08\times10^{-8}\) |

这并不意味着局域 CR flux ratio 必须与总功率比例相同。局域测量还受空间分布、谱形、传播以及能量损失控制。

然而，以上差异已经足以说明论文的极低 CR 贡献需要额外物理解释。

### 推荐独立 benchmark

首先建立 leaky-box 模型

\[
N(E)\simeq Q(E)\tau_{\rm esc}(E),
\]

\[
\tau_{\rm esc}\sim\frac{H^2}{2D(E)},
\]

\[
J(E)=\frac{v(E)}{4\pi}n(E).
\]

然后使用 AstroLab

```python
astrolab.cr_transport.solve_thin_disk_density(...)
```

建立 axisymmetric steady-state benchmark，分别输入

1. Paper Appendix B 的 \(P_p,E_{\max},p\)。
2. Table 2 BHJet。
3. Table 2 MLJet。
4. 明确的 \(f_{\rm esc}\) sensitivity scan。
5. 保持相同传播算子的标准 Galactic source population。

比较

\[
\mathcal R_p(E)=
\frac{J_{p,\rm qBHXB}(E)}
{J_{p,\rm observed}(E)}.
\]

**当前审计结论：尚未独立验证 \(\mathcal R_p\lesssim10^{-10}\)。**

这个数值应该作为等待检验的 published claim。禁止通过倒推 \(f_{\rm esc}\) 或调整任意归一化把它强行复现。

---

# 4. 其他论文矛盾与歧义清单

| ID | 精确位置 | 观察到的问题 | 决定性检验 |
|---|---|---|---|
| A01 | `192–197,402–405` | 非热粒子功率超过 jet injection power | 同一参考系、同一能量定义的通量闭合 |
| A02 | `194,170–171` | MLJet \(z_{\rm diss}=4r_g\) 与默认喷流几何冲突 | 确认 nozzle origin 和 loading interval |
| A03 | `255–262` | Fig. 3 Disc 图注写 \(1.2\times10^4\)，文件名为 `N120000` | 图件点数或距离 histogram 积分 |
| A04 | `288–289,616` | 正文半径 20 kpc，Appendix B 为 12 kpc | 独立计算不同边界的 normalization |
| A05 | `294–296` | Halo 与 Bulge 的 BH mass sample 表述不统一 | 核对 Olejak supplementary data |
| A06 | `301` | 具体 mass / inclination SED rescaling 缺失 | 需要作者代码或额外方法说明 |
| A07 | `311,377–378` | Fig. 5 写 \(10^3\) Boxy Bulge，正文采用 \(10^4\) | 利用矢量谱分量反推累计比例 |
| A08 | `378,443,496` | NuSTAR 最大贡献 20% 与 10% 不一致 | 读取 Fig. 5 inset 的逐能量比例 |
| A09 | `380,445` | INTEGRAL 的下降能区被写成几十 MeV 与几十 keV | 直接读取 Fig. 6 数据 |
| A10 | `453,498` | CTAO viewing limit 为 \(17^\circ\) 与 \(15^\circ\) | 保存完整 detected-source distribution |
| A11 | `458,498` | Radio detection 为数百与数十源 | 从 Fig. 9 提取 \(N(>10\,\mu\mathrm{Jy})\) |
| A12 | `586,621` | \(\varepsilon\) 同时表示 scale height 和 GC population fraction | 代码中采用 `height_kpc` 与 `gc_fraction` |
| A13 | `632–644` | CR 注入参数与 Table 2 不一致 | 多组配置并列运行 |
| A14 | `639–644` | 未完成的引用占位及未完成的纯幂律归一化说明 | 记录为 missing specification |
| A15 | `665` | Fig. C.2 primary 与 secondary 均被称为 dotted line | 根据原始图件线型重新辨认 |

这些问题中，A01、A06、A13 直接决定 reproduction 的科学边界，应优先于图件外观匹配处理。

---

# 5. 可复现边界划分

## 5.1 证据等级说明

AstroLab 当前 `reproductions/README.md` 的定义为

- **L2 — Implementation Agreement**
- **L3 — Numerical Convergence**
- **L4 — Physical Admissibility**
- **L5 — Statistical Inference**

因此，建议将用户要求的 “Exact/Lossless Reproduced” 作为数据和计算范围的额外标签，同时保留仓库已有 L1–L5 定义。

从 vector PDF 恢复原始绘图路径，可以构成高精度 L2 benchmark。通过独立物理、收敛和守恒验证后，相关计算才具备 L4 证据。

---

## 5.2 Exact / Lossless benchmark candidates

本次实际检查了 `.cache/2406.11981/src/figs/` 下 PDF 的内部 content streams，包括矢量路径和嵌入图像对象。

### 可高精度提取的图件

| Paper figure | 本地文件 | 可提取内容 | 类型 |
|---|---|---|---|
| Fig. 1 | `hadronic__BLJet__mJy.pdf` | BHJet absorbed spectrum、components、data、residuals | Vector |
| Fig. 1 | `hadronic__MLJet__mJy.pdf` | MLJet 对应分量 | Vector |
| Fig. 2 | `hadronic__BLJet__SED.pdf` | A0620−00 broadband SED、\(pp\)、synchrotron、IC、sensitivity | Vector |
| Fig. 2 | `hadronic__MLJet__SED.pdf` | MLJet broadband SED | Vector |
| Fig. 5 | `Prompt_Emission/{BHJet,MLJet}/NUSTAR.pdf` | Diffuse data、累计谱、upper/lower、贡献比例 | Vector |
| Fig. 6 | `.../INTEGRAL_0.pdf` | Diffuse、SPI sensitivity、individual sources、累计谱 | Vector |
| Fig. 7 | `.../FERMI_centre.pdf` | Fermi centre 四类累计分量及观测点 | Vector |
| Fig. A.1 | `.../FERMI_intermediate.pdf` | Intermediate ROI | Vector |
| Fig. A.1 | `.../FERMI_ridge.pdf` | Ridge ROI | Vector |
| Fig. A.1 | `.../FERMI_off_plane.pdf` | Off-plane ROI | Vector |
| Fig. 8 | `BHJet/HESS.pdf` | Diffuse、sources、sensitivity | Vector |
| Fig. 8 | `BHJet/HAWC.pdf` | Inner/outer diffuse、population、sensitivity | Vector |
| Fig. 8 | `BHJet/LHAASO.pdf` | Inner/outer 对比 | Vector |
| Fig. 8 | `BHJet/CTA.pdf` | CTAO sensitivity 及候选源曲线 | Vector |

以上共 **20 个没有发现嵌入 raster image 的科学绘图 PDF**。

特别是 Fig. 2 的 BHJet 和 MLJet 文件中，检查到大量线段路径、组件图例及独立的灵敏度路径，具有很好的 extraction 潜力。

### 重要限制

矢量无损提取可以恢复 PDF 中保存的路径坐标，但不能保证恢复作者未简化的原始计算网格。Matplotlib path simplification、clipping、插值和绘图精度仍可能损失信息。

建议将提取结果命名为 `vector-extracted published curves`，并保存坐标变换和 extraction uncertainty。

### 可以严格复现的计算

- Appendix B 各归一化公式的字面实现。
- 独立解析和有限域空间归一化。
- Lorimer radial CDF 和 vertical distribution。
- Boxy Bulge 三维概率分布。
- Galactic observer geometry。
- Uniform 和 isotropic inclination sampling。
- 已知样本的 ROI 分类及通量累加。
- HAWC 解析观测谱。
- 给定单源模板及明确缩放假设后的确定性计算。
- 已发表曲线的总量、分量与百分比内部一致性。

---

## 5.3 仅可近似 digitization 的图件

| Figure | 文件类型 | 限制 |
|---|---|---|
| Fig. 3 Skymaps | PDF 内嵌 raster | 无法直接恢复完整源目录 |
| Fig. 3 distance histograms | PNG | 只能提取 histogram 近似值 |
| Fig. 4 BH masses | PNG | 无原始质量样本与 KDE 参数 |
| Fig. 9 radio cumulative | `lum_function.png` | 可恢复近似 logN–logS |
| Fig. 10 neutrinos | `Neutrinos/BHJet.png` | 无损 extraction 不可行 |
| Fig. C.1 proton CR | PNG | Broken axis，需分别标定 |
| Fig. C.2 electron CR | PNG | Primary/secondary 线型与坐标标定 |

尤其是 Fig. 3 的三个 skymap PDF，本次检测到每个文件都包含一个 6,480,000-byte 的解压 raster data stream。因此不能依据 PDF 扩展名将它们视为可无损提取的星族目录。

---

## 5.4 Clean-room / Independent Analytical Benchmark

建议明确标为独立模型的部分如下。

| 物理量 | 独立实现方式 |
|---|---|
| A0620−00 \(r_g,L_{\rm Edd},P_{\rm jet}\) | `jet_thermodynamics` |
| Pair/proton enthalpy | Maxwell–Jüttner + power-law moments |
| Jet boundaries | `jet_mass_loading`，显式定义可行域 |
| Proton acceleration limits | Hillas、lateral escape、loss-time comparison |
| Electron cooling | Synchrotron + KN IC |
| Hadronic photon output | Optically thin \(pp\to\pi^0\to2\gamma\) |
| Mass-dependent spectral scaling | Parameterized physical scaling |
| Galactic population spectra | 自建可审计的 forward population model |
| Orientation systematics | Paired Monte Carlo |
| CR propagation | Leaky box + axisymmetric thin-disc transport |
| Detectability | Sensitivity crossing 和概率选择模型 |

这些计算具有独立科学价值，可以达到 L4，但需要避免将其表述为原始作者模型的逐项恢复。

## 5.5 Not Reproduced

以下内容当前不具备完整复现条件。

1. ISIS detector-space forward-folding fit。
2. 原始 EMCEE posterior 和 chain convergence。
3. 论文采用的完整 hadronic BHJet / MLJet 数值实现。
4. 原始 Olejak binary population synthesis 表和 KDE realization。
5. 作者实际采用的单源 SED 缩放算子。
6. 作者的随机源目录、seed 和 250 次原始 realizations。
7. 完整 DRAGON2 3D propagation、gas/ISRF、secondary spectra。
8. 完整 \(p\gamma\)、charged-pion decay 和 neutrino transport。
9. CTAO / INTEGRAL instrument-response detection likelihood。

ISIS、DRAGON2 和基础 BHJet 本身具有公开实现。这里的限制主要来自论文特定输入、配置、扩展实现和数据产品不完整。

## 5.6 Cold-run provenance

必须遵循 AstroLab 的规则，即 `main.py` 不读取 `outputs/` 和 `reference/`。

建议将后续实现分成两条流程。

**Independent calculation**

```text
Physical parameters
    → generated populations
    → analytic / independently computed spectra
    → outputs/
```

**Published benchmark comparison**

```text
Published vector curves
    → reference/
    → verify.py / figures.py
    → metrics and comparison plots
```

若某个实验确实需要用 Fig. 2 提取的模板作为计算输入，应单独设计为明确声明外部输入的 conditional benchmark，并按项目规则确定数据入口。不能让计算驱动程序暗中读取 benchmark 曲线。

---

# 6. Toolkit 审计与正交模块设计

## 6.1 现有 26 个模块的复用判断

此次通过 AST 检查了 `astrolab/` 下全部 26 个公开科学模块，排除了 `__init__.py` 和 `_io.py`。

### A. 高价值直接复用

| 现有模块 | 关键 API | 在本论文中的用途 |
|---|---|---|
| `jet_thermodynamics` | `gravitational_radius_cm`, `eddington_luminosity_erg_s`, `maxwell_juttner_mean_lorentz`, `specific_enthalpy`, `critical_proton_enthalpy`, `lateral_escape_max_lorentz` | 喷流、粒子及能量预算 |
| `jet_mass_loading` | `base_lepton_density`, `solve_steady_jet_profile`, `solve_mass_loaded_jet_profile` | 稳态与 mass-loaded dynamics |
| `jet_synchrotron` | `doppler_factor`, `beta_from_gamma`, `two_sided_flux_ratio`, `equipartition_jet_base` | Doppler、两侧喷流、基区 |
| `hadronic_pp` | `pp_inelastic_cross_section`, `pp_gamma_differential_cross_section` | \(pp\) interactions |
| `hadronic_radiation` | `gamma_emissivity_from_density`, `secondary_spectrum_moments` | 独立 hadronic benchmark |
| `leptonic_radiation` | `synchrotron_loss_rate`, `ic_loss_rate`, `synchrotron_kernel_isotropic`, `ic_photon_kernel` | 电子冷却和辐射 |
| `cr_kinematics` | `rigidity_gv`, `convert_density_dp_to_de`, `power_law_mean` | CR 能量、动量和谱转换 |
| `cr_transport` | `axisymmetric_source_transform`, `solve_thin_disk_density` | 独立 Galactic transport |

这里尤其应复用现有的 `doppler_factor()`，它已经支持 `receding=True`，并处理小角数值稳定性。

### B. 有条件复用

| 模块 | 用途及边界 |
|---|---|
| `cr_composition` | `resample_spectrum_loglog` 可用于正值谱插值 |
| `cr_diffusion_3d` | 局域 Green-function 传播对照 |
| `catalog_association` | angular separation、Galactic coordinate 转换 |
| `spherical_projection` | Spherical bulge 的连续投影核验 |
| `two_body_decay` | 中性 pion 两光子衰变运动学 |
| `transport_1d` | 独立电子输运扩展 |
| `censored_stats` | upper limits 与不确定性处理 |
| `nuclear_enhancement` | 额外成分系统学，论文主模型不需要 |
| `multiplicity_likelihood` | 后续 source-count likelihood 的部分统计思路 |

### C. 无需引入本次核心计算

- `error_region_association`
- `fv_schemes`
- `pulse_profile`
- `rmhd_constitutive`
- `rmhd_waves`
- `schwarzschild_rays`
- `scintillation`
- `spectral_acf`
- `time_series_ccf`

不建议为了扩大复用数量而引入额外物理层。

---

## 6.2 新模块一 — `galactic_population.py`

**推荐程度：最高。**

负责空间密度、归一化、抽样和观测者几何。

```python
def exponential_disk_volume(
    r_scale_kpc,
    height_kpc,
    radial_index,
    radial_decay,
    *,
    r_max_kpc=np.inf,
    z_max_kpc=np.inf,
) -> float:
    ...
```

输出无量纲 shape profile 对应的有效体积，单位 \(\mathrm{kpc^3}\)。

```python
def sample_exponential_disk(
    size,
    *,
    r_scale_kpc,
    height_kpc,
    radial_index,
    radial_decay,
    r_max_kpc,
    z_max_kpc,
    rng,
) -> np.ndarray:
    ...
```

输出 `(N, 3)` Galactocentric Cartesian coordinates，单位 kpc。

```python
def boxy_radius(xyz_kpc, axes_kpc) -> np.ndarray:
    ...

def boxy_k0_volume(axes_kpc) -> float:
    ...

def sample_boxy_k0(
    size,
    *,
    axes_kpc,
    rng,
) -> np.ndarray:
    ...

def observer_coordinates(
    xyz_kpc,
    observer_xyz_kpc,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ...
```

最后一个 API 返回 \(l,b,d\)，采用 degree、degree、kpc。

### 可复用性

适用于

- Galactic pulsars。
- X-ray binaries。
- SNR populations。
- Compact-object foreground。
- Galactic transient surveys。

无需将 Lorimer、Cao、A0620−00 的具体参数写入 toolkit。

可直接使用 SciPy 已有的 `gamma`、`gammainc`、`k0`、`roots_legendre` 和 NumPy RNG。

---

## 6.3 新模块二 — `relativistic_spectra.py`

负责谱的参考系变换、频率平移及通量几何缩放。

```python
def transform_log_sed(
    frequency_hz,
    sed_erg_cm2_s,
    target_frequency_hz,
    *,
    frequency_ratio,
    amplitude_ratio,
    bounds="raise",
) -> np.ndarray:
    ...
```

```python
def boost_isotropic_sed(
    frequency_hz,
    comoving_sed_erg_s,
    observed_frequency_hz,
    *,
    doppler,
    distance_cm,
    geometry,
) -> np.ndarray:
    ...
```

其中

- 输入 SED 采用 \(\nu L_\nu\)。
- 输出采用 \(\nu F_\nu\)。
- `geometry` 显式区分 `continuous` 和 `moving_blob`。
- Doppler factor 由已有 `jet_synchrotron.doppler_factor()` 计算。
- 不允许默认将谱外区域悄悄填零或外推。

还可支持

```python
def sample_axis_inclination(
    size,
    *,
    distribution,
    min_angle_rad,
    max_angle_rad,
    rng,
) -> np.ndarray:
    ...
```

质量缩放参数 \(a,b\) 应由 reproduction 配置决定。Toolkit 只负责一般的物理变换。

---

## 6.4 新模块三 — `survey_selection.py`

负责观测窗口、源群通量累加和探测统计。

```python
def rectangular_sky_mask(
    lon_deg,
    lat_deg,
    *,
    longitude_bounds_deg,
    latitude_bounds_deg,
) -> np.ndarray:
    ...
```

```python
def rectangular_solid_angle_sr(
    longitude_bounds_deg,
    latitude_bounds_deg,
) -> float:
    ...
```

```python
def sensitivity_crossing(
    energy,
    source_sed,
    sensitivity_sed,
    *,
    energy_bounds,
) -> np.ndarray:
    ...
```

```python
def cumulative_source_counts(
    flux,
    thresholds,
    *,
    weights=None,
) -> np.ndarray:
    ...
```

```python
def accumulate_region_spectra(
    source_sed,
    region_masks,
    *,
    weights=None,
) -> np.ndarray:
    ...
```

该模块应明确区分

- Integrated flux。
- Intensity per steradian。
- Point-source sensitivity。
- Resolved / unresolved source counts。
- Energy flux 与 flux density。

还可以采用 chunked accumulation，避免建立整个 \(N_{\rm src}\times N_E\) 的超大数组。

### 推荐依赖关系

```text
galactic_population
        │
        ▼
   Source catalogue
        │
        ├── jet_synchrotron.doppler_factor
        │
        ▼
relativistic_spectra
        │
        ▼
  survey_selection
        │
        ▼
Population observables
```

建议把具体的 qBHXB catalogue assembly、各仪器 ROI 和论文参数留在 reproduction 内。

---

# 7. 推荐四张论文级对比图

## Figure R1 — Galactic source distributions and normalization

**核心结论：归一化约定直接影响星族空间密度及源数预算。**

推荐 2×3 panels。

| Panel | 内容 |
|---|---|
| A | Disc radial PDF，解析 Gamma distribution 与 Monte Carlo |
| B | GC 三种 Gaussian 定义与论文归一化 |
| C | Boxy Bulge projected density |
| D | Galactic sky map |
| E | Heliocentric distance distributions |
| F | Paper / analytic / numerical normalization ratio |

右下角重点标记

- B.4 的 factor 2。
- B.5 的 98040 恢复结果。
- B.7 的 Gaussian integral discrepancy。
- B.8 的 3.43%–3.74% offset。

---

## Figure R2 — A0620−00 jet energetics and spectral benchmarks

**核心结论：两种喷流动力学可以产生不同的 hadronic emission，已发表非热功率需要额外能量学解释。**

推荐 2×2 panels。

- BHJet broadband SED。
- MLJet broadband SED。
- 独立 synchrotron、IC、\(pp\) benchmark。
- \(P_{\rm jet},P_e,P_p\) 和能量闭合比值。

明确使用

- `Published vector curve`
- `This work`
- `Independent physical benchmark`

保留 radio-to-X-ray 数据点、关键分量以及 INTEGRAL、Fermi、CTAO sensitivity。

应将 independent model discrepancy 与 extraction error 分开。

---

## Figure R3 — Multi-messenger diffuse contribution

**核心结论：qBHXB 在软硬 X-ray 波段可能形成显著贡献，在 GeV–TeV 和中微子能段受到强烈限制。**

建议 3×2 panels。

| Panel | 对比 |
|---|---|
| A | NuSTAR diffuse emission |
| B | INTEGRAL/SPI |
| C | Fermi-LAT 四个 ROI 的贡献比例 |
| D | H.E.S.S.、HAWC、LHAASO |
| E | IceCube templates 与 BHJet neutrino prediction |
| F | 各能段 \(S_{\rm pop}/S_{\rm diffuse}\) 总览 |

每个主面板采用相同的视觉约定。

- Paper diffuse measurements 使用数据点及误差棒。
- Paper population 使用细实线。
- This work 使用独立颜色。
- Disc low/high envelope 使用浅色区间。
- Ratio subplot 明确单位为 fraction 或 percent。

IceCube 使用 PNG digitization uncertainty 标记。

---

## Figure R4 — Detectability, orientation bias and escaping CRs

**核心结论：可探测源预测对 orientation prior 高度敏感，CR 的极低贡献则需要独立逃逸与传播约束。**

推荐 2×3 panels。

1. Radio \(N(>F_\nu)\) at 1.28 GHz。
2. CTAO sensitivity 与最亮候选源谱。
3. INTEGRAL / CTAO detected source-count distributions。
4. \(d-\theta\) detectability plane。
5. Uniform / isotropic 的 Doppler moment 和源数比。
6. Proton CR fraction 随能量及 \(f_{\rm esc}\) 的变化。

最后一个面板应明确绘制论文 \(10^{-10}\) reference level，同时展示独立传播模型。若两者差异巨大，应保留实际差异。

---

# 8. 推荐验证标准 V01–V10

以下为 Stage 2 的建议验收标准。本次已完成的解析审计与未来需要运行的统计验证分开标记。

| ID | 验证对象 | 建议通过标准 | 当前状态 |
|---|---|---|---|
| **V01** | Lorimer normalization | 解析解与 quadrature 相对误差 \(<10^{-8}\)，恢复 B.4 因子 2 | 已核验 |
| **V02** | GC 与 spherical Gaussian | 恢复 98040 的替代约定，B.7 正确 Gaussian 积分误差 \(<10^{-8}\) | 已核验 |
| **V03** | Boxy Bulge | 无限域 Beta/Bessel 解析解与 quadrature 一致，有限域 refinement \(<10^{-6}\)，保留 7420 偏差 | 已核验 |
| **V04** | Population sampling | 各组分源数严格守恒，经验 CDF 满足预设 KS/DKW 界，坐标变换通过特殊位置测试 | 待实现 |
| **V05** | Single-source spectrum | 参考源 identity、\(d^{-2}\)、Doppler frequency shift、积分变换通过；矢量提取回投影误差在绘图精度内 | 待实现 |
| **V06** | Jet energetics | \(r_g,L_{\rm Edd},P_{\rm jet}\) 对表计算一致，独立模型满足能量边界，显式报告 Table 2 的 13.73 和 2.57 | 部分核验 |
| **V07** | Multi-band diffuse spectra | HAWC 解析谱 pivot 精确恢复，ROI flux/intensity 转换闭合，矢量 published component summation 在提取精度内一致 | 待实现 |
| **V08** | Orientation sensitivity | 恢复 \(P_{\rm uni}(<17^\circ)/P_{\rm iso}(<17^\circ)=4.1143\)，验证 \(\Gamma=3\) 的 Doppler moment ratios | 解析部分已核验 |
| **V09** | Radio / CTAO / INTEGRAL | 至少 250 realizations，报告完整源数分布、MC uncertainty、零探测概率及论文值差异 | 待实现 |
| **V10** | CR injection and transport | \(\int E Q(E)dE=P_{\rm esc}\) 相对误差 \(<10^{-6}\)，验证 \(f_{\rm esc}\) 线性、传播网格收敛，定量检验 \(10^{-10}\) claim | 预算部分已核验 |

### 验证规则补充

**V05 和 V07 的严格一致性只适用于明确定义的谱变换、解析输入和已发表路径内部关系。**

对于缺失作者缩放公式、质量样本或随机 realization 的 population spectra，应采用统计区间和定量 discrepancy，而不能任意设置一个 5% 或 10% 的通过阈值。

**V10 的通过标准是物理计算正确，并如实报告是否支持论文。** 独立结果与论文不一致仍可能构成成功的科学复现与勘误分析。

---

# 9. 建议计算规模与工程可行性

| Scale | Population realizations | Sources | Spectral grid | 用途 |
|---|---:|---:|---:|---|
| `test` | 1–2 | 约 1000–3000 | 64–96 | Cold run、解析及数据结构验证 |
| `default` | 约 20 | 完整 23000 / 131000 | 128–256 | 主要图件和收敛诊断 |
| `paper` | 至少 250 | 完整 low/high | 256–512 | Detectability statistics、系统学分析 |

最大规模单个 upper scenario 对应

\[
250\times131000
=
3.275\times10^7
\]

个 source realizations。

采用两个倾角先验和两套喷流模型时，对应的谱计算规模进一步增加。

对 \(131000\times512\) 的单个 float64 二维数组，内存约为 537 MB。若同时保存多个喷流分量和大量 realization，很容易达到数 GB。

建议

- 分块计算 spectrum。
- 在线累加 ROI spectra。
- 仅保存探测候选源和必要统计量。
- 使用相同位置、质量和随机均匀变量实现 paired orientation comparison。
- 使用显式 NumPy `Generator` 和 `SeedSequence`。
- 保留每个 scale 的种子、参数和来源。

以向量化模板变换为主的实现适合本地 CPU。完整 multi-zone jet solver 若对每个源重复运行，计算成本会显著增加，应先建立代表性 benchmark。本次未执行性能测试，因此不提供未经测量的运行时间承诺。

---

# 10. Method Playbook 归属判断

## 建议新建一篇独立方法卡

**推荐标题**

> **Galactic Source Population Synthesis, Relativistic Beaming & Survey Selection**

**建议路径**

```text
methods/galactic_source_population_synthesis.md
```

**建议一级分类**

```text
Population Inference & Survey Selection
```

### 为什么值得独立成卡

现有九篇 Method Playbooks 中最接近的四篇如下。

| Existing playbook | 已覆盖内容 | 本论文增加的方法 |
|---|---|---|
| `relativistic_jet_mass_loading.md` | 单源喷流动力学、焓和粒子能量学 | 从单源扩展到 Galactic population |
| `self_absorbed_jet_lag_inversion.md` | Doppler、compact jet、equipartition | 随机取向与群体选择偏差 |
| `thin_disk_cr_transport.md` | CR diffusion 与局域谱 | Population-dependent source injection |
| `catalog_association_censored_stats.md` | 目录关联与统计推断 | Forward population synthesis 与 instrumental selection |

其余五篇分别围绕 leptonic transport、hadronic gamma emission、GR pulse profiles、RMHD 和 scintillation，均未覆盖完整的 forward population framework。

新方法卡应系统回答一个独立问题：

> 给定源的内禀参数分布、空间密度、参考系相关辐射模型和仪器选择函数，如何预测可观测源数、累计辐射及未分辨背景，并量化这些结果对星族假设的依赖？

### 建议方法卡内容

1. Spatial density 与 probability measure。
2. Cylindrical / spherical / triaxial Jacobians。
3. Analytic normalization 与 finite-volume truncation。
4. Galactic observer geometry。
5. Intrinsic parameter distributions and KDE。
6. Relativistic beaming and viewing-angle priors。
7. Spectral template transformations。
8. Sky masks, solid angles and flux integration。
9. Detection selection and cumulative source counts。
10. Monte Carlo convergence and rare bright sources。
11. Energy-budget closure and escaping CR injection。
12. Failure boundaries and missing-model diagnostics。

具体的 Table 1、Table 2 和论文勘误留在 reproduction 内。方法卡保留跨论文可复用的原理与失败条件。

---

# 11. Stage 2 最终建议

| 决策项 | 推荐 |
|---|---|
| 是否推进 | **GO** |
| Scientific priority | High |
| 首要复现对象 | Galactic population synthesis 与 multi-band selection |
| 最有价值的解析贡献 | Boxy \(K_0\) normalization 与 Gaussian convention recovery |
| 最有价值的系统学实验 | Uniform \(\theta\) vs isotropic \(\cos\theta\) |
| 最重要的科学审计 | 喷流能量闭合与 CR normalization |
| 新 Toolkit 模块 | 3 个 |
| 新 Method Playbook | 1 篇 |
| Figures | 4 张多面板对比图 |
| Verification | V01–V10 |
| 目标证据 | 独立计算达到 L4，论文曲线形成 L2 comparison |
| 当前不纳入 | 完整 ISIS fitting、原始人口演化表、完整 DRAGON2 与 neutrino solver |

**建议这一项 reproduction 的科学定位为**

> *Independent reconstruction of Galactic quiescent BHXB populations and multi-messenger observables, with analytic normalization, beaming-selection, and cosmic-ray energy-budget audits.*

这项工作最有潜力产生的成果，是建立一套可迁移的 Galactic source population forward modelling 方法，同时给出对原论文空间归一化、倾角先验和 CR 注入功率的可检验独立结论。

---

**交付状态**：完整报告保留于本次对话。已检查本地源码、参考文献记录、科学绘图文件、26 个工具模块以及九篇方法卡目录，并完成 Appendix B 数值积分和倾角、功率的独立计算。未修改受保护源文件、`scouting/queue.yaml`、`astrolab/`、`methods/` 或任何其他仓库文件。未执行实际复现、矢量曲线完整提取和 DRAGON2 传播计算。
