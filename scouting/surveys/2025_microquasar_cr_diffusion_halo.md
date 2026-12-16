# Stage 1 Survey — Finite-Source Cosmic-Ray Diffusion around Microquasars

**建议保存路径**　`scouting/surveys/2025_microquasar_cr_diffusion_halo.md`

| 项目 | 内容 |
|---|---|
| Paper | Very-high-energy gamma-rays from cosmic rays escaping from Galactic black hole binaries |
| Author | Yutaka Ohira |
| Journal | MNRAS **541**(3), 2434–2439 (2025) |
| DOI | [10.1093/mnras/staf1176](https://doi.org/10.1093/mnras/staf1176) |
| arXiv | [2410.22976v2](https://arxiv.org/abs/2410.22976v2) |
| Accepted | 2025 July 15 |
| Survey date | 2026-12-16 |
| Suggested reproduction slug | `2025_microquasar_cr_diffusion_halo` |
| Domain | Particle Transport & Escape |
| Secondary domain | Hadronic Gamma-Ray Emission |
| Method action | `merge` |
| Target playbook | `methods/thin_disk_cr_transport.md` |
| Recommended evidence target | **L4 — Physical Admissibility** |
| Computational feasibility | Excellent, CPU only |
| Survey recommendation | **High priority — proceed to Stage 2** |
| Audit mode | Strictly read-only |

---

## 1. Executive summary

这篇论文具有很高的 AstroLab 复现价值。它提供了一个可独立检验、计算成本很低的有限尺度宇宙线扩散模型，可以连接已经完成的 Galactic CR transport 与 Kafexhiu et al. (2014) 强子辐射工具链。

最有价值的科学结果是，**即使逃逸宇宙线具有完全相同的单幂律注入谱，有限逃逸半径、有限发射区域和有限传播时间也可以自然产生单拐折或双拐折的区域积分能谱。**

对于连续注入和 \(D\propto p^\delta\)，薄发射层的渐近谱依次为

\[
F(p)\propto
\begin{cases}
p^{-s_{\rm esc}},\\
p^{-(s_{\rm esc}+\delta/2)},\\
p^{-(s_{\rm esc}+\delta)}.
\end{cases}
\]

论文用统一的 \(s_{\rm esc}=2\)、Bohm diffusion、\(B=10\,\mu{\rm G}\)、\(R_1=30\) pc 和 \(R_2=60\) pc，通过改变有效逃逸时间解释五个微类星体的 VHE gamma-ray 谱。

### 1.1 关键审计发现

| 优先级 | 发现 | 对复现的影响 |
|---|---|---|
| Critical | 原文 Eq. (2) 的 Gaussian 指数多写了一个距离平方 | 必须修正，否则量纲错误且无法守恒 |
| High | 真实注入几何是连续、均匀、无限薄球壳 | 均匀实心球只能作为扩展验证 |
| High | 发射区是 \(R_1\leq r\leq R_2\) 的同心球层 | 没有独立的偏移分子云参数 |
| High | Gamma-ray 谱明确使用 Naima 和 Kafexhiu et al. (2014) | 可以直接复用现有 hadronic toolkit |
| High | 论文没有逐源最佳拟合表、绝对 CR luminosity 或气体密度 | 可严格复现形状，绝对归一化存在退化 |
| High | Fig. 1 与标准物理常数计算的 Bohm diffusion 存在约 0.037 dex 以内的系统差异 | 必须披露，不能静默调节 \(D\) |
| High | 最高能 gamma-ray 谱对质子积分上限和截面外推敏感 | 需要单独进行有效域及积分截断审计 |
| High | 均匀气体球层的预测角尺度与部分 LHAASO 上限存在张力 | 值得加入扩展形态验证 |
| Medium | \(3\delta/2\) 是瞬时注入的高能渐近修正 | 不属于论文连续注入模型的高能斜率 |
| Medium | 六幅 EPS 全部具备直接矢量数字化条件 | 可建立独立 L2 曲线基准 |

### 1.2 Stage 1 已完成的数值试算

本次只读调研已经实际完成以下工作。

- 逐行核对 `ms_v2.tex`，包括全部 17 个编号公式及六幅图的图注。
- 检查六幅 EPS 的 PostScript 绘图结构。
- 从 EPS 内存提取模型折线、观测点、误差棒和上限箭头。
- 独立计算 Eq. (9) 及等价的连续球壳解析密度积分。
- 验证全空间粒子数守恒。
- 实际调用仓库已有的 `hadronic_pp` 与 `hadronic_radiation` 计算完整 pp gamma-ray 谱。
- 对 Fig. 1–6 进行初步定量残差比较。
- 独立试算完整强子辐射的视线投影及通量闭合。
- 对照 LHAASO 和 HAWC 原始观测文献，核查距离、能段及角尺度。

**结论**　该项目具备实现 L4 的条件。目前仍为 Stage 1 survey，尚未经过正式 cold-run、独立 Stage 4 review 或完整验证门禁，不能登记为已达到 L4。

---

## 2. Citation, source provenance and access

### 2.1 一手输入

仓库根目录：

```text
/Users/sss/Projects/AstroLab
```

| 文件 | 大小 | 用途 |
|---|---:|---|
| `.cache/2410.22976/src/ms_v2.tex` | 31,693 B | 主公式、参数、假设与文字结论 |
| `.cache/2410.22976/2410.22976.pdf` | 187,386 B | 出版排版与图文辅助参考 |
| `.cache/2410.22976/src/f1.eps` | 25,861 B | 扩散修正函数 |
| `.cache/2410.22976/src/f2.eps` | 26,298 B | V4641 Sgr |
| `.cache/2410.22976/src/f3.eps` | 26,633 B | SS 433 |
| `.cache/2410.22976/src/f4.eps` | 25,072 B | GRS 1915+105 |
| `.cache/2410.22976/src/f5.eps` | 24,766 B | MAXI J1820+070 |
| `.cache/2410.22976/src/f6.eps` | 25,203 B | Cygnus X-1 |

出版社卷期及页码已通过 [MNRAS Volume 541, Issue 3](https://academic.oup.com/mnras/issue/541/3) 交叉核对。

本次公式审计以本地 v2 LaTeX 为准。PDF 已核验文件身份和元数据，未进行逐页光栅化视觉审计。

### 2.2 SHA-256 provenance

```text
ms_v2.tex
cb489d842fd386fa1faf87b2022d2d641a48b34394e35ff62cc3e17d137e54c4

2410.22976.pdf
b4ba3af1fa8571ec37e0e496554229a984ee89a852117600dd2176cdb8bb2f09

f1.eps
ab21be5dc672778ee0b8a7b1da7e2ed5afcf03b2b7b5eed9ce72b22544f8ebba

f2.eps
551324e7f9c0107b8c767b35367421d25c49a300d1611e257522c91684bf9807

f3.eps
e4cdae7029a2b30816f68f590f9f3ec0f7a33f7873b551c48cde51a49b3e44c3

f4.eps
865f26cab946e24a56001dc126e1758281a0318dc8aedc76e462ef4ad0cd7746

f5.eps
63ce0d1b8213df8018f98e2196f08a52dfa8b1971652613b94bd801a0bc56b54

f6.eps
2c38de5d017887164fd6c18a66ae74af4462caf046032502b5f8530657a9f37e
```

### 2.3 Companion code and data

`ms_v2.tex` 第 472–473 行说明底层数据可向通讯作者合理申请。

正文没有提供公开伴随代码仓库、模型参数文件或作者实现的许可证，也没有提供直接可下载的数值模型表。

因此建议采用 clean-room reproduction：

1. 从公开公式独立实现 transport kernel。
2. 复用 AstroLab 已验证的 Kafexhiu pp toolkit。
3. 从公开 EPS 独立提取数值参考。
4. 明确记录所有未公开的模型选择。
5. 在公开发布数字化参考数据前核查再分发条件。

---

## 3. Scientific motivation and physical picture

### 3.1 研究问题

论文试图解释三个相互关联的观测特征。

- 微类星体附近存在尺度达到数十 pc 的 VHE/UHE gamma-ray 辐射。
- 不同微类星体表现出不同的 gamma-ray 谱斜率及谱弯曲。
- 部分源的 gamma-ray 谱明显比标准激波加速给出的 \(E^{-2}\) 谱更软。

Ohira 的基本假设是，观测到的谱差异可以来自粒子的传播和空间选择效应。

### 3.2 几何结构

```text
                    Galactic surroundings
                 r > R2, CRs continue diffusing

             ┌──────────────────────────────┐
             │                              │
             │    Dense target material     │
             │       R1 ≤ r ≤ R2            │
             │       pp → π⁰ → 2γ           │
             │                              │
             │     ┌──────────────────┐     │
             │     │ Injection shell  │     │
             │     │      r = R1      │     │
             │     │                  │     │
             │     │   Hot bubble     │     │
             │     │       MQ         │     │
             │     │                  │     │
             │     └──────────────────┘     │
             │                              │
             └──────────────────────────────┘
```

一维径向表示：

\[
\underbrace{0<r<R_1}_{\text{low-density bubble}}
\quad
\underbrace{r=R_1}_{\text{continuous CR injection}}
\quad
\underbrace{R_1<r<R_2}_{\text{gamma-ray emitting gas}}
\quad
\underbrace{r>R_2}_{\text{continued diffusion}}.
\]

必须保留以下区别。

| 物理量 | 论文模型 |
|---|---|
| 逃逸半径 | \(R_{\rm esc}=R_1\) |
| 注入几何 | 无限薄球壳 |
| 发射区内半径 | \(R_{\rm in}=R_1\) |
| 发射区外半径 | \(R_{\rm out}=R_2\) |
| 发射层厚度 | \(\Delta R=R_2-R_1\) |
| 偏移距离 | \(d_{\rm offset}=0\) |
| 气体分布 | 区域积分公式隐含发射区内均匀加权 |
| 传播空间 | 无限、均匀、三维 |
| \(R_1\) 边界 | 允许双向扩散 |
| \(R_2\) 边界 | 发射区域选择边界，粒子可以穿过 |

尤其重要的是，\(R_1\) 没有设置反射边界。注入粒子可以重新扩散进入低密度气泡。

这直接解释了低扩散长度极限下的 \(M\rightarrow 1/2\)。

---

## 4. Governing equations — complete source audit

以下保留 `ms_v2.tex` 原始公式编号。额外推导使用独立编号 A1–A10，避免与论文内容混淆。

### 4.1 Eq. (1) — Hot bubble radius

**源码位置**　`ms_v2.tex:142–156`

\[
\boxed{
R_1=
78\,{\rm pc}
\left(\frac{L}{10^{39}\,{\rm erg\,s^{-1}}}\right)^{1/5}
\left(\frac{n}{10\,{\rm cm^{-3}}}\right)^{-1/5}
\left(\frac{t_{\rm age}}{10^6\,{\rm yr}}\right)^{3/5}
}
\tag{1}
\]

其中：

- \(L\) 为喷流或风的机械功率。
- \(n\) 为周围介质数密度。
- \(t_{\rm age}\) 为系统物理年龄。
- \(R_1\) 为低密度气泡的特征半径。

这是经典能量驱动气泡标度，引用 Castor et al. (1975) 和 Weaver et al. (1977)。

论文还指出，如果微类星体累积注入的机械能低于形成黑洞的超新星爆炸能，则气泡可能主要来自超新星遗迹。

**复现注意事项**

Eq. (1) 用于物理动机。五源统一模型直接指定 \(R_1=30\) pc，没有逐源通过 Eq. (1) 反演 \(L\)、\(n\) 或 \(t_{\rm age}\)。

---

### 4.2 Effective escape time

**源码位置**　`ms_v2.tex:158–181`

论文区分三个时间尺度：

\[
t_{\rm age},\qquad
t_{\rm esc},\qquad
t_{\rm amp}.
\]

| 符号 | 含义 |
|---|---|
| \(t_{\rm age}\) | 系统形成以来的年龄 |
| \(t_{\rm esc}\) | CR 从加速区到达气泡边界所需的时间 |
| \(t_{\rm amp}\) | CR streaming instability 放大磁场扰动的时间 |
| \(t\) | 有效逃逸或有效强约束传播持续时间 |

论文考虑两种解释：

\[
t\simeq t_{\rm age}-t_{\rm esc},
\]

或

\[
t\simeq t_{\rm age}-t_{\rm amp}.
\]

固定半径近似可能成立的条件为

\[
t_{\rm age}-t_{\rm esc}\ll t_{\rm age},
\]

或者

\[
t_{\rm age}-t_{\rm amp}\ll t_{\rm age}.
\]

此外，当外部致密区域质量远大于被激波扫过的质量时，可以将 \(R_2\) 近似为固定云边界。

**重要限制**　论文没有独立求解 \(t_{\rm esc}\)、\(t_{\rm amp}\)、\(R_1(t)\) 或 \(D(t)\)。统一模型中的 \(10^5\)–\(10^7\) yr 应记录为有效传播时间。

---

### 4.3 Transport equation

作者没有单独写出完整 PDE，但 Eq. (2)–(5) 对应

\[
\boxed{
\frac{\partial f}{\partial t}
=
D_{\rm xx}(p)\nabla^2 f+q_{\rm s}(t,r,p)
}
\tag{A1}
\]

球对称形式为

\[
\frac{\partial f}{\partial t}
=
\frac{D_{\rm xx}(p)}{r^2}
\frac{\partial}{\partial r}
\left(
r^2\frac{\partial f}{\partial r}
\right)
+q_{\rm s}(t,r,p).
\]

初始及边界条件取

\[
f(0,r,p)=0,
\]

\[
f(t,r\rightarrow\infty,p)=0,
\]

并要求有限球壳源在 \(r=0\) 处正则。

物理假设：

- 均匀、各向同性空间扩散。
- \(D_{\rm xx}\) 仅依赖动量。
- 固定注入几何及气体几何。
- 忽略 advection。
- 忽略连续能量损失与灾变损失。
- 忽略动量扩散和再加速。
- 忽略粒子对磁场及背景介质的动态反馈。

这里 \(f\) 应理解为单位空间体积、单位标量动量的粒子数密度：

\[
f=\frac{dN}{dV\,dp}.
\]

其定义已经包含动量角度积分。不能再额外乘入 \(4\pi p^2\)。

---

### 4.4 Eq. (2) — Three-dimensional Green function

**源码位置**　`ms_v2.tex:183–186`

原始 LaTeX 中的指数为

\[
-\left(
\frac{|\mathbf r-\mathbf r'|^2}{R_{\rm d}}
\right)^2.
\]

这是明确的源码错误。

正确的三维热核应为

\[
\boxed{
G(\tau,|\mathbf r-\mathbf r'|,p)
=
\frac{1}{\pi^{3/2}R_{\rm d}^3}
\exp\left[
-\frac{|\mathbf r-\mathbf r'|^2}{R_{\rm d}^2}
\right]
}
\tag{2, corrected}
\]

其中

\[
\tau=t-t'>0.
\]

等价表达为

\[
G=
\frac{1}{(4\pi D_{\rm xx}\tau)^{3/2}}
\exp\left(
-\frac{|\mathbf r-\mathbf r'|^2}
{4D_{\rm xx}\tau}
\right).
\]

修正依据：

1. 指数必须无量纲。
2. Gaussian 必须满足热方程。
3. 全空间积分必须等于 1。
4. 修正后的公式可以严格导出作者 Eq. (5)。
5. 后续 Eq. (9) 的 erf 和 exponential 组合也要求该 Gaussian。

这项勘误应进入 `meta.yaml` 的 `caveats`，并通过守恒单元测试固化。

---

### 4.5 Eq. (3) — Diffusion length

**源码位置**　`ms_v2.tex:188–196`

\[
\boxed{
R_{\rm d}(\tau,p)
=
\sqrt{4D_{\rm xx}(p)\tau}
}
\tag{3}
\]

建议内部记作

\[
\ell(\tau,p)\equiv R_{\rm d}(\tau,p).
\]

必须区分三种常见长度尺度。

| 定义 | 长度 |
|---|---|
| Gaussian 核的指数尺度 | \(\sqrt{4D\tau}\) |
| 单个 Cartesian 分量的标准差 | \(\sqrt{2D\tau}\) |
| 三维均方根位移 | \(\sqrt{6D\tau}\) |

因此

\[
\langle |\mathbf r-\mathbf r'|^2\rangle
=
6D\tau
=
\frac32 R_{\rm d}^2.
\]

如果错误使用 \(\sqrt{2Dt}\) 替代论文传播长度，Bohm diffusion 的拐折能量会产生因子 2 的偏移。

---

### 4.6 Eq. (4) — Continuous thin-shell injection

**源码位置**　`ms_v2.tex:197–204`

\[
\boxed{
q_{\rm s}(t,r,p)
=
\frac{Q_{\rm esc}(p)}{4\pi r^2}
\delta(r-R_1)
}
\tag{4}
\]

\(Q_{\rm esc}(p)\) 为单位时间、单位动量逃逸的宇宙线数量。

归一化满足

\[
\int_0^\infty
4\pi r^2q_{\rm s}\,dr
=
Q_{\rm esc}(p).
\]

在 \(R_1>0\) 时也可以等价写成

\[
q_{\rm s}
=
\frac{Q_{\rm esc}(p)}{4\pi R_1^2}
\delta(r-R_1).
\]

通用注入谱可参数化为

\[
Q_{\rm esc}(p)
=
Q_0\left(\frac{p}{p_0}\right)^{-s_{\rm esc}}.
\]

论文统一模型取

\[
s_{\rm esc}=2.
\]

正文在高能区使用

\[
\frac{dN}{dE}\propto E^{-2},
\]

且没有显式指数截断。

若需要测试截断，应单独定义扩展模型

\[
Q_{\rm esc}(p)=
Q_0
\left(\frac{p}{p_0}\right)^{-s}
\exp\left[-\left(\frac{p}{p_{\max}}\right)^\beta\right].
\]

该扩展不能混入论文基线。

---

### 4.7 Eq. (5) — Exact continuous shell solution

**源码位置**　`ms_v2.tex:205–210`

\[
\boxed{
\begin{aligned}
f(t,r,p)
&=
\frac{Q_{\rm esc}(p)}
{4\pi^{3/2}R_1r}
\int_0^t
\frac{dt'}{R_{\rm d}(t-t',p)}
\\
&\quad\times
\left[
\exp\left(
-\frac{(r-R_1)^2}{R_{\rm d}^2}
\right)
-
\exp\left(
-\frac{(r+R_1)^2}{R_{\rm d}^2}
\right)
\right].
\end{aligned}
}
\tag{5}
\]

这里及后续式中，积分内部 \(R_{\rm d}=R_{\rm d}(t-t',p)\)。

#### 独立推导

设

\[
a=R_1,\qquad \mu=\cos\theta.
\]

在注入球壳上有

\[
|\mathbf r-\mathbf r'|^2
=
r^2+a^2-2ra\mu.
\]

各向同性归一化的瞬时球壳核为

\[
K_{\rm sh}(r,a,\ell)
=
\frac12\int_{-1}^{1}
\frac{
e^{-(r^2+a^2-2ra\mu)/\ell^2}
}{\pi^{3/2}\ell^3}
\,d\mu.
\]

完成角积分得到

\[
\boxed{
K_{\rm sh}
=
\frac{
e^{-(r-a)^2/\ell^2}
-
e^{-(r+a)^2/\ell^2}
}{
4\pi^{3/2}ar\ell
}
}
\tag{A2}
\]

于是

\[
f(t,r,p)=Q_{\rm esc}(p)
\int_0^tK_{\rm sh}(r,a,\sqrt{4D\tau})\,d\tau.
\]

原文 Eq. (5) 的 \(4\pi^{3/2}\) 系数正确。

---

### 4.8 Additional exact result — time-integrated shell kernel

这是本次调研独立导出的高价值解析表达，推荐作为 toolkit 的主要计算路径。

定义

\[
\mathcal H(x)
=
\frac{e^{-x^2}}{\sqrt{\pi}}
-x\,{\rm erfc}(x),
\qquad x\geq0.
\]

有

\[
\mathcal H'(x)=-{\rm erfc}(x),
\]

\[
\mathcal H(0)=\frac1{\sqrt{\pi}}.
\]

对于

\[
\ell=\sqrt{4Dt},
\]

时间积分满足

\[
\int_0^t
\frac{e^{-u^2/(4D\tau)}}{\sqrt{4D\tau}}
\,d\tau
=
\frac{2\sqrt{\pi}t}{\ell}
\mathcal H\left(\frac{|u|}{\ell}\right).
\]

因此

\[
\boxed{
f(t,r,p)
=
\frac{Q_{\rm esc}(p)t}
{2\pi ar\ell}
\left[
\mathcal H\left(\frac{|r-a|}{\ell}\right)
-
\mathcal H\left(\frac{r+a}{\ell}\right)
\right]
}
\tag{A3}
\]

这是对 Eq. (5) 的精确时间积分。

优点：

- 不需要时间网格。
- 消除 \(t'\rightarrow t\) 时的可积奇异性。
- 可以直接广播到半径和动量数组。
- 适合高精度区域积分以及多能段表面亮度计算。
- 可与 Eq. (9) 构成两条独立验证路径。

#### 中心极限

对于 \(r\rightarrow0\)，

\[
\boxed{
f(t,0,p)
=
\frac{Q_{\rm esc}(p)}
{4\pi Da}
{\rm erfc}\left(\frac{a}{\ell}\right)
}
\tag{A4}
\]

对于有限球壳，这一极限有限。

---

### 4.9 Eq. (6) — Locally planar approximation

**源码位置**　`ms_v2.tex:212–220`

当

\[
r\simeq R_1,\qquad
R_{\rm d}\ll R_1,
\]

并且

\[
|r-R_1|\ll R_{\rm d},
\]

可得

\[
\boxed{
f(t,r,p)
\simeq
\frac{Q_{\rm esc}(p)t}
{2\pi^{3/2}R_1R_{\rm d}r}
}
\tag{6}
\]

由于

\[
R_{\rm d}\propto \sqrt{Dt},
\]

该局部解具有

\[
f\propto Q_{\rm esc}\sqrt{\frac{t}{D}}
\]

的依赖关系。

这就是双拐折模型中 \(\delta/2\) 软化的物理来源。

**适用条件修正**　仅有 \(r\sim R_1\) 不足以令指数项接近 1。强渐近形式还需要径向偏离远小于扩散长度。

---

### 4.10 Eq. (7) — Continuous point-source approximation

**源码位置**　`ms_v2.tex:220–226`

\[
\boxed{
f(t,r,p)
\simeq
\frac{Q_{\rm esc}(p)t}
{\pi R_{\rm d}^2r}
{\rm erfc}\left(\frac r{R_{\rm d}}\right)
}
\tag{7}
\]

等价于

\[
f_{\rm point}(t,r,p)
=
\frac{Q_{\rm esc}(p)}
{4\pi Dr}
{\rm erfc}\left(\frac r{\sqrt{4Dt}}\right).
\]

对于 \(R_1\rightarrow0\) 和固定 \(r>0\)，Eq. (7) 是精确点源解。

长时间极限为

\[
\lim_{t\rightarrow\infty}
f_{\rm point}
=
\frac{Q_{\rm esc}(p)}{4\pi Dr}.
\]

精确球壳长时间极限则为

\[
\boxed{
f_{\rm sh,\infty}(r,p)=
\frac{Q_{\rm esc}(p)}
{4\pi D\max(r,R_1)}
}
\tag{A5}
\]

即

\[
f_{\rm sh,\infty}
=
\begin{cases}
\dfrac{Q_{\rm esc}}{4\pi DR_1}, &r<R_1,\\[6pt]
\dfrac{Q_{\rm esc}}{4\pi Dr}, &r\geq R_1.
\end{cases}
\]

这为球壳内外分段稳态单元测试提供了直接目标。

---

### 4.11 Eq. (8) — Region-integrated CR spectrum

**源码位置**　`ms_v2.tex:228–234`

\[
\boxed{
F(t,p)
=
\int_{R_1}^{R_2}4\pi r^2f(t,r,p)\,dr
=
Q_{\rm esc}(p)tM(t,p)
}
\tag{8}
\]

这里

\[
F(t,p)=\frac{dN_{\rm CR,em}}{dp}
\]

是整个发射层内的微分粒子总数。

无量纲函数

\[
M(t,p)
=
\frac{F(t,p)}{Q_{\rm esc}(p)t}
\]

代表注入粒子目前位于发射层中的比例。

必须满足

\[
0\leq M\leq1.
\]

若采用区域体积平均密度，

\[
\overline f(t,p)=
\frac{F(t,p)}{V_{\rm em}},
\]

其中

\[
V_{\rm em}
=
\frac{4\pi}{3}(R_2^3-R_1^3).
\]

对于 \(R_1=30\) pc、\(R_2=60\) pc，

\[
V_{\rm em}
=
252000\pi\,{\rm pc^3}
\simeq
7.917\times10^5\,{\rm pc^3}
\simeq
2.326\times10^{61}\,{\rm cm^3}.
\]

---

### 4.12 Eq. (9) — Exact spectral modification function

**源码位置**　`ms_v2.tex:236–249`

令

\[
a=R_1,\quad b=R_2,\quad
\ell_\tau=\sqrt{4D\tau}.
\]

原文完整表达式为

\[
\boxed{
\begin{aligned}
M(t,p)
=&\frac1{2t}\int_0^t d\tau
\Bigg[
\frac{\ell_\tau}{\sqrt{\pi}a}
\left\{
1-e^{-(b-a)^2/\ell_\tau^2}
\right.
\\
&\left.\qquad
+e^{-(b+a)^2/\ell_\tau^2}
-e^{-4a^2/\ell_\tau^2}
\right\}
\\
&+
{\rm erf}\left(\frac{b-a}{\ell_\tau}\right)
+
{\rm erf}\left(\frac{b+a}{\ell_\tau}\right)
\\
&-
{\rm erf}\left(\frac{2a}{\ell_\tau}\right)
\Bigg].
\end{aligned}
}
\tag{9}
\]

该式的所有正负号和系数与独立球壳积分一致。

#### 无量纲化

定义

\[
x=\frac{R_1}{R_{\rm d}(t,p)},
\qquad
\eta=\frac{R_2}{R_1}.
\]

令

\[
u=\sqrt{\frac{\tau}{t}},
\qquad
d\tau=2tu\,du.
\]

则

\[
\begin{aligned}
M(x,\eta)
=&\int_0^1u\,du
\Bigg[
\frac{u}{\sqrt{\pi}x}
\left\{
1-e^{-[(\eta-1)x/u]^2}
\right.
\\
&\left.
+e^{-[(\eta+1)x/u]^2}
-e^{-(2x/u)^2}
\right\}
\\
&+
{\rm erf}\left(\frac{(\eta-1)x}{u}\right)
+
{\rm erf}\left(\frac{(\eta+1)x}{u}\right)
-
{\rm erf}\left(\frac{2x}{u}\right)
\Bigg].
\end{aligned}
\]

这一形式非常适合独立数值验证。

#### 独立径向积分形式

从 Eq. (A3) 还可直接获得

\[
\boxed{
M=
\frac{2}{a\ell}
\int_a^b r
\left[
\mathcal H\left(\frac{r-a}{\ell}\right)
-
\mathcal H\left(\frac{r+a}{\ell}\right)
\right]dr
}
\tag{A6}
\]

本次试算已经验证，Eq. (9) 与 Eq. (A6) 在正常尺度范围内一致。

#### 可选的完全解析区域积分

定义两个原函数

\[
\mathcal A(z)
=
\frac14{\rm erf}(z)
+
\frac{ze^{-z^2}}{2\sqrt{\pi}}
-\frac{z^2}{2}{\rm erfc}(z),
\]

\[
\mathcal B(z)
=
\frac{(2z^2-1)e^{-z^2}}{6\sqrt{\pi}}
-\frac{z^3}{3}{\rm erfc}(z).
\]

满足

\[
\mathcal A'(z)=\mathcal H(z),
\qquad
\mathcal B'(z)=z\mathcal H(z).
\]

令

\[
z_-=\frac{b-a}{\ell},
\quad
z_+=\frac{b+a}{\ell},
\quad
z_0=\frac{2a}{\ell}.
\]

则有

\[
\boxed{
\begin{aligned}
M={}&
2\left[
\mathcal A(z_-)-\mathcal A(0)
+\mathcal A(z_+)-\mathcal A(z_0)
\right]\\
&+
\frac{2\ell}{a}
\left[
\mathcal B(z_-)-\mathcal B(0)
-\mathcal B(z_+)+\mathcal B(z_0)
\right].
\end{aligned}
}
\tag{A7}
\]

该闭式为本次额外推导，尚未在正式浮点实现中完成全域稳定性验证。

在 \(a/\ell\rightarrow0\) 时存在严重消减风险。建议先采用 Eq. (A6) 作为生产基线，再通过 V02 验证 Eq. (A7) 是否适合作为优化路径。

---

## 5. Asymptotic physics and spectral breaks

### 5.1 Eq. (10) — Small diffusion length

**源码位置**　`ms_v2.tex:253–259`

条件为

\[
R_{\rm d}\ll R_2-R_1\lesssim R_1.
\]

论文给出

\[
\boxed{
M\simeq\frac12
}
\tag{10}
\]

因此

\[
F(t,p)\simeq\frac12Q_{\rm esc}(p)t.
\]

原因是粒子从发射层内边界处注入，在局部平面近似下，约一半向外传播进入发射区，另一半向内传播。

通过保留 Eq. (9) 中的首个曲率修正，还能得到

\[
\boxed{
M=
\frac12+
\frac{\ell}{3\sqrt{\pi}R_1}
+\text{exponentially small terms}
}
\tag{A8}
\]

当 \(R_1=30\) pc、\(\ell=3\) pc 时，

\[
M\simeq0.51880631945,
\]

与精确数值积分一致。

这解释了 Fig. 1 的低能平台略高于 0.5，以及部分曲线在转折前的轻微上升。

---

### 5.2 Eq. (11) — Intermediate locally one-dimensional diffusion

**源码位置**　`ms_v2.tex:261–267`

在

\[
R_2-R_1\ll R_{\rm d}\ll R_1
\]

时，

\[
\boxed{
M\simeq
\frac{R_2^2-R_1^2}
{2R_1\sqrt{\pi Dt}}
}
\tag{11}
\]

等价于

\[
M\simeq
\frac{R_2^2-R_1^2}
{\sqrt{\pi}R_1R_{\rm d}}.
\]

因此

\[
F\propto Q_{\rm esc}t^{1/2}D^{-1/2}.
\]

如果

\[
Q_{\rm esc}\propto p^{-s_{\rm esc}},
\qquad D\propto p^\delta,
\]

则

\[
F\propto p^{-(s_{\rm esc}+\delta/2)}.
\]

该中间渐近区需要真正的尺度分离。

对论文的 \(30/40\) pc 和 \(30/50\) pc 配置，中间区分别仅跨越 3 倍和 1.5 倍扩散长度，因此实际斜率过渡应当平滑，不能要求存在宽阔且严格等于 \(-2.5\) 的平台。

---

### 5.3 Eq. (12) — Large diffusion length

**源码位置**　`ms_v2.tex:269–279`

\[
\boxed{
M\simeq
\frac{R_2^2-R_1^2}{2Dt}
}
\tag{12}
\]

等价于

\[
M\simeq
\frac{2(R_2^2-R_1^2)}{R_{\rm d}^2}.
\]

于是

\[
\boxed{
F_\infty(p)
=
\frac{Q_{\rm esc}(p)}{2D(p)}
(R_2^2-R_1^2)
}
\]

与时间无关。

高能光滑渐近斜率为

\[
F_\infty\propto p^{-(s_{\rm esc}+\delta)}.
\]

论文以 \(R_{\rm d}>R_1\) 表述转入三维传播的条件。要将 Eq. (12) 当作高精度数值近似，应要求

\[
R_{\rm d}\gg R_2.
\]

仅在拐折处使用 Eq. (12) 可能甚至导出 \(M>1\)。

例如 \(R_1=30\) pc、\(R_2=60\) pc、\(R_{\rm d}=60\) pc：

\[
M_{\rm asym}=1.5,
\qquad
M_{\rm exact}=0.47661015.
\]

这不意味着精确模型违反守恒，原因是渐近式在过渡区尚未成立。

---

### 5.4 Eq. (13) — Effectively point-like source

**源码位置**　`ms_v2.tex:281–292`

对于

\[
R_2/R_1\gg1,
\]

论文给出

\[
\boxed{
M\simeq
\begin{cases}
1,&R_{\rm d}<R_2,\\[4pt]
\dfrac{R_2^2-R_1^2}{2Dt},&R_{\rm d}>R_2.
\end{cases}
}
\tag{13}
\]

需要补充一个容易遗漏的条件。

对于有限 \(R_1\)，若

\[
R_{\rm d}\ll R_1,
\]

真实极限依然趋向 \(1/2\)。

因此点源平台 \(M\simeq1\) 对有限源要求

\[
R_1\ll R_{\rm d}\ll R_2.
\]

当严格取 \(R_1\rightarrow0\) 时，点源区域积分可以写成

\[
\boxed{
M_{\rm point}(x)=
{\rm erf}(x)
+
2x^2{\rm erfc}(x)
-
\frac{2x}{\sqrt{\pi}}e^{-x^2}
}
\tag{A9}
\]

其中

\[
x=\frac{R_2}{R_{\rm d}}.
\]

有

\[
M_{\rm point}\rightarrow1
\quad(x\rightarrow\infty),
\]

\[
M_{\rm point}\sim2x^2
\quad(x\rightarrow0).
\]

这表明 \(R_1\rightarrow0\) 与 \(R_{\rm d}\rightarrow0\) 两个极限不能任意交换。

---

### 5.5 Eq. (14) — Double-break spectrum

**源码位置**　`ms_v2.tex:295–304`

对于 \(R_2/R_1\sim1\)，

\[
\boxed{
\frac{d\ln F}{d\ln p}
\simeq
\begin{cases}
-s_{\rm esc},
&p<p_{2-1},\\[3pt]
-(s_{\rm esc}+\delta/2),
&p_{2-1}<p<p_1,\\[3pt]
-(s_{\rm esc}+\delta),
&p>p_1.
\end{cases}
}
\tag{14}
\]

两个特征动量分别满足

\[
R_{\rm d}(t,p_{2-1})=R_2-R_1,
\]

\[
R_{\rm d}(t,p_1)=R_1.
\]

统一模型 \(s_{\rm esc}=2,\delta=1\) 对应

\[
2\longrightarrow2.5\longrightarrow3.
\]

原文使用 \(\propto\) 连接对数导数和常数分段。数值实现应理解为渐近等式。

---

### 5.6 Eq. (15) — Single-break spectrum

**源码位置**　`ms_v2.tex:306–314`

\[
\boxed{
\frac{d\ln F}{d\ln p}
\simeq
\begin{cases}
-s_{\rm esc},&p<p_2,\\
-(s_{\rm esc}+\delta),&p>p_2.
\end{cases}
}
\tag{15}
\]

其中

\[
R_{\rm d}(t,p_2)=R_2.
\]

统一模型对应

\[
2\longrightarrow3.
\]

对于五源统一几何，

\[
R_2-R_1=R_1=30\,{\rm pc}.
\]

两个内部特征尺度恰好重合，不存在宽阔的中间渐近区。

论文将 \(R_2=60\) pc 作为主要单拐折尺度。这里 \(R_2/R_1=2\)，其数值并未真正达到 \(R_2/R_1\gg1\) 的严格点源极限。

生产计算必须保留完整 Eq. (9)。

---

### 5.7 Generalized break energies

一般扩散系数为

\[
D(p)=D_0\left(\frac{p}{p_0}\right)^\delta.
\]

对于任意特征长度 \(R\)，

\[
\boxed{
p_{\rm b}(R)
=
p_0\left(\frac{R^2}{4D_0t}\right)^{1/\delta}
}
\]

在超相对论极限下，

\[
\boxed{
E_{\rm b}(R)
\simeq
E_0\left(\frac{R^2}{4D_0t}\right)^{1/\delta}.
}
\]

三个特征能量分别为

\[
E_{\rm b1}=E_{\rm b}(R_2-R_1),
\]

\[
E_{\rm b2}=E_{\rm b}(R_1),
\]

\[
E_{\rm b,out}=E_{\rm b}(R_2).
\]

双拐折间距满足

\[
\boxed{
\frac{E_{\rm b2}}{E_{\rm b1}}
=
\left(\frac{R_1}{R_2-R_1}\right)^{2/\delta}
}
\]

这是完全独立于 \(D_0\) 和 \(t\) 的几何诊断量。

| 扩散律 | \(\delta\) | 中间区软化 | 高能区总软化 | \(E_{\rm b}\) 标度 |
|---|---:|---:|---:|---|
| Kolmogorov | \(1/3\) | \(1/6\) | \(1/3\) | \(R^6t^{-3}\) |
| Kraichnan | \(1/2\) | \(1/4\) | \(1/2\) | \(R^4t^{-2}\) |
| Bohm | \(1\) | \(1/2\) | \(1\) | \(R^2t^{-1}\) |

前两行是通用扩展诊断，论文图线只采用 Bohm diffusion。

---

## 6. Continuous versus impulsive injection

论文明确将中年 SNR 的瞬时逃逸与微类星体持续逃逸进行对照，但只求解后者。

### 6.1 Impulsive injection

设

\[
q_{\rm imp}(t,r,p)
=
\frac{N_0(p)}{4\pi R_1^2}
\delta(r-R_1)\delta(t).
\]

则

\[
f_{\rm imp}(t,r,p)
=
N_0(p)K_{\rm sh}(r,R_1,R_{\rm d}).
\]

区域比例为 Eq. (9) 方括号内表达式的二分之一，以当前传播长度直接求值，无需时间平均。

当

\[
R_{\rm d}\gg R_2,
\]

有

\[
f_{\rm imp}
\simeq
\frac{N_0}{\pi^{3/2}R_{\rm d}^3},
\]

所以

\[
F_{\rm imp}
\simeq
N_0
\frac{4(R_2^3-R_1^3)}
{3\sqrt{\pi}R_{\rm d}^3}.
\]

因此

\[
\boxed{
F_{\rm imp}\propto
p^{-(s_{\rm esc}+3\delta/2)}
}
\]

### 6.2 物理差异

| Regime | Continuous shell | Impulsive shell |
|---|---|---|
| \(\ell\ll\Delta R\ll R_1\) | \(F\sim Qt/2\) | \(F\sim N_0/2\) |
| \(\Delta R\ll\ell\ll R_1\) | \(\Delta s=\delta/2\) | \(\Delta s=\delta/2\) |
| \(\ell\gg R_2\) | \(\Delta s=\delta\) | \(\Delta s=3\delta/2\) |
| 高能时间依赖 | \(t^0\) | \(t^{-3/2}\) |
| 全空间粒子数 | \(Qt\) | \(N_0\) |

对于 Bohm diffusion 和 \(s=2\)，

\[
s_{\rm high,cont}=3,
\qquad
s_{\rm high,imp}=3.5.
\]

这组结果是极有价值的跨论文 transport 验证基准。

---

## 7. Bohm diffusion, units and physical benchmarks

### 7.1 Bohm diffusion coefficient

对于电荷 \(Ze\) 的粒子，在 Gaussian cgs 单位制下，

\[
r_{\rm L}=\frac{pc}{ZeB}.
\]

Bohm diffusion 为

\[
D_{\rm B}=\frac13vr_{\rm L}.
\]

超相对论质子满足

\[
\boxed{
D_{\rm B}
=
\frac{cE}{3eB}
}
\]

其中 \(E\simeq pc\)。

采用

\[
c=2.99792458\times10^{10}\ {\rm cm\,s^{-1}},
\]

\[
e=4.803204712570263\times10^{-10}\ {\rm statC},
\]

\[
B=10^{-5}\ {\rm G},
\]

得到

\[
\boxed{
D_{\rm B}(1\,{\rm PeV},10\,\mu{\rm G})
=
3.33333333333333\times10^{27}
\ {\rm cm^2\,s^{-1}}.
}
\]

相应的归一化为

\[
D_{\rm B}(E)
=
3.3333333333\times10^{24}
\left(\frac{E}{1\,{\rm TeV}}\right)
\left(\frac B{10\,\mu{\rm G}}\right)^{-1}
{\rm cm^2\,s^{-1}}.
\]

### 7.2 Unit conversion ledger

| 物理量 | 数值 |
|---|---:|
| \(1\ {\rm pc}\) | \(3.0856775814913673\times10^{18}\ {\rm cm}\) |
| \(1\ {\rm yr}\) | \(31\,557\,600\ {\rm s}\) |
| \(1\ {\rm kyr}\) | \(3.15576\times10^{10}\ {\rm s}\) |
| \(1\ {\rm GeV}\) | \(1.602176634\times10^{-3}\ {\rm erg}\) |
| \(1\ {\rm TeV}\) | \(1.602176634\ {\rm erg}\) |
| \(1\ {\rm PeV}\) | \(1.602176634\times10^3\ {\rm erg}\) |
| \(1\ {\rm TeV}\) | \(10^3\ {\rm GeV}\) |
| \(1\ {\rm PeV}\) | \(10^6\ {\rm GeV}\) |
| \(1\,\mu{\rm G}\) | \(10^{-6}\ {\rm G}\) |
| \(1\ {\rm mb}\) | \(10^{-27}\ {\rm cm^2}\) |

### 7.3 Eq. (16) — Bohm break energy

**源码位置**　`ms_v2.tex:328–338`

\[
\boxed{
cp_{\rm b}
=
0.2\ {\rm PeV}
\left(\frac{B}{10\,\mu{\rm G}}\right)
\left(\frac R{30\,{\rm pc}}\right)^2
\left(\frac t{10^5\,{\rm yr}}\right)^{-1}
}
\tag{16}
\]

独立推导为

\[
cp_{\rm b}
=
\frac{3eBR^2}{4ct}.
\]

使用上述常数得到

\[
cp_{\rm b}
=
0.20365772880130076\ {\rm PeV}
\]

对应 \(R=30\) pc、\(B=10\,\mu{\rm G}\)、\(t=10^5\) yr。

论文的 0.2 PeV 是合理的近似。

### 7.4 Fig. 1 特征能量

单位为 TeV，取 \(t=10^5\) yr。

| \(R_1\) | \(R_2\) | \(\Delta R\) | \(cp_{2-1}\) | \(cp_1\) | \(cp_2\) |
|---:|---:|---:|---:|---:|---:|
| 30 pc | 40 pc | 10 pc | 22.629 | 203.658 | 362.058 |
| 30 pc | 50 pc | 20 pc | 90.515 | 203.658 | 565.716 |
| 30 pc | 60 pc | 30 pc | 203.658 | 203.658 | 814.631 |

对于 \(t=10^7\) yr，以上能量全部除以 100。

这些是由扩散长度条件定义的特征尺度。连续曲线的最大曲率位置未必严格等于这些数值。

### 7.5 Eq. (17) — Diffusion coefficient required by the hard spectra

**源码位置**　`ms_v2.tex:417–426`

由

\[
\frac{R_1}{R_{\rm d}}
=
\frac{R_1}{\sqrt{4Dt}}
\]

反演得到

\[
\boxed{
D_{\rm xx}
=
2.7\times10^{27}
\left(\frac{R_1}{30\,{\rm pc}}\right)^2
\left(\frac t{10^5\,{\rm yr}}\right)^{-1}
\left(\frac{R_1/R_{\rm d}}{0.5}\right)^{-2}
{\rm cm^2\,s^{-1}}
}
\tag{17}
\]

论文指出，在 \(cp=1\) PeV 处，

\[
R_1/R_{\rm d}\sim0.5
\]

适用于 V4641 Sgr，

\[
R_1/R_{\rm d}\sim0.15
\]

适用于 SS 433。

独立数值核查：

| Case | \(D\,[{\rm cm^2\,s^{-1}}]\) |
|---|---:|
| Eq. (17) 精确常数，V4641 Sgr | \(2.7154363840\times10^{27}\) |
| Eq. (17) 精确常数，SS 433 | \(3.0171515378\times10^{27}\) |
| 标准 Bohm，\(10\,\mu{\rm G}\) | \(3.3333333333\times10^{27}\) |

采用精确 Bohm diffusion 时，

| \(t\) | \(R_{\rm d}(1\,{\rm PeV})\) | \(R_1/R_{\rm d}\) |
|---:|---:|---:|
| \(10^5\) yr | 66.4769073 pc | 0.45128453 |
| \(10^6\) yr | 210.218 pc | 0.14271 |
| \(10^7\) yr | 664.769073 pc | 0.04512845 |

三个扩散系数处在相同物理量级，但并非数值完全一致。

### 7.6 Additional physical scale

\[
r_{\rm L}(1\,{\rm PeV},10\,\mu{\rm G})
\simeq0.1081\ {\rm pc}.
\]

与论文讨论中的约 \(0.1\) pc 一致。

扩散近似要求散射平均自由程远小于相关空间尺度。由于 Bohm 极限下 \(\lambda\sim r_{\rm L}\)，在超过数十至数百 PeV 的质子积分尾部，应开始监测扩散近似是否仍然成立。

---

## 8. Five-microquasar unified model

### 8.1 论文实际采用的参数

**源码位置**　`ms_v2.tex:389–411`

论文没有 `table` 或 `tabular` 数据表环境。以下为依据源代码正文重建的统一参数表。

| Parameter | Adopted value |
|---|---|
| Injection | Continuous |
| Source geometry | Thin spherical shell |
| Injection index | \(s_{\rm esc}=2\) |
| Diffusion | Bohm |
| Diffusion index | \(\delta=1\) |
| Magnetic field | \(10\,\mu{\rm G}\) |
| Escape radius | \(R_1=30\) pc |
| Emission outer radius | \(R_2=60\) pc |
| Emission thickness | 30 pc |
| Injection high-energy cutoff | 无显式截断 |
| Low-energy propagation cutoff | 未考虑 |
| Gamma-ray mechanism | Hadronic pp interactions |
| Radiation implementation | Naima |
| Cross-section prescription | Kafexhiu et al. (2014) |
| Flux normalization | 逐源调整 |
| Statistical fitting | 未进行正式逐源最优拟合 |

### 8.2 逐源时间及拐折

作者采用

\[
E_{\gamma,{\rm b}}\simeq0.1cp_{\rm b}.
\]

这用于估算 characteristic break energy，完整谱计算使用 pp 辐射核。

| Figure | Source | \(t\) [yr] | \(cp_2\) [TeV] | 论文 \(E_{\gamma,\rm b}\) [TeV] | 精确常数估算 [TeV] |
|---|---|---:|---:|---:|---:|
| 2 | V4641 Sgr | \(10^5\) | 814.631 | 80 | 81.463 |
| 3 | SS 433 | \(10^6\) | 81.463 | 8 | 8.146 |
| 4 | GRS 1915+105 | \(10^7\) | 8.146 | 0.8 | 0.815 |
| 5 | MAXI J1820+070 | \(10^7\) | 8.146 | 0.8 | 0.815 |
| 6 | Cygnus X-1 | \(10^7\) | 8.146 | 0.8 | 0.815 |

### 8.3 参数退化

论文 Eq. (9) 仅依赖两个无量纲组合：

\[
\frac{R_1}{\sqrt{4Dt}},
\qquad
\frac{R_2}{R_1}.
\]

因此变换

\[
R_1\rightarrow\lambda R_1,
\qquad
R_2\rightarrow\lambda R_2,
\]

\[
Dt\rightarrow\lambda^2Dt
\]

保持整个 \(M(p)\) 不变。

在 Bohm diffusion 下，

\[
D\propto B^{-1},
\]

所以谱形约束的是

\[
\frac{BR_1^2}{t}
\]

以及半径比。

统一模型中五个系统的时间差异是一种物理解释。单靠文章中的 SED 无法独立测定它们的真实年龄、磁场或半径。

---

## 9. Observational data and external measurements

### 9.1 数据来源

论文引言第 121 行引用了三组主要观测工作。

| Observatory | Reference | 用途 |
|---|---|---|
| HAWC | [Abeysekara et al. 2018, Nature 562, 82–85](https://www.nature.com/articles/s41586-018-0565-5) | SS 433 jets |
| HAWC | [HAWC Collaboration 2024, Nature 634, 557](https://www.nature.com/articles/s41586-024-07995-9) | V4641 Sgr |
| LHAASO | [LHAASO Collaboration, arXiv:2410.08988v1](https://arxiv.org/pdf/2410.08988v1) | 五个微类星体统一观测 |

Cygnus X-1 的 HAWC 上限可以与 [HAWC Search for High-Mass Microquasars, arXiv:2101.08945](https://arxiv.org/pdf/2101.08945) 的四个准微分能段对应。Ohira 本地正文没有为这组上限提供独立明确的引文，建议将其记录为根据能段及图形匹配识别的来源。

### 9.2 LHAASO 原始观测参数

以下来自 [LHAASO 2024, Table 1](https://arxiv.org/pdf/2410.08988v1#page=2)，属于外部观测资料。

| Source | Distance [kpc] | LHAASO source | Significance | Photon index \(\Gamma\) | Energy [TeV] | Extension |
|---|---:|---|---:|---:|---:|---:|
| SS 433 East | \(4.6\pm1.3\) | J1913+0457 | \(9.7\sigma\) | \(2.78\pm0.19\) | 25–100 | 两源间隔 \(0.70^\circ\) |
| SS 433 West | 同上 | J1910+0509 | \(8.6\sigma\) | \(2.92\pm0.21\) | 25–100 | 同上 |
| SS 433 central | 同上 | J1911+0513 | \(9.8\sigma\) | \(4.03\pm0.29\) | 100–400 | \(0.32^\circ\) |
| V4641 Sgr | \(6.2\pm0.7\) | J1819−2541 | \(8.1\sigma\) | \(2.67\pm0.27\) | 40–1000 | \(0.36^\circ\) |
| GRS 1915+105 | \(9.4\pm0.6\) | J1914+1049 | \(6.1\sigma\) | \(3.07\pm0.15\) | 25–400 | \(0.33^\circ\) |
| MAXI J1820+070 | \(2.96\pm0.33\) | J1821+0726 | \(5.9\sigma\) | \(3.19\pm0.29\) | 25–400 | \(<0.28^\circ\) |
| Cygnus X-1 | \(2.2\pm0.2\) | J1957+3517 | \(4.0\sigma\) | \(4.07\pm0.35\) | 25–100 | \(<0.22^\circ\) |

SS 433 两个低能分量的联合显著性为 \(12.9\sigma\)。

角尺度定义需要分别处理：

- SS 433 双叶的 \(0.70^\circ\) 是两个点状分量的间隔。
- SS 433 central、V4641 Sgr 和 GRS 1915+105 采用二维 Gaussian 的 \(r_{39}\)。
- MAXI J1820+070 和 Cygnus X-1 给出单侧 95% 源尺寸上限。

### 9.3 LHAASO flux normalization

LHAASO Table 1 还给出了 100 TeV 处的 Crab Unit 通量。

该表定义近似为

\[
1\ {\rm Crab\ Unit}
\simeq10^{-12}\ {\rm erg\,cm^{-2}\,s^{-1}}.
\]

| Source | Flux at 100 TeV [Crab Unit] |
|---|---:|
| SS 433 East | 0.10 |
| SS 433 West | 0.082 |
| SS 433 central | 0.32 |
| V4641 Sgr | 3.9 |
| GRS 1915+105 | 0.17 |
| MAXI J1820+070 | 0.13 |
| Cygnus X-1 | \(<0.01\) |

这些数据来源于观测论文的特定谱拟合及能段定义，应与 Ohira EPS 中的 individual SED points 分开保留。

### 9.4 Spatial information

| Source | RA [deg] | Dec [deg] | 与系统的角偏移 |
|---|---:|---:|---|
| SS 433 central | \(287.89\pm0.11\) | \(5.22\pm0.12\) | \(0.25^\circ\) north |
| SS 433 East | \(288.25\pm0.03\) | \(4.95\pm0.03\) | East lobe |
| SS 433 West | \(287.55\pm0.04\) | \(5.15\pm0.03\) | West lobe |
| V4641 Sgr | \(274.82\pm0.09\) | \(-25.68\pm0.11\) | \(0.18^\circ\) |
| GRS 1915+105 | \(288.63\pm0.06\) | \(10.83\pm0.06\) | \(0.21^\circ\) southwest |
| MAXI J1820+070 | \(275.20\pm0.06\) | \(7.43\pm0.06\) | \(0.27^\circ\) northeast |
| Cygnus X-1 | \(299.48\pm0.14\) | \(35.37\pm0.06\) | \(0.19^\circ\) |

来源为 [LHAASO 2024, pp. 6–7](https://arxiv.org/pdf/2410.08988v1#page=6)。

这些偏移说明，在后续物理建模中，非均匀靶气体、偏移云和喷流终止区可能十分重要。Ohira 当前模型没有拟合这些偏移量。

### 9.5 SS 433 特别注意事项

LHAASO 对 SS 433 发现明显能量依赖的形态变化。

- 1–25 TeV 主要表现为两个 jet-associated components。
- 25–100 TeV 仍以双叶结构为主。
- 100 TeV 以上出现中心扩展分量。
- 中心分量与大质量原子气体云存在空间关联。

LHAASO 还讨论了 leptonic emission 与高能 hadronic component 的组合解释。

因此，Ohira Fig. 3 单一强子模型与总 SED 的宽泛一致性，不能单独证明 SS 433 的整个 TeV 波段均来自同一强子粒子群。

---

## 10. Gamma-ray production and existing toolkit coupling

### 10.1 作者实际采用的辐射模型

**源码位置**　`ms_v2.tex:389–392`

论文明确说明：

- CR 区域谱通过 Eq. (3)、(8)、(9) 计算。
- Gamma-ray production 使用 Naima。
- pp 截面来自 Kafexhiu et al. (2014)。

相关来源：

- [Kafexhiu et al. 2014, PRD 90, 123014](https://arxiv.org/abs/1406.7369)
- [Naima radiation implementation](https://naima.readthedocs.io/en/latest/_modules/naima/radiative.html)

**结论**　`astrolab.hadronic_pp` 和 `astrolab.hadronic_radiation` 可以直接承担论文的完整 pp 辐射复现。

Kelner et al. (2006) 和简单 \(\delta\)-approximation 均未被指定为这篇文章的生产计算方案。

### 10.2 Momentum-to-energy conversion

transport 自然输出

\[
F_p(p)=\frac{dN}{dp}.
\]

现有 pp 截面要求质子动能

\[
T_p=E_{p,\rm tot}-m_pc^2.
\]

在 \(c=1\) 的 GeV 单位下，

\[
p=\sqrt{T_p(T_p+2m_p)},
\]

\[
\beta_p=\frac{p}{T_p+m_p},
\]

\[
\frac{dp}{dT_p}=\frac1{\beta_p}.
\]

因此

\[
\boxed{
F_T(T_p)=
\frac{F_p[p(T_p)]}{\beta_p}.
}
\]

对应仓库接口：

- `cr_kinematics.momentum_per_nucleon_from_kinetic`
- `cr_kinematics.beta_from_momentum`
- `cr_kinematics.convert_density_dp_to_de`

对于质子取 \(A=1\)。

需要明确记录论文没有交代 \(E^{-2}\) 在 Naima 中具体使用 kinetic energy、total energy 还是由 \(p^{-2}\) 转换。

在本次 TeV–PeV 试算中，采用精确的 \(p^{-2}\rightarrow dN/dT_p\) Jacobian。

### 10.3 Volumetric emissivity

对于质子密度

\[
n_p(T_p,r)=\frac{dN}{dV\,dT_p},
\]

gamma-ray emissivity 为

\[
\boxed{
q_\gamma(E_\gamma,r)
=
n_{\rm H}(r)c
\int_{T_{\rm min}}^{T_{\rm max}}
\beta_p
n_p(T_p,r)
\epsilon_{\rm nuc}(T_p)
\frac{d\sigma_\gamma(T_p,E_\gamma)}{dE_\gamma}
\,dT_p
}
\]

其中：

- \(E_\gamma,T_p\) 使用 GeV。
- \(d\sigma_\gamma/dE_\gamma\) 在 toolkit 内使用 \({\rm mb\,GeV^{-1}}\)。
- 截面需要通过 \(10^{-27}\) 转换为 \({\rm cm^2\,GeV^{-1}}\)。
- \(\epsilon_{\rm nuc}\) 为可选核增强因子。

输出单位：

\[
[q_\gamma]={\rm cm^{-3}\,s^{-1}\,GeV^{-1}}.
\]

### 10.4 Integrated gamma-ray luminosity

对于均匀发射层气体，

\[
\boxed{
\frac{d\dot N_\gamma}{dE_\gamma}
=
n_{\rm H}c
\int
\beta_p F_T(T_p)
\epsilon_{\rm nuc}
\frac{d\sigma_\gamma}{dE_\gamma}
\,dT_p
}
\]

远场各向同性辐射通量为

\[
\frac{d\Phi_\gamma}{dE_\gamma}
=
\frac{1}{4\pi d_{\rm src}^2}
\frac{d\dot N_\gamma}{dE_\gamma}.
\]

相应 SED：

\[
\boxed{
{\rm SED}(E_\gamma)
=
1.602176634\times10^{-3}
E_{\gamma,\rm GeV}^2
\frac{d\Phi_\gamma}{dE_{\gamma,\rm GeV}}
}
\]

输出为

\[
{\rm erg\,cm^{-2}\,s^{-1}}.
\]

若使用现有 `gamma_emissivity_from_density`，应先计算

\[
\overline n_p(T_p)=\frac{F_T(T_p)}{V_{\rm em}},
\]

再乘回 \(V_{\rm em}\) 得到 luminosity。

必须避免将区域总数直接解释成物理体积密度，或者对已经积分的总粒子数重复乘以体积。

### 10.5 Existing API audit

| Module | API | 使用方式 |
|---|---|---|
| `cr_kinematics` | `momentum_per_nucleon_from_kinetic` | \(T_p\rightarrow p\) |
| `cr_kinematics` | `beta_from_momentum` | 精确速度 |
| `cr_kinematics` | `convert_density_dp_to_de` | 动量谱 Jacobian |
| `hadronic_pp` | `pp_gamma_differential_cross_section` | 完整 Kafexhiu 截面 |
| `hadronic_pp` | `pp_gamma_energy_bounds` | 运动学支撑区间 |
| `hadronic_pp` | `pp_inelastic_cross_section` | pp 有效域与损失诊断 |
| `hadronic_radiation` | `gamma_emissivity_from_density` | 首选体积发射率接口 |
| `hadronic_radiation` | `gamma_emissivity_from_momentum_intensity` | 独立 Jacobian 路径 |
| `hadronic_radiation` | `piecewise_log_quadrature_nodes` | 分段高精度辐射积分 |
| `hadronic_radiation` | `min_proton_kinetic_energy_for_gamma` | 精确最低质子能量 |
| `nuclear_enhancement` | `nuclear_enhancement_factor` | 可选核增强敏感性 |
| `two_body_decay` | 已通过 hadronic 模块使用 | 无须重新实现 |
| `cr_transport` | `solve_thin_disk_density` 等 | 保留银河盘求解用途，不直接套用在球壳传播上 |

### 10.6 Critical default-parameter trap

现有仓库的默认值包括

```python
model="geant4"
tp_max_gev=1.0e5
```

这套默认配置无法覆盖 Ohira 的 1–1000 TeV gamma-ray 能段。

原因：

1. \(10^5\) GeV 仅为 100 TeV 质子。
2. 100 TeV 以上 gamma-ray 谱将失去运动学支撑。
3. 现有 `hadronic_pp` 明确限制 Geant4 原生适用区间至 \(10^5\) GeV。

建议显式选择

```python
model="pythia8"
```

并单独记录 \(T_{p,\max}\)。

本次只读试算采用

\[
T_{p,\max}=10^7,\ 10^8,\ 10^9\ {\rm GeV}
\]

进行敏感性检查。

较高上限用于诊断尾部截断效应。Kafexhiu et al. (2014) 给出的主要物理标定范围到约 1 PeV 质子，超出该范围的结果必须标识为外推。

### 10.7 Naima settings and unresolved choices

当前可访问的 [Naima `PionDecay` 源码文档](https://naima.readthedocs.io/en/latest/_modules/naima/radiative.html) 显示以下默认选择：

| Parameter | 文档中的当前默认值 |
|---|---|
| High-energy interaction model | Pythia8 |
| Nuclear enhancement | True |
| Lookup table | True |
| Maximum proton energy | 10 PeV |
| Energy samples per decade | 100 |

上述设置可作为兼容性对照候选。论文没有说明所使用的 Naima 版本、具体参数覆盖、质子上限和核增强配置。

现有 AstroLab `.conda` 环境未发现 Naima。复现可以直接依赖现有 toolkit，无需增加新包。

建议定义两条公开配置：

| Configuration | 用途 |
|---|---|
| Pure-pp physical baseline | 独立 Kafexhiu Pythia8，\(\epsilon_{\rm nuc}=1\) |
| Naima-compatible sensitivity | Pythia8、核增强及 10 PeV 上限，核查与论文图线的兼容性 |

除非获得作者配置，两条路径都不能标注为已确认的原始实现。

### 10.8 Normalization degeneracy

论文调整每个源的 gamma-ray 通量归一化。

对于固定谱形，

\[
\Phi_\gamma
\propto
\frac{Q_0\,n_{\rm H}}{d_{\rm src}^2}.
\]

时间和空间积分还通过 \(tM\) 进入实际表达式。

没有独立的 \(n_{\rm H}\)、距离及 CR luminosity，无法从论文图线唯一恢复 \(Q_0\)。

特别是对于无截断的 \(E^{-2}\) 注入，

\[
L_{\rm CR}
=
\int_{E_{\min}}^{E_{\max}}
EQ(E)\,dE
\propto
\ln\frac{E_{\max}}{E_{\min}}.
\]

假如不指定有限积分边界，就无法定义有限的总 CR 功率。

这项物理限制必须进入方法卡。

---

## 11. Exact numerical benchmarks from Stage 1

### 11.1 Computational environment

本地只读试算使用以下现有环境。

| Component | Version |
|---|---|
| Python | 3.12.16 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Interpreter | `./.conda/bin/python -B` |
| Arithmetic | float64 |
| Random sampling | None |
| GPU | None |

已确认 SciPy 存在以下上游函数：

```text
scipy.special.erf
scipy.special.erfc
scipy.special.erfcx
scipy.special.roots_legendre
scipy.integrate.quad
scipy.integrate.quad_vec
```

本次实际使用的 toolkit 文件 SHA-256 前缀：

| File | SHA-256 prefix |
|---|---|
| `cr_kinematics.py` | `78605cb6bf6b415f` |
| `cr_transport.py` | `7d1cde41caaf8e46` |
| `hadronic_radiation.py` | `85ee758c7e636053` |
| `hadronic_pp.py` | `5edb3516bde5f939` |
| `nuclear_enhancement.py` | `37b87b9047a31199` |

### 11.2 Exact modification function

本次独立计算采用

\[
R_1=30\ {\rm pc}
\]

并使用 Eq. (9) 的 \(u=\sqrt{\tau/t}\) 变换及自适应积分。

| \(R_{\rm d}\) [pc] | \(M_{30,40}\) | \(M_{30,50}\) | \(M_{30,60}\) |
|---:|---:|---:|---:|
| 0.3 | 0.501880632 | 0.501880632 | 0.501880632 |
| 3 | 0.518806198 | 0.518806319 | 0.518806319 |
| 10 | 0.522398818 | 0.562026097 | 0.562685725 |
| 30 | 0.319871939 | 0.520521618 | 0.623535061 |
| 60 | 0.172688402 | 0.335768124 | 0.476610150 |
| 66.4769073 | 0.153133680 | 0.303297255 | 0.438890252 |
| 600 | 0.003631688 | 0.008207968 | 0.013687555 |
| 664.769073 | 0.002978830 | 0.006740281 | 0.011253931 |
| 3000 | 0.000153494 | 0.000350095 | 0.000589470 |

这些数值适合成为 independent regression fixtures。

应从数学表达式独立重算，不能在生产实现中硬编码。

### 11.3 全空间守恒

连续球壳理论要求

\[
\boxed{
\int_0^\infty4\pi r^2f(t,r,p)\,dr
=
Q_{\rm esc}(p)t.
}
\]

这是严格恒等式，直接来自归一化热核及源项：

\[
\begin{aligned}
\int f\,d^3r
&=
\int_0^t dt'\int d^3r'\,
q_{\rm s}(t',r',p)
\int d^3r\,G\\
&=
\int_0^tQ_{\rm esc}(p)\,dt'\\
&=
Q_{\rm esc}(p)t.
\end{aligned}
\]

本次以 Eq. (A3) 进行独立的径向全空间积分，在球壳位置分段，并在距注入球壳 12 个传播长度处截断数值尾部。

| \(R_{\rm d}\) [pc] | \(\int4\pi r^2f\,dr/(Qt)\) |
|---:|---:|
| 0.3 | 0.999999999999986 |
| 3 | 1.0000000000000002 |
| 10 | 1.0000000000000000 |
| 30 | 1.0000000000000000 |
| 60 | 1.0000000000000000 |
| 66.4769073 | 1.0000000000000002 |
| 600 | 0.9999999999999997 |
| 3000 | 1.000000000000004 |

最大绝对误差约为

\[
1.4\times10^{-14}.
\]

该检查支持 Eq. (2) 修正及 Eq. (5) 系数。

### 11.4 球壳与实心球独立对照

均匀实心球注入可以由薄球壳核进行径向混合：

\[
q_{\rm ball}
=
\frac{3Q}{4\pi a^3}\Theta(a-r),
\]

\[
f_{\rm ball}
=
\int_0^a
\frac{3a'^2}{a^3}
f_{\rm sh}(r;a')\,da'.
\]

保持发射区为 \(30\leq r\leq60\) pc，实心球半径取 30 pc。

| \(R_{\rm d}\) [pc] | Thin shell | Uniform solid ball |
|---:|---:|---:|
| 10 | 0.562685725 | 0.185973334 |
| 30 | 0.623535061 | 0.470676636 |
| 60 | 0.476610150 | 0.454915871 |
| 600 | 0.013687555 | 0.013687120 |

薄球壳与实心球在低扩散长度明显不同；在长时间外部稳态极限汇合。

实心球的短时间外逸比例满足

\[
M_{\rm ball}\sim\frac{\ell}{a\sqrt{\pi}}
\qquad(\ell\ll a,\ \ell\ll\Delta R).
\]

因此

\[
M_{\rm ball}\rightarrow0,
\]

薄球壳则满足

\[
M_{\rm shell}\rightarrow\frac12.
\]

这是 V07 最有辨识力的检查之一。

---

## 12. EPS vector audit and independent L2 reference extraction

### 12.1 六幅图的结构

所有 EPS 文件均为

```text
%!PS-Adobe-2.0 EPSF-2.0
%%Creator: gnuplot 6.0 patchlevel 1
%%BoundingBox: 50 50 410 302
```

绘图区采用

```text
50 50 translate
0.050 0.050 scale
```

主要 PostScript 命令：

| Token | 含义 |
|---|---|
| `M` | Absolute moveto |
| `L` | Absolute lineto |
| `R` | Relative moveto |
| `V` | Relative lineto |
| `N` | New path followed by moveto |
| `Circle` | 圆形观测符号 |
| `Box` | 方形观测符号 |
| `CircleF` | 白色填充底层等用途 |
| `LC0` | Red |
| `LC2` | Blue |
| `LT2` | 虚线样式 |
| `% Begin plot` | 可独立识别的绘图对象起始 |
| `% End plot` | 绘图对象结束 |

**数字化可行性极高。** 无需从 PDF 截图进行人工像素点击。

建议使用只解析合法数值绘图命令的文本读取器，不执行任意 PostScript 内容。

### 12.2 Plot coordinates

所有图的绘图区边界实际为

\[
x_{\min}=1210,\qquad x_{\max}=6803,
\]

\[
y_{\min}=704,\qquad y_{\max}=4819.
\]

因此

\[
\Delta x=5593,\qquad\Delta y=4115.
\]

#### Figure 1

横轴为 CR energy，范围 \(1\)–\(10^4\) TeV。

纵轴为 \(M(t,p)\)，范围 \(10^{-2}\)–1。

精确绘图坐标反变换为

\[
\boxed{
E_{\rm CR,TeV}
=
10^{4(x-1210)/5593}
}
\]

\[
\boxed{
M=
10^{-2+2(y-704)/4115}
}
\]

#### Figures 2–6

横轴为 gamma-ray energy，范围 1–1000 TeV。

纵轴为 Energy flux，范围约

\[
3\times10^{-15}
\text{ 至 }
3\times10^{-11}
\ {\rm erg\,cm^{-2}\,s^{-1}}.
\]

反变换为

\[
\boxed{
E_{\gamma,\rm TeV}
=
10^{3(x-1210)/5593}
}
\]

\[
\boxed{
S_\gamma=
3\times10^{-15}
10^{4(y-704)/4115}
}
\]

原图 \(10^{-14},10^{-13},10^{-12},10^{-11}\) 四个纵向主刻度分别位于

\[
y=1242,\ 2271,\ 3299,\ 4328,
\]

可以作为轴标定验证。

每个 gnuplot 整数坐标对应的 SED 对数分辨率为

\[
\frac4{4115}=9.72\times10^{-4}\ {\rm dex}.
\]

因此 EPS 数字化误差通常远低于百分之一。模型残差达到数个百分点时，不应简单归因于数字化精度。

### 12.3 Figure-by-figure inventory

| Fig. | Target | Plot blocks | 模型顶点 | 数据结构 |
|---|---|---:|---:|---|
| 1 | \(M(t,p)\) | 6 | 75 / 75 / 75 / 47 / 54 / 58 | 六条理论曲线 |
| 2 | V4641 Sgr | 4 | 39 | LHAASO、HAWC、上限、模型 |
| 3 | SS 433 | 4 | 39 | LHAASO、上限、HAWC、模型 |
| 4 | GRS 1915+105 | 3 | 39 | LHAASO、上限、模型 |
| 5 | MAXI J1820+070 | 3 | 39 | LHAASO、上限、模型 |
| 6 | Cygnus X-1 | 5 | 38 | LHAASO、两组上限、HAWC 图例、模型 |

共识别：

- Fig. 1 理论顶点 384 个。
- Fig. 2–6 模型顶点 194 个。
- 独立观测中心点 37 个。
- 上限箭头 12 个。

EPS 中图例符号必须排除。

Fig. 3 在约 502 TeV 位置同时存在红色圆点和上限箭头，应记录为一个上限。

Fig. 6 的 HAWC 方框只有图例；真实 HAWC 数据以四个上限箭头表示。

另外，`f2.eps` 内部的 `%%Title` 为 `f3.eps`。应以 `ms_v2.tex` 的 `\includegraphics` 关系和图注确定文件身份。

---

## 13. Digitized observational reference ledger

以下是本次从 EPS 坐标直接提取的近似值，可作为 Stage 2 数字化结果的人工交叉核验。

统一采用

\[
S_{12}
=
\frac{E_\gamma^2d\Phi_\gamma/dE_\gamma}
{10^{-12}\ {\rm erg\,cm^{-2}\,s^{-1}}}.
\]

区间列表示 EPS 误差棒的上下端点。论文未在图注中说明所有误差棒的统计定义，因此应保留其几何数值，不自行赋予统一置信水平。

### 13.1 Figure 2 — V4641 Sgr

| Instrument | \(E_\gamma\) [TeV] | \(S_{12}\) | 图示区间 / 上限 |
|---|---:|---:|---:|
| HAWC | 10.27 | — | \(<3.879\) |
| HAWC | 21.286 | 2.119 | 1.076–3.164 |
| HAWC | 37.153 | 2.735 | 2.036–3.437 |
| LHAASO | 50.096 | 10.667 | 1.968–19.303 |
| HAWC | 66.389 | 2.529 | 1.960–3.101 |
| LHAASO | 79.508 | 2.529 | 0.847–4.242 |
| HAWC | 126.188 | 3.012 | 2.365–3.692 |
| LHAASO | 126.344 | 2.138 | 1.316–2.965 |
| LHAASO | 199.781 | 1.824 | 1.200–2.435 |
| HAWC | 219.985 | 0.887 | 0.473–1.287 |
| LHAASO | 317.075 | 1.452 | 0.905–2.110 |
| LHAASO | 501.993 | 0.955 | 0.540–1.653 |
| LHAASO | 796.719 | 0.310 | 0.112–0.885 |

### 13.2 Figure 3 — SS 433

| Instrument | \(E_\gamma\) [TeV] | \(S_{12}\) | 图示区间 / 上限 |
|---|---:|---:|---:|
| LHAASO | 1.617 | 1.7444 | 1.0058–2.4568 |
| LHAASO | 2.750 | 1.2386 | 0.9618–1.5116 |
| LHAASO | 4.305 | 1.0637 | 0.8638–1.2609 |
| LHAASO | 6.536 | 0.6244 | 0.4892–0.7271 |
| LHAASO | 12.331 | 0.5267 | 0.4202–0.6357 |
| HAWC | 20.011 | 0.2878 | 0.0640–0.5244 |
| LHAASO | 24.263 | 0.4689 | 0.3808–0.5558 |
| LHAASO | 31.486 | 0.5082 | 0.3946–0.6428 |
| LHAASO | 49.849 | 0.3608 | 0.2878–0.4404 |
| LHAASO | 79.410 | 0.2044 | 0.1645–0.2494 |
| LHAASO | 125.722 | 0.2281 | 0.1886–0.2859 |
| LHAASO | 199.288 | 0.0532 | 0.0234–0.0899 |
| LHAASO | 315.513 | 0.0524 | 0.0236–0.0909 |
| LHAASO | 501.993 | — | \(<0.0612\) |

### 13.3 Figure 4 — GRS 1915+105

| \(E_\gamma\) [TeV] | \(S_{12}\) | 图示区间 / 上限 |
|---:|---:|---:|
| 31.642 | 0.42871 | 0.36084–0.49585 |
| 50.158 | 0.25279 | 0.21040–0.29699 |
| 79.410 | 0.19325 | 0.16193–0.22502 |
| 125.877 | 0.11549 | 0.09089–0.14221 |
| 199.534 | 0.05023 | 0.03076–0.07202 |
| 316.293 | 0.04333 | 0.02279–0.06856 |
| 526.11 | — | \(<0.03997\) |
| 837.07 | — | \(<0.04989\) |

全部来自 LHAASO 图层。

### 13.4 Figure 5 — MAXI J1820+070

| \(E_\gamma\) [TeV] | \(S_{12}\) | 图示区间 / 上限 |
|---:|---:|---:|
| 31.564 | 0.09028 | 0.05102–0.12974 |
| 50.158 | 0.05384 | 0.03342–0.07565 |
| 83.23 | — | \(<0.04256\) |
| 126.344 | 0.02745 | 0.01712–0.03962 |
| 200.028 | 0.02180 | 0.01251–0.03372 |
| 331.90 | — | \(<0.00816\) |

全部来自 LHAASO 图层。

### 13.5 Figure 6 — Cygnus X-1

| Instrument | \(E_\gamma\) [TeV] | \(S_{12}\) | 图示区间 / 上限 |
|---|---:|---:|---:|
| HAWC | 1.80 | — | \(<1.92061\) |
| HAWC | 5.60 | — | \(<0.68289\) |
| HAWC | 17.80 | — | \(<0.28527\) |
| LHAASO | 20.01 | — | \(<0.11705\) |
| LHAASO | 31.564 | 0.07719 | 0.05432–0.10098 |
| LHAASO | 50.096 | 0.05505 | 0.04097–0.07027 |
| HAWC | 56.19 | — | \(<0.17395\) |
| LHAASO | 79.41 | — | \(<0.02180\) |

HAWC 的四个能量位置与其 [2021 Table 2](https://arxiv.org/pdf/2101.08945#page=4) 中的 1.8、5.6、17.8、56.2 TeV 一致。

该 HAWC 工作还指出，Cygnus X-1 最高能段的统计量有限，拟合收敛存在困难。上限不应作为普通 Gaussian flux detection 处理。

---

## 14. Independent comparison with the published model curves

### 14.1 Figure 1 — Spectral modification function

图线对应关系来自 `ms_v2.tex:319–338`。

| EPS block | Color | Style | \(R_2\) [pc] | \(t\) [yr] |
|---|---|---|---:|---:|
| 1 | Black | Solid | 40 | \(10^5\) |
| 2 | Red | Solid | 50 | \(10^5\) |
| 3 | Blue | Solid | 60 | \(10^5\) |
| 4 | Black | Dashed | 40 | \(10^7\) |
| 5 | Red | Dashed | 50 | \(10^7\) |
| 6 | Blue | Dashed | 60 | \(10^7\) |

本次采用精确 Bohm 常数、Eq. (A6) 及 48 点径向 Gauss–Legendre 积分。

直接定义

\[
\Delta_i=\log_{10}
\frac{M_{\rm calc}(E_i)}{M_{\rm EPS}(E_i)}.
\]

没有调整归一化。

| \(R_2\) [pc] | \(t\) [yr] | Vertices | RMS [dex] | Mean [dex] | Max absolute [dex] |
|---:|---:|---:|---:|---:|---:|
| 40 | \(10^5\) | 75 | 0.01851 | −0.01329 | 0.03451 |
| 50 | \(10^5\) | 75 | 0.01680 | −0.01002 | 0.03553 |
| 60 | \(10^5\) | 75 | 0.01536 | −0.00793 | 0.03506 |
| 40 | \(10^7\) | 47 | 0.02677 | −0.02556 | 0.03444 |
| 50 | \(10^7\) | 54 | 0.02682 | −0.02432 | 0.03615 |
| 60 | \(10^7\) | 58 | 0.02663 | −0.02290 | 0.03678 |

整体趋势、曲率、时间移动和高能软化均可恢复。

但存在明确的系统偏差，最高约为 8%–9%。

#### 高能端诊断

对于 \(t=10^5\) yr、\(E_{\rm CR}=10^4\) TeV：

| \(R_2\) [pc] | EPS | 精确标准 Bohm | \(0.91D_{\rm B}\) 敏感性试算 |
|---:|---:|---:|---:|
| 40 | 0.0278741 | 0.0257840 | 0.0280319 |
| 50 | 0.0616992 | 0.0568520 | 0.0616837 |
| 60 | 0.1000560 | 0.0923242 | 0.0999517 |

该诊断表明，使用接近 \(3.0\times10^{27}\ {\rm cm^2\,s^{-1}}\) 的 1 PeV 扩散归一化可能解释相当一部分差异。

但作者没有公布确切的数值常数，因此不能将这一诊断值登记为作者的真实参数。

建议同时展示：

- 标准物理常数 Bohm baseline。
- 明确标注的 rounded-coefficient sensitivity。
- 两者与 EPS 的 residual。

### 14.2 Figures 2–6 — Digitized model flux anchors

根据模型折线在 log-log 空间内插得到以下近似值。

单位为 \({\rm erg\,cm^{-2}\,s^{-1}}\)。

| Source | 1 TeV | 10 TeV | 100 TeV |
|---|---:|---:|---:|
| V4641 Sgr | \(2.1625\times10^{-12}\) | \(2.4844\times10^{-12}\) | \(1.8030\times10^{-12}\) |
| SS 433 | \(8.0771\times10^{-13}\) | \(5.8948\times10^{-13}\) | \(1.7184\times10^{-13}\) |
| GRS 1915+105 | \(3.2282\times10^{-12}\) | \(9.5122\times10^{-13}\) | \(1.4291\times10^{-13}\) |
| MAXI J1820+070 | \(5.9574\times10^{-13}\) | \(1.7515\times10^{-13}\) | \(2.6350\times10^{-14}\) |
| Cygnus X-1 | \(5.1049\times10^{-13}\) | \(1.5008\times10^{-13}\) | \(2.2579\times10^{-14}\) |

后三个源的归一化不同，谱形几乎完全一致，符合论文共享 \(10^7\) yr 传播时间的设定。

### 14.3 Actual pp convolution benchmark

本次已运行仓库既有 API，试算配置：

```text
Interaction model       pythia8
Cross-section boundary  prd
Injection spectrum      dN/dp ∝ p^-2
Kinematic Jacobian      exact
R1                      30 pc
R2                      60 pc
B                       10 μG
Diffusion               standard Bohm
Nuclear enhancement     disabled
Hydrogen density        1 cm^-3, shape normalization only
Radial quadrature       48-point Gauss–Legendre
Proton quadrature       48 and 96 nodes per segment
Upper bound             10^7, 10^8, 10^9 GeV
```

计算目标是谱形。

定义每个源单独的常数偏移

\[
a=
\frac1N
\sum_i
\left[
\log_{10}S_{\rm EPS}(E_i)
-
\log_{10}S_{\rm calc}(E_i)
\right],
\]

然后计算

\[
\Delta_i=
\log_{10}S_{\rm calc}(E_i)+a
-
\log_{10}S_{\rm EPS}(E_i).
\]

该做法只消除作者未公开的整体归一化，不改变曲率和谱斜率。

| Source | RMS, \(10^7\) GeV | RMS, \(10^8\) GeV | RMS, \(10^9\) GeV | Max abs., \(10^8\) GeV |
|---|---:|---:|---:|---:|
| V4641 Sgr | 0.03368 | 0.00953 | 0.01076 | 0.04214 |
| SS 433 | 0.02652 | 0.01218 | 0.01307 | 0.04549 |
| GRS 1915+105 | 0.00586 | 0.02923 | 0.03032 | 0.10674 |
| MAXI J1820+070 | 0.00534 | 0.02851 | 0.02954 | 0.09835 |
| Cygnus X-1 | 0.00458 | 0.02373 | 0.02451 | 0.08434 |

全部残差单位为 dex。

#### 主要判断

1. 现有 toolkit 能够直接恢复论文中的主要谱形。
2. 不同传播时间的高能尾部对质子上限具有明显不同的响应。
3. V4641 Sgr 和 SS 433 更接近本次 \(10^8\) GeV 积分上限试算。
4. 另外三个源更接近 \(10^7\) GeV 试算。
5. 目前没有单一已确认的辐射配置能在整个能段逐点完全重合。

不能为了缩小残差而逐源偷偷修改 \(T_{p,\max}\)。

正式复现应固定共同的辐射设定，并报告上限、核增强、扩散常数及其他缺失设置的敏感性。

### 14.4 Numerical convergence

在 \(T_{p,\max}=10^8\) GeV 的上述试算中，将 proton Gauss–Legendre 节点从 48 加倍到 96，五组谱的最大相对变化小于

\[
10^{-14}.
\]

这一结果说明在本次 smooth high-energy convolution 中，固定积分区间内的质子求积误差很小。

它不能证明物理积分上限已经收敛，也不能证明截面外推准确。

### 14.5 High-energy extrapolation ledger

独立采用 Pythia8 高能解析表达式及相同球壳谱，比较质子 \(T_p\leq1\) PeV 与 \(T_p\leq100\) PeV 的积分。

对于 V4641 Sgr 的 \(t=10^5\) yr 设置：

| \(E_\gamma\) [TeV] | 来自 \(T_p>1\) PeV 的估计比例 |
|---:|---:|
| 1 | 0.93% |
| 10 | 6.52% |
| 100 | 43.65% |
| 1000 | 100% |

这是指定截面外推下的诊断值。

1 PeV gamma-ray 的 pp 生产必然需要超过 1 PeV 的母质子，因此最高能图线无法完全停留在 Kafexhiu 原始标定范围内。

方法卡和 `meta.yaml` 都应明确记录这一限制。

---

## 15. Surface brightness and gamma-ray morphology

### 15.1 原论文覆盖范围

原文 Fig. 1–6 没有展示径向表面亮度、二维 gamma-ray sky map 或 PSF 卷积。

扩展的 morphology calculation 可以作为 L4 守恒与物理一致性验证，并可直接检验统一几何的局限。

### 15.2 Exact line-of-sight projection

设 \(b\) 为 impact parameter，\(z\) 为视线坐标。

\[
r=\sqrt{b^2+z^2}.
\]

对于各向同性 emissivity，

\[
\boxed{
I_\gamma(E_\gamma,b)
=
\frac1{4\pi}
\int_{\rm LOS}
q_\gamma(E_\gamma,\sqrt{b^2+z^2})\,dz
}
\tag{A10}
\]

若靶气体只存在于 \(R_1\leq r\leq R_2\)，定义

\[
z_2=\sqrt{R_2^2-b^2},
\]

\[
z_1=\sqrt{\max(R_1^2-b^2,0)}.
\]

则对于 \(b<R_2\)，

\[
I_\gamma(E_\gamma,b)
=
\frac{2}{4\pi}
\int_{z_1}^{z_2}
q_\gamma(E_\gamma,\sqrt{b^2+z^2})\,dz.
\]

对于 \(b\geq R_2\)，

\[
I_\gamma=0.
\]

等价 Abel projection 为

\[
I_\gamma(E_\gamma,b)
=
\frac1{2\pi}
\int_{\max(b,R_1)}^{R_2}
\frac{q_\gamma(E_\gamma,r)r}
{\sqrt{r^2-b^2}}\,dr.
\]

数值实现优先使用 \(z\) 积分，避免 Abel 积分下端的显式根号奇异性。

### 15.3 Uniform-shell analytic target

如果 \(q_\gamma=q_0\) 为常数，

\[
\boxed{
I_\gamma(b)=
\frac{q_0}{2\pi}
\left[
\sqrt{R_2^2-b^2}
-
\sqrt{\max(R_1^2-b^2,0)}
\right].
}
\]

其 limb-to-centre ratio 为

\[
\frac{I(R_1)}{I(0)}
=
\sqrt{\frac{R_2+R_1}{R_2-R_1}}.
\]

论文几何给出

\[
\frac{I(30\,{\rm pc})}{I(0)}
=
\sqrt3
=
1.73205080757.
\]

这适合作为不依赖 transport 或 pp kernel 的纯几何测试。

### 15.4 Steady shell analytic target

稳态均匀气体下

\[
q_\gamma(r)\propto\frac1r.
\]

对应视线积分满足

\[
I(b)
\propto
{\rm arcosh}\left(\frac{R_2}{b}\right)
-
\Theta(R_1-b)
{\rm arcosh}\left(\frac{R_1}{b}\right).
\]

因此

\[
\frac{I(R_1)}{I(0)}
=
\frac{{\rm arcosh}(R_2/R_1)}
{\ln(R_2/R_1)}.
\]

当 \(R_2/R_1=2\) 时，

\[
\boxed{
\frac{I(R_1)}{I(0)}
\simeq1.89997.
}
\]

这是扩散稳态与投影组合的独立检验。

### 15.5 Full pp projection benchmark

本次独立数值投影使用：

- \(R_1=30\) pc。
- \(R_2=60\) pc。
- \(t=10^5\) yr。
- \(B=10\,\mu{\rm G}\)。
- 均匀靶气体。
- Pythia8 高能 pp 核。
- 质子上限 100 PeV。
- 无核增强。
- 无 PSF 和光子吸收。

| \(E_\gamma\) [TeV] | \(I(30\,{\rm pc})/I(0)\) | \(R_{39}\) [pc] |
|---:|---:|---:|
| 1 | 4.06674 | 26.515 |
| 10 | 2.72362 | 29.268 |
| 100 | 2.15641 | 31.663 |
| 1000 | 1.96632 | 33.032 |

随能量增加，粒子能够更充分填充外部发射层，limb brightening 减弱，投影包含半径增加。

投影守恒要求

\[
\boxed{
2\pi\int_0^{R_2}b\,db
\int_{\rm LOS}q_\gamma\,dz
=
4\pi\int_{R_1}^{R_2}r^2q_\gamma\,dr.
}
\]

本次初始投影试算错误地将 \(z\) 直接作为径向坐标，未通过通量闭合。改为

\[
r=\sqrt{b^2+z^2}
\]

后，以独立数值积分复核，32–64 点求积的最大相对闭合误差小于

\[
3\times10^{-13}.
\]

以上形态数值来自独立解析核试算。正式 V10 仍须使用仓库内的完整生产接口重新验证。

### 15.6 Morphological tension with observations

对 \(t=10^7\) yr、\(E_\gamma=50\) TeV 的三个老源，独立计算得到

\[
R_{39}\simeq33.36\ {\rm pc}.
\]

通过小角度近似

\[
\theta_{39}\simeq\frac{R_{39}}{d_{\rm src}},
\]

得到：

| Source | \(d_{\rm src}\) [kpc] | Predicted \(R_{39}\) | LHAASO angular constraint |
|---|---:|---:|---:|
| GRS 1915+105 | 9.4 | \(0.203^\circ\) | \(0.33^\circ\) |
| MAXI J1820+070 | 2.96 | \(0.646^\circ\) | \(<0.28^\circ\) |
| Cygnus X-1 | 2.2 | \(0.869^\circ\) | \(<0.22^\circ\) |

在均匀球层扩展假设下，后两个源的预测包含半径约为公开尺寸上限的 2.3 倍和 4.0 倍。

这是一个重要物理张力。

需要注意：

- 计算的是指定能量的 intrinsic spherical profile。
- 观测采用仪器响应、有限能段和拟合模板。
- 原始形态可能并非二维 Gaussian。
- 非均匀气体可以显著改变投影。
- 源中心与观测 peak 可能存在偏移。

目前不能据此给出统计排除显著性。后续若要开展 L5 分析，应先进行 instrument response forward modelling。

---

## 16. Source-level errata and physical assumption audit

| ID | Severity | Source location | Finding | Required treatment |
|---|---|---|---|---|
| E01 | Critical | L184 | Eq. (2) 指数出现距离四次方 | 修正为标准 Gaussian，验证归一化 |
| E02 | High | L181–204 | \(f\) 的相空间定义没有完整写明 | 明确采用 \(dN/(dV\,dp)\) |
| E03 | High | L212–226 | 两个密度渐近式的覆盖条件写得过宽 | 精确核为主，渐近式只用于验证 |
| E04 | High | L254–278 | 转折条件与渐近条件混合 | 对数值验证使用充分尺度分离 |
| E05 | High | L281–292 | 有限球壳的低扩散极限仍为 \(1/2\) | 区分 point-source 极限次序 |
| E06 | Medium | L266、289 | `\label{eq:am2}` 重复定义 | 文档引用原式编号 11 和 13 |
| E07 | Low | L298、309 | 用 \(\propto\) 表述分段对数导数 | 解释为渐近相等 |
| E08 | High | L328–338 | Fig. 1 标准 Bohm 复现有系统偏差 | 保留原始常数和 sensitivity 对照 |
| E09 | High | L337、405 | \(R_2/R_1=2\) 未达到严格点源极限 | 统一模型使用完整有限壳解 |
| E10 | Low | L352 | HAWC 拼写为 `HWAC` | 统一修正仪器名称 |
| E11 | Low | L390、458 | LHAASO 拼写为 `LAHHSO`、`LHASSO` | 统一修正 |
| E12 | High | L389 | Naima 配置及质子积分上限缺失 | 建立明确配置和敏感性表 |
| E13 | High | L391–392 | 通量逐源调整，缺少唯一绝对归一化 | 独立记录 shape 和 normalization |
| E14 | High | L398–402 | 统一参数存在 \(Dt/R^2\) 退化 | 禁止将传播时间解释成唯一年龄测量 |
| E15 | High | L409–411 | 无显式 cutoff 的 \(E^{-2}\) 不能定义有限总能量 | 能量预算需要有限上下界 |
| E16 | High | L418–426 | Eq. (17) 与精确 Bohm 数值只有近似一致 | 分别记录反演值及理论值 |
| E17 | Medium | L431、446 | `microquars`、`hot bobble` 等排版错误 | 无数值影响 |
| E18 | High | L472–473 | 缺少公开数值模型与完整参数文件 | EPS 作为独立 citable reference |

### 16.1 Physical loss consistency

原模型采用无损扩散，同时计算 pp 辐射。

对于指定气体密度，必须评估

\[
t_{pp}^{-1}
\simeq
n_{\rm H}\kappa_{pp}\sigma_{\rm inel}c.
\]

例如取示意值

\[
\kappa_{pp}=0.5,\qquad
\sigma_{\rm inel}=50\,{\rm mb},
\]

则

\[
t_{pp}
\simeq
4.2\times10^7
\left(\frac{n_{\rm H}}{1\,{\rm cm^{-3}}}\right)^{-1}
{\rm yr}.
\]

在 \(n_{\rm H}=10\,{\rm cm^{-3}}\) 时，对应约 \(4.2\) Myr。

实际损失应由粒子在靶气体中的累计驻留时间判断。对于老源和致密云，这一点可能很重要。

论文没有给出用来判定损失自洽性的逐源气体密度。复现应采用 optically thin/test-particle 假设，并报告其限制。

### 16.2 Low-energy cutoff

**源码位置**　`ms_v2.tex:340–342`

如果发射区内半径大于逃逸半径，

\[
R_{\rm in}>R_{\rm esc},
\]

则低能粒子可能无法在有限时间内到达靶气体。

特征条件为

\[
R_{\rm d}(p)\lesssim R_{\rm in}-R_{\rm esc}.
\]

由 Gaussian 核可见，信号受到类似

\[
\exp\left[
-\frac{(R_{\rm in}-R_{\rm esc})^2}{4Dt}
\right]
\]

的强烈抑制。

这与论文的共边界几何不同，属于自然的后续扩展。

---

## 17. Recommended orthogonal toolkit architecture

### 17.1 总体建议

建议新增一个核心 transport 模块：

```text
astrolab/cr_diffusion_3d.py
```

复用现有高能辐射、核增强和运动学模块。

对于表面亮度，优先考虑一个极小且独立的球对称投影 primitive。当前不建议直接引入包含 gamma-ray、气体、仪器响应及源模型的综合 `gamma_halo_morphology.py`。

### 17.2 Module responsibilities

```text
astrolab/
├── cr_kinematics.py            existing
├── cr_composition.py           existing
├── cr_transport.py             existing, Galactic thin disk
├── cr_diffusion_3d.py          NEW, homogeneous 3D diffusion
├── hadronic_pp.py              existing
├── nuclear_enhancement.py      existing
├── hadronic_radiation.py       existing
├── two_body_decay.py           existing
└── spherical_projection.py     optional, generic geometry
```

依赖方向建议为：

```text
                  cr_kinematics
                        │
                        ▼
                 cr_diffusion_3d
                        │
               proton distributions
                        │
                        ▼
hadronic_pp ──► hadronic_radiation ◄── nuclear_enhancement
                        │
                  emissivity qγ
                        │
                        ▼
              spherical_projection
                        │
                   Iγ(E,b), R39
```

实际组装由 reproduction driver 完成，避免 transport 模块直接 import 特定辐射模型。

### 17.3 Proposed `cr_diffusion_3d.py`

以下为 Stage 2 接口候选，尚未实施。

| Candidate API | Responsibility |
|---|---|
| `diffusion_length_cm` | \(\sqrt{4Dt}\) |
| `bohm_diffusion_coefficient` | \(vr_{\rm L}/3\)，显式带电量及磁场单位 |
| `point_green_density` | 三维 Gaussian 点源核 |
| `shell_green_density` | 瞬时球壳核 Eq. (A2) |
| `continuous_point_density` | 连续点源 erfc 解 |
| `continuous_shell_density` | 连续球壳闭式 Eq. (A3) |
| `shell_region_fraction` | 给定传播长度的瞬时区域占比 |
| `continuous_shell_region_fraction` | 连续注入发射区比例 |
| `diffusion_break_momentum` | 单一长度 \(R\) 对应的 \(p_b\) |
| `uniform_ball_region_fraction` | 实心球混合，可作为有独立测试的扩展 |

推荐 public boundary 采用：

- 宇宙线动量 `p_gev_c`。
- 长度 `radius_cm`，明确支持内部无量纲形式。
- 时间 `time_s`。
- 扩散系数 `diffusion_cm2_s`。
- 磁场 `magnetic_field_g`。
- 无量纲区域比例 \(M\)。
- normalized kernel 返回 \({\rm cm^{-3}}\)。

注入谱和归一化最好由调用者提供，使 Green kernel 不依赖具体加速模型。

### 17.4 为什么不直接扩展 `cr_transport.py`

当前 `cr_transport.py` 提供：

- `thin_disk_escape_rate`
- `axisymmetric_source_transform`
- `reacceleration_source_term`
- `solve_thin_disk_density`

其自然职责是银河盘稳态轴对称传播，包括有限 halo、thin-disk source 和 reacceleration 等。

Ohira 求解的是无限三维空间、局部有限源、有限时间的 Green function 问题。

二者共享输运方程、运动学和谱转换方法，但边界条件、基函数以及数值结构不同。独立的 `cr_diffusion_3d.py` 更容易维护和验证。

### 17.5 Projection module decision

建议优先级如下。

| 方案 | 判断 |
|---|---|
| 把所有投影功能塞进 `cr_diffusion_3d.py` | 仅当接口完全针对该核且极少量时可接受 |
| 新增 `gamma_halo_morphology.py` | 当前范围过大，容易和 radiation/PSF 重叠 |
| 新增 `spherical_projection.py` | 推荐作为独立的小型数学 primitive |
| 暂时保留 paper-specific morphology plotting | 可用于纯展示，通用 Abel 积分不宜长期困在 driver |

若实现 `spherical_projection.py`，候选接口仅需：

- `project_spherical_emissivity`
- `projected_enclosed_fraction`
- `projected_containment_radius`

该模块可以复用于：

- Hadronic CR halos。
- SNR shells。
- Pulsar wind nebulae。
- Stellar wind bubbles。
- Thermal gas emission。
- Spherically symmetric dark-matter emissivities。

无需知道输入 emissivity 的辐射过程，也无需知道具体微类星体。

### 17.6 保留在 reproduction driver 的内容

```text
reproductions/2025_microquasar_cr_diffusion_halo/
├── meta.yaml
├── plan.md
├── main.py
├── figures.py
├── verify.py
├── reference/
│   ├── fig1_modification.csv
│   ├── fig2_v4641_model.csv
│   ├── fig3_ss433_model.csv
│   ├── fig4_grs1915_model.csv
│   ├── fig5_maxij1820_model.csv
│   ├── fig6_cygx1_model.csv
│   └── observed_sed.csv
└── outputs/
```

该结构为规划建议，`plan.md` 的最终跟踪方式遵循仓库当前工作流及检查器约束。

`main.py` 负责：

- 五源共同参数。
- Fig. 1 六组配置。
- 三个有效传播时间。
- 单幂律注入。
- Transport 与 pp radiation 的组装。
- 数值积分上限敏感性。
- 输出物理数组。

`figures.py` 负责：

- EPS-derived paper reference overlay。
- `"This work"` 与论文预测对照。
- LHAASO/HAWC 数据和上限。
- Residual panels。
- 可选 morphology 扩展图。

`verify.py` 负责：

- 守恒、解析极限与收敛。
- 数值实现交叉验证。
- 模型 EPS quantitative residual。
- 独立单位与适用域审计。

**严格保持 `main.py` 不读取 `reference/` 和 `outputs/`。**

### 17.7 Reference data schema

建议理论曲线使用：

```text
figure
curve_id
energy_tev
value
source_radius_pc
outer_radius_pc
time_yr
line_style
eps_block
is_boundary_clipped
```

观测文件使用：

```text
source
instrument
energy_tev
sed_erg_cm2_s
sed_lower_erg_cm2_s
sed_upper_erg_cm2_s
is_upper_limit
confidence_level
eps_figure
eps_block
provenance_note
```

论文没有明确的置信水平时，保留缺失标记和来源说明。

Fig. 5 和 Fig. 6 的模型曲线分别在约 929.72 TeV 和 808.62 TeV 触及绘图区下边界。数字化时应标记为 clipped endpoint，不得解释成真实物理 cutoff。

---

## 18. Numerical stability and performance

### 18.1 Small radius cancellation

瞬时球壳核的差值可写为

\[
e^{-(r-a)^2/\ell^2}
-
e^{-(r+a)^2/\ell^2}
=
e^{-(r-a)^2/\ell^2}
\left[
1-e^{-4ra/\ell^2}
\right].
\]

使用

\[
-\operatorname{expm1}(-4ra/\ell^2)
\]

可减少小 \(ra/\ell^2\) 下的相消误差。

### 18.2 Large-argument stability

\[
\mathcal H(z)
=
e^{-z^2}
\left[
\frac1{\sqrt{\pi}}
-z\,{\rm erfcx}(z)
\right].
\]

大 \(z\) 时，方括号内部存在两个接近数字的相减。

可以使用渐近展开

\[
\mathcal H(z)
\sim
\frac{e^{-z^2}}{2\sqrt{\pi}z^2}
\left[
1-\frac{3}{2z^2}
+\frac{15}{4z^4}
-\cdots
\right].
\]

切换阈值需要由独立高精度或误差测试确定，避免任意硬编码。

### 18.3 Under-resolved injection layer

对于

\[
\ell\ll R_2-R_1,
\]

径向积分的贡献集中在 \(R_1\) 附近的薄层。

本次试算发现，固定 48 节点的整体径向求积在 \(\ell=0.3\) pc 时得到

\[
M_{48}=0.50188028219,
\]

而独立 Eq. (9) 给出

\[
M_{\rm ref}=0.50188063195.
\]

绝对偏差约为

\[
3.50\times10^{-7}.
\]

正式结果建议使用：

- 无量纲径向坐标 \((r-R_1)/\ell\)。
- 在注入层附近自适应分段。
- 或直接使用经过稳定性验证的解析区域积分。

### 18.4 Large diffusion length

对于

\[
\ell\gg R_2,
\]

Eq. (9) 中的 erf 与指数项存在低阶消减。

不建议直接将出现的负占比裁剪到零。应采用：

- Eq. (A6) 作为稳定对照。
- 小参数解析展开。
- 明确的误差控制。
- 守恒及非负性检查。

### 18.5 Recommended scales

原文没有公布数值采样网格、Naima energy mesh 或时间积分步数。

以下为建议复现尺度。

| Parameter | `test` | `default` | Optional `paper` |
|---|---:|---:|---:|
| CR energy samples | 128 | 512 | 2048 |
| Gamma-ray energy samples | 48 | 192 | 512 |
| Radial quadrature nodes | 32 | 64 | 128 |
| Time verification nodes | 48 | 128 | 256 |
| Proton quadrature per segment | 32 | 64 | 128 |
| Impact parameter samples | 48 | 160 | 400 |
| Morphology photon energies | 3 | 6 | 12 |
| Source configurations | 5 | 5 | 5 |
| Fig. 1 curves | 6 | 6 | 6 |

对于同一年龄的三个老源，底层 transport 和归一化前的 gamma-ray 谱只需计算一次。

本次 CPU 试算完成五源、四组 pp 积分配置及约 194 个 EPS 模型采样点的累计卷积耗时约 1.13 s。

这是局部计算路径计时，没有包含完整 plotting、cold startup 和正式验证。

| Scale | Estimated CPU runtime | Estimated peak memory |
|---|---:|---:|
| `test` | 3–15 s | <150 MiB |
| `default` | 10–60 s | <300 MiB |
| `paper` | 1–5 min | <1 GiB |

使用逐能量或分块积分即可。无需 GPU、Monte Carlo 粒子传播或新的数值依赖。

---

## 19. Verification contract — V01–V10

以下为建议在 Stage 2 预先固定的十项验证，包含证据类别、接受条件和独立基准。

容差为规划建议。正式实现前应根据数值误差来源确认并登记，禁止在看到失败结果后无依据放宽。

### V01 — Gaussian normalization and global particle conservation

**Evidence**　L4

验证：

\[
\int G\,d^3r=1,
\]

\[
\int4\pi r^2K_{\rm sh}\,dr=1,
\]

\[
\int4\pi r^2f_{\rm continuous}\,dr=Qt,
\]

\[
\int4\pi r^2f_{\rm impulsive}\,dr=N_0.
\]

额外检查二阶矩：

\[
\langle r^2\rangle_{\rm imp}=a^2+6Dt,
\]

\[
\langle r^2\rangle_{\rm cont}=a^2+3Dt.
\]

建议测试

\[
\ell/a=10^{-2},10^{-1},1,10,10^2.
\]

**Acceptance**

- 全空间粒子数相对误差 \(<10^{-9}\)。
- 二阶矩相对误差 \(<10^{-7}\)。
- 无 NaN、负核或无来源的裁剪。

**Stage 1 evidence**　连续注入全空间积分最大误差约 \(1.4\times10^{-14}\)。

---

### V02 — Independent exact solution equivalence

**Evidence**　L2 + L3

比较：

1. Eq. (5) 直接时间积分。
2. Eq. (A3) 解析时间积分。
3. Eq. (9) 直接区域比例。
4. Eq. (A6) 径向区域积分。
5. Eq. (A7) 完全解析候选实现，如采用。

测试配置：

\[
R_1=30\ {\rm pc},
\quad R_2=40,\ 50,\ 60\ {\rm pc},
\]

\[
\ell=0.3,\ 3,\ 10,\ 30,\ 60,\ 600,\ 3000\ {\rm pc}.
\]

**Acceptance**

- 正常非零区间相对误差 \(<10^{-8}\)。
- 极小值采用绝对误差 \(<10^{-12}\) 或公开的混合容差。
- 满足 \(0\leq M\leq1\)。
- 体积平均密度乘回体积后恢复区域总数。

---

### V03 — Small-diffusion and intermediate spectral slopes

**Evidence**　L4

验证

\[
M\rightarrow\frac12,
\]

\[
M-\frac12
\sim
\frac{\ell}{3\sqrt{\pi}R_1},
\]

以及

\[
M_{\rm intermediate}
\simeq
\frac{R_2^2-R_1^2}{\sqrt{\pi}R_1\ell}.
\]

为避免论文图线缺乏尺度分离，额外使用合成薄层，例如

\[
\frac{\Delta R}{R_1}=10^{-5},
\qquad
\frac{\ell}{R_1}=10^{-3}\text{–}10^{-2}.
\]

由数值对数导数测量

\[
s_{\rm eff}
=
-\frac{d\ln F}{d\ln p}.
\]

**Acceptance**

- 低能斜率与 \(s_{\rm esc}\) 的偏差 \(<0.01\)。
- 中间斜率与 \(s_{\rm esc}+\delta/2\) 的偏差 \(<0.01\)。
- 充分分离下渐近系数误差 \(<1\%\)。

---

### V04 — High-energy and steady-state limits

**Evidence**　L4

验证

\[
f_{\infty}(r)=
\frac{Q}{4\pi D\max(r,a)},
\]

\[
F_\infty=
\frac{Q(b^2-a^2)}{2D}.
\]

连续注入要求

\[
\Delta s=\delta.
\]

瞬时注入要求

\[
\Delta s=\frac32\delta.
\]

还应验证 steady diffusive flux：

\[
-4\pi r^2D\frac{\partial f_\infty}{\partial r}
=
\begin{cases}
0,&r<a,\\
Q,&r>a.
\end{cases}
\]

**Acceptance**

- 使用充分大的 \(\ell/b\)，例如 \(10^3\) 或更大。
- 稳态归一化相对误差 \(<0.5\%\)。
- 两类高能斜率误差 \(<0.005\)。
- 时间增加时固定区域内连续注入谱收敛至稳态。
- 不允许将全空间总粒子数错误判为稳态。

---

### V05 — Point-source and central regularity limits

**Evidence**　L4

验证

\[
\lim_{a\rightarrow0}K_{\rm sh}=G,
\]

\[
\lim_{a\rightarrow0}f_{\rm sh}
=
\frac Q{4\pi Dr}{\rm erfc}(r/\ell),
\]

以及 Eq. (A4)、Eq. (A9)。

建议使用

\[
a/\ell=10^{-2},10^{-4},10^{-6}
\]

进行序列收敛测试。

**Acceptance**

- 固定 \(r/\ell>0\) 时，点源相对误差 \(<10^{-7}\)。
- 有限球壳中心解析解相对误差 \(<10^{-8}\)。
- \(r=0\) 不得出现数值除零。
- 明确处理严格点源优先极限与低扩散优先极限。

---

### V06 — Dimensional, break-energy and scaling checks

**Evidence**　L4

验证

\[
R_{\rm d}^2=4Dt,
\]

\[
p_b\propto R^{2/\delta}t^{-1/\delta}D_0^{-1/\delta},
\]

\[
\frac{p_{b2}}{p_{b1}}
=
\left(\frac{R_1}{\Delta R}\right)^{2/\delta}.
\]

具体基准：

\[
D_{\rm B}(1\,{\rm PeV})
=
3.33333333333333\times10^{27}
\ {\rm cm^2\,s^{-1}},
\]

\[
R_{\rm d}(1\,{\rm PeV},10^5\,{\rm yr})
=
66.4769073041\ {\rm pc},
\]

\[
cp_b(30\,{\rm pc},10^5\,{\rm yr})
=
0.2036577288013\ {\rm PeV}.
\]

验证 \(s=2\)、\(\delta=1/3,1/2,1\) 的全部理论斜率。

**Acceptance**

- 精确单位换算与解析标度误差 \(<10^{-10}\)。
- Eq. (16) 的四舍五入值误差 \(<2\%\)。
- 三组 gamma-ray 特征能量与 80、8、0.8 TeV 的近似值误差 \(<2\%\)。
- 相同 \(Dt\) 对应相同 \(M\)，相对误差 \(<10^{-10}\)。

---

### V07 — Shell versus solid-ball source geometry

**Evidence**　L4

验证：

\[
M_{\rm shell}\rightarrow\frac12,
\]

\[
M_{\rm ball}\rightarrow0,
\]

\[
M_{\rm ball}
\sim\frac{\ell}{a\sqrt{\pi}}.
\]

还要验证有限球壳与实心球在外部稳态区域满足相同的总注入率和 \(1/r\) 密度。

使用第 11.4 节四组数值作为独立比对。

**Acceptance**

- 两类几何全空间归一化误差 \(<10^{-9}\)。
- 独立径向混合与直接积分误差 \(<10^{-6}\)。
- 短时间渐近系数误差 \(<1\%\)。
- 在充分大的 \(\ell/a\) 下，外部稳态解相对差 \(<10^{-4}\)。

---

### V08 — Direct EPS comparison for Figure 1

**Evidence**　L2 + L3

全部六条曲线使用原始 EPS 的 384 个理论顶点。

比较应采用原始无量纲幅度，不对 \(M\) 再做自由归一化。

定义

\[
{\rm RMS}_{\rm dex}
=
\sqrt{
\frac1N\sum_i
\left[
\log_{10}\frac{M_{\rm calc}}{M_{\rm EPS}}
\right]^2
}.
\]

**Suggested acceptance**

- 六条曲线全部可比较。
- 标准 Bohm baseline 每条 RMS \(<0.03\) dex。
- 最大绝对偏差 \(<0.04\) dex。
- 必须报告每条曲线的平均有符号偏差。
- 32、64、128 节点加密后的残差稳定。
- 单独展示精确 Bohm 与 rounded-coefficient sensitivity。

该容差对应允许公开常数不确定性的论文曲线一致性目标。目标不能替代 V02 的高精度数学核验。

**Stage 1 evidence**　六条曲线的 RMS 为 0.0154–0.0268 dex。

---

### V09 — Full pp gamma-ray spectra and Figures 2–6

**Evidence**　L2 + L3 + L4

执行完整链条：

\[
Q(p)
\rightarrow F(p)
\rightarrow F_T(T_p)
\rightarrow
\frac{d\sigma_\gamma}{dE_\gamma}
\rightarrow
{\rm SED}(E_\gamma).
\]

验证内容：

1. 全部 194 个模型顶点。
2. 每个源仅允许一个整体归一化参数。
3. 五源共享相同的扩散和 pp 核配置。
4. 对 37 个观测点和 12 个 upper limits 作独立 overlay。
5. 计算 \(T_{p,\max}\) 敏感性。
6. 比较启用和禁用 nuclear enhancement。
7. 检查 Kafexhiu 截面的高能外推贡献。
8. 对比 exact \(p\rightarrow T_p\) Jacobian 与超相对论近似。
9. 验证三个 \(10^7\) yr 源的归一化前谱形一致。

**Suggested acceptance**

- 每源归一化后 RMS \(<0.04\) dex。
- 最大绝对偏差 \(<0.12\) dex，并定位对应能段。
- 固定积分上限下，求积节点加倍导致的变化 \(<10^{-4}\)。
- 三个相同传播时间的 intrinsic shapes 相对差 \(<10^{-10}\)。
- 声明物理外推和积分尾部影响。
- 任何上限不得被当作对称检测值拟合。

如果共同配置无法达到预先设定的 shape 阈值，应记录为 partial agreement，并保留完整差异。

---

### V10 — Full pp surface brightness and flux closure

**Evidence**　L3 + L4

验证四层结果：

1. 均匀球层的解析 limb brightening。
2. 稳态 \(1/r\) 发射率的解析投影。
3. 有限年龄、完整 pp 卷积的能量依赖亮度。
4. 二维积分与三维积分的通量闭合。

守恒要求

\[
\frac{
2\pi\int b\,db\int q_\gamma dz
}{
4\pi\int r^2q_\gamma dr
}
=1.
\]

建议测试

\[
E_\gamma=1,\ 10,\ 100,\ 1000\ {\rm TeV}.
\]

**Acceptance**

- 均匀球层解析投影误差 \(<10^{-8}\)。
- 稳态投影比值误差 \(<10^{-6}\)。
- 完整 pp 投影通量闭合相对误差 \(<10^{-6}\)。
- 视线及 impact-parameter 网格加倍后 \(R_{39}\) 和 \(R_{68}\) 变化 \(<0.5\%\)。
- 外部区域 \(b>R_2\) 的发射为零。
- 非负亮度，无中心奇异异常。
- 单独报告与 LHAASO 角尺度的张力。

观测形态与模型之间的物理差异应该忠实保留。它不应通过调节数值验证容差消失。

---

## 20. Evidence-level assessment

| Evidence | Requirement | 当前进度 |
|---|---|---|
| L1 | 完整 cold executable | 尚未实施 |
| L2 | 论文曲线或独立公式一致性 | 已建立六幅 EPS 基准及初步数值对比 |
| L3 | 网格、求积、截断收敛 | 已有部分求积试算，正式检查待完成 |
| L4 | 守恒、解析极限、单位和物理有效域 | 已有强初步证据，可实施完整 V01–V10 |
| L5 | 完整响应、统计误差、后验与拟合诊断 | 原论文未提供足够的信息 |

建议最终目标：

```yaml
status: reproduced
evidence_level: L4
```

上述状态只适用于正式验证通过、已准确披露模型假设和残差的情况。

如果完整辐射配置仍然无法解释部分论文图线，应考虑：

```yaml
status: partial
evidence_level: L4
```

数学和物理核的高等级验证可以与部分论文数值差异同时存在，具体登记应遵循 AstroLab 最终审查判断。

---

## 21. Recommended figures for AstroLab reproduction

### 21.1 Mandatory targets

| Output | Paper target | Content |
|---|---|---|
| `fig1_modification.png` | Fig. 1 | 六组 \(M(E)\)、EPS 标记、解析尺度、残差 |
| `fig2_v4641.png` | Fig. 2 | V4641 Sgr 完整 pp SED |
| `fig3_ss433.png` | Fig. 3 | SS 433 完整 pp SED |
| `fig4_grs1915.png` | Fig. 4 | GRS 1915+105 完整 pp SED |
| `fig5_maxij1820.png` | Fig. 5 | MAXI J1820+070 完整 pp SED |
| `fig6_cygx1.png` | Fig. 6 | Cygnus X-1 完整 pp SED |

每一幅 SED 图建议包含：

- `"This work"` 连续实线。
- `"Ohira (2025), digitized"` 不同样式的参考曲线或稀疏空心标记。
- LHAASO 红色圆点。
- HAWC 蓝色方框。
- 原始方向的 upper-limit arrows。
- 下方 log residual panel。
- 共同模型参数与有效传播时间。

### 21.2 Recommended extension targets

| Output | Scientific purpose |
|---|---|
| `fig7_asymptotic_slopes.png` | 展示 \(\delta/2,\delta,3\delta/2\) 的传播机制 |
| `fig8_source_geometry.png` | 瞬时与连续、球壳与实心球的对比 |
| `fig9_surface_brightness.png` | 完整 pp 表面亮度及能量依赖形态 |
| `fig10_validity.png` | 质子积分上限与截面外推对高能 SED 的影响 |

扩展图必须明确标注为 AstroLab diagnostics，避免被误解为作者原图。

---

## 22. Integration into the existing living method playbook

### 22.1 Existing card

当前卡片：

```text
methods/thin_disk_cr_transport.md
```

目前标题为：

```text
Galactic CR Transport
```

主要来源：

- Bhadra, Thoudam, Nath & Sharma (2024), ApJ 961, 215。
- Thoudam & Hörandel (2014), A&A 567, A33。

当前 `scouting/queue.yaml` 已将 Ohira 项目的 `method_action` 设为 `merge`，目标为该方法卡。

建议保留当前文件名和标题，以稳定现有门户链接。

### 22.2 Suggested unified structure

```markdown
# Galactic CR Transport

## 1. Core Idea

## 2. Mathematical and Physical Formulation

### 2.1 Common transport equation and spectral conventions
### 2.2 Steady Galactic thin-disk transport
### 2.3 Finite-age three-dimensional diffusion
### 2.4 Point, shell and volume source geometries
### 2.5 Regional spectra and diffusion-induced breaks
### 2.6 Connection to hadronic gamma-ray emissivity

## 3. Assumptions and Failure Boundaries

### 3.1 Global disk approximation
### 3.2 Local homogeneous diffusion
### 3.3 Diffusion validity and particle losses
### 3.4 Geometry, target gas and observational degeneracies

## 4. Implementation Pitfalls

## 5. Transferable Use Cases

## 6. Minimal Usage Examples
```

### 22.3 Two complementary transport regimes

| Property | Bhadra et al. (2024) | Ohira (2025) |
|---|---|---|
| Spatial scale | Galactic | Local source environment |
| Geometry | Axisymmetric disk | Spherical 3D |
| Time | Steady | Finite age |
| Injection | Distributed sources | Continuous escape shell |
| Boundary | Finite Galactic halo | Infinite homogeneous space |
| Mathematical method | Integral transform / disk solution | Gaussian Green function |
| Reacceleration | Included | Neglected |
| Species | Multiple nuclei | Proton-dominated radiation model |
| Primary observable | CR flux, composition | Regional spectrum, gamma rays |
| Spectral modification | Escape and reacceleration | Finite geometry and age |
| Reusable modules | `cr_transport`, `cr_composition` | `cr_diffusion_3d` |
| Shared module | `cr_kinematics` | `cr_kinematics` |

统一方法卡应强调：

\[
\boxed{
\text{Observed CR spectrum}
=
\text{Injection}
\otimes
\text{Transport}
\otimes
\text{Spatial selection}.
}
\]

观测谱斜率通常同时包含加速、传播和测量区域选择的影响。

### 22.4 Cross-link to hadronic playbook

现有卡片：

```text
methods/hadronic_pp_gamma_emission.md
```

继续负责：

- Kafexhiu 截面。
- \(\pi^0\rightarrow2\gamma\) 运动学。
- 核增强。
- 质子谱卷积。
- 截面适用域与误差。

新的 Galactic CR Transport 内容只需提供从

\[
F_p(p)\rightarrow F_T(T_p)
\]

到 radiation interface 的连接，不重复展开全部 pp 截面参数。

### 22.5 Suggested INDEX.md update

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| Galactic CR Transport | Galactic thin-disk spectra, finite-age 3D diffusion, finite-source escape and regional spectral breaks | Bhadra et al. (2024), Ohira (2025) | `cr_kinematics`, `cr_transport`, `cr_composition`, `cr_diffusion_3d` | Lossless diffusion, homogeneous local medium, finite-source geometry, trans-ballistic transition, age–diffusion degeneracy |

该变更应在 Ohira reproduction 正式通过后实施。

---

## 23. Scientific transferability and future extensions

### 23.1 Supernova remnants

将连续注入改为能量依赖的瞬时逃逸：

\[
t_{\rm esc}=t_{\rm esc}(p),
\qquad
R_{\rm esc}=R_{\rm esc}(p).
\]

则传播年龄成为

\[
\tau(p)=t_{\rm age}-t_{\rm esc}(p).
\]

可以直接利用相同的瞬时球壳 Green kernel 处理逃逸粒子照亮分子云的问题。

### 23.2 Stellar wind bubbles and superbubbles

连续球壳注入适用于：

- Stellar associations。
- Collective stellar winds。
- Wind termination shocks。
- Superbubble boundaries。

需要根据目标系统独立检查边界演化、气体分布和损失时间。

### 23.3 Moving escape surface

如果逃逸半径随时间变化，

\[
f(t,r,p)
=
\int_0^t
Q(p,t')
K_{\rm sh}
\left(
r,R_{\rm esc}(t'),\sqrt{4D(t-t')}
\right)dt'.
\]

固定半径解可作为这一时间依赖问题的解析 regression target。

### 23.4 Offset molecular cloud

设发射区为半径 \(R_{\rm c}\)、中心距源 \(d\) 的球体。

对于球对称 CR 分布，可在径向积分中加入部分立体角权重

\[
F_{\rm cloud}
=
4\pi\int_0^\infty r^2f(r)W(r;d,R_{\rm c})\,dr.
\]

其中 \(d>0\) 时，

\[
W=
\begin{cases}
1,&r+d\leq R_{\rm c},\\[3pt]
0,&|r-d|\geq R_{\rm c}
\ \text{且该球面不在云内},\\[3pt]
\dfrac{R_{\rm c}^2-(r-d)^2}{4rd},
&|r-d|<R_{\rm c}<r+d.
\end{cases}
\]

这一几何推广可以在不进行完整三维网格模拟的情况下研究偏移发射区。

它不属于 Ohira 原始统一模型，应作为后续独立扩展。

### 23.5 Cross-check for numerical propagation codes

瞬时和连续有限源解析解可以验证：

- 三维有限差分输运方程。
- Monte Carlo isotropic random walks。
- 能量依赖扩散求解器。
- 复杂气体加权的辐射计算。
- 区域积分和投影工具。

这使得该论文的长期复用价值明显超过五个具体微类星体的谱拟合。

---

## 24. Stage 2 planning handoff

### 24.1 Recommended scope

**Primary objective**

独立复现 Ohira (2025) 的有限球壳连续注入、区域积分 CR 谱和五源完整 hadronic gamma-ray SED，并提取一个经过守恒及渐近极限验证的通用三维扩散模块。

**Protected inputs**

```text
.cache/2410.22976/src/ms_v2.tex
.cache/2410.22976/src/f1.eps
.cache/2410.22976/src/f2.eps
.cache/2410.22976/src/f3.eps
.cache/2410.22976/src/f4.eps
.cache/2410.22976/src/f5.eps
.cache/2410.22976/src/f6.eps
.cache/2410.22976/2410.22976.pdf
```

**Candidate new components**

```text
astrolab/cr_diffusion_3d.py
astrolab/spherical_projection.py
tests/test_cr_diffusion_3d.py
tests/test_spherical_projection.py
```

第二个模块仅在正式计划纳入通用投影 primitive 时新增。

**Existing components to reuse**

```text
astrolab/cr_kinematics.py
astrolab/hadronic_pp.py
astrolab/hadronic_radiation.py
astrolab/nuclear_enhancement.py
astrolab/two_body_decay.py
```

### 24.2 Decisions to document before implementation

| Decision | Recommended baseline | Remaining uncertainty |
|---|---|---|
| Gaussian | 修正 Eq. (2) | 无实质歧义 |
| Geometry | Continuous thin shell | 无实质歧义 |
| Diffusion | 精确常数 Bohm | 作者数值常数未公布 |
| Injection | \(dN/dp\propto p^{-2}\)，精确 Jacobian | Naima 原始能量定义不详 |
| Hadronic model | Pythia8 | 作者未公布 high-energy branch |
| Nuclear enhancement | 纯 pp 主基线，增强作为显式对照 | Naima 设置未知 |
| Proton maximum | 共同上限及积分敏感性 | 作者上限未公布 |
| Normalization | `verify.py` 独立 shape normalization | 缺少绝对 CR luminosity |
| Morphology | 均匀气体球层的独立扩展 | 原文未进行形态拟合 |
| Statistical status | 无 posterior claim | 无完整 instrument response |

### 24.3 Proposed acceptance tests

Stage 2 应将以下事项写进正式计划。

- V01–V10 均具有明确计算入口和对应的前置容差。
- Fig. 1 六条曲线全部独立数字化。
- Fig. 2–6 五条理论 SED 和全部观测点均有来源。
- `main.py` 完全 cold。
- `reference/` 只由 `figures.py` 和 `verify.py` 读取。
- 基线参数和 sensitivity 参数明确分离。
- 保留 Fig. 1 的系统偏差和高能 pp 外推限制。
- 输出形态诊断时明确其扩展性质。
- 不引入新的 Python dependency。
- 方法卡使用既有 `methods/thin_disk_cr_transport.md`。

---

## 25. Final assessment

| Criterion | Assessment |
|---|---|
| Scientific value | Very high |
| Analytical tractability | Excellent |
| Computational cost | Very low |
| Equation completeness | High, with one critical typo |
| Figure digitization | Excellent |
| Existing toolkit reuse | Very high |
| New toolkit leverage | Very high |
| Absolute flux reproducibility | Limited by missing normalization |
| Statistical inference reproducibility | Insufficient |
| L4 feasibility | Excellent |
| Recommended priority | **High** |

**建议进入 Stage 2。**

这篇论文最适合沉淀的核心资产包括：

1. 有限球壳与点源的三维瞬时及连续扩散 Green kernels。
2. 有限发射区域内的精确粒子占比及单、双拐折物理。
3. 可直接连接现有 Kafexhiu pp 辐射工具链的区域质子谱。
4. 由投影守恒和解析极限约束的球对称表面亮度计算。
5. 一张同时覆盖银河盘稳态输运和局部有限年龄扩散的活方法卡。

本次调研已经发现足以影响正式复现结论的三个未决问题：Fig. 1 的扩散归一化偏差、Naima 高能配置的不确定性，以及统一均匀球层与部分观测角尺度的张力。这些应保留为科学结果和模型边界。

---

**交付说明**　本报告可直接保存为 `scouting/surveys/2025_microquasar_cr_diffusion_halo.md`。遵照严格只读要求，已将本地仓库操作控制在 5 次命令调用以内，没有创建、修改或删除任何文件，也没有修改队列、方法卡或 toolkit。正式实现与完整 L4 验证留待 Stage 2–4。
