# Stage 1 Deep Survey — Cosmic ray protons and electrons from supernova remnants

| 项目 | 内容 |
|---|---|
| Slug | `2021_snr_cr_proton_electron_escape` |
| Authors | P. Cristofari, P. Blasi & D. Caprioli |
| Publication | A&A **650**, A62 (2021) |
| Sources | [DOI](https://doi.org/10.1051/0004-6361/202140448) · [arXiv:2103.02375v1](https://arxiv.org/abs/2103.02375v1) |
| Tags | supernova-remnants, cosmic-rays, particle-acceleration, particle-transport |
| Method target | Merge into `methods/thin_disk_cr_transport.md` |
| Recommendation | **High priority · Proceed to Stage 2** |
| Evidence target | **L4**，完整图谱复现存在条件性风险 |
| Audit scope | Read-only，源码、编译 PDF、11 张原生矢量图及独立 Python 验算 |

---

## 1. 科学问题与方法价值

本文研究单个 SNR 在整个演化历史中注入 ISM 的累计质子与电子谱，检验电子在下游经历的同步辐射冷却能否解释 Galactic CR propagation 模型要求的电子源谱陡化。

核心计算链为

$$
(R_{\rm sh},u_{\rm sh},\rho)
\rightarrow(B_1,B_2,p_{\max})
\rightarrow f^{p,e}
\rightarrow N_{\rm loss}+N_{\rm esc}
\rightarrow\Delta q.
$$

主要结论：

- Bell 非共振不稳定性在年轻 SNR 中有效，但晚期磁场迅速衰减，电子谱显著陡化通常局限于 $\gtrsim100$–$1000$ GeV。
- 持续至低激波速度的磁场放大可使电子谱在更低能量出现系统性陡化。
- 普通 Ia、II 型难以贡献 knee 附近的主要质子通量，极端高能 Type II* 可以达到 PeV。
- 文件名中的 **IIb 实际对应正文 Type II***，不应直接解释为光谱分类中的 Type IIb。

---

## 2. 完整方程与物理模型

以下编号对应 `main.tex`。采用 Gaussian-cgs，记 $u=v_{\rm sh}$、$R=R_{\rm sh}$、$x=p/(m_pc)$、$X=p_{\max,p}/(m_pc)$。

### 2.1 激波动力学（§4，Eqs. 23–25）

| 参数 | Ia | II | II* |
|---|---:|---:|---:|
| $E_{\rm SN}$ [erg] | $10^{51}$ | $10^{51}$ | $5\times10^{51}$ |
| $M_{\rm ej}$ [$M_\odot$] | 1 | 5 | 1 |
| $n_0$ [cm$^{-3}$] | 1 | 未明确 | 未明确 |
| $\dot M$ [$M_\odot$/yr] | — | $10^{-5}$ | $10^{-4}$ |
| $u_w$ [cm/s] | — | $\sim10^6$ | 未单独指定 |
| 环境 | uniform ISM | RSG wind → bubble → ISM | 高质量损失率致密风 → bubble → ISM |
| $\xi_{\rm CR}$ | 0.1 | 0.1 | 0.1 |
| $\alpha$ | 4、4.3 | 4、4.3 | 4、4.3 |

**Type Ia，Eq. (23) 必须修正后使用。**

令 $\tau=t/t_c$，$a=-5$，$\lambda_f=4/7$，$\lambda_s=2/5$，

$$
R_0=\left(\frac{3M_{\rm ej}}{4\pi mn_0}\right)^{1/3},
\qquad
t_c=\left[R_0\left(\frac{mn_0M_{\rm ej}}
{0.38E_{\rm SN}^2}\right)^{1/7}\right]^{7/4}.
$$

定义 $S=\tau^{a\lambda_f}+\tau^{a\lambda_s}$，满足正确渐近行为的形式为

$$
R=R_0S^{1/a},
$$

$$
u=\frac{R_0}{t_c}S^{1/a-1}
\left(\lambda_f\tau^{a\lambda_f-1}
+\lambda_s\tau^{a\lambda_s-1}\right).
$$

早期 $R\propto t^{4/7}$，晚期 $R\propto t^{2/5}$。平滑过渡尺度 $t_c$ 与扫掠质量等于抛射质量的时刻不同。

辐射阶段起点由

$$
t_{\rm rad}=t_{\rm cool}(t_{\rm rad}),\qquad
t_{\rm cool}=10^3n_0^{-1}
\left(\frac{u}{10^8\,{\rm cm/s}}\right)^3{\rm kyr}
$$

确定，其中 $n_0$ 取 cm$^{-3}$ 数值。正文在 ST 结束时释放粒子，**没有给出 PDS 演化方程**。Fig. 5 另采用固定 20、80 kyr。

**Type II / II*，Eqs. (24–25)。**

$$
n(r)=
\begin{cases}
\dot M/(4\pi mu_wr^2),&r<r_1,\\
n_b,&r_1\le r<r_b,\\
n_0,&r\ge r_b.
\end{cases}
$$

$$
m=m_p\frac{1+4f_{\rm He}}{1+f_{\rm He}}\simeq1.27m_p,
\quad n_b=0.01(L_{36}^6n_0^{19}t_{\rm Myr}^{-22})^{1/35}.
$$

$$
r_1=\sqrt{\frac{\dot Mu_w}{4\pi k_Bn_bT_b}},
\quad r_b=27\left(\frac{L_{36}}{1.27n_0}\right)^{1/5}
t_{\rm Myr}^{3/5}\ {\rm pc}.
$$

令 $M(R)=M_{\rm ej}+4\pi\int_0^R\rho r^2dr$，$d=6(\gamma-1)/(\gamma+1)$，则 thin-shell 解为

$$
u(R)=\frac{\gamma+1}{2}
\sqrt{\frac{2dE_{\rm SN}}{M(R)^2R^d}
\int_0^Rr^{d-1}M(r)dr},
\qquad
t(R)=\int_0^R\frac{dr}{u(r)}.
$$

正文未明确 ED–ST 拼接。其引用的 [Cristofari et al. 2013](https://arxiv.org/abs/1302.2150) 在风区采用 $R\propto t^{7/8}$，随后接 thin-shell。建议保留该方案与全程 thin-shell 两个分支。

### 2.2 CR 归一化、磁场放大与最大动量（§2）

| Eq. | 方程 |
|---|---|
| (1) | $\frac{4\pi}{3}\int p^3vf_{\rm CR}dp=\xi_{\rm CR}\rho u^2$ |
| (2) | $J_{\rm CR}(>p)\simeq 3eu\xi_{\rm CR}\rho u^2x^{3-\alpha}/[m_pc^2(\alpha-3)I]$ |
| (3) | $k_{\max}B_0\simeq4\pi J_{\rm CR}/c,\quad\gamma_{\max}=k_{\max}v_{A,0}$ |
| (4) | $pc\,n_{\rm CR}(>p)u/c\gtrsim B_0^2/(4\pi)$ |
| (5) | $\delta B^2/(4\pi)\simeq3(u/c)\xi_{\rm CR}\rho u^2x^{4-\alpha}/[(\alpha-3)I]$ |

其中

$$
f_{\rm CR}=Ax^{-\alpha},\quad
A=\frac{3\xi_{\rm CR}\rho u^2}{4\pi m_p^4c^5I},
\quad I=\int_{x_{\min}}^X\frac{x^{4-\alpha}}{\sqrt{1+x^2}}dx.
$$

取 $p_{\min}=\chi m_pu$，Fig. 1 使用 $\chi=3$。$\alpha=4$ 时 $I=\operatorname{asinh}X-\operatorname{asinh}x_{\min}$。

定义 $Q_i=B_i^2/(8\pi\rho)$，$r_B=\sqrt{(1+2r^2)/3}$，$r=4$ 时 $B_2=\sqrt{11}B_1$。

| 放大机制 | 原式 | 速度标度 |
|---|---|---|
| Bell / NRI (6–7) | $Q_1=\frac32\chi^{4-\alpha}(u/c)^{5-\alpha}\frac{\xi_{\rm CR}u^2}{(\alpha-3)I},\ Q_2=r_B^2Q_1$ | $u^{7-\alpha}/I$ |
| Resonant (8–9) | $Q_1=\xi_{\rm CR}u^2/(4M_A),\ Q_2=r_B^2Q_1$ | $u$ |
| Modified resonant (10) | $Q_2=(1+2r^2)\xi_{\rm CR}^2u^2/24$ | $u^2$ |
| Hybrid simulation (11) | $B_1^2/B_0^2=3M_A\xi_{\rm CR}$ | $u$ |

$M_A=u\sqrt{4\pi\rho}/B_0$。晚期 Bell 关闭时，§2 给出压缩背景场 $\sqrt{11}B_0$，但 §5 又写为 $B_0$，须分别测试。Richtmyer–Meshkov 湍流仅作物理讨论，没有独立数值处方。

**质子最大动量，Eqs. (12–13)：**

由 $\int_0^t\gamma_{\max}dt'\simeq5$ 得

$$
X^{\alpha-3}=
\frac{3eR}{10m_pc^2}\frac{\sqrt{4\pi\rho}}c
\frac{\xi_{\rm CR}u^2}{(\alpha-3)I}.
$$

因 $I=I(X)$，建议对 $\ln X$ 求根。式 (13) 的等价改写存在四倍系数错误，详见下文。

**电子最大动量。** 正文仅指定 $t_{\rm acc}=\min(t_{\rm syn},t_{\rm age})$。依据其引用的 [Blasi 2010](https://arxiv.org/abs/0912.2053)，可采用

$$
t_{\rm acc}=\frac3{u_1-u_2}
\left(\frac{D_1}{u_1}+\frac{D_2}{u_2}\right),
\quad D_i=\eta_i\frac{pc^2}{3eB_i},
$$

$$
t_{\rm syn,i}=\frac{6\pi m_e^2c^2}{\sigma_TB_i^2p},
\quad t_{\rm loss,eff}^{-1}
=\frac{\sum_i(D_i/u_i)t_{\rm syn,i}^{-1}}
{\sum_iD_i/u_i}.
$$

是否额外限定 $p_{\max,e}\le p_{\max,p}$、$\eta_i$ 与驻留时间加权方式均未明确。

### 2.3 瞬时 DSA 谱与累计释放（§3，Eqs. 14–22）

记 $W(t)=4\pi R^2u/r$，$q_0=3r/(r-1)$。

$$
f^p=A(t)\exp\left[-q_0\int_{p_{\rm inj}}^p
\frac{dp'}{p'[1-e^{-p_{\max}/p'}]}\right].
\tag{14}
$$

$$
dn_{\rm acc}=Wf^pdt,\qquad
N_{\rm acc}=\int_{t_i}^{T_{\rm SN}}Wfdt.
\tag{15–16}
$$

$$
f^e=K_{ep}f^p
[1+0.523(p/p_{\max,e})^{9/4}]^2
e^{-(p/p_{\max,e})^2}.
\tag{17}
$$

$K_{ep}$ 仅给出典型范围 $10^{-4}$–$10^{-2}$。$\alpha=4.3$ 代表有效散射中心压缩比变化，建议以 $\alpha$ 替换式 (14) 的 $q_0$，保留气体压缩比 $r=4$。

**下游累计释放：**

$$
N_{\rm loss}(p)=\int_{t_i}^{T}W(t)
\left(\frac{p'}p\right)^2f(p',t)
\frac{\partial p'}{\partial p}dt.
\tag{18}
$$

式 (19–20) 按物理一致性修正为

$$
L(s,t)=\left[\frac{\rho_d(s)}{\rho_d(t)}\right]^{1/3}
=\left[\frac{\rho(s)u(s)^2}{\rho(t)u(t)^2}\right]^{1/(3\gamma)},
$$

$$
\dot p=p\frac{\dot L}{L}-b(s,t)p^2,\qquad
b=\frac{4\sigma_T}{3m_e^2c^2}
\left(\frac{B_d^2}{8\pi}+U_{\rm ph}\right).
$$

此处使用超相对论 Thomson 极限。质子取 $b=0$。定义 $J=\int_t^Tb(s,t)L(s,t)ds$，精确特征线及逆映射为

$$
p=\frac{Lp'}{1+Jp'},\qquad
p'=\frac{p}{L-Jp},\qquad
\boxed{\frac{\partial p'}{\partial p}=\frac{L}{(L-Jp)^2}}.
$$

仅在 $L-Jp>0$ 时有贡献。纯绝热极限恢复 $p'=p/L$ 及 $L^{-3}$ 相空间因子。正文没有指定流体元磁场历史，应比较 $B_d=B_2(s)$、$B_2(t)L^2$ 和 $B_2(t)$。

**上游逃逸：**

$$
N_{\rm esc}(p)=\int_{t_i}^TW(t)f(p,t)G(p,t)dt,
\tag{21}
$$

$$
G=\frac1{\exp[p_{\max,p}(t)/p]-1}.
\tag{22}
$$

电子在冷却限制阶段关闭上游逃逸。最终 $N_{\rm tot}=N_{\rm loss}+N_{\rm esc}$，$N_{\rm acc}$ 仅为无损失对照。物理粒子数谱为 $dN/dp=4\pi p^2N$。

$$
q=-\frac{d\ln N}{d\ln p},\qquad
\Delta q=q_e-q_p.
$$

超相对论下 $dN/dE\propto E^{-(q-2)}$，故 $\Delta\gamma\simeq\Delta q$。AMS-02 等观测经传播模型反演要求约 10 GeV 起存在额外陡化。本文未直接拟合 AMS-02、DAMPE、CALET 数据。[相关传播分析](https://arxiv.org/abs/2007.01302)

---

## 3. 公式自洽性与隐含参数审计

| 优先级 | 源码位置 | 发现与处理 |
|---|---|---|
| P0 | L265，(19) | 绝热项符号与式 (20) 相反，辐射项写成正号且多一个 $c$，实际为能量损失率量纲。采用上述修正式 |
| P0 | L302–306，(23) | $R_0$ 中 $m$ 误置分子，半径指数 $-1/a$ 导致随时间收缩，速度也不是半径导数 |
| P0 | L206–210，(13) | 代入式 (6) 后 RHS 为式 (12) 的四倍，应将 $4/10$ 改为 $1/10$。旧稿 `PLOTS/main.tex` L128 使用 $2\pi\rho$，解释了版本残留 |
| P1 | L108、117 | 电流积分缺 $dp$，激发条件应为 $k_{\max}r_L>1$ |
| P1 | L111 | 电流近似舍去有限上限项 $X^{3-\alpha}$，不能在严格截断端直接解释为精确积分 |
| P1 | L224–226 | 高能渐近主指数实际为 $-q_0p/p_{\max}$，正文省略 $q_0$。式 (1) 与 (14) 的 $A$ 定义也需转换 |
| P1 | L148、177、370 | Fig. 1 图注颠倒 Bell 线型，L177 晚期强场应指式 (10)，背景场压缩约定矛盾 |
| P1 | L285–287 | $G$ 自身单调递增，真正局域化的是含 $fG$ 的加权逃逸谱 |
| P1 | L306–321 | $t_0$ 同时表示注入起点与动力学尺度，$t_{\rm Mpc}$ 应为 $t_{\rm Myr}$。$m$ 的公式对应平均粒子质量，须统一数密度定义 |
| P1 | L383、392 | Fig. 4、5 图注复制了其他图的分量说明，与原生图例不符 |
| P2 | L308、321 | $T_b,L_{36},t_{\rm Myr},r_1,r_b,\gamma$、早期边界和风区持续时间未完整指定 |

### 3.1 独立 Python 数值验算

环境为 AstroLab `.conda`，Python 3.12.16、NumPy 2.5.5、SciPy 1.18.1、Astropy 8.0.3。

| 检查 | 实测结果 |
|---|---|
| 修正 Ia 动力学 | $R_0=1.9666$ pc，$t_c=241.41$ yr，扫掠等质量时刻 322.16 yr |
| Ia 辐射起点 | 16.465 kyr，$R=10.591$ pc，$u=254.4$ km/s |
| Ia 20 kyr | $R=11.457$ pc，$u=226.19$ km/s |
| Ia 20 kyr，式 (12) | $X=3388,\ 780$，对应 $\alpha=4,\ 4.3$ |
| Ia 20 kyr，纯 Bell | $B_2=1.96,\ 6.38~\mu$G，尚未应用背景下限 |
| 特征线独立 ODE | DOP853 同时积分动量和变分方程，映射及 Jacobian 相对误差约 $10^{-12}$ |
| 同步冷却 | 1 TeV、100 μG 时 $t_{\rm syn}=1253$ yr |

采用 $n_0=L_{36}=t_{\rm Myr}=1$、$T_b=10^6$ K 的示例，全程 thin-shell 得 $r_b=25.74$ pc，II/II* 的 $r_1=1.95/6.18$ pc，扫掠等质量年龄分别为 2799/4.37 yr。II* 风质量达到 $60.4M_\odot$，说明该组假设需要风持续时间约束，不能直接作为论文参数。

Ia 质子独立试算采用 10 yr 起点、1200 时间点、300 动量点、$\gamma=5/3$。在低动量统一归一化后：

| $T$ | $\alpha$ | $N_{\rm tot}$ 中位偏差 | $N_{\rm loss}/N_{\rm acc}$ 低动量，计算 / 原图 |
|---|---:|---:|---:|
| 16.465 kyr | 4 | 0.038 dex | 0.555 / 0.609 |
| 16.465 kyr | 4.3 | 0.046 dex | 0.454 / 0.506 |
| 20 kyr | 4 | 0.045 dex | 0.547 / 0.609 |
| 20 kyr | 4.3 | 0.055 dex | 0.445 / 0.506 |

高能尾部仍有明显偏差。电子试算中，Ia、$\alpha=4$、20 kyr、$B_0=3~\mu$G、当前激波场历史，在 $p/(m_pc)=100$ 得 Bell / modified 的 $\Delta q=0.0004/0.1207$，原图为 $0.0006/0.3761$。时间点加倍基本不改变结果，主要差异来自物理闭合选择。

---

## 4. 原生矢量图与 reference 基准

11 张 PDF 均为 **Matplotlib 3.2.2 PDF backend**，无嵌入栅格图像。已读取 FlateDecode 内容流、路径、线宽、刻度和裁剪矩形。

原生矢量顶点可无损提取，原始模拟数组及 Matplotlib 简化前的采样点无法完整恢复。

### 4.1 全部面板清单

谱图横轴为 $P[mc]$，上轴为 $p^4N(p)$，下轴为 $q(p)$。前两者为对数轴，斜率为线性轴。

| Fig. / PDF | 横轴范围 | 纵轴范围 | 曲线 |
|---|---|---|---|
| 1 `vink.pdf` | $10^3$–$5\times10^4$ km/s | $10^{13}$–$4\times10^{17}$ erg/g | 4 理论线、6 观测点及双向误差棒 |
| 2 `protons_Ia.pdf` | 20–$10^6$ | $3\times10^3$–$5\times10^7$，3.8–5.5 | P |
| 2 `protons_II.pdf` | 20–$10^6$ | $3\times10^4$–$5\times10^8$，3.8–5.5 | P |
| 2 `protons_IIb.pdf` | 20–$3\times10^7$ | $10^4$–$10^8$，3.8–6.5 | P |
| 3 `electrons_Ia.pdf` | 20–$10^6$ | 0.2–5000，3.8–5.5 | E |
| 3 `electrons_II.pdf` | 20–$10^6$ | 0.2–50000，3.8–5.5 | E |
| 3 `electrons_IIb.pdf` | 20–$10^6$ | 0.2–50000，3.8–5.5 | E |
| 4 `difference_typeIa.pdf` | 6.31–30000 | −0.4–1.0 | D |
| 4 `difference_typeII.pdf` | 6.31–30000 | −0.4–1.0 | D |
| 4 `difference_typeIIb.pdf` | 6.31–40000 | −0.2–0.8 | D |
| 5 `electrons_Ia_fig5.pdf` | 20–$10^5$ | 0.2–500，3.8–5.5 | F |

- **P**：蓝点划 acc、红虚线 loss、绿点线 esc、橙实线 tot，两种 $\alpha$，上下共 16 条。
- **E**：灰蓝点划 acc、紫实线 loss、绿点线 esc、橙虚线 tot，上下共 16 条。
- **D**：红点线 modified resonant、蓝虚线 Bell，粗 4、细 4.3，共 4 条。
- **F**：橙 Bell、绿 modified、紫 Bell + resonant 候选，粗 20 kyr、细 80 kyr，上下共 12 条。原图将后两者标作 “Modified non-resonant” 和 “Bell + Non-resonant”，物理对应关系待核实。

### 4.2 Fig. 1 磁场定量反演

令 $U=u/(1000\,{\rm km/s})$。矢量路径精确恢复以下直线：

| 实际线型 | $B_2^2/(8\pi\rho)$ [erg/g] |
|---|---:|
| 红点线 Bell 4 | $3.9285714\times10^{12}U^3$ |
| 红实线 Bell 4.3 | $2.5264494\times10^{13}U^{2.7}$ |
| 绿虚线 modified | $1.3750000\times10^{14}U^2$ |
| 紫点划 resonant | $1.2551762\times10^{13}U$ |

取 $c=3\times10^{10}$、$\chi=3$、$\xi=0.1$，前两条分别隐含 $I=14$ 与 $6.6667$。然而

$$
I_{\max}(4.3)=\tfrac12 B(0.35,0.15)=4.46774.
$$

**Fig. 1 的陡谱归一化与式 (1) 不相容。** 应同时输出精确积分与图示有效常数分支，禁止静默调整效率。紫线对应 $v_{A,0}=4.564$ km/s。

Vink 数据中心点提取为

| $u$ [km/s] | 3130 | 4303 | 5174 | 4460 | 6304 | 19975 |
|---|---:|---:|---:|---:|---:|---:|
| $Q_2$ [erg/g] | $1.52e14$ | $4.08e14$ | $8.05e14$ | $2.12e15$ | $7.45e15$ | $1.05e17$ |

### 4.3 跨图一致性与关键基准

| 类型 | Bell $\Delta q(100)$，4 / 4.3 | Modified $\Delta q(100)$，4 / 4.3 |
|---|---:|---:|
| Ia | 0.0006 / 0.0363 | 0.3761 / 0.4181 |
| II | 0.0004 / 0.0026 | 0.0064 / 0.0413 |
| II* | −0.0006 / 0.0086 | 0.1389 / 0.3751 |

其他关键发现：

- 六组质子曲线均满足 $N_{\rm tot}=N_{\rm loss}+N_{\rm esc}$，可见重叠区域最大相对偏差约 0.5%。电子 II* 急剧截止区达 8.4%。
- 根据式 (14)、(21) 可推导 $-\partial_{\ln p}(p^\alpha N_{\rm acc})=\alpha p^\alpha N_{\rm esc}$。六组矢量积分比为 **0.987–0.990**，支持保留式 (21) 的 $1/r$。
- 图示局部斜率高度符合后向差分 $q_h=4-[\log_{10}Y(p)-\log_{10}Y(p10^{-h})]/h$，其中 $Y=p^4N$。质子 $h=0.1$、电子 $h=0.2$ dex，90 分位绝对误差 $\lesssim0.011$。
- Fig. 4 在截止附近不能由 Fig. 2、3 的斜率直接精确相减恢复。Ia 厚线最大差约 0.44。
- 电子和质子低能 acc 纵坐标比约 $5.08\times10^{-5}$，因单位为 arbitrary units，不能直接认定为物理 $K_{ep}$。

建议 CSV 保存 `figure,type,species,alpha,model,component,segment,x,y`，保留断裂路径，禁止跨裁剪缺口插值。

---

## 5. AstroLab 工具箱设计

### 5.1 现有组件复用

| 模块 | 复用内容 |
|---|---|
| `cr_kinematics` | 动量、动能、$\beta$、rigidity 与 $dN/dp\rightarrow dN/dE$ |
| `leptonic_radiation` | `synchrotron_loss_rate`、`ic_loss_rate`、`blackbody_photon_density`，注意返回能量损失率 |
| `transport_1d` | `build_cooling_remap_matrix` 独立守恒交叉验证 |
| `cr_transport`、`cr_diffusion_3d` | 后续 Galactic propagation 接口，本篇主计算无需调用 |
| SciPy / Astropy | `brentq`、`cumulative_trapezoid`、`PchipInterpolator`、`solve_ivp`、物理常数 |

### 5.2 建议新增三个正交模块

| 模块 | 建议接口 | 独立验证 |
|---|---|---|
| `spherical_blast_wave.py` | `swept_mass`、`thin_shell_velocity`、`shock_age` | 均匀介质及风区自相似极限 |
| `diffusive_shock_acceleration.py` | `pressure_normalization`、`free_escape_spectrum`、`acceleration_time`、`escape_kernel` | 压力积分、低能幂律、逃逸恒等式 |
| `momentum_characteristics.py` | `linear_quadratic_loss_map`、`inverse_momentum_jacobian`、`remap_spectrum` | 特征线、粒子数守恒、ODE 对照 |

论文专属磁场切换、爆炸参数、终止条件和图例映射留在 reproduction driver。三模块均有独立物理定义，无需新增依赖。

---

## 6. 可复现性与 L4 验收

**当前判定：完整论文暂按 `partial` 风险规划，物理计算核心具备达到 L4 的条件。**

主要障碍是磁场历史、电子上限、动力学拼接和归一化未充分公开。建议预注册以下分支：

| 维度 | 必保留方案 |
|---|---|
| Explosion | Ia / II / II* |
| Injection | $\alpha=4,4.3$ |
| Magnetic field | Bell + floor / modified resonant / Bell → resonant |
| Duration | 自洽 $t_{\rm rad}$ / 20 kyr / 80 kyr |
| Cooling | 当前场 / flux freezing / 固定注入场 |
| Maximum momentum | 精确 $I(X)$ / Fig. 1 有效常数，电子有无质子上限 |
| Dynamics | 全程 thin-shell / ED–thin-shell 拼接 |

建议 `test/default/paper` 采用 $(N_t,N_p)=(256,192)/(1200,600)/(4800,1200)$，均为规划值。可分离冷却历史时复杂度 $O(N_tN_p)$，CPU 可行，原论文未公布网格。

### V01–V10 独立验证准则

| ID | 验收内容 | 建议阈值 |
|---|---|---|
| V01 | Ia 半径导数及早晚渐近指数 | 相对误差 $<10^{-4}$ |
| V02 | Thin-shell 质量连续、均匀与风区 ST 指数 $2/5,2/3$ | $<0.5\%$ |
| V03 | CR 压力归一化、$I(4)$ 解析积分 | $<10^{-6}$ |
| V04 | 磁场压缩、四条 Fig. 1 标度及振幅 | 图示分支 $<1\%$，物理分支记录偏差 |
| V05 | 式 (12) 隐式根、加速与冷却时间平衡 | 残差 $<10^{-6}$ |
| V06 | 特征线、Jacobian 与独立 ODE | $<10^{-7}$ |
| V07 | 下游粒子数守恒，显式核算网格边界流出 | $<0.1\%$ |
| V08 | 上游逃逸恒等式、双通道求和 | 数值 $<0.5\%$，矢量积分 $<2\%$ |
| V09 | 时间及动量网格加倍，检查截止和 $\Delta q$ | 主谱 $<2\%$，斜率差 $<0.02$ |
| V10 | 11 图 reference 叠加、独立残差与物理结论 | 主谱中位 $<0.05$ dex，平滑区 $\Delta q<0.05$，单列截止偏差 |

所有阈值为 Stage 2 建议，须在实现前冻结比较区间与归一化规则。`main.py` 完全冷启动，reference 仅供 `figures.py`、`verify.py` 使用。

**最终建议：优先复现 Fig. 1、Fig. 2 和 Fig. 4，随后补齐 Fig. 3、5。** 若独立守恒、收敛和物理边界全部通过，且预注册核心图谱达到验收标准，可对明确限定的目标声明 `reproduced + L4`。若关键电子差谱仍依赖未公开参数或人为调幅，应保留 `partial + L4`，明确物理正确性与论文曲线一致性的证据边界。

---

### 原始材料与审计记录

- LaTeX 主稿 :codex-file-citation{path="/tmp/arxiv_2103_02375/src/main.tex" purpose="source"}
- 编译论文 :codex-file-citation{path="/tmp/arxiv_2103_02375/paper.pdf" purpose="source"}
- 旧稿版本对照 :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/main.tex" purpose="source"}
- Fig. 1 :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/vink.pdf" purpose="source"}
- Fig. 2 :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/protons_Ia.pdf" purpose="source"} :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/protons_II.pdf" purpose="source"} :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/protons_IIb.pdf" purpose="source"}
- Fig. 3 :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/electrons_Ia.pdf" purpose="source"} :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/electrons_II.pdf" purpose="source"} :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/electrons_IIb.pdf" purpose="source"}
- Fig. 4 :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/difference_typeIa.pdf" purpose="source"} :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/difference_typeII.pdf" purpose="source"} :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/difference_typeIIb.pdf" purpose="source"}
- Fig. 5 :codex-file-citation{path="/tmp/arxiv_2103_02375/src/PLOTS/electrons_Ia_fig5.pdf" purpose="source"}

本报告基于此前已完成的只读核查整理，未执行新命令，未修改仓库或生成 CSV。