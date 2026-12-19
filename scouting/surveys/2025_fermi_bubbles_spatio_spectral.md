# Stage 1 Survey — Fermi Bubbles

**建议立项，优先复现能量预算、两点辐射谱、3D 几何与冷却时标。** 这篇论文具有较高的 Toolkit 提取价值，而且存在值得独立验证的定量差异。

本次使用 AstroLab 当前版本 `522768e`、仓库 `.conda` 环境、原始 TeX、PNG 和全部五份 Zenodo 数组完成只读计算，未修改任何文件。

文献版本方面，2025 年是预印本首次提交年份，v2 于 2026 年 6 月 26 日提交。[arXiv v2](https://arxiv.org/abs/2511.07066v2) · [OJA 正式论文](https://doi.org/10.33232/001c.164086) · [Zenodo 拟合结果](https://doi.org/10.5281/zenodo.19675422)

---

## 1. Zenodo 数据与能量预算

### 1.1 五份数组的精确定义

全部为 `float64`，行号一一对应，无 NaN 或 Inf。

| 文件 | Shape | 列定义 | 单位 |
|---|---:|---|---|
| `lat_lon.npy` | (39570, 2) | `[b, l]` | deg，deg |
| `proton_fit_EPL.npy` | (39570, 3) | `[A, α, E_cut]` | eV⁻¹，1，GeV |
| `proton_fit_BPL.npy` | (39570, 4) | `[A, E_break, α₁, α₂]` | eV⁻¹，GeV，1，1 |
| `electron_fit_EPL.npy` | (39570, 3) | `[A, α, E_cut]` | eV⁻¹，1，GeV |
| `electron_fit_BPL.npy` | (39570, 4) | `[A, E_break, α₁, α₂]` | eV⁻¹，GeV，1，1 |

关键约定来自 [TeX 第 355–361 行](file:///tmp/arxiv_2511_07066/Fermi_bubble.tex) 与 Fig. 5，并已通过总能量积分交叉验证。

- \(E_0=10\) GeV。
- \(A\) 对应每个像素的粒子数谱归一化 \(dN/dE\)，单位为 eV⁻¹。正文使用了 density 一词，但这里不能再乘像素体积。
- 经度存储为 \(0\!-\!360^\circ\)，需要转换为有符号经度。
- EPL 的 \(A\) 是指数因子之前的归一化。
- BPL 必须保证断点两侧连续。

### 1.2 总能量独立积分

以 GeV 为积分变量，计算

\[
W=1.602176634\times10^{-3}
\sum_i\int_{E_{\min}}^\infty
E\,10^9N_i(E)\,dE.
\]

其中 \(10^9\) 将 eV⁻¹ 转换为 GeV⁻¹。EPL 使用对数能量 Gauss–Legendre 积分至 \(50E_{\rm cut}\)，BPL 使用分段解析积分至无穷。

| 模型 | \(W(>1\,\mathrm{GeV})\) 实算 [erg] | 正文 [erg] | 相对差异 | \(W(>5.6\,\mathrm{GeV})\) 实算 [erg] |
|---|---:|---:|---:|---:|
| Proton EPL | \(1.722105\times10^{57}\) | \(1.7\times10^{57}\) | +1.30% | \(7.871219\times10^{56}\) |
| Proton BPL | \(1.572062\times10^{57}\) | \(1.6\times10^{57}\) | −1.75% | \(7.869098\times10^{56}\) |
| Electron EPL | \(3.574327\times10^{53}\) | \(3.6\times10^{53}\) | −0.71% | \(3.595043\times10^{52}\) |
| Electron BPL | \(3.326353\times10^{53}\) | \(3.3\times10^{53}\) | +0.80% | \(3.473144\times10^{52}\) |

**五个正文基准全部通过有效数字检验。** 两种质子模型在 5.6 GeV 下均得到正文的 \(7.9\times10^{56}\) erg，彼此仅差 0.027%。

质子结果均采用 \(n_{\rm H}=10^{-3}\,\mathrm{cm^{-3}}\)，一般情形乘以 \(n_{\rm H,-3}^{-1}\)。

### 1.3 非零选区与黑线轮廓

这是第一个重要发现。

| 检查项目 | 结果 |
|---|---:|
| HEALPix | RING，NSIDE = 128 |
| 原始选区 | 39,570 pixels |
| 四个拟合数组共同非零 | 20,736 pixels |
| 共同零值 | 18,834 pixels |
| 非零选区立体角 | 1.32536 sr |
| 非零纬度范围 | −63.824° 至 +60.056° |
| 最大绝对经度 | 30.234° |

[Fig. 1 黑线](file:///tmp/arxiv_2511_07066/figs/FB_boundary_revised.png) 与 [Fig. 9 LOS 深度](file:///tmp/arxiv_2511_07066/figs/los_depth_revised.png) 存在明显范围差异。

我对 Fig. 1 黑线进行了近似多边形描迹，并按 Mollweide 投影匹配像素中心。

| 选区 | 像素数 | Proton EPL [erg] | Electron EPL [erg] |
|---|---:|---:|---:|
| Zenodo 非零区 | 20,736 | \(1.7221\times10^{57}\) | \(3.5743\times10^{53}\) |
| 黑线内非零区，近似 | 14,161 | \(1.1799\times10^{57}\) | \(1.8092\times10^{53}\) |

黑线外约有 **6,575 个有效像素**，贡献约 31.5% 的质子能量和 49.4% 的电子能量。

黑线数字化存在边界读图误差，但上述差异足够显著。正文总能量明确支持采用完整非零选区。

另有两个需要保留的异常参数：

- Electron EPL 有 2,584 个像素的 \(E_{\rm cut}>10\) TeV，最大达到 \(3.745\times10^{10}\) GeV。
- Electron BPL 的最大 \(\alpha_2=107.16\)。

这些参数提示部分像素拟合退化，不能静默截断或删除。

---

## 2. 辐射物理与三维几何

### 2.1 两个基准像素

点 b 的位置可直接从 [Fig. 8](file:///tmp/arxiv_2511_07066/figs/ISRF_contribution_revised.png) 标题确定。

| 参数 | 点 a | 点 b |
|---|---:|---:|
| NumPy 行号，0-based | 4322 | 19275 |
| \(b\) [deg] | 44.993880 | 1.193748 |
| \(\ell\) [deg] | 0.375000 | 1.054688 |
| Proton EPL \(A\) [eV⁻¹] | \(9.30610\times10^{43}\) | \(3.11931\times10^{44}\) |
| Proton EPL \(\alpha\) | 2.39183 | 2.52048 |
| Proton \(E_{\rm cut}\) [GeV] | 2761.28 | 3493.17 |
| Electron EPL \(A\) [eV⁻¹] | \(1.07390\times10^{40}\) | \(1.36912\times10^{39}\) |
| Electron EPL \(\alpha\) | 3.28244 | 3.45047 |
| Electron \(E_{\rm cut}\) [GeV] | 2319.04 | 10116.00 |
| Fig. 9 LOS 深度，读图 [kpc] | ≈8.68 | ≈1.24 |

### 2.2 强子与电子 γ 射线谱

实际调用了以下现有模块：

- [hadronic_pp.py](file:///Users/sss/Projects/AstroLab/astrolab/hadronic_pp.py#L763) 的 Kafexhiu 微分截面。
- [hadronic_radiation.py](file:///Users/sss/Projects/AstroLab/astrolab/hadronic_radiation.py#L324) 的粒子谱卷积。
- [leptonic_radiation.py](file:///Users/sss/Projects/AstroLab/astrolab/leptonic_radiation.py#L219) 的完整 Klein–Nishina IC kernel。
- `nuclear_enhancement.py` 的核增强因子。

本次点源通量采用 \(D=8.2/(\cos b\cos\ell)\) kpc，即 a、b 分别为 11.596、8.203 kpc。正文未充分明确 Naima 使用的逐像素距离约定，因此这是需要保留的显式假设。

以下均为 \(E_\gamma^2d\Phi/dE_\gamma\)，单位 \(10^{-14}\,\mathrm{erg\,cm^{-2}\,s^{-1}}\)。

| 点位与模型 | 1.334 GeV | 13.335 GeV | 133.35 GeV |
|---|---:|---:|---:|
| a，正文观测点，读图 | 13.42 | 7.16 | 2.02 |
| a，Proton EPL，纯氢 | 7.83 | 3.92 | 1.25 |
| a，Proton EPL，核增强 | 14.06 | 6.88 | 2.15 |
| a，Proton BPL，核增强 | 13.52 | 7.15 | 2.09 |
| a，Electron EPL，仅 CMB | 0.380 | 0.173 | 0.0331 |
| b，正文观测点，读图 | 81.73 | 33.73 | 8.44 |
| b，Proton EPL，纯氢 | 50.36 | 19.17 | 5.13 |
| b，Proton EPL，核增强 | 90.60 | 33.70 | 8.87 |
| b，Proton BPL，核增强 | 84.19 | 35.20 | 8.60 |
| b，Electron EPL，仅 CMB | 0.0601 | 0.0316 | 0.0128 |

**第二个重要发现：核增强设置直接影响论文的强子归一化。**

TeX 第 128 行声明忽略重核贡献，但纯氢计算系统性偏低。采用 Pythia 8、质子总能量谱转换为截面所需的动能，并使用 Naima 风格的核增强及 \(v=c\) 约定后，两点谱明显更接近原图。

[Naima 辐射源码](https://naima.readthedocs.io/en/latest/_modules/naima/radiative.html) 的核增强系数为 \(1.37,0.29,0.10\)。

建议后续保留两种物理设置分别验算。现有结果支持作者可能沿用了核增强默认行为，但不足以证明其实际调用参数。

### 2.3 ISRF 分量与 KN 抑制

正文采用 [Popescu et al. ISRF](https://doi.org/10.26093/cds/vizier.74702539)，具体要求为：

- \(23\times22\) 的 \((r,z)\) 网格。
- 星光 15 个波长点，尘埃 120 个波长点。
- 星光末三个点进行幂律外推。
- 网格内部双线性插值。
- \(z>10\) kpc 时，\(r<4\) kpc 用末三个高度拟合幂律，\(r>4\) kpc 用 \(z^{-1}\)。
- CMB 温度 2.73 K。

从 Fig. 8 提取以下分量，单位同上。

| 位置与能量 | 星光 | 尘埃 | CMB 读图 | CMB 独立计算 |
|---|---:|---:|---:|---:|
| a，1.334 GeV | 2.71 | 10.16 | 0.377 | 0.380 |
| a，13.335 GeV | 1.04 | 5.66 | 0.171 | 0.173 |
| a，133.35 GeV | 0.176 | ≈1.9 | 0.0325 | 0.0331 |
| b，13.335 GeV | 13.28 | 20.63 | 0.0314 | 0.0316 |
| b，133.35 GeV | 1.95 | 6.71 | 0.0126 | 0.0128 |

**CMB 独立谱与原图达到约 1–2% 一致性。** 星光和尘埃列是数字化参考值，当前资料目录缺少 Popescu 原始空间光谱表，尚未完成这两个分量的独立前向计算。

KN 参数为

\[
\Gamma_e=\frac{4\epsilon E_e}{m_e^2c^4}.
\]

| 种子场 | 代表光子能量 | \(\Gamma_e=1\) 对应电子能量 | 点 a 截断处 \(\Gamma_e\) |
|---|---:|---:|---:|
| 星光 | 1.6 eV | 40.8 GeV | 56.8 |
| 尘埃 | 0.1 eV | 653 GeV | 3.55 |
| 远红外尘埃 | 0.03 eV | 2.18 TeV | 1.07 |
| CMB | 0.00093 eV | 70.2 TeV | 0.033 |

进一步使用 `ic_loss_rate` 对窄带种子场计算点 a 的 KN 损失率与 Thomson 损失率之比，分别得到 **0.0031、0.121、0.346、0.950**。

因此星光抑制及尘埃主导具有清晰的物理依据；但正文将整个 FB 的 IC 损失近似为 Thomson regime，在 TeV 截断附近需要重新量化。

### 2.4 冷却时标存在明确矛盾

使用完整 Planck CMB 和 [ic_loss_rate](file:///Users/sss/Projects/AstroLab/astrolab/leptonic_radiation.py#L285) 计算

\[
t_{\rm IC}(E)=\frac{E}{|\dot E_{\rm IC}|}.
\]

| 位置 | \(E_{\rm cut}\) | 仅 CMB，完整 KN | [Fig. 11](file:///tmp/arxiv_2511_07066/figs/cooling_time_e_revised.png) 色标反演 |
|---|---:|---:|---:|
| a | 2.319 TeV | **0.5372 Myr** | ≈0.943 Myr |
| b | 10.116 TeV | **0.1425 Myr** | ≈0.131 Myr |

**点 a 存在物理上无法通过增加 ISRF 消除的差异。**

对于相同电子能量，

\[
t_{\rm IC,total}\leq t_{\rm IC,CMB}.
\]

Fig. 11 点 a 的时间却比 CMB 单独计算长约 **76%**。加入尘埃和星光只会进一步缩短冷却时间。

建议将此列为最高优先级科学核查项，检查 GAMERA 输入能量、CMB 是否实际纳入、所用参数图版本及场归一化。当前证据尚不能确定具体原因。

### 2.5 强子带内光度

将 20,736 个像素的质子谱求和，再与截面卷积，积分 \(1-316.23\) GeV。

| 模型 | \(L_\gamma\) [erg s⁻¹] |
|---|---:|
| EPL，纯氢 | \(6.537\times10^{37}\) |
| BPL，纯氢 | \(6.536\times10^{37}\) |
| EPL，Naima 风格核增强 | \(1.156\times10^{38}\) |
| BPL，Naima 风格核增强 | \(1.156\times10^{38}\) |
| EPL，近似黑线内，纯氢 | \(4.61\times10^{37}\) |
| 正文观测积分 | \(4.0\times10^{37}\) |

质子积分网格从 700 加密至 1400 点，结果变化约 0.084%。

正文的光度来自 M2 非尘埃观测强度积分，当前计算来自公开粒子拟合谱，两者尚未闭合。需要分开审计选区、距离、核增强和观测能量分箱。

正文后续算术成立：

\[
t_{\rm had}=
\frac{7.9\times10^{56}}
{4\times10^{37}\times2\times3}
=104.3\ \mathrm{Gyr}.
\]

---

## 3. Toolkit 提取建议

现有辐射核已足够支撑主要前向物理，建议新增三个具有明确独立边界的模块。

| 建议模块 | 核心职责 | 独立验证 |
|---|---|---|
| `axisymmetric_geometry.py` | 任意 \(R(z)\) 旋转曲面、射线求交、弦长、LOS 积分 | 球体解析弦长、切线、南北对称性 |
| `radiation_fields.py` | 空间光谱网格、双线性插值、波长到光子能量转换、路径平均 | 黑体总能量、变量变换守恒、均匀场 |
| `spectral_inversion.py` | 像素批量前向折叠、线性振幅解析消元、非线性形状拟合、退化诊断 | 已知参数回收、尺度不变性、相关误差测试 |

EPL/BPL 的能量矩积分也适合提取为通用 `particle_spectra.py`，现有 `broken_powerlaw_sed.py` 应先检查谱定义是否匹配。

### 3D 几何核心

原文 TeX 第 323–336 行给出的边界方程为

\[
r^2(s)=R_0^2-2R_0s\cos b\cos\ell+s^2\cos^2b
=R^2(s\sin b),
\]

其中 \(R_0=8.2\) kpc。求得 \(s_\pm\) 后计算

\[
d=s_+-s_-,
\qquad
\bar u_\lambda=\frac{1}{d}\int_{s_-}^{s_+}u_\lambda(r,z)\,ds.
\]

**主要复现缺口是作者未公开数值化的南北 \(R(z)\) 曲线。** 可以从边界图重建近似曲线，并用 Fig. 9 以及 Zenodo mask 独立验收。应明确记录其几何非唯一性。

空间反演则可利用模型对振幅的线性关系，将每个像素的拟合降维：

\[
A_*=\frac{\sum_j y_j f_j/\sigma_j^2}
{\sum_j f_j^2/\sigma_j^2}.
\]

这对 20,736 像素的批量计算很有价值。原文已明确指出相邻能量箱误差相关，所以 reduced \(\chi^2\) 主要用于模型相对比较。

---

## 4. 真实数据冷启方案

### 无损压缩已经实测可行

本次在内存中完成了压缩及解压回读验证。

| 方案 | 大小 | 结果 |
|---|---:|---|
| 非零像素全部 16 列 float64 | 2,654,208 B | 超出目标 |
| 普通 NPZ 压缩，含索引 | 2,291,012 B | 超出目标 |
| **float64 字节重排 + NPZ + uint16 行号** | **1,890,413 B，1.803 MiB** | **逐值完全一致** |

因此可以保存全部有效参数和坐标，无需降低浮点精度。尤其不要直接将 \(A\) 转为 float32，其数量级会导致溢出。

### 建议目录

```text
reproductions/2026_fermi_bubbles/
├── main.py
├── figures.py
├── verify.py
├── meta.yaml
└── reference/
    ├── zenodo_fits.npz
    ├── fig8_sed.csv
    ├── fig9_depth.csv
    └── fig11_cooling.csv
```

- `main.py` 从物理模型冷启，用明确声明的代表参数执行前向计算。
- `verify.py` 读取真实 Zenodo 数据，独立验证能量矩、掩膜、两点谱与带内光度。
- `figures.py` 叠加公开参考点和 `This work`。
- `meta.yaml` 记录 DOI、原文件校验和、压缩变换、坐标约定、数字化误差及许可。

仓库的 `scripts/run_reproductions.py` 虽然存在 `cold_run_reference` 机制，本项目仍建议遵守 AGENTS.md 对 `main.py` 禁读 `reference/` 的规定。

**许可限制**：本次未能从 Zenodo 页面独立核实具体再分发许可证。正式提交完整压缩数据前需要确认其许可与署名条款。若无法确认，优先保留可引用的少量数值基准和公开数据提取说明。

### CPU 实测与目标

在当前机器上，单次全新 Python 进程完成数组加载、无损压缩回读、全部能量积分、两点辐射核、完整 mask 强子光度及网格加密，实测 **1.253 s**。

因此 `<20 s` 的 test scale 有充足余量，但该计时尚未包含完整 Popescu 网格、绘图及逐像素非线性重拟合。

---

## 5. 最终立项判断

| 复现目标 | 可行性 | 验收建议 |
|---|---|---|
| Zenodo 总能量 | 很高，已验证 | 正文有效数字全部一致 |
| Fig. 5–7 参数分布 | 很高 | 全像素参数和掩膜一致 |
| Fig. 4、8 两点辐射谱 | 高 | CMB 误差 <3%，核增强单独报告 |
| Fig. 9–10 三维几何与能量密度 | 中等 | 明确记录边界重建误差 |
| Fig. 11 冷却时间 | 高科学价值 | 保留 CMB 冷却上界检验 |
| 全部 M2 像素重新拟合 | 后续阶段 | 需要原始 M2 观测及 Popescu 数据 |

**建议 Stage 2 将目标定为 `partial reproduction + independent physics audit`，预期达到 L3–L4。**

最值得保留的三个独立发现是：

1. **20,736 个非零像素精确解释了正文全部能量预算，但与手绘轮廓选区存在显著差异。**
2. **核增强显著改善两点强子谱的一致性，提示正文物理描述与实际计算设置可能存在差距。**
3. **点 a 的 Fig. 11 冷却时间超过 CMB 单独给出的物理上限约 76%，应作为独立科学核查结果保留。**

以上均为只读调研结果，未生成或修改仓库文件。