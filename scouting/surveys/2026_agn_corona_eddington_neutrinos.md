# Stage 1 Deep Survey — AGN Coronae, Eddington-Ratio Distributions & Diffuse Neutrinos

- **Paper** — Yu-Jia Wei, Demma Al-Fadhel & Kohta Murase (2026), *Impacts of the Eddington Ratio Distribution on High-Energy Neutrino and Gamma-Ray Emission from Coronae of Active Galactic Nuclei*
- **arXiv** — [2612.49088v1](https://arxiv.org/abs/2612.49088v1)
- **Slug** — `2026_agn_corona_eddington_neutrinos`
- **Priority** — Tier 1 · Second paper in the AGN-corona series
- **Recommended status** — `partial`
- **Target evidence** — L4 for population construction and cosmological integration, L2–L4 for explicitly scoped emission benchmarks.
- **Source** — `.cache/2612.49088/ms.tex`, `ref.bib`, five vector figure PDFs.
- **Companion code** — [Murase MKM20 AGN Corona Multimessenger Model](https://github.com/pegasuskmurase/ModelTemplates/tree/main/AGNcoronaMM_MKM20model), cited in `ref.bib`. Exact revision, license and correspondence to the present calculation remain unverified.

## 1. Executive assessment

**Strongly recommend proceeding.** The principal transferable contribution is the construction of a joint AGN population distribution and its convolution with arbitrary source-frame multimessenger spectra. This complements the first Karavola paper by extending individual-source modelling to cosmological populations.

Two important corrections emerge from the source audit.

1. **The population model is independent of the coronal emission model, but `ms.tex` does not contain all numerical inputs required to reconstruct it.** Wright, Ueda and Zou parameters must be obtained from their original publications or accompanying data products.
2. **The representative multimessenger spectra require substantially more physics than Table 1 specifies.** The paper relies on an existing numerical emission framework incorporating stochastic acceleration, particle transport and electromagnetic cascades.

| Scientific component | Feasibility | Recommended evidence |
|---|---|---|
| Hybrid bolometric correction and black-hole mass mapping | Fully specified | L4 |
| Joint AGN density and conditional ERDF | High after acquiring upstream inputs | L4 |
| Effective Eddington-ratio fit | Fully specified analytic benchmark | L4 |
| Cosmological background integration | Fully specified given source spectra | L4 |
| Energy-dependent population decomposition | Fully specified given source spectra | L4 |
| Stochastic proton acceleration | Requires additional prescriptions | L3–L4 for independent implementation |
| Absolute neutrino and escaping photon spectra | External model dependency | L2 comparison, conditional on solver |
| Appendix B calibration | Partially specified | Partial |
| IceCube NGC 1068 likelihood inference | Separate NuSrcAgent analysis | Out of scope |

The appropriate initial repository status is **`partial`**, with a clearly defined L4 population-and-integration core. Upgrading to `reproduced` requires independently establishing agreement for the paper's central emission predictions.

---

## 2. Governing equations and source audit

### 2.1 Equation numbering correction

The supplied equation references differ from the numbering obtained by counting the active `equation` and `align` environments in `ms.tex`.

| Source equation | Quantity | `ms.tex` lines |
|---|---|---|
| 1 | Joint AGN density | 172–174 |
| 2–3 | Duras / Hopkins corrections | 178–186 |
| 4–5 | Black-hole mass relation | 191–199 |
| 6–7 | Hybrid accretion distribution | 205–217 |
| 8–9 | Raw and normalized joint densities | 220–239 |
| 10 | Conditional Eddington-ratio PDF | 244–247 |
| 11 | Effective Eddington ratio, mode | 285–288 |
| 12 | Broken-power-law fit | 290–298 |
| 13–14 | ERDF and XLF marginalizations | 309–322 |
| 15–16 | Power-law and stepped coronal radii | 339–351 |
| 17 | Cosmological intensity | 383–389 |
| 18 | Source-frame neutrino peak | 456–459 |
| 19–20 | Integrated neutrino and photon luminosities | 461–466 |
| 21–23 | Contribution weights, effective properties, redshift Jacobian | 525–539 |

Use the TeX labels as durable identifiers during implementation. In particular, `eq:diffuse_intensity` is the cosmological integral.

### 2.2 Joint AGN population

Define

\[
x=\log_{10}L_X,\qquad
u=\log_{10}\lambda_{\rm Edd},\qquad
m=\log_{10}(M_\star/M_\odot).
\]

Here \(L_X\) is the intrinsic **2–10 keV** luminosity in \(\mathrm{erg\,s^{-1}}\).

\[
\tilde\rho_{\rm AGN}(x,u;z)
=\frac{d^2\rho_{\rm AGN}}{dx\,du},
\qquad
[\tilde\rho_{\rm AGN}]
=\mathrm{Mpc^{-3}\,dex^{-2}}.
\]

The Eddington ratio is bolometric,

\[
\lambda_{\rm Edd}
=\frac{L_{\rm bol}}{1.26\times10^{38}(M_{\rm BH}/M_\odot)}.
\]

This distinction matters when sharing interfaces with the first paper.

#### Hybrid bolometric correction

Solve the implicit relation \(L_{\rm bol}=k_X(L_{\rm bol})L_X\).

\[
k_X=
\begin{cases}
10.96\left[1+
\left(\dfrac{\log_{10}(L_{\rm bol}/L_\odot)}{11.93}\right)^{17.79}
\right],&L_X\le10^{45},\\[6pt]
10.83\,b^{0.28}+6.08\,b^{-0.02},&L_X>10^{45},
\end{cases}
\]

where \(b=L_{\rm bol}/(10^{10}L_\odot)\).

Use a bracketed root solver in logarithmic luminosity. The branch selection depends on \(L_X\).

**Numerical check**, adopting \(L_\odot=3.828\times10^{33}\,\mathrm{erg\,s^{-1}}\).

| \(L_X\) | Duras \(k_X\) | Hopkins \(k_X\) |
|---:|---:|---:|
| \(4\times10^{43}\) | 14.39845 | 35.42684 |
| \(10^{45}\) | 99.07870 | 104.42429 |
| \(10^{46}\) | 1122.973 | 244.9402 |

The hybrid prescription introduces a genuine approximately **5.4% jump** at \(10^{45}\,\mathrm{erg\,s^{-1}}\). Preserve it in the unsmoothed calculation. The extreme Duras extrapolation illustrates the motivation for the high-luminosity branch.

#### Black-hole mass relation

\[
M_{\rm BH}
=10^{7.45}M_\odot
\left(\frac{M_\star}{10^{11}M_\odot}\right)^{1.05}
+1.29\times10^7M_\odot
\left(\frac{L_X}{10^{44}}\right)^{0.83}.
\]

The second term is an **additive mass correction in linear units**.

Writing it as \(\Delta M\), the inverse mapping is

\[
M_\star=10^{11}M_\odot
\left[
\frac{M_{\rm BH}-\Delta M}{10^{7.45}M_\odot}
\right]^{1/1.05}.
\]

Physical support requires \(M_{\rm BH}>\Delta M\), followed by the stellar-mass domain cut.

#### Analytic Jacobian — high-value verification hook

Since \(\log_{10}\lambda_X=x-m\), the determinant simplifies exactly to

\[
\boxed{
\mathcal J
=\left|\frac{\partial m}{\partial u}\right|_x
=\frac{M_{\rm BH}}
{1.05(M_{\rm BH}-\Delta M)}
}
\]

This result follows directly from the published transformation and is useful for both implementation and independent finite-difference verification.

The apparent divergence near \(M_{\rm BH}=\Delta M\) must be handled through physical support and the finite stellar-mass domain. An alternative conservative implementation integrates in \(m\) and remaps probability mass into \(u\) bins.

#### Hybrid specific-accretion-rate distribution

\[
\lambda_X=L_X/M_\star
\quad[\mathrm{erg\,s^{-1}}M_\odot^{-1}].
\]

- \(\log_{10}\lambda_X\ge31.5\) — Zou et al. (2024) broken power law.
- \(27\le\log_{10}\lambda_X<31.5\) — Zou et al. (2025) Box–Cox extension.
- At each \((M_\star,z)\), adjust the low-rate amplitude and location parameter \(\mu\) to enforce continuity and

\[
\int_{27}^{\infty}p_{\rm hybrid}(v\mid M_\star,z)\,dv=1.
\]

The below-break extension is explicitly phenomenological at high redshift, because its observational calibration uses galaxies within 50 Mpc.

#### Raw density and XLF normalization

\[
\rho_i(x,u;z)
=\mathcal J\,\phi_{\star,\mathrm{W18}}(m,z)
p_{\rm hybrid}(x-m\mid m,z),
\]

\[
\boxed{
\tilde\rho(x,u;z)
=\phi_{X,\mathrm{U14}}(x,z)
\frac{\rho_i(x,u;z)}
{\int \rho_i(x,u';z)\,du'}
}
\]

and

\[
P_\lambda(x,z)
=\frac{\tilde\rho(x,u;z)}
{(\ln10)\lambda\phi_X(x,z)}.
\]

The three related quantities \(P_\lambda\), \(\lambda P_\lambda\) and \((\ln10)\lambda P_\lambda\) are densities per unit \(\lambda\), \(\ln\lambda\) and \(\log_{10}\lambda\), respectively.

| Domain | Published prescription |
|---|---|
| Stellar mass | \(9.5\le m\le12\) |
| Population redshift | \(0.05<z\le4\) |
| Local extension | Adopt the \(z=0.05\) distribution for \(0<z\le0.05\) |
| Population luminosity lower bound | \(L_X\ge10^{41}\,\mathrm{erg\,s^{-1}}\) |
| Background luminosity domain | \(10^{42}\le L_X\le10^{46}\) |

#### B-spline smoothing

`ms.tex:249` specifies sequential curvature-penalized cubic B-spline fits to

\[
\ln[(\ln10)\lambda P_\lambda]
\]

along \(x\), \(u\), then \(\log_{10}(1+z)\), targeting **eight effective degrees of freedom** per one-dimensional fit.

Only positive-density regions are fitted. Renormalize per \((x,z)\) after all three operations and restore the Ueda XLF.

Important unresolved choices include knot placement, grid spacing, penalty definition, endpoint conditions and disconnected positive-support treatment. Eight effective degrees of freedom does not imply eight spline coefficients.

### 2.3 Missing upstream inputs

**Appendix B does not provide a complete parameter compilation.**

| Dependency | What `ms.tex` provides | Missing for exact reconstruction |
|---|---|---|
| Duras+2020 / Hopkins+2007 | Full equations and switch | Solar luminosity convention |
| Reines & Volonteri 2015 | Full adopted relation | None material |
| Wright+2018 | Double Schechter, Table A3, quadratic redshift regressions | Numerical regression coefficients and exact adopted parameter conventions |
| Ueda+2014 | Intrinsic hard XLF, LDDE attribution | LDDE parameters, evolution branches and normalization |
| Zou+2024 | Broken power law, matching threshold | Functional coefficients or fitted distributions versus mass and redshift |
| Zou+2025 | Box–Cox extension, matching conditions | Complete transformation and fitted shape parameters |
| BASS22 | All-AGN ERDF, Table E2 | Numerical ERDF and corresponding calibration XLF |
| Population smoothing | Ordering, cubic penalty, target EDF | Exact numerical realization |

Acquiring and auditing these upstream inputs should be the first Stage 2 milestone. No numerical values should be inferred by fitting the target curves when published inputs are available.

### 2.4 Appendix B calibration

`ms.tex:665–670` specifies a two-stage calibration.

1. Construct the local ERDF averaged over \(0.01<z<0.3\) using comoving-volume weighting, the BASS-compatible Duras correction and corresponding BASS XLF.
2. Scan \(10^3\le A_M/M_\odot\le10^{11}\), \(-1\le\beta_M\le3\), minimizing mean squared log-density residuals. This yields

\[
(A_{M,0},\beta_{M,0})=(1.84\times10^7M_\odot,0.221).
\]

3. Refine over \(\pm0.75\) dex in \(A_M\) and \(\pm0.75\) in \(\beta_M\).
4. Require agreement within 0.7 dex at every ERDF fitting point and \(\lambda_{\rm Edd}^{\rm eff}<30\) over \(10^{42}\)–\(10^{46}\,\mathrm{erg\,s^{-1}}\).
5. Adopt \((1.29\times10^7M_\odot,0.83)\).

**Ambiguity.** Appendix B describes a redshift-integrated population-density-weighted **mean**, whereas the main text defines a fixed-redshift **mode per dex**. The scan resolution and unique selection criterion among accepted pairs are also unspecified. Use the published final parameters for the main reproduction and treat recalibration as a separate experiment.

---

## 3. Effective Eddington ratio and NGC 1068

The fixed-redshift effective value is

\[
\lambda_{\rm Edd}^{\rm eff}(L_X,z)
=\operatorname*{arg\,max}_{\lambda}\tilde\rho(x,u;z).
\]

The \(z=0\) fit is

\[
\lambda_{\rm Edd}^{\rm eff}\simeq
0.11\frac{k_X}{20}
\begin{cases}
(L_X/L_X^b)^{0.97},&L_X\le L_X^b,\\
(L_X/L_X^b)^{0.53},&L_X>L_X^b,
\end{cases}
\]

with \(L_X^b=1.4\times10^{43}\,\mathrm{erg\,s^{-1}}\) and reported RMS \(0.06\) dex.

### Independent numerical check

For NGC 1068, the paper adopts \(D_L=10\) Mpc, \(L_X=4\times10^{43}\,\mathrm{erg\,s^{-1}}\) and \(M_{\rm BH}=10^7M_\odot\).

| Quantity | Calculated value |
|---|---:|
| Hybrid \(k_X\) | 14.39845 |
| \(L_{\rm bol}\) | \(5.75938\times10^{44}\,\mathrm{erg\,s^{-1}}\) |
| Individual-source \(\lambda_{\rm Edd}\) | **0.457094** |
| Hopkins-only \(\lambda_{\rm Edd}\) | 1.12466 |
| Population broken-power-law fit | **0.138141** |
| Population \(z=0\) blue curve, vector extraction | **0.124375** |

The quoted NGC 1068 value of 0.46 is internally consistent. Its difference from the population fit is physically meaningful. The source has a specified black-hole mass, while the fit summarizes the population distribution at the same luminosity.

The direct curve and analytic fit differ by approximately 0.046 dex at this luminosity, consistent with the reported global RMS.

A second useful diagnostic occurs at \(L_X=10^{46}\). The analytic fit gives 43.85, whereas the vector curve gives 30.80. The Appendix B limit of 30 therefore needs careful interpretation in terms of the statistic actually constrained. Do not impose an artificial cap on the fitted relation.

---

## 4. Turbulent AGN corona model

### 4.1 Geometry and radius conventions

\[
R_{\rm S}=\frac{2GM_{\rm BH}}{c^2},\qquad
\mathcal R=\frac{R_{\rm cor}}{R_{\rm S}},\qquad
H=\frac{R_{\rm cor}}{\sqrt3}.
\]

**Critical cross-paper conversion**

\[
\boxed{\tilde R_{\rm Karavola}=2\mathcal R_{\rm Wei}}
\]

| Wei et al. | Karavola convention |
|---:|---:|
| \(\mathcal R=3\) | \(R=6r_g\) |
| \(\mathcal R=30\) | \(R=60r_g\) |

The reconnection-zone scale and global coronal radius may additionally represent different physical regions even after unit conversion.

The two prescriptions are

\[
\mathcal R_{\rm PL}
=3\left(\frac{\lambda_{\rm Edd}}{0.46}\right)^{-0.42},
\]

\[
\mathcal R_{\rm step}
=\begin{cases}
30,&\lambda_{\rm Edd}<0.4,\\
3,&\lambda_{\rm Edd}\ge0.4.
\end{cases}
\]

The power-law normalization uses NGC 1068. The step threshold is associated with the population ERDF break.

### 4.2 Table 1 — exact transcription

| Model | Radius | \(q\) | \(\eta_{\rm tur}\) | \(f_{\rm inj}^{1\,\rm TeV}\) | \(\alpha\) | \(\beta\) | \(\xi_{e,\rm nth}^{L}\) | \(s_e\) | \(\gamma_{e,\max}\) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A′ | PL | 5/3 | 18 | \(4.0\times10^{-5}\) | 0.1 | 1.0 | 1.5 | 2.1 | \(10^4\) |
| C′ | Step | 2.0 | 2.0 | \(6.5\times10^{-5}\) | 0.1 | 0.3 | 3 | 2.1 | \(10^4\) |
| D′ | Step | 1.9 | 3.6 | \(3.3\times10^{-5}\) | 0.1 | 0.5 | 2 | 2.1 | \(10^4\) |

All models inject protons at 1 TeV.

### 4.3 Magnetic field, acceleration and emission

The magnetic closure is

\[
U_B=\frac{B^2}{8\pi}=\frac{P_{\rm th}}{\beta}.
\]

The approximate magnetic luminosity is

\[
L_B\simeq8.5\times10^{43}
\tau_{\rm T,-0.4}\zeta_e^{-1}
\mathcal R_1^{-1/2}\beta^{-3/2}M_{\rm BH,7.5}
\ \mathrm{erg\,s^{-1}},
\]

with \(\zeta_e=1\). Check the stated magnetic-power condition \(L_X<L_B\) across the full source grid.

The stochastic acceleration model adopts

\[
D_{\varepsilon_p}\propto\eta_{\rm tur}^{-1}\varepsilon_p^q.
\]

Steady-state proton transport includes diffusion in energy, radiative and hadronic losses, spatial diffusion and radial infall.

Radiation ingredients include:

- Thermal Comptonized cutoff power law normalized to intrinsic 2–10 keV luminosity.
- Eddington-dependent \(\Gamma_X\) and \(\varepsilon_{X,\rm cut}\).
- \(k_BT_e=\varepsilon_{X,\rm cut}/2\).
- Optical/UV disk template.
- \(pp\), \(p\gamma\), Bethe–Heitler losses and secondary production.
- Primary electron/positron power-law injection with
  \(\gamma_{e,\rm tr}=1+6.79\,k_BT_e/(m_ec^2)\).
- Electron radiative cooling, internal \(\gamma\gamma\) absorption and electromagnetic cascades.

For \(k_BT_e=256\) keV, \(\gamma_{e,\rm tr}\simeq4.40\), consistent with the source.

The electron injection normalization \(\xi_{e,\rm nth}^{L}=L_{e,\rm nth}^{\rm inj}/L_X\) is distinct from the equilibrium kinetic-energy-density fraction \(\xi_{e,\rm nth}^{U}\). The former may exceed unity.

**Missing closure.** The source does not give the full acceleration normalization, Fokker–Planck coefficients and boundaries, escape prescriptions, \(f_{\rm inj}\)-to-power conversion, spectral templates, cascade kernels or numerical energy grids. These must be recovered from the cited code and literature or replaced by explicitly documented independent approximations.

### 4.4 Magnetization–turbulence degeneracy

At fixed geometry,

\[
B\propto\beta^{-1/2},\qquad
\sigma_p\simeq(3\mathcal R\beta)^{-1},
\]

\[
t_{\rm acc}\propto
\eta_{\rm tur}
\left[\beta+(3\mathcal R)^{-1}\right]
\beta^{(2-q)/2}.
\]

Constant acceleration time implies

\[
\eta_{\rm tur}\propto
\frac{\beta^{(q-2)/2}}
{\beta+(3\mathcal R)^{-1}}.
\]

The empirically selected approximately peak-intensity-matched sequences instead yield

| Model | Fitted exponent in \(\eta_{\rm tur}\propto\beta^a\) |
|---|---:|
| A′ | −0.48 |
| C′ | −0.71 |
| D′ | −0.79 |

These are useful emergent diagnostics. They depend on synchrotron cooling, escape and population integration in addition to acceleration. The published sequences restrict \(\eta_{\rm tur}\ge1\).

---

## 5. Cosmological integration and effective contributors

Adopt flat \(\Lambda\)CDM with

\[
(H_0,\Omega_m,\Omega_\Lambda)
=(70\,\mathrm{km\,s^{-1}\,Mpc^{-1}},0.3,0.7).
\]

For \(h(z)=\sqrt{\Omega_m(1+z)^3+\Omega_\Lambda}\) and emitted energy \(\varepsilon=(1+z)E\),

\[
\boxed{
\Phi(E)=
\frac{c}{4\pi H_0}
\int_0^4\frac{dz}{h(z)}
\int dx\,du\,
f_{\rm CT}\tilde\rho(x,u;z)
\frac{L_\varepsilon(x,u)}{\varepsilon}
}
\]

where \(L_\varepsilon\) is energy luminosity per unit emitted energy.

For a tabulated source SED \(S(\varepsilon)=\varepsilon L_\varepsilon\),

\[
E^2\Phi(E)=
\frac{c}{4\pi H_0}
\int\frac{dz\,dx\,du}{h(z)(1+z)^2}
f_{\rm CT}\tilde\rho\,
S[(1+z)E].
\]

This equivalent expression is an especially useful redshift-factor regression test.

| Component | \(\log_{10}L_X\) | \(\lambda_{\rm Edd}\) | \(z\) | \(f_{\rm CT}\) |
|---|---|---|---|---:|
| CXB | 42–46 | Full supported distribution | 0–4 | 1.5 |
| EGB | 42–46 | 0.003–10 | 0–4 | 1.5 |
| ENB | 42–46 | 0.003–10 | 0–4 | 1.5 |

Do not renormalize the conditional PDF after applying the nonthermal emission cut. The excluded source population retains its original statistical weight.

The source-frame diagnostics are

\[
\varepsilon_\nu^{\rm pk}
=\arg\max_{\varepsilon_\nu}
[\varepsilon_\nu L_{\varepsilon_\nu}],
\]

and the integrations of \(L_\varepsilon\,d\varepsilon\) over 1–100 TeV for all-flavor neutrinos and 1–100 MeV for escaping photons.

### Energy-dependent effective population

\[
\mathcal W_\nu(E;z,x,u)=
\frac{d^3(E^2\Phi_\nu)}{dz\,dx\,du},
\]

\[
Y^{\rm eff}(E)
=\operatorname*{arg\,max}_Y
\left[\frac{d(E^2\Phi_\nu)}{d\log_{10}Y}\right],
\qquad
Y\in\{\lambda_{\rm Edd},L_X,z\}.
\]

For redshift,

\[
\frac{d(E^2\Phi_\nu)}{d\log_{10}z}
=(\ln10)z\int dx\,du\,\mathcal W_\nu.
\]

The redshift Jacobian is mandatory. All three diagnostics are marginal modes. Their numerical convergence can be weaker than that of the integrated intensity when multiple peaks exchange dominance.

The key physical prediction is that increasingly energetic neutrinos preferentially trace lower-\(\lambda_{\rm Edd}\), lower-luminosity and lower-redshift sources. The high-energy tail above approximately 100 TeV is particularly sensitive to the low-accretion-rate boundary.

---

## 6. Four target figures and vector-extracted benchmarks

**Extraction method.** Directly decompressed the Matplotlib PDF content streams with Python `zlib`, identified clipping rectangles and tick coordinates, selected stroked paths by color and dash pattern, and interpolated in plotted coordinates. No rasterization was performed.

The following are numerical anchors of the published vector paths. The displayed precision records the extraction, not the physical uncertainty or original solver precision. Use these exclusively as independent comparison benchmarks.

### Target 1 — Fig. 2, effective Eddington ratio

`effective_lambda_vs_mayers.pdf`

Log–log plot over \(10^{42}\)–\(10^{46}\,\mathrm{erg\,s^{-1}}\). Blue solid is the local population mode, blue shading spans \(0\le z\le4\), orange and pink dashed curves represent Mayers and Shen.

| \(L_X\) | Population \(z=0\) | Mayers | Shen |
|---:|---:|---:|---:|
| \(10^{42}\) | 0.00462649 | 0.0252117 | 0.00535853 |
| \(10^{43}\) | 0.0479107 | 0.0719788 | 0.0163962 |
| \(4\times10^{43}\) | 0.124375 | 0.153464 | 0.0340976 |
| \(10^{44}\) | 0.242981 | 0.290305 | 0.0589946 |
| \(10^{45}\) | 6.29278 | 4.08106 | 0.381247 |
| \(10^{46}\) | 30.7992 | 26.5371 | 1.71617 |

**Primary population challenge.** Recover the slope change, high-luminosity behavior and redshift envelope from the independently constructed density.

### Target 2 — Fig. 3, ERDF and XLF

`lx_integrated_lambda_vs_bass2022.pdf`  
`xlf_full_table_vs_ueda14.pdf`

Both panels use density per dex in \(\mathrm{Mpc^{-3}}\).

**Panel (a) — ERDF**

| \(\lambda_{\rm Edd}\) | \(z=0.3\) | \(z=2\) | \(z=3.5\) |
|---:|---:|---:|---:|
| 0.01 | \(6.05036\times10^{-4}\) | \(2.16652\times10^{-4}\) | \(1.60823\times10^{-4}\) |
| 0.1 | \(1.06930\times10^{-4}\) | \(7.51145\times10^{-5}\) | \(4.24451\times10^{-5}\) |
| 1 | \(8.05951\times10^{-7}\) | \(2.52201\times10^{-5}\) | \(8.84711\times10^{-6}\) |

Despite the filename, the current vector figure contains the three model redshift curves. Do not interpret these as BASS measurements.

**Panel (b) — XLF**

| \(L_X\) | \(z=0.3\) | \(z=2\) | \(z=3.5\) |
|---:|---:|---:|---:|
| \(10^{42}\) | \(5.10696\times10^{-4}\) | \(1.59321\times10^{-4}\) | \(8.67233\times10^{-5}\) |
| \(10^{44}\) | \(4.48404\times10^{-6}\) | \(3.87334\times10^{-5}\) | \(1.21208\times10^{-5}\) |

Recovering the XLF is an imposed normalization test. The ERDF carries substantially more independent information about the population construction.

### Target 3 — Fig. 7, representative diffuse multimessenger backgrounds

`diffuse_flux_representative_power_law_model_A_C_D.pdf`

Axes span \(10^{-4}\)–\(10^8\) GeV and \(10^{-10}\)–\(10^{-4}\,\mathrm{GeV\,cm^{-2}\,s^{-1}\,sr^{-1}}\).

Solid, dashed and dotted paths correspond to A′, C′ and D′. Blue denotes all-flavor neutrinos, red nonthermal photons and black total photons.

**All-flavor \(E_\nu^2\Phi_\nu\)**

| Observed energy | A′ | C′ | D′ |
|---|---:|---:|---:|
| 10 TeV | \(1.83878\times10^{-7}\) | \(1.07634\times10^{-7}\) | \(1.07792\times10^{-7}\) |
| 100 TeV | \(5.09435\times10^{-8}\) | \(6.36642\times10^{-8}\) | \(6.49197\times10^{-8}\) |
| 1 PeV | \(1.78334\times10^{-9}\) | \(7.21131\times10^{-9}\) | \(7.97137\times10^{-9}\) |

**Nonthermal \(E_\gamma^2\Phi_\gamma\)**

| Observed energy | A′ | C′ | D′ |
|---|---:|---:|---:|
| 0.1 MeV | \(2.83145\times10^{-6}\) | \(2.97052\times10^{-6}\) | \(2.57468\times10^{-6}\) |
| 1 MeV | \(1.26688\times10^{-6}\) | \(1.38229\times10^{-6}\) | \(1.25134\times10^{-6}\) |
| 10 MeV | \(7.55983\times10^{-8}\) | \(1.77152\times10^{-7}\) | \(1.72970\times10^{-7}\) |

These anchors expose the strong separation between the turbulence prescriptions at PeV energies.

The plotted factor-of-two bands describe population systematics. They should remain separate from numerical convergence tolerances.

### Target 4 — Fig. 8, energy-dependent effective AGN contributors

`energy_dependent_agn_population_contributions_model_A_C_D.pdf`

Three panels over \(10^3\)–\(10^7\) GeV. The left and middle panels have logarithmic vertical axes. The right panel uses linear redshift.

| Model | \(E_\nu\) | \(\lambda_{\rm Edd}^{\rm eff}\) | \(L_X^{\rm eff}\,[\mathrm{erg\,s^{-1}}]\) | \(z^{\rm eff}\) |
|---|---:|---:|---:|---:|
| A′ | 10 TeV | 0.300169 | \(7.49279\times10^{43}\) | 1.10796 |
| A′ | 100 TeV | 0.0497225 | \(1.75169\times10^{43}\) | 0.739883 |
| A′ | 1 PeV | 0.0137732 | \(6.48524\times10^{42}\) | 0.516396 |
| C′ | 10 TeV | 0.174923 | \(1.92954\times10^{43}\) | 0.848441 |
| C′ | 100 TeV | 0.0143533 | \(2.22483\times10^{42}\) | 0.550896 |
| C′ | 1 PeV | 0.00789115 | \(1.37713\times10^{42}\) | 0.420836 |
| D′ | 10 TeV | 0.388273 | \(3.16773\times10^{43}\) | 0.925381 |
| D′ | 100 TeV | 0.0137539 | \(2.62979\times10^{42}\) | 0.572617 |
| D′ | 1 PeV | 0.00652333 | \(1.79234\times10^{42}\) | 0.429581 |

The caption explicitly states that these curves are smoothed for display. Compare broad trends and peak locations while retaining the underlying unsmoothed numerical modes.

---

## 7. Numerical pitfalls and source errata

| Priority | Location | Finding and decisive test |
|---|---|---|
| Critical | 333–351 | \(R_{\rm S}=2r_g\). Verify \(\mathcal R=3\rightarrow6r_g\) explicitly. |
| Critical | 219–249 | Logarithmic Jacobian and PDF conventions. Verify both per-dex and per-\(\lambda\) normalization independently. |
| Critical | 383–393 | Source-frame spectral convention. Compare the \(L_\varepsilon/\varepsilon\) and SED formulations of the intensity. |
| Critical | 506–509 | CXB and ENB/EGB have different \(\lambda\) support. Check that restricted contributions retain their original population normalization. |
| High | 665–670 | Appendix B mean versus main-text mode. Compute both and document their differences. |
| High | 249 | EDF, endpoint treatment and grid are underspecified. Perform independent smoothing sensitivity tests. |
| High | 177–188 | Hybrid correction jumps at \(10^{45}\). Split quadrature or place an explicit breakpoint. |
| High | 543 | Optical/UV template changes near \(\lambda\simeq0.1\), independently of the radius transition at 0.4. Resolve both. |
| High | 525–539 | Redshift marginal requires \(z\ln10\). Test against integration in uniformly spaced \(\log_{10}z\). |
| Medium | 652–653 | Appendix A uses original Model A, single effective \(\lambda\) and \(z_{\max}=5\). Keep separate from representative A′. |
| Medium | 475 | NGC 1068 inferred luminosity and model prediction are different quantities. Preserve both. |

Additional textual errors:

- `ms.tex:116` — `Eddingto` → `Eddington`.
- `ms.tex:336–337` — repeated NGC 1068 normalization sentence.
- `ms.tex:407` — Table 1 caption `rotons` → `Protons`.
- `ms.tex:469` — `enerally` → `generally`.
- `ms.tex:583` — `turubulent` → `turbulent`.
- `ms.tex:112` — submission date says 24 December 2023, inconsistent with the supplied 2026 arXiv record. Treat as stale metadata.

The NGC 1068 external inference reports \(L_\nu^{1-100\,\rm TeV}\simeq1.8\times10^{42}\,\mathrm{erg\,s^{-1}}\), with projected \(2\sigma\) range \((0.4–3)\times10^{42}\). The three representative diffuse-model parameter sets predict approximately \((0.4–0.5)\times10^{42}\,\mathrm{erg\,s^{-1}}\).

---

## 8. Orthogonal `astrolab/` toolkit extraction

The first Karavola survey already proposes `coronal_reconnection.py` and `photomeson.py`. Neither currently appears in the local `astrolab/` directory. Coordinate their interfaces before implementation.

### Shared primitives

| Module | Reuse and boundary |
|---|---|
| `coronal_reconnection.py` | Reuse gravitational scales, compactness, X-ray spectral normalization and generic photon-field utilities. Keep reconnection-specific injection and magnetic closure separate from turbulent acceleration. |
| `photomeson.py` | Reuse arbitrary-field \(p\gamma\) interaction and cooling kernels, Bethe–Heitler cooling, meson survival and neutrino production. |
| Existing `hadronic_pp.py` / `hadronic_radiation.py` | Audit applicable energy domains and secondary conventions before reuse. |
| Existing `radiation_fields.py` / `leptonic_radiation.py` | Inspect thermal target fields, electron losses and emissivity kernels. |
| Existing `transport_1d.py` / `fv_schemes.py` | Inspect suitability for conservative energy-space Fokker–Planck transport. |

### Three proposed additions

| New module | Responsibility |
|---|---|
| **`agn_population.py`** | Bolometric transformations, mass mappings, Jacobians, SMF/XLF/ERDF evaluation, conditional-distribution construction, normalization and marginalization. |
| **`cosmological_backgrounds.py`** | General comoving-emissivity integration, spectral redshifting, differential intensity, marginal contribution weights and effective source properties. |
| **`turbulent_corona.py`** | Turbulent magnetic closure, radius prescriptions, diffusion and escape coefficients, stochastic acceleration and coronal source-state construction. |

Keep empirical coefficient tables, Table 1 configurations, BASS calibration choices and comparison datasets in the reproduction directory.

A general Fokker–Planck integrator should live in the existing transport layer if compatible, with `turbulent_corona.py` supplying its physical coefficients.

### Important interface distinction

Both papers should ultimately expose a common source-spectrum contract,

\[
(L_X,\lambda_{\rm Edd},\text{physical parameters})
\longrightarrow
\{\varepsilon L_{\varepsilon,\nu},
\varepsilon L_{\varepsilon,\gamma}\},
\]

with explicitly declared source-frame energies, flavor convention, energy units and escaping/intrinsic photon definitions.

This permits subsequent population studies to exchange reconnection and stochastic-acceleration models while holding the demographic model fixed.

---

## 9. Reproduction strategy and acceptance tests

### Proposed computational scales

The paper does not report its underlying grids. The following are proposed starting resolutions, not recovered author settings.

| Scale | \(N_{L_X}\) | \(N_\lambda\) | \(N_z\) | \(N_E\) |
|---|---:|---:|---:|---:|
| `test` | 25 | 41 | 15 | 32 |
| `default` | 81 | 161 | 61 | 100 |
| `paper` | 161 | 321 | 121 | 200 |

Population calculations and tabulated spectral integration should be practical on a local CPU. Precompute source spectra on the two-dimensional \((L_X,\lambda)\) grid and integrate in redshift or energy chunks. The full cascade solver remains the dominant and presently unquantified computational cost.

### Verification gates

| Evidence | Proposed test |
|---|---|
| L2 | Recover the independently calculated NGC 1068 correction, effective-ratio fit and extracted figure anchors. |
| L3 | Double population and energy resolution, targeting \(<2\%\) changes in smooth integrated quantities away from support boundaries. |
| L3 | Check effective modes for stability under bin refinement and document peak switching. |
| L4 | Confirm analytic Jacobian against finite differences and conservative mass-space integration. |
| L4 | Verify conditional normalization and XLF recovery to relative \(10^{-6}\) where support is resolved. |
| L4 | Verify that integrating each contribution marginal returns the total intensity. |
| L4 | Test analytical power-law source spectra and narrow-redshift populations for redshift-factor correctness. |
| L4 | Verify positivity, luminosity normalization, magnetic-power consistency and energy accounting across the transport solver. |

### Recommended implementation sequence

1. Recover Wright, Ueda and Zou numerical inputs and establish their provenance.
2. Implement the joint population calculation and reproduce Figs. 2–3.
3. Implement the cosmological integrator and verify it against analytical source spectra.
4. Recover the cited MKM20 numerical prescriptions, including license and revision information.
5. Implement an independent turbulent-corona calculation with explicit approximation boundaries.
6. Compare Figs. 7–8 using the vector benchmarks and quantify residuals without fitting to those benchmarks.

The primary electron cascade and escaping MeV spectrum should remain explicitly deferred if the available implementation has only proton cooling and approximate neutrino yields.

## 10. Method distillation recommendation

**Primary method card** — `methods/agn_population_cosmological_backgrounds.md`

Cover construction of joint luminosity–accretion distributions, Jacobian transformations, empirical marginal constraints, cosmological spectral integration and energy-dependent source-population attribution.

**Shared method card** — `methods/agn_corona_multimessenger.md`

Extend the first paper's coronal modelling discussion to distinguish reconnection and stochastic acceleration, \(r_g/R_{\rm S}\) conventions, photon-field normalization, competing cooling processes and cascade limitations.

**Final recommendation — proceed to Stage 2 with `partial`, targeting L4 for the independently reconstructable population and cosmological integration layers.** The most valuable result is a general population-convolution framework capable of testing multiple coronal acceleration mechanisms against the same AGN demographics.

---

*Survey provenance — Completed with eight read-only commands using the repository Python interpreter, direct TeX inspection and vector PDF stream decoding. No Ghostscript, PIL, full-paper PDF access, external downloads, production code or repository file modifications. Upstream parameter tables and companion-code equivalence remain unverified.*
