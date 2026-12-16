# Stage 1 Survey — Composition and Mass-Loading in Hadronic Relativistic Jets

**Saved path**: `scouting/surveys/2023_hadronic_jet_composition_mass_loading.md`

| Field | Value |
|---|---|
| Paper | Exploring the role of composition and mass-loading on the properties of hadronic jets |
| Authors | Dimitrios Kantzas, Sera Markoff, Matteo Lucchini, Chiara Ceccobello & Koushik Chatterjee |
| Journal | MNRAS **520**(4), 6017–6039 (2023) |
| DOI | [10.1093/mnras/stad521](https://doi.org/10.1093/mnras/stad521) |
| arXiv | [2301.06382v1](https://arxiv.org/abs/2301.06382) |
| Survey date | 2026-12-16 |
| Reproduction slug | `2023_hadronic_jet_composition_mass_loading` |
| Primary domain | Relativistic Jets & Radiation |
| Secondary domain | Hadronic Gamma-Ray Emission |
| Method action | `new` |
| Target playbook | `methods/relativistic_jet_mass_loading.md` |
| Recommended evidence target | **L4 — Physical Admissibility** |
| Computational feasibility | Excellent, CPU only (`< 2 s` paper run) |
| Survey recommendation | **High priority — proceed to Stage 2** |

---

## 1. Executive Summary

Kantzas et al. (2023) generalize semi-analytical relativistic black-hole jet models (BHJet / HadJet) beyond the standard cold electron-proton ($\eta_e = 1, h \ll 1$) approximation in two major steps:

1. **Steady-state magnetized jets with finite specific enthalpy $h$ and arbitrary pair-to-proton composition $\eta_e = n_e / n_p \ge 1$**: Retaining $h = (\Gamma_e U_e + \Gamma_p U_p)/(\rho c^2)$ in the hot magnetization $\sigma = B^2 / [4\pi\rho c^2(1+h)]$ and conserved Bernoulli specific energy flux $\mu = \gamma(1+\sigma)(1+h)$ shows that pair-dominated jets ($\eta_e \gtrsim m_p/m_e \simeq 1836$) or jets with efficient hadronic acceleration reach $h \sim \text{few}$ to $10^3$, directly reshaping the required base magnetization $\sigma_0$ and downstream bulk acceleration $\gamma(z)$.
2. **GRMHD-calibrated baryonic mass-loading and self-consistent proton power budget**: Parameterizing the high-resolution GRMHD simulation B10 of Chatterjee et al. (2019) across the entrainment zone $z_{\rm diss} = 100\,r_g \to z_{\rm load,end} = 10^4\,r_g$ (net mass-density enhancement $f_\rho = 10$), the authors connect magnetic dissipation and wind entrainment directly to non-thermal proton energy density $U_p = (h\rho c^2 - \Gamma_e U_e)/\Gamma_p$. Because $\Gamma_p U_p / (\rho c^2) = h - h_{\rm crit} < h < \mu$, the accelerated proton population **cannot violate the total jet energy budget**, resolving the classic lepto-hadronic "proton energy crisis" with a sharp acceleration threshold $h > h_{\rm crit}$.

This paper is an ideal AstroLab reproduction target because:
- All analytical thermodynamics, steady-state Bernoulli kinematics, GRMHD polynomial mass-loading dynamics, Appendix C artificial-mass-loss guard, Discussion $f_{\rm heat}$ dissipation sweep, and proton-power budget equations are completely specified in the LaTeX source (`arXiv:2301.06382v1`).
- Thirteen publication figures (`12` composition panels in `figs/eta/*.pdf` for Figs. 1 & A1, plus `1` steady-state evolution panel in `figs/mu/eta_10000__geav_32__gpav_4__pspec_2.2__gacc_3__dge_1.001.pdf` for Fig. B4 bottom-right) are **native vector PDFs** with exact lossless curves (`40 × 50` and `4 × 80` vertices), enabling machine-precision L2/L4 reference benchmarks.
- The dynamical engine composes cleanly with AstroLab's existing `astrolab.jet_synchrotron`, `astrolab.leptonic_radiation`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`, and `astrolab.cr_kinematics` modules to build a transparent, clean-room multi-zone lepto-hadronic SED scaling comparison alongside the exact dynamical reproduction.

---

## 2. Citation, Source Provenance & Available Artifacts

- **Primary source**: `arXiv:2301.06382v1` (complete LaTeX source unpacked in `.cache/2301.06382/src/`):
  - `mass-loading.tex` (abstract, intro, conclusion, Appendices A–E)
  - `Sections/Steady_jet.tex` (Part I equations, Table 1, radiative overview)
  - `Sections/Steady_jet_results.tex` (Figs. 1–3)
  - `Sections/Mass_loaded_jets.tex` (Table 2, B10 polynomials, post-loading extrapolation, $U_p$ & $K_p$)
  - `Sections/Mass_loaded_jets_results.tex` (Figs. 6–8)
  - `Sections/Discussion.tex` (Fig. 9 $f_{\rm heat}$, Fig. 10 proton energy crisis & $h_{\rm crit}$)
- **Native vector PDFs**:
  - `figs/eta/p2.2_*.pdf` (6 panels, Fig. 1) & `figs/eta/p1.7_*.pdf` (6 panels, Fig. A1): each contains 40 curves of 50 points spanning $\eta_e \in [10^{-1}, 10^7]$.
  - `figs/mu/eta_10000__geav_32__gpav_4__pspec_2.2__gacc_3__dge_1.001.pdf` (Fig. B4 bottom-right): 4 native vector curves ($\mu, \gamma, \sigma, h$) of 80 points each spanning $z \in [6, 10^8]\,r_g$.
- **Raster figures**: Remaining 19 `figs/mu/*.pdf` panels embed raster bitmaps; `figs/mass_loading/*.png`, `figs/constrain_h/*.png`, and `figs/SEDs/*.png` are PNGs (visually inspected to confirm profile rescaling, $h_0$ flooring, `constrain_h` behavior, $f_{\rm heat}$ curves, and Fig. 10 scaling).

---

## 3. Equation-by-Equation Physics Audit

### 3.1 Part I — Steady-State Magnetically Accelerated Jets (`Steady_jet.tex`)

- **Bulk Lorentz factor & parabolic-to-conical geometry** ($z_0 = 6\,r_g$, $\gamma_0 = (1 - 0.43^2)^{-1/2} = 1.10763 \approx 1.11$, $z_{\rm acc} = 10^3\,r_g$, $\gamma_{\rm acc} = 3$):
  $$\gamma(z \le z_{\rm acc}) = \gamma_0 + (\gamma_{\rm acc} - \gamma_0)\frac{z^{1/2} - z_0^{1/2}}{z_{\rm acc}^{1/2} - z_0^{1/2}}, \qquad \theta(z) = \frac{0.15}{\gamma(z)}, \qquad r(z) = r_0 + (z - z_0)\tan\theta(z).$$
- **Particle conservation & base density** ($n_p = n_e / \eta_e$, $\eta_e \ge 1$):
  $$n(z) = n_0 \left(\frac{\gamma\beta}{\gamma_0\beta_0}\right)^{-1}\left(\frac{r}{r_0}\right)^{-2}, \qquad \rho = n_p m_p + n_e m_e = n_e m_e \left(1 + \frac{m_p/m_e}{\eta_e}\right).$$
  $$L_{\rm jet} = 2\beta_0\gamma_0 c\pi r_0^2 \omega_0 \;\Longrightarrow\; n_0 = \frac{L_{\rm jet}}{2\beta_0\gamma_0 c\pi r_0^2 (m_p/\eta_e + m_e) c^2 (1 + \sigma_c)} \quad (\text{cold-base limit}).$$
- **Specific enthalpy** ($\Gamma_e = 4/3$, $\Gamma_p = 5/3$, $U_{e,p} \simeq (\langle\varepsilon_{e,p}\rangle - 1) n_{e,p} m_{e,p} c^2$):
  $$h = \frac{\Gamma_e U_e + \Gamma_p U_p}{\rho c^2} = \frac{\Gamma_e(\langle\varepsilon_e\rangle - 1) + \Gamma_p(\langle\varepsilon_p\rangle - 1)(m_p/m_e)/\eta_e}{1 + (m_p/m_e)/\eta_e}.$$
- **Hot magnetization & multiplicative Bernoulli invariant**:
  $$\sigma = \frac{B^2}{4\pi\rho c^2 (1+h)}, \qquad \omega = \rho c^2 (1+\sigma)(1+h), \qquad \mu = \gamma(1+\sigma)(1+h) = \text{const}.$$
  For $z \le z_{\rm acc}$: $\sigma(z) = \frac{\gamma_{\rm acc}}{\gamma(z)}(1+\sigma_{\rm acc})\frac{1+h_{\rm acc}}{1+h(z)} - 1$.
  For $z > z_{\rm acc}$: $B(z) = B_{\rm acc}(z/z_{\rm acc})^{-1}$, $\sigma(z) = \sigma_{\rm acc}\frac{\rho_{\rm acc}(1+h_{\rm acc})}{\rho(z)(1+h(z))}(z/z_{\rm acc})^{-2}$, and $\gamma(z) = \gamma_{\rm acc}\frac{1+h_{\rm acc}}{1+h(z)}\frac{1+\sigma_{\rm acc}}{1+\sigma(z)}$.
  Note that for $z > z_{\rm acc}$, $\rho(z)$ and $\sigma(z)$ are weakly coupled through $\gamma(z)\beta(z)$ and $r(z) = r_0 + (z-z_0)\tan(0.15/\gamma)$; solving the exact coupled algebraic system converges in a few fixed-point iterations and naturally explains the plateau of $\sigma(z) \to 0.0823$ at large $z$ seen in Fig. B4!

### 3.2 Part II — GRMHD-Calibrated Mass-Loaded Jets (`Mass_loaded_jets.tex`, Appendices C & E)

- **Entrainment zone**: $z_{\rm diss} = 100\,r_g$ to $z_{\rm load,end} = 100\,z_{\rm diss} = 10^4\,r_g$, with mass density enhanced by $f_\rho = 10$ relative to the non-loaded steady profile and composition shifting from initial $\eta_{e,0}$ toward $\eta_e \to 1$ via neutral electron-proton disc wind entrainment.
- **Pre-loading ($z_0 \le z \le z_{\rm diss}$)**: $\gamma$ accelerates from $\gamma_0 = 1.11$ to $\gamma_{\rm acc}$, $h(z) = h_0$ (thermal Maxwell–Jüttner pairs at $k_B T_e$ plus cold protons), $\mu_0 = \gamma_0(\sigma_0 + h_0 + 1)$ conserved, $\sigma(z) = \mu_0/\gamma(z) - h_0 - 1$.
- **B10 GRMHD polynomials for $x = \log_{10}(z/z_{\rm diss}) \in [0, 2]$**:
  - $\log_{10}\sigma_{\rm B10}(x) = 0.621 x^5 - 3.005 x^4 + 4.599 x^3 - 2.502 x^2 + 0.242 x + 0.563$
  - $\log_{10}\gamma_{\rm B10}(x) = -0.276 x^6 + 1.412 x^5 - 2.207 x^4 + 0.853 x^3 + 0.257 x^2 - 0.075 x + 0.394$
  - $\log_{10}h_{\rm B10}(x) = 0.467 x^5 - 1.903 x^4 + 1.100 x^3 + 2.482 x^2 - 1.171 x - 1.826$
  - Rescaled continuously to the jet's values at $z_{\rm diss}$: $\gamma(x) = \gamma_{\rm acc}\,[\gamma_{\rm B10}(x)/\gamma_{\rm B10}(0)]$, $\sigma(x) = \sigma(z_{\rm diss})\,[\sigma_{\rm B10}(x)/\sigma_{\rm B10}(0)]$, and $h(x) = \max(h_0,\, h_0 [h_{\rm B10}(x)/h_{\rm B10}(0)])$ (visually confirmed in Figs. 5, 6, and 9, where $h$ remains flat at $h_0$ until $x \approx 0.46$ where $h_{\rm B10}(x)$ crosses back above $h_{\rm B10}(0)$), with additive $\mu(x) = \gamma(x)(\sigma(x) + h(x) + 1)$.
- **Post-loading ($z > z_{\rm load,end}$, $x > 2$)**: $\log_{10}\sigma = -0.097 x - 0.178$ and $\log_{10}h = -0.245 x - 0.576$ (power-law slopes $-0.097$ and $-0.245$ matched continuously at $z_{\rm load,end}$ in the shifted/renormalized runs of Figs. 6 & 9, whereas raw B10 exhibits a jump at $x=2$), constant $\mu(z) = \mu(z_{\rm load,end})$, and $\gamma(z) = \mu / (\sigma + h + 1)$.
- **Appendix C artificial mass-loss guard (`constrain_h`)**: For extreme pair-dominated or high-$\gamma_{\rm acc}$ jets where the rescaled $h(x)$ peak would force $\mu(x)$ to rise above $\mu(z_{\rm diss})$ (unphysical "mass loss"), compute $\mu_{\rm B10}(x)$ from
  $$\log_{10}\mu_{\rm B10}(x) = 0.2231 x^5 - 0.7242 x^4 + 0.4546 x^3 + 0.104 x^2 - 0.09267 x + 1.031,$$
  rescale $\mu(x) = \min(\mu(z_{\rm diss}),\, \mu(z_{\rm diss})[\mu_{\rm B10}(x)/\mu_{\rm B10}(0)])$, and invert $h(x) = \max(\sigma(x)/100,\, \mu(x)/\gamma(x) - \sigma(x) - 1)$.
- **Magnetic-to-particle heating parameterization ($f_{\rm heat}$, Discussion Fig. 9)**: Transfers a fraction $f_{\rm heat} \in [0, 1)$ of magnetic energy into enthalpy for $z \ge z_{\rm diss}$ via a smooth $\tanh^2$ ramp: $\Delta(z) = f_{\rm heat}\,\sigma(z)\,\tanh^2((z - z_{\rm diss})/z_{\rm diss})$ (note the paper writes $\tanh^2(z/z_{\rm diss})$ in prose while Fig. 9 visibly starts from $0$ at $z = z_{\rm diss}$), giving $h \to h + \Delta$ and $\sigma \to \sigma - \Delta$ while conserving $\sigma + h$ and therefore keeping $\mu(z)$ and $\gamma(z)$ invariant!

### 3.3 Part III — Self-Consistent Proton Power Budget & Critical Enthalpy (Fig. 10 & Fig. E1)

- Solving $h = (\Gamma_e U_e + \Gamma_p U_p)/(\rho c^2)$ for the non-thermal proton energy density gives:
  $$U_p = \frac{h\rho c^2 - \Gamma_e U_e}{\Gamma_p}, \qquad K_p = \frac{U_p}{m_p c^2 \int_{\varepsilon_{p,\min}}^{\infty} \varepsilon^{-p+1} e^{-\varepsilon/\varepsilon_{p,\max}}\,d\varepsilon}.$$
- Positivity $U_p > 0$ enforces the exact critical specific enthalpy threshold:
  $$h_{\rm crit}(\eta_e, \langle\varepsilon_e\rangle) = \frac{\Gamma_e(\langle\varepsilon_e\rangle - 1)}{1 + (m_p/m_e)/\eta_e}.$$
- Normalizing the proton specific enthalpy to the total jet energy flux gives:
  $$\frac{\Gamma_p U_p}{\mu \rho c^2} = \frac{\max(0,\, h - h_{\rm crit})}{\mu}.$$
  Visually inspecting Fig. 10 (`logzload_2-4__sO_30__gacc_3.0__eta_10.png`) confirms that at $\langle\varepsilon_e\rangle = 1$ ($h_{\rm crit} = 0$), $\Gamma_p U_p / (\mu\rho c^2)$ increases linearly from $5 \times 10^{-5}$ at $h = 10^{-3}$ to $0.50$ at $h = 10$, corresponding to constant $\mu = 20$ (`h / mu`).

---

## 4. Paper Errata, Ambiguities & Discrepancies (Audit Findings)

All discrepancies below were empirically verified directly against the LaTeX source and native vector PDFs and will be documented transparently without silent tuning:

| Severity | Issue | Quantitative Evidence | Reproduction Handling |
|---|---|---|---|
| **Critical** | **Multiplicative vs. additive $\mu$ convention switch** | Steady-state Eq. (`eq: mu`) writes $\mu = \gamma(1+\sigma)(1+h)$ (hot $\sigma$); native vector PDF Fig. B4 matches multiplicative $\mu$ to `6.57e-6` relative error vs `80.3%` error for additive. Conversely, mass-loaded Eq. (`eq: h for mass loading`) and Appendix C use **additive** $\mu = \gamma(\sigma+h+1)$ (cold $\sigma$): raw B10 at $x=1.5$ gives $\mu_{\rm add}=4.904$ vs $\mu_{\rm poly}=4.877$ (`0.55%` match) vs $\mu_{\rm mult}=6.140$ (`25.9%` mismatch). | Implement both conventions explicitly (`mode="multiplicative"` vs `"additive"`) and audit the difference directly in `jet_thermodynamics.py` and Fig. 2. |
| **High** | **Fig. 1 middle row caption vs. plotted $\langle\varepsilon_p\rangle$ & hard-cutoff power law** | Vector extraction of `figs/eta/p2.2_gemin_1_gpmin_1_gpav_5.pdf` yields left-end $h(\eta_e \to 0) = 7.935 \Rightarrow \langle\varepsilon_p\rangle = 5.7611$, matching a **hard-cutoff** power law with $p=2.2, \varepsilon_{p,\min}=1, \varepsilon_{p,\max}=10^7$ (`5.761135`) rather than the caption's stated $\varepsilon_{p,\max}=100$ (`3.6258` hard cutoff, `~3.16` exponential cutoff). Similarly, `gpav_1` right endpoints match hard-cutoff $\varepsilon_{e,\max} \in [10^2, 10^7]$ to `< 1e-4` (`5.1477..8.6114` for $\varepsilon_{e,\min}=1.5$; `23.6337..56.2143` for $\varepsilon_{e,\min}=10$). | Provide both exact `power_law_mean_lorentz(cutoff="hard" | "exponential")` in `jet_thermodynamics.py`, document the caption discrepancy explicitly, and verify against the extracted vector PDFs. |
| **High** | **Printed domain typo in `Mass_loaded_jets.tex:88`** | Prints $1 \le x \le \log_{10}(z_{\rm diss}/z_{\rm load,end}) = -2$ (empty inverted interval). Actual domain is $0 \le x \le \log_{10}(z_{\rm load,end}/z_{\rm diss}) = 2$. | Implement $x = \log_{10}(z/z_{\rm diss}) \in [0, 2]$ and log the typo clearly. |
| **High** | **Raw B10 polynomial-to-linear jump at $x=2$ ($z=10^4\,r_g$)** | Raw B10 polynomials give $\sigma(2) = 0.4198, h(2) = 0.1138$, while the $x>2$ linear log-fits give $\sigma(2^+) = 0.4246$ (`+1.14%`) and $h(2^+) = 0.0859$ (`-24.5%`). Shifted/renormalized runs (Figs. 6 & 9) match continuously at $z_{\rm load,end}$ using only the post-loading power-law slopes (`-0.097`, `-0.245`). | Support both raw B10 (preserving and quantifying the `-24.5%` $h$ jump) and continuous slope-matched rescaling. |
| **Medium** | **Fig. B4 `dge_1.001` hidden enthalpy drift & base $h_0$** | Vector PDF Fig. B4 (`eta=10000, geav=32, gpav=4, dge=1.001`) uses exact $\gamma_0 = (1-0.43^2)^{-1/2} = 1.10763$, a warm base $h_0 = 15.2855$ ($\langle\varepsilon_e\rangle_0 \approx 14.57$), $h(z_{\rm acc}) = 36.7381$ (`mu = 124.5355 = 3.0 * 1.1 * 37.7381`), and a slight post-$z_{\rm acc}$ upward drift in $h$ (`36.738 -> 37.051`) from `dge = 1.001`. | Match B4's exact vector curves transparently in `verify.py` (separating exact Bernoulli conservation `6.6e-6` from the `dge=1.001` drift). |
| **Medium** | **Internal energy integral $\varepsilon$ vs $\varepsilon - 1$ & comoving base power $\gamma_0$ vs $\gamma_0^2$** | Eq. (`eq: U internal energy density integral`) integrates $\varepsilon$ (total energy including rest mass) while Eq. (`eq: U internal energy density`) subtracts rest mass ($\langle\varepsilon\rangle - 1$). Eq. (`eq: injected power at the jet base`) writes single $\gamma_0$ (comoving) rather than lab-frame $\gamma_0^2$. | Implement exact kinetic internal energy $(\varepsilon - 1) m c^2$ by default with clear documentation of the paper's notation. |
| **Low** | **Fig. 3 caption vs. text vs. filename mismatch** | Fig. 3 caption gives $k_B T_e = 500\,\text{keV}$, $L_{\rm jet} = 2\times 10^{-2}$ / $2\times 10^{-3}\,L_{\rm Edd}$; text gives $1000\,\text{keV}$, $10^{-2}$ / $10^{-3}\,L_{\rm Edd}$; filenames encode `Te_1000` and `jetrat_-1.70` ($2\times 10^{-2}$) for $\eta_e=1$ vs `jetrat_-2.70` ($2\times 10^{-3}$) for $\eta_e=10^4$ (varying by $\eta_e$, not leptonic vs. hadronic!). Also Fig. 9 prose writes $\tanh^2(z/z_{\rm diss})$ while the plotted curve starts smoothly at $0$ at $z = z_{\rm diss}$ ($\tanh^2((z-z_{\rm diss})/z_{\rm diss})$). | Document explicitly in `meta.yaml` Notes & Deviations. |

---

## 5. Reproduction Boundary

1. **Strictly Reproduced to L4 (Quantitative Physics + Lossless Vector Benchmarks)**:
   - Relativistic pair-proton plasma thermodynamics: Maxwell–Jüttner $\langle\varepsilon_e\rangle(\Theta)$ via exact modified Bessel ratio $K_3(1/\Theta)/K_2(1/\Theta) - \Theta$ (Wait: exact relativistic MJ mean Lorentz factor is $\langle\gamma\rangle = \frac{K_1(1/\Theta)}{K_2(1/\Theta)} + 3\Theta = \frac{K_3(1/\Theta)}{K_2(1/\Theta)} - \Theta$ — verify algebraically!), hard-cutoff & exponential-cutoff power-law mean Lorentz factors, specific enthalpy $h(\eta_e, \langle\varepsilon_e\rangle, \langle\varepsilon_p\rangle)$ against digitized Fig. 1 & Fig. A1 vector curves.
   - Steady-state magnetically accelerated jet Bernoulli evolution ($\gamma, \sigma, h, \mu, r, n, B$) across $z \in [6, 10^8]\,r_g$ against the 80-point lossless vector benchmark of Fig. B4, including the coupled post-$z_{\rm acc}$ $\sigma(z)$-$\gamma(z)$ fixed-point solver and multiplicative vs. additive $\mu$ audit.
   - GRMHD-calibrated mass-loaded jet dynamics: density enhancement $f_\rho = 10$ (Fig. 4), B10 polynomials + post-loading power-law continuation + $x=2$ jump quantification (Fig. 5), $\eta_e = 1$ vs $\eta_e = 10^4$ renormalized dynamics (Fig. 6), Appendix C `constrain_h` artificial mass-loss guard (`eta=10^4, sigma_0=5, gacc=3` and `gacc=10`), and Discussion $f_{\rm heat} \in \{0, 0.05, 0.25, 0.50\}$ sweep (Fig. 9).
   - Proton energy crisis & critical enthalpy threshold $h_{\rm crit}(\eta_e, \langle\varepsilon_e\rangle)$, non-thermal proton normalization $U_p, K_p$, and proton energy flux fraction $(\Gamma_p U_p / \rho c^2)/\mu$ (Fig. 10 & Fig. E1).
2. **Clean-Room Multi-Zone Lepto-Hadronic SED Scaling Check (Reusing Existing AstroLab Toolkits)**:
   - Using our solved multi-zone jet profiles $(r(z), B(z), n_e(z), n_p(z), \gamma(z), U_p(z), K_p(z))$ directly as inputs to AstroLab's existing `astrolab.jet_synchrotron`, `astrolab.leptonic_radiation`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`, and `astrolab.cr_kinematics` modules, compute clean-room multi-zone primary synchrotron + $pp$ $\pi^0 \to 2\gamma$ SEDs comparing $\eta_e = 1$ vs $\eta_e = 10^4$ and steady vs. mass-loaded jets.
3. **Explicitly Not Reproduced**:
   - The proprietary C++ `HadJet` multi-zone radiative transfer tables (multi-scattering thermal+non-thermal SSC with Klein–Nishina cutoffs, Kelner & Aharonian 2008 $p\gamma$ photopion & Bethe–Heitler secondary pair cascades, and $\gamma\gamma$ pair annihilation absorption) are unpublished internal codes and are explicitly out of scope for exact point-by-point SED matching.

---

## 6. Toolkit Decomposition & Method Playbook Decision

- **Two New Orthogonal Toolkit Modules**:
  1. `astrolab/jet_thermodynamics.py`: Pure relativistic jet plasma thermodynamics (composition $\eta_e$, Maxwell–Jüttner & power-law moments, specific enthalpy $h$, hot vs. cold magnetization $\sigma, \sigma_c$, multiplicative vs. additive Bernoulli invariant $\mu$, critical proton-acceleration enthalpy $h_{\rm crit}$, proton energy density $U_p$, power-law normalization $K_p$, and lateral-escape maximum proton Lorentz factor $\varepsilon_{p,\max}$). Zero dependency on GRMHD fits or jet geometry.
  2. `astrolab/jet_mass_loading.py`: Relativistic jet axial kinematics and GRMHD-calibrated baryonic mass-loading solver (parabolic-to-conical geometry $r(z), \theta(z), n(z), B(z)$, steady-state Bernoulli solver with post-$z_{\rm acc}$ fixed-point coupling, B10 polynomials and post-loading continuation, density boost $f_\rho$, Appendix C `constrain_h` artificial mass-loss guard, and Discussion $f_{\rm heat}$ magnetic dissipation ramp).
- **Direct Reuse of Existing Modules**: `astrolab.jet_synchrotron`, `astrolab.leptonic_radiation`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`, `astrolab.cr_kinematics` (for the clean-room multi-zone radiative scaling verification).
- **Method Playbook Decision**: **`new`** → `methods/relativistic_jet_mass_loading.md` (Domain: `Relativistic Jets & Radiation`), cross-linked with `methods/self_absorbed_jet_lag_inversion.md` (conical jet synchrotron core-shift) and `methods/hadronic_pp_gamma_emission.md` (hadronic $\gamma$-ray emission). The relativistic Bernoulli enthalpy + GRMHD baryonic entrainment + proton energy-budget method is a distinct, reusable core technique in relativistic jet astrophysics and does not belong folded inside radio-lag timing or pure $pp$ cross-section playbooks.

---

## 7. Stage 2/3 Blueprint — 4 Figures & 10 Verification Checks

- **4 Publication-Grade Figures**:
  1. `fig1_specific_enthalpy_and_composition.png`: Fig. 1 ($p=2.2$) & Fig. A1 ($p=1.7$) specific enthalpy $h(\eta_e)$ overlaid on digitized vector PDF curves + residual diagnostics + caption vs. vector $\langle\varepsilon_p\rangle$ audit.
  2. `fig2_steady_jet_bernoulli_evolution.png`: Fig. 2 & Fig. B4 steady-state jet evolution ($\mu, \gamma, \sigma, h$) overlaid on B4's 80 lossless vector points + multiplicative vs. additive $\mu$ audit.
  3. `fig3_mass_loading_dynamics_and_guards.png`: Mass-loading dynamics (Fig. 4 $f_\rho=10$ density boost, Fig. 5 raw B10 + $x=2$ jump audit, Fig. 6 $\eta_e=1$ vs $10^4$, Appendix C `constrain_h` artificial mass-loss guard, and Fig. 9 $f_{\rm heat}$ dissipation sweep).
  4. `fig4_proton_energy_crisis_and_seds.png`: Fig. 10 & Fig. E1 proton energy flux fraction $(\Gamma_p U_p / \rho c^2)/\mu$ vs. $h$ with exact $h_{\rm crit}$ cutoffs + clean-room multi-zone synchrotron + $pp$ $\gamma$-ray SED comparison ($\eta_e = 1$ vs $10^4$, steady vs. mass-loaded).
- **10 Independent Verification Checks (`V01`–`V10`)**:
  - `V01`: Exact $h(\eta_e)$ match against digitized Fig. 1 ($p=2.2$) & Fig. A1 ($p=1.7$) vector PDF curves (leptonic & lepto-hadronic panels).
  - `V02`: Fig. 1 middle-row proton-mean forensic check ($\langle\varepsilon_p\rangle = 5.7611$ hard-cutoff $\varepsilon_{p,\max}=10^7$ vs. caption $\varepsilon_{p,\max}=100 \Rightarrow 3.6258$).
  - `V03`: Steady-state Fig. B4 80-point vector benchmark ($\gamma, \sigma, h, \mu$ agreement & exact multiplicative Bernoulli conservation $\lvert\mu/\mu_0 - 1\rvert < 10^{-10}$).
  - `V04`: Multiplicative vs. additive $\mu$ convention discriminator (B4 favors multiplicative to `< 1e-5`; raw B10 favors additive vs. Appendix C $\mu_{\rm poly}$ to `< 2%` vs `> 20%` for multiplicative).
  - `V05`: Mass-loaded density enhancement $f_\rho = 10$ exact conservation and parabolic-to-conical continuity across $z_{\rm diss} = 100\,r_g \to 10^4\,r_g$ (Fig. 4).
  - `V06`: Raw B10 polynomial benchmark & explicit $x=2$ discontinuity audit (`+1.1%` in $\sigma$, `-24.5%` in $h$) + post-loading constant-$\mu$ re-acceleration (Fig. 5 & Fig. 6).
  - `V07`: Appendix C artificial mass-loss guard (`constrain_h`): unguarded $\mu$ rises unphysically above $\mu(z_{\rm diss})$ for $\eta_e = 10^4, \sigma_0 = 5, \gamma_{\rm acc} = 3$ and $\gamma_{\rm acc} = 10$, while guarded $\mu(z)$ is non-increasing and $h(z) \ge \sigma(z)/100$ everywhere.
  - `V08`: Discussion $f_{\rm heat}$ dissipation invariance: $\sigma + h$, $\mu(z)$, and $\gamma(z)$ remain invariant to `< 1e-12` across $f_{\rm heat} \in \{0, 0.05, 0.25, 0.50\}$ while $h$ peaks rise proportionally to $f_{\rm heat}\sigma$.
  - `V09`: Proton energy crisis bound & exact $h_{\rm crit}(\eta_e, \langle\varepsilon_e\rangle)$ cutoff across $\eta_e \in \{1, 10, 100\}$: $U_p = 0$ for $h \le h_{\rm crit}$, exact recovery of $U_p$ by integrating $K_p \varepsilon^{-p+1} e^{-\varepsilon/\varepsilon_{\max}}$, and strict energy-budget compliance $\Gamma_p U_p / (\mu \rho c^2) < 1$ everywhere.
  - `V10`: Clean-room multi-zone radiative consistency (finite positive synchrotron + $pp$ $\gamma$-ray fluxes via `astrolab.jet_synchrotron` & `astrolab.hadronic_radiation`, monotone pair-density scaling of leptonic emission, and proton-budget scaling of $pp$ $\gamma$-ray flux under mass-loading).
