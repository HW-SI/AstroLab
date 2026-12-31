# AGN Corona Multi-Messenger Emission & Detector Folding

- **Domain**: Relativistic Jets & Radiation
- **Tags**: `multi-messenger`, `radiative-processes`, `particle-acceleration`, `statistical-inference`, `numerical-methods`
- **Source Reproduction(s)**: `reproductions/2026_seyfert_corona_reconnection_neutrinos/`, `reproductions/2026_agn_corona_eddington_neutrinos/`
- **Primary Reference(s)**: Sanchez Zaballa et al. (2026), *A&A* submitted (`arXiv:2612.39446v1`); Wei, Al-Fadhel & Murase (2026), `arXiv:2612.49088v1`; Karavola et al. (2025), `arXiv:2410.12638`; Murase, Kimura & Mészáros (2020), *Phys. Rev. Lett.* 125, 011101; Murase et al. (2026), `arXiv:2602.20145`
- **Linked Toolkit Components**: `astrolab.coronal_reconnection`, `astrolab.photomeson`, `astrolab.turbulent_corona`, `astrolab.hadronic_pp`, `astrolab.detector_response`, `astrolab.recovery_statistics`
- **Verification Level**: `L4`
- **Related Playbooks**: [AGN Demographics & Cosmological Diffuse Backgrounds](agn_population_cosmological_backgrounds.md), [Hadronic Gamma-Ray Emission](hadronic_pp_gamma_emission.md), [High-Energy Catalog Association & Censored Stats](catalog_association_censored_stats.md)

---

## 1. Problem & Physical Setting

Magnetically powered X-ray coronae around accreting supermassive black holes (Seyfert galaxies and jet-quiet AGNs) are prime candidates for IceCube's $1\text{–}100\,\mathrm{TeV}$ neutrinos and hidden-source multi-messenger emission (exemplified by NGC 1068 and NGC 4151). Building a transferable, auditable modeling pipeline across competing acceleration paradigms requires uniting four orthogonal layers:

1. **Coronal geometry & magnetization closures**: Reconciling relativistic magnetic-reconnection current sheets ($\sigma_p \gg 1$, compact scale $R = \tilde{R}\,r_g$) with magnetically powered turbulent coronae ($\beta = P_{\mathrm{th}}/P_B \sim 0.01\text{–}1$, Schwarzschild compactness $\mathcal{R} = R_{\mathrm{cor}}/R_{\mathrm{S}}$).
2. **Proton acceleration, cooling & transport**: Solving either injected broken power-law reconnection spectra or steady-state stochastic Fokker–Planck diffusion–cooling–escape equations (Chang–Cooper conservative discretization) coupled to isotropic photomeson ($p\gamma$), exact Bethe–Heitler ($p\gamma \to p e^+ e^-$), inelastic $pp$, proton synchrotron cooling, and charged pion/muon synchrotron cooling.
3. **Neutrino detector forward folding**: Converting source-frame neutrino luminosities to Earth-frame differential fluxes, folding through declination-dependent effective areas $A_{\mathrm{eff}}(E_\nu, \delta)$ (with Earth absorption) and column-normalized energy dispersion matrices, and generating exact zero-truncated Poisson synthetic event samples for unbinned/binned likelihood recovery.
4. **Population-level statistical constraints**: Combining individual-source recovery probabilities into exact Poisson–binomial $\mathrm{CL_s}$ limits, marginalized Bernoulli mixture profile likelihoods across magnetization mixtures, ordered-rank binomial scans, and TS-weighted boundary-reflected 2D KDE highest-density regions (HDR).

---

## 2. Governing Equations & Cross-Paper Unit Traps

### 2.1 Two Critical Cross-Paper Convention Traps

Before combining reconnection and turbulent-corona models in a shared study, enforce two explicit conversions:

| Quantity | Reconnection Convention (Karavola / Sanchez Zaballa) | Turbulent Corona Convention (MKM20 / Wei & Murase) | Exact Conversion |
|---|---|---|---|
| **Coronal radius** | Gravitational radius $r_g = G M_{\mathrm{BH}}/c^2$, $\tilde{R} = R/r_g$ | Schwarzschild radius $R_{\mathrm{S}} = 2 G M_{\mathrm{BH}}/c^2$, $\mathcal{R} = R_{\mathrm{cor}}/R_{\mathrm{S}}$ | $\tilde{R}_{\mathrm{Karavola}} = 2\mathcal{R}_{\mathrm{Wei}}$ ($\mathcal{R}=3 \Rightarrow 6 r_g$) |
| **Eddington ratio** | Broadband X-ray $\lambda_{X,\mathrm{Edd}} = L_{0.1\text{–}100\,\mathrm{keV}} / L_{\mathrm{Edd}}$ ($C_X = \ln(1000)/\ln(5) = 4.292030$) | Bolometric $\lambda_{\mathrm{Edd}} = L_{\mathrm{bol}} / L_{\mathrm{Edd}}$ via $k_X(L_{\mathrm{bol}}) = L_{\mathrm{bol}} / L_{2\text{–}10\,\mathrm{keV}}$ | $\lambda_{\mathrm{Edd}} / \lambda_{X,\mathrm{Edd}} = k_X / C_X$ |

### 2.2 Reconnection Calorimetry vs. Turbulent Corona Closure

**Magnetic-reconnection current sheet** (`astrolab.coronal_reconnection`): Given $R = \tilde{R}\,r_g$, radiative efficiency $\eta_X \simeq 0.5$, reconnection rate $\beta_{\mathrm{rec}} \simeq 0.1$, and proton-to-X-ray power ratio $\eta_p/\eta_X = 0.2$:

$$
B = \left(\frac{L_X}{\eta_X c \beta_{\mathrm{rec}} R^2}\right)^{1/2},
\qquad
F_{\nu_\mu}^{\max} = \frac{1}{3}\,\frac{3}{8}\frac{\eta_p}{\eta_X}\frac{L_X}{4\pi d_L^2},
\qquad
\lambda_{X,\mathrm{Edd}}^{\mathrm{crit}}(\sigma_p) = \max\!\left(\frac{2800}{\sigma_p},\; 2.8\times 10^{-3}\right).
$$

Protons are injected as an analytically normalized broken power law ($d\dot{N}_p/d\gamma_p \propto \gamma_p^{-1}$ for $\gamma_p \le \sigma_p$, steepening to $\gamma_p^{-s_p}$ for $\gamma_p > \sigma_p$).

**Magnetized turbulent corona** (`astrolab.turbulent_corona`): With $R_{\mathrm{cor}} = \mathcal{R} R_{\mathrm{S}}$, scale height $H = R_{\mathrm{cor}}/\sqrt{3}$, volume $\mathcal{V} = 2\pi R_{\mathrm{cor}}^2 H$, virial proton temperature $k_B T_p = m_p c^2 / (6\mathcal{R})$, Thomson depth $\tau_T(\lambda_{\mathrm{Edd}}) = 10^{(2.16-\Gamma_X)/1.06}(k_B T_e/\mathrm{keV})^{-0.3}$ ($k_B T_e = \varepsilon_{X,\mathrm{cut}}/2$), and plasma $\beta = P_{\mathrm{th}} / P_B$:

$$
n_p = \frac{\tau_T}{\zeta_e \sigma_T H},
\qquad
B = \sqrt{\frac{8\pi n_p k_B T_p}{\beta}},
\qquad
\sigma_p = \frac{B^2}{4\pi n_p (m_p + \zeta_e m_e) c^2} \simeq \frac{1}{3\mathcal{R}\beta},
\qquad
V_A = c\sqrt{\frac{\sigma_p}{1+\sigma_p}}.
$$

The magnetic dissipation power is $L_B = \mathcal{V} U_B / (H/V_A)$, and coronal heating requires $L_X < L_B$ over the active volume (audited explicitly across the $(L_X, \lambda_{\mathrm{Edd}})$ grid).

### 2.3 Photohadronic Cooling, Meson Synchrotron Suppression & Chang–Cooper Transport

**Competing proton losses** (`astrolab.photomeson`, `astrolab.hadronic_pp`):
- Photomeson $p\gamma$: isotropic two-band Atoyan & Dermer (2003) kernel integrating over $\bar{\varepsilon} \ge \varepsilon_{\mathrm{th}} \approx 145\,\mathrm{MeV}$.
- Bethe–Heitler $p\gamma \to p e^+ e^-$: exact Chodorowski, Zdziarski & Sikora (1992) Eq. (2.2)/(3.12) with the mandatory **$1/2$ prefactor** in $t_{\mathrm{BH}}^{-1} = \frac{1}{2}\alpha_{\mathrm{fs}} r_e^2 c (m_e/m_p)\gamma_p^{-2}\int_2^\infty dk\,[\phi(k)/k^2]\int_{k m_e c^2/(2\gamma_p)}^\infty d\varepsilon\,n(\varepsilon)/\varepsilon^2$ (verified `< 0.5%` continuity across $k = 25$).
- Inelastic $pp$: $t_{pp}^{-1} = \kappa_{pp} n_p c \sigma_{\mathrm{inel}}(T_p)$ with $\kappa_{pp} = 0.5$ (`pp_inelastic_cross_section`). Because $t_{pp}^{-1}$ **already contains** $\kappa_{pp}$, the all-flavor neutrino share of the $pp$ energy-loss rate is $\frac{2}{3}\times\frac{3}{4} = \mathbf{\frac{1}{2}}$ (and $\frac{1}{2}\times\frac{3}{4} = \mathbf{\frac{3}{8}}$ for $p\gamma$).
- Meson synchrotron cooling: in kG-scale coronae, charged pions and muons cool before decaying above $E_{\mathrm{syn}} \propto B^{-1}$, suppressing all-flavor neutrinos via $f_{\mathrm{mes}}(E_\nu, B) = \frac{1}{3}f_\pi(4E_\nu) + \frac{2}{3}f_\pi(4E_\nu)f_\mu(3E_\nu)$ where $f_i = (1 + t_{\mathrm{dec},i}/t_{\mathrm{syn},i})^{-1}$.

**Conservative Chang–Cooper steady-state Fokker–Planck solver** (`solve_chang_cooper_steady_state`): Transforming MKM20 Eq. (17) to $u(y) = \varepsilon_p n_{\varepsilon_p}$ on uniform $y = \ln\varepsilon_p$ with $A(y) = D_{\varepsilon_p}/\varepsilon_p^2 = t_{\mathrm{acc}}^{-1}$ yields

$$
\frac{\partial}{\partial y}\!\left[A(y)\frac{\partial u}{\partial y} + \bigl(t_{p,\mathrm{cool}}^{-1} - 3 A(y)\bigr) u\right] - \frac{u}{t_{p,\mathrm{esc}}} + \varepsilon_p \dot{n}_{p,\mathrm{inj}} = 0.
$$

Discretizing with Chang–Cooper interface weights $\delta(w) = w^{-1} - (e^w - 1)^{-1}$ preserves M-matrix positivity, exact discrete particle balance $\sum_i r_{\mathrm{esc},i} u_i \Delta y = \sum_i q_{\mathrm{inj},i}\Delta y$ (`~1e-14`), and exact analytic limits: $u \propto \varepsilon_p^3$ below injection, $\varepsilon_p^2 n_{\varepsilon_p} \propto \varepsilon_p^{3-q}$ in the constant-flux escape regime, and $\varepsilon_p^2 n_{\varepsilon_p} \propto \varepsilon_p^4$ in the zero-escape cooling pileup limit. Two-point conservative seed deposition guarantees simultaneous particle-number and energy conservation for arbitrary $\varepsilon_{p,\mathrm{inj}}$ even off-node (`0.034%` error across `n_p = 109 -> 217`).

### 2.4 Detector Forward Folding & Population Recovery Statistics

1. **Forward counts** (`astrolab.detector_response`): $\mu_j = T \int dE_\nu\, A_{\mathrm{eff}}(E_\nu, \delta_j)\,\Phi_{\nu_\mu}(E_\nu)$ mapped through a column-normalized log-normal energy dispersion matrix $M(E_{\mathrm{reco}} \mid E_\nu)$ (exact column sum $= 1$ to $10^{-15}$). Synthetic signal counts are drawn from exact zero-truncated Poisson (inverse-CDF for small $\mu$, rejection for large $\mu$) inside unbinned Braun+2008 / binned Poisson LLR trials.
2. **Jeffreys–Beta $\mathrm{CL_s}$ & Bernoulli mixture likelihoods** (`astrolab.recovery_statistics`): From $m_i$ recoveries in $M_i$ trials per source $i$, posterior Beta draws $p_i \sim \mathrm{Beta}(m_i + \tfrac{1}{2}, M_i - m_i + \tfrac{1}{2})$ propagate via exact `poisson_binom` to $\mathrm{CL_s} = P(N \le D \mid s+b)/P(N \le D \mid b)$ (and unconditional Eq. 9 correction $p_i^{\mathrm{uncond}} = p_i (1 - e^{-\mu_i}) + p_{\mathrm{bkg}} e^{-\mu_i}$). For a four-magnetization population mixture $\mathbf{f}$ on the simplex, exact analytic marginalization over Beta posteriors agrees with memory-bounded chunked-MC `logsumexp` ($\lvert\Delta\ln L\rvert \approx 4\times 10^{-3}$).
3. **Boundary-reflected 2D KDE/HDR**: Fit bandwidth strictly on the unreflected interior $(\hat{n}_s, \hat{\gamma})$ samples, then evaluate on 9 reflected tiles across $[0, 100]\times[1, 4]$ so probability integrates identically to `1.0000` without inflating covariance.

---

## 3. Failure Boundaries & Numerical Pitfalls

1. **Double-counting $\kappa_{pp}$ in hadronic neutrino yields**: Always check whether $t_{pp}^{-1}$ already includes inelasticity $\kappa_{pp} = 0.5$; multiplying by $0.25$ instead of $0.50$ underestimates the $pp$ neutrino component by $2\times$.
2. **Missing $1/2$ prefactor in Chodorowski+1992 Bethe–Heitler rate**: Omitting the factor of $1/2$ doubles BH cooling, artificially suppressing NGC 1068 neutrino counts by ~20–25%.
3. **Soft X-ray target-field leakage into optical/UV**: Extending the coronal Comptonized power law $L_\varepsilon \propto \varepsilon^{1-\Gamma_X}$ down to $2\,\mathrm{eV}$ without a low-energy exponential rolloff below $\max(\varepsilon_{\mathrm{disk,cut}}, 0.1\,\mathrm{keV})$ double-counts the disk UV bump and artificially suppresses PeV protons via excess BH cooling.
4. **Conditioned vs. unconditional $\mathrm{CL_s}$ divergence**: Under fixed-position proxy recovery ($\mathrm{TS} \ge 3.841$) and competing BH cooling, conditioned $\mathrm{CL_s}(10^6) = 1.63\times 10^{-6}$ excludes $\sigma_p = 10^6$, whereas unconditional $\mathrm{CL_s}(10^6) = 0.076$ does not reach 95% exclusion without relaxing the threshold; always report both explicitly.
5. **Single-delta $E_\nu = 0.05 E_p$ mapping vs. broad secondary kernels & EM cascades**: Delta-function neutrino mapping reproduces the $10\text{–}100\,\mathrm{TeV}$ diffuse peak within a factor of 2 (`0.82x..1.96x`), but underpredicts the exponential tail above $\sim 300\,\mathrm{TeV}$ compared to full differential `AMES`/`ATHEνA` kernels and omits escaping $1\text{–}100\,\mathrm{MeV}$ pair-cascade gamma rays.
6. **Magnetic-power $L_X < L_B$ validity across energies**: Even when $L_X \ge L_B$ sources contribute `< 0.06%` at $10\text{–}100\,\mathrm{TeV}$, they can dominate sub-TeV tails (up to `84.5%` in Model A′ below 1 TeV); always audit and save the strictly filtered $L_X < L_B$ spectrum alongside the full-domain spectrum.
7. **Chang–Cooper post-hoc clipping**: Never silently clip `np.maximum(u, 0)` before verifying `min(u_raw) >= -1e-10 * max(u_raw)`; silent clipping masks real numerical instabilities.
