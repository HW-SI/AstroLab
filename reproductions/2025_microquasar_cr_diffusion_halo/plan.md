# Reproduction Plan — Ohira (2025): VHE Gamma-Rays from Cosmic Rays Escaping Galactic Black Hole Binaries

- **Target paper**: Yutaka Ohira (2025), *"Very-high-energy gamma-rays from cosmic rays escaping from Galactic black hole binaries"*, *MNRAS* 541(3), 2434–2439 (`DOI: 10.1093/mnras/staf1176`, `arXiv:2410.22976v2`).
- **Survey**: `scouting/surveys/2025_microquasar_cr_diffusion_halo.md`.
- **Target evidence level**: `L4` (cold executable reproduction + exact EPS curve benchmarks + quadrature/cutoff convergence + analytic conservation, asymptotic slope regimes, and spherical line-of-sight projection closure).

## 1. Scientific Scope & Critical Erratum

Ohira (2025) models extended TeV–PeV gamma-ray halos around five Galactic microquasars (`V4641 Sgr`, `SS 433`, `GRS 1915+105`, `MAXI J1820+070`, `Cygnus X-1`) as hadronic `pp -> pi0 -> 2 gamma` emission from cosmic-ray protons escaping continuously from a finite bubble shell of radius $R_1$ into an infinite homogeneous medium with Bohm diffusion ($\delta = 1$, $B = 10\,\mu\mathrm{G}$) and illuminating an outer emission shell $R_1 \le r \le R_2$.

- **Critical paper erratum (Eq. 2)**: The printed Green function has an extra square in the exponent, $\exp(-(\lvert\mathbf{r}-\mathbf{r}'\rvert^2 / R_d)^2)$, which is dimensionally inconsistent. Replacing it with the exact 3D Gaussian heat kernel $\exp(-\lvert\mathbf{r}-\mathbf{r}'\rvert^2 / R_d^2) / (\pi^{3/2} R_d^3)$ with $R_d = \sqrt{4 D_{xx} \tau}$ rigorously yields Eqs. (5) and (9) and global conservation $\int_0^\infty 4\pi r^2 f\,dr = Q_{\mathrm{esc}} t$.
- **Exact closed-form time-integrated shell density**: Eliminates the integrable $t' \to t$ singularity in Eq. (5) using $\mathcal{H}(x) = e^{-x^2}/\sqrt{\pi} - x\,\mathrm{erfc}(x)$ (evaluated via `erfcx` / asymptotic series at large $x$ for zero catastrophic cancellation).
- **Exact Bohm baseline vs rounded-gyroradius offset**: We adopt exact CGS Bohm diffusion $D_B(p) = \beta c r_g / 3 = \beta c (p c) / (3 e B)$ ($D_B(1\,\mathrm{PeV}, 10\,\mu\mathrm{G}) = \frac{1}{3}\times 10^{28} = 3.33333\times 10^{27}\,\mathrm{cm^2\,s^{-1}}$ exactly by SI–CGS unit definition) as the canonical physics baseline without tuning, while explicitly quantifying the ~8–9% offset relative to the paper's rounded gyroradius $r_g \approx 0.1\,\mathrm{pc}$ (`D_B(1 PeV) ~ 3.08e27`, `~0.925 D_B`) / `3.0e27` (`0.90 D_B`) in diagnostics.
- **Cross-paper toolkit reuse**: Directly reuses `astrolab.cr_kinematics`, `astrolab.hadronic_pp` (`model="pythia8"`), `astrolab.nuclear_enhancement`, and `astrolab.hadronic_radiation` (from the Kafexhiu et al. 2014 reproduction) for full `pp -> gamma` SEDs, explicitly reporting high-energy $T_p > 1\,\mathrm{PeV}$ extrapolation fractions and `tp_max_gev = 1e7, 1e8, 1e9 GeV` sensitivity.

## 2. Architecture & Orthogonal Toolkit Extraction

### New Reusable Toolkit Modules (Delegated to Claude Code)

1. **`astrolab/cr_diffusion_3d.py`** (+ `tests/test_cr_diffusion_3d.py`):
   - `diffusion_length_cm(d_cm2_s, time_s)`: $R_d = \sqrt{4 D t}$.
   - `bohm_diffusion_coefficient(p_gev_c, b_gauss, *, charge=1.0, m_n_gev=M_PROTON_GEV, ultrarelativistic=False)`: exact Bohm diffusion coefficient $D_B = \beta c r_g / 3$ in $\mathrm{cm^2\,s^{-1}}$ (reusing `astrolab.cr_kinematics`).
   - `point_green_density(r_cm, rd_cm)`: corrected 3D Gaussian Green function $G(r; R_d)$ ($\mathrm{cm^{-3}}$).
   - `shell_green_density(r_cm, r_shell_cm, rd_cm)`: instantaneous thin-shell Green kernel $K_{\mathrm{sh}}(r, R_1; R_d)$ with exact $r \to 0$ limit ($\mathrm{cm^{-3}}$).
   - `continuous_point_density(r_cm, d_cm2_s, time_s)`: exact $\mathrm{erfc}(r / R_d) / (4 \pi D r)$ ($\mathrm{s\,cm^{-3}}$ per unit injection rate).
   - `continuous_shell_density(r_cm, r_shell_cm, d_cm2_s, time_s)`: exact closed-form time-integrated shell solution via $\mathcal{H}(x)$ with cancellation-free `erfcx` evaluation and exact $r \to 0$ limit ($\mathrm{s\,cm^{-3}}$ per unit injection rate).
   - `shell_region_fraction(r_min_cm, r_max_cm, r_shell_cm, rd_cm)`: exact instantaneous fraction of thin-shell-injected particles inside $[r_{\min}, r_{\max}]$ (integrand of Ohira Eq. 9, supporting arbitrary $r_{\min} \ge 0$ including $r_{\min} = R_1$).
   - `continuous_shell_region_fraction(r_min_cm, r_max_cm, r_shell_cm, d_cm2_s, time_s, *, method="time_u", n_quad=128)`: exact $M(t, p)$ via singularity-free $u = \sqrt{\tau / t}$ Gauss–Legendre integration of Eq. (9) (`method="time_u"`) and independent radial Gauss–Legendre integration of $4\pi r^2 f(t,r)/t$ (`method="radial"`), plus closed-form antiderivative (`method="analytic"`) for cross-verification.
   - `diffusion_break_momentum(radius_cm, time_s, b_gauss, *, charge=1.0)`: exact break momentum $p_b$ satisfying $R_d(t, p_b) = R$ under Bohm diffusion.
   - `uniform_ball_region_fraction(r_min_cm, r_max_cm, r_ball_cm, d_cm2_s, time_s, *, n_quad=96)`: continuous uniform-ball injection diagnostic contrasting $M_{\mathrm{ball}} \to 0$ vs $M_{\mathrm{shell}} \to 1/2$ as $R_d \to 0$.

2. **`astrolab/spherical_projection.py`** (+ `tests/test_spherical_projection.py`):
   - `project_spherical_emissivity(b_cm, emissivity_fn, r_max_cm, *, r_min_cm=0.0, split_radii_cm=(), n_per_segment=64)`: exact line-of-sight integral $I(b) = \frac{1}{2\pi} \int_{z_{\min}}^{z_{\max}} q(\sqrt{b^2 + z^2})\,dz$ (surface brightness per steradian for an optically thin isotropic source, so $2\pi \int_0^{r_{\max}} I(b)\,b\,db = \frac{1}{4\pi} \int_0^{r_{\max}} 4\pi r^2 q(r)\,dr$, or dimensionless `factor=2.0` returning $2 \int q\,dz$ directly matching $2\pi \int b\,db \int q\,dz = 4\pi \int r^2 q\,dr$ — we will make the normalization convention explicit and document `factor` cleanly!).
   - `projected_enclosed_flux(b_grid_cm, surface_brightness, *, r_max_cm=None)` and `projected_containment_radius(b_grid_cm, surface_brightness, fraction=0.39)`: computes $R_{39}$, $R_{68}$, and 2D-to-3D total luminosity closure.
   - Analytic benchmarks: uniform hollow shell $[R_1, R_2]$ (limb-to-center ratio $\sqrt{3}$ for $R_2 = 2 R_1$) and steady $1/r$ emissivity on $[R_1, R_2]$ (limb-to-center ratio $\operatorname{arcosh}(2)/\ln(2) \approx 1.89997$).

### Existing Toolkit Modules Reused (Zero Duplication)

- `astrolab.cr_kinematics` (`C_CGS`, `GEV_TO_ERG`, `KPC_TO_CM`, `M_PROTON_GEV`, `beta_from_momentum`, `momentum_per_nucleon_from_kinetic`)
- `astrolab.hadronic_pp` (`pp_differential_cross_section`, `PP_BREAKPOINTS_GEV`)
- `astrolab.nuclear_enhancement` (`nuclear_enhancement_factor`)
- `astrolab.hadronic_radiation` (`gamma_emissivity_from_intensity`, `gamma_emissivity_from_momentum_intensity`)

## 3. Reproduction Deliverables (`reproductions/2025_microquasar_cr_diffusion_halo/`)

- `main.py` (cold executable — NEVER reads `reference/`):
  - Computes all 6 Fig. 1 modification curves (`R1=30 pc`, `R2=40,50,60 pc`, `t=1e5, 1e7 yr`) with exact Bohm baseline AND `0.91 D_B` / `r_g = 0.1 pc` sensitivity, plus Eq. (9) vs radial vs closed-form equivalence, global conservation & second-moment checks, asymptotic $\delta/2, \delta, 3\delta/2$ slope diagnostics, continuous vs impulsive comparison, and thin-shell vs solid-ball geometry comparison.
  - Computes full hadronic `pp -> gamma` SEDs (`Pythia8`, `Q_esc(p) ~ p^-2`) for the three unified escape ages (`t = 1e5, 1e6, 1e7 yr`, `R1 = 30 pc`, `R2 = 60 pc`) across `E_gamma in [1, 1000] TeV`, plus sensitivity sweeps (`tp_max_gev = 1e7, 1e8, 1e9 GeV`, `n_per_segment = 48 vs 96`, with/without nuclear enhancement, exact vs ultra-relativistic Jacobian, high-energy $T_p > 1\,\mathrm{PeV}$ contribution fractions).
  - Computes L4 spherical line-of-sight surface brightness profiles $I_\gamma(E_\gamma, b)$ at $E_\gamma = 1, 10, 50, 100, 1000\,\mathrm{TeV}$ for `t = 1e5, 1e6, 1e7 yr`, exact 2D-to-3D flux closure, analytic shell/steady-state benchmarks, $R_{39}$/$R_{68}$ containment radii, and angular comparison against LHAASO constraints for MAXI J1820+070 ($d = 2.96\,\mathrm{kpc}$, $\theta_{39} < 0.28^\circ$) and Cygnus X-1 ($d = 2.2\,\mathrm{kpc}$, $\theta_{39} < 0.22^\circ$).
  - Saves compact `output/results.npz` and `output/summary.json`.
- `figures.py`: Generates 4 publication-grade figures into `output/`:
  1. `fig1_diffusion_modification_and_regimes.png`: Fig. 1 6-curve reproduction vs digitized EPS + log residual panel + asymptotic $\delta/2, \delta, 3\delta/2$ slope diagnostic.
  2. `fig2_microquasar_unified_seds.png`: 5-panel unified SED reproduction (Figs. 2–6: V4641 Sgr, SS 433, GRS 1915+105, MAXI J1820+070, Cygnus X-1) overlaying our cold Pythia8 SED, digitized Ohira (2025) model curve, LHAASO & HAWC detections/error bars/upper limits, and per-source residual inset/panel.
  3. `fig3_pp_sensitivity_and_geometry.png`: High-energy $T_p^{\max}$ & $T_p > 1\,\mathrm{PeV}$ extrapolation fraction + nuclear enhancement sensitivity + thin-shell vs uniform-ball and continuous vs impulsive injection comparison.
  4. `fig4_halo_morphology_and_tension.png`: Energy-dependent projected surface brightness $I_\gamma(E_\gamma, b)$, limb-brightening analytic checks, and $R_{39}(E_\gamma)$ angular comparison highlighting the uniform-shell tension with LHAASO MAXI J1820+070 and Cygnus X-1 limits.
- `verify.py`: 10 non-tautological checks (`V01`–`V10`), recomputing every metric directly from `results.npz` arrays and `reference/*.csv`, validated with a 5-array zeroing fault-injection test:
  - `V01`: Global conservation ($\int_0^\infty 4\pi r^2 K\,dr = 1$) & second moment ($\langle r^2 \rangle = R_1^2 + 6 D \tau$) of corrected 3D Green kernel (`< 1e-10`).
  - `V02`: Three-way solver equivalence for $M(t,p)$ (time-$u$ Eq. 9 vs radial Eq. A6 vs closed-form antiderivative Eq. A7; `< 1e-10`) & exact $r \to 0$ continuity.
  - `V03`: Asymptotic regimes & break scaling (`M -> 1/2 + R_d/(3 sqrt(pi) R1)`, 1D $\Delta s = \delta/2$, 3D steady $\Delta s = \delta$, impulsive $\Delta s = 3\delta/2$, solid ball $M_{\mathrm{ball}} \to 0$).
  - `V04`: Fig. 1 benchmark vs 384 digitized EPS vertices (all 6 curves exact Bohm RMS `< 0.03 dex`, plus `r_g = 0.1 pc` / `0.91 D_B` sensitivity `< 0.01 dex`).
  - `V05`: Hadronic `pp` convolution numerical convergence (`n_per_segment` doubling `< 1e-5`; `tp_max_gev = 1e8 -> 1e9 GeV` originally differed by `1.18%–1.57%` at `1 PeV` and failed `< 1e-3`, motivating raising the canonical cutoff-free baseline to `1e9 GeV` where `1e9 -> 1e10 GeV` converges to `< 1e-3`; explicit `beta`-Jacobian cancellation `< 1e-14`; exact relativistic vs ultra-relativistic kinematics `O(m_p / T_p) ~ 3e-4` at `1 TeV`).
  - `V06`: Unified 5-microquasar SED shape reproduction vs 192 unclipped digitized EPS vertices (per-source shape-normalized RMS `< 0.04 dex` across Figs. 2–6).
  - `V07`: Observational consistency check against 37 LHAASO/HAWC detections & 12 upper limits (no upper-limit violation beyond documented tolerance; transparent reporting of residuals).
  - `V08`: High-energy $T_p > 1\,\mathrm{PeV}$ extrapolation fraction & nuclear-enhancement / cutoff sensitivity diagnostics (non-degenerate, physically ordered).
  - `V09`: Spherical projection analytic benchmarks (uniform-shell $\sqrt{3}$ error `< 1e-8`, steady $1/r$ $\operatorname{arcosh}(2)/\ln(2)$ error `< 1e-6`) and full-`pp` 2D-to-3D flux closure (`< 1e-6`) + $R_{39}/R_{68}$ grid convergence (`< 0.5%`).
  - `V10`: Morphological L4 extension audit (zero emission for $b > R_2$, non-negative brightness, monotonic high-energy outer-shell filling as higher-energy CRs diffuse deeper into $[R_1, R_2]$ increasing $R_{39}$, and explicit LHAASO angular tension for MAXI J1820+070 & Cygnus X-1).
- `meta.yaml`: Complete metadata linking `thin_disk_cr_transport.md` (multi-paper living playbook!), all 6 reused+new toolkit modules, 4 figures, transparent limitations/errata, and clean human-readable LaTeX.

## 4. Living Playbook Integration (Stage 5)

Merge into existing `methods/thin_disk_cr_transport.md` (keeping filename and title `Galactic CR Transport`, with `- **Domain**: Particle Transport & Escape` without backticks), uniting Galactic steady thin-disk transport (Bhadra et al. 2024) and local finite-age 3D source-escape diffusion (Ohira 2025) under one clean playbook, and cross-linking `methods/hadronic_pp_gamma_emission.md`.
