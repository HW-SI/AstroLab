# Stage 2 Implementation Plan — Kafexhiu et al. (2014) Hadronic `pp -> gamma` Parametrization

- **Paper**: Ervin Kafexhiu, Felix Aharonian, Andrew M. Taylor & Gabriela S. Vila (2014), *"Parametrization of gamma-ray production cross-sections for pp interactions in a broad proton energy range from the kinematic threshold to PeV energies"*, *Phys. Rev. D* **90**(12), 123014 (`arXiv:1406.7369v2`, DOI: `10.1103/PhysRevD.90.123014`).
- **Slug**: `2014_hadronic_pp_gamma_parametrization`
- **Target Status / Evidence Level**: `partial`, `L4` (all 29 analytical equations, all 4 high-energy models, exact two-body decay kinematics/conservation, Sihver nuclear enhancement, full proton-spectrum convolution with grid convergence, and EPS-digitized direct curve comparisons verified; original raw MC event files, full experimental datasets, and Fig. 6 $A_1,A_2,A_3$ partial-wave fit coefficients are not shipped in the paper).
- **Stage 1 Survey**: `scouting/surveys/2014_hadronic_pp_gamma_parametrization.md`

---

## 1. Scientific & Numerical Design Decisions

1. **Constants & Units** (natural units $\hbar = c = k_B = 1$ internally; energies in $\mathrm{GeV}$, cross-sections in $\mathrm{mb}$, CGS emissivities via `MB_TO_CM2` and `C_CGS` reused from `astrolab.cr_kinematics`):
   - `M_PROTON_GEV = 0.93827208816` (reused directly from `astrolab.cr_kinematics`)
   - `M_PI0_GEV = 0.1349768` (PDG neutral pion mass; $m_{\pi^0}/2 = 0.0674884\,\mathrm{GeV}$)
   - Exact kinematic threshold derived from masses: $T_p^{\mathrm{th}} = 2 m_{\pi^0} + m_{\pi^0}^2/(2 m_p) = 0.2796622638130566\,\mathrm{GeV}$ (never rounded `0.2797`).
   - All `log` in Eqs. (1), (12), and (19) are natural logarithms (`np.log` / `np.log1p`).
2. **PRD vs. arXiv v2 `T_p = 1 GeV` Boundary Convention**:
   - Default `boundary_convention="prd"` assigns $T_p = 1\,\mathrm{GeV}$ to Geant4 ($1 \le T_p \le 4\,\mathrm{GeV}$), matching Eq. (12) and the published red curve in `Geant4Tp1GeV.eps` (within `~1%`, whereas arXiv Table V's $T_p \le 1$ branch is `+27.4%` higher at $E_\gamma = 0.2\,\mathrm{GeV}$).
   - Provide explicit `boundary_convention="arxiv"` option for audit/regression comparisons.
3. **High-Energy Model Switching & Native-Branch Evaluation**:
   - Hybrid composite prescription: experimental $\sigma_{1\pi}+\sigma_{2\pi}$ ($T_p^{\mathrm{th}} \le T_p < 2\,\mathrm{GeV}$), Geant4 Eq. (6) ($2 \le T_p < 5\,\mathrm{GeV}$), Geant4 Eq. (7) ($5 \le T_p \le T_{\mathrm{tran}}$), selected high-energy model (`geant4`, `pythia8`, `sibyll`, `qgsjet`) above $T_{\mathrm{tran}}$ (`1e5`, `50`, `100`, `100` GeV).
   - Explicit `allow_extrapolation: bool = False` guard for `geant4` above $10^5\,\mathrm{GeV}$ (set `True` only when explicitly reproducing Fig. 5's $10^6\,\mathrm{GeV}$ comparison).
   - Provide `native_branch=True` mode on multiplicity / $A_{\max}$ / differential cross-section helpers for single-generator benchmarks (e.g., Geant4 Eq. (6) at $1 \le T_p < 5\,\mathrm{GeV}$, Pythia 8 at $T_p = 50\,\mathrm{GeV}$).
4. **Catastrophic-Cancellation-Free Algebra**:
   - Factored CM pion momentum: $D = 2 m_p (T_p - T_p^{\mathrm{th}})$, $P_\pi^{*,\max} = \sqrt{D(D + 8 m_p m_{\pi^0})} / (2\sqrt{s})$.
   - Inelastic threshold factor: $-\mathrm{expm1}(-1.9\,\mathrm{log1p}((T_p - T_p^{\mathrm{th}})/T_p^{\mathrm{th}}))$.
   - Photon endpoints: $E_\gamma^{\max} = (E_\pi^{\max,\mathrm{LAB}} + \sqrt{(E_\pi^{\max,\mathrm{LAB}})^2 - m_{\pi^0}^2})/2$, $E_\gamma^{\min} = m_{\pi^0}^2 / (4 E_\gamma^{\max})$.
   - Peak-centered variable: $Y_\gamma - m_{\pi^0} = (E_\gamma - m_{\pi^0}/2)^2 / E_\gamma$, $X_\gamma = (E_\gamma - m_{\pi^0}/2)^2 / [E_\gamma (E_\pi^{\max,\mathrm{LAB}} - m_{\pi^0})]$, and $1 - X_\gamma^\alpha = -\mathrm{expm1}(\alpha \ln X_\gamma)$ near $X_\gamma \to 1$.
5. **Honest Preservation of Published Model Limitations**:
   - Preserve paper-faithful $\sigma_{1\pi}$ and $\sigma_{\mathrm{inel}}$ without silent clipping; explicitly diagnose and report the near-threshold $\sigma_{1\pi} > \sigma_{\mathrm{inel}}$ crossing ($T_p < 0.28326\,\mathrm{GeV}$), piecewise jumps (`+30.9%` at 1 GeV, `+11.5%` at 5 GeV, `+70.3%` QGSJET-I at 100 GeV), empirical photon-number non-unitarity ($R_N \ne 1$), and low-energy nuclear enhancement divergence ($\epsilon A_{\max} \propto \Delta^{-2.025}$ below $1\,\mathrm{GeV/n}$).

---

## 2. Orthogonal Reusable Toolkit Modules (`astrolab/`)

Four orthogonal, independently testable modules (reusing `astrolab.cr_kinematics` for proton momentum/kinetic-energy/velocity conversions and CGS constants):

1. **`astrolab/two_body_decay.py`** (+ `tests/test_two_body_decay.py`):
   - `two_photon_energy_bounds(parent_energy_gev, parent_mass_gev)`
   - `minimum_parent_energy_two_photon(photon_energy_gev, parent_mass_gev)`
   - `isotropic_two_photon_kernel(photon_energy_gev, parent_energy_gev, parent_mass_gev, branching_ratio=1.0)`
   - `isotropic_two_photon_spectrum(photon_energy_gev, parent_spectrum_fn, parent_mass_gev, parent_energy_max_gev, branching_ratio=1.0, n_quad=128)` using singularity-free hyperbolic substitution $E_\pi = m_\pi \cosh u$ ($dE_\pi / \sqrt{E_\pi^2 - m_\pi^2} = du$).
2. **`astrolab/hadronic_pp.py`** (+ `tests/test_hadronic_pp.py`):
   - `M_PI0_GEV`, `PP_MODEL_NAMES = ("geant4", "pythia8", "sibyll", "qgsjet")`, `PP_BREAKPOINTS_GEV`
   - `pp_pion_threshold(proton_mass_gev=..., pion_mass_gev=...)`
   - `pp_cm_energy_squared(tp_gev, proton_mass_gev=...)`
   - `pp_pion_max_energy(tp_gev, proton_mass_gev=..., pion_mass_gev=...)`
   - `pp_gamma_energy_bounds(tp_gev, proton_mass_gev=..., pion_mass_gev=...)`
   - `pp_inelastic_cross_section(tp_gev, ...)` (Eq. 1)
   - `pp_single_pi0_cross_section(tp_gev, ...)` (Eqs. 2–4)
   - `pp_two_pi0_cross_section(tp_gev)` (Eq. 5) & `pp_exclusive_two_pion_fit(tp_gev, channel)` (Fig. 3 caption)
   - `neutral_pion_multiplicity(tp_gev, model="geant4", native_branch=False, allow_extrapolation=False, ...)` (Eqs. 6–7, Table IV)
   - `inclusive_neutral_pion_cross_section(tp_gev, model="geant4", allow_extrapolation=False, ...)`
   - `pp_gamma_peak(tp_gev, model="geant4", native_branch=False, allow_extrapolation=False, ...)` (Eq. 12, Table VII)
   - `pp_gamma_shape(tp_gev, egamma_gev, model="geant4", boundary_convention="prd", native_branch=False, ...)` (Eqs. 9, 11, 14, 15, Table V)
   - `pp_gamma_differential_cross_section(tp_gev, egamma_gev, model="geant4", boundary_convention="prd", native_branch=False, allow_extrapolation=False, ...)` (Eq. 8)
   - `pp_delta_approx_differential_cross_section(tp_gev, egamma_gev, k_pi=0.17, ...)` (Eq. 29 + Eq. 13)
3. **`astrolab/nuclear_enhancement.py`** (+ `tests/test_nuclear_enhancement.py`):
   - `sihver_reaction_cross_section(projectile_a, target_a, radius_fm=1.36)` (Eq. 17)
   - `wounded_nucleon_factor(projectile_a, target_a, sigma_pa_mb, sigma_pb_mb, sigma_ab_mb)` (Eq. 16)
   - `high_energy_nuclear_growth(tp_gev_per_n, pp_inelastic_fn, reference_energy_gev=1e3)` (Eq. 19)
   - `nuclear_enhancement_coefficients(projectile_a, projectile_abundance, target_a, target_abundance, reaction_xs_fn=..., proton_radius_fm=1.0)` (Eqs. 21–23)
   - `nuclear_enhancement_factor(tp_gev_per_n, coefficients, pp_inelastic_fn, reference_energy_gev=1e3, include_growth=True, min_valid_energy_gev=None, low_energy_policy="raw")` (Eq. 24, supporting `"raw"`, `"raise"`, `"clamp"` — explicit caller choice, never silent!).
   - `nuclear_enhancement_direct_sum(tp_gev_per_n, projectile_a, projectile_abundance, target_a, target_abundance, pp_inelastic_fn, ...)` (Eq. 20 exact double sum for closure testing).
4. **`astrolab/hadronic_radiation.py`** (+ `tests/test_hadronic_radiation.py`):
   - `min_proton_kinetic_energy_for_gamma(egamma_gev, proton_mass_gev=..., pion_mass_gev=...)` (exact kinematic inversion of $E_\gamma^{\max}(T_p) = Y_\gamma$!)
   - `piecewise_log_quadrature_nodes(t_min, t_max, breakpoints, n_per_segment=64)`
   - `gamma_emissivity_from_intensity(egamma_gev, intensity_fn, *, hydrogen_density_cm3, dsigma_fn, tp_min_gev=..., tp_max_gev=..., breakpoints=..., n_per_segment=64, enhancement_fn=None, scale_factor=None)` (Eq. 25, exact piecewise Gauss–Legendre in $\ln T_p$!)
   - `gamma_emissivity_from_density(egamma_gev, density_fn, ...)` ($J(T_p) = \frac{\beta_p c}{4\pi} N_p(T_p)$ via `astrolab.cr_kinematics.beta_from_momentum`)
   - `gamma_emissivity_from_momentum_intensity(egamma_gev, momentum_intensity_fn, ...)` (exact $dp_p/dT_p = 1/\beta_p$ Jacobian via `astrolab.cr_kinematics`!)
   - `secondary_spectrum_moments(tp_gev, dsigma_fn, *, n_quad=128, proton_mass_gev=..., pion_mass_gev=...)` (computes $M_0$, $M_1$, $R_N = M_0/(2\sigma_\pi)$, and $K_\gamma = M_1/(T_p \sigma_{\mathrm{inel}})$ via split-at-$m_{\pi^0}/2$ $\ln E_\gamma$ quadrature).

---

## 3. Reproduction Deliverables (`reproductions/2014_hadronic_pp_gamma_parametrization/`)

- **`reference/`** (staged from arXiv vector EPS files — read ONLY by `figures.py` and `verify.py`, NEVER by `main.py`):
  - `fig10_13_model_spectra_eps.csv` (Geant4 1 & 1000 GeV, Pythia 8 / SIBYLL / QGSJET 1000 GeV MC points & red fit curves)
  - `fig14_nuclear_enhancement_eps.csv` (Sihver, Letaw, Tripathi with and without $\mathcal{G}(T_p)$)
  - `fig15_astrophysical_sed_eps.csv` (Geant4 full, nuclear-enhanced, $\delta$-approx, threshold fit)
- **`main.py`** (`--scale test|default|paper`, `--out`):
  - Computes 1D cross-section & multiplicity arrays (`sigma_inel`, `sigma_1pi`, `sigma_2pi`, `sigma_pi`, `<n_pi0>`, `A_max`) across all 4 models from $T_p^{\mathrm{th}}$ to $10^6\,\mathrm{GeV}$ (with explicit Geant4 extrapolation flag above $10^5\,\mathrm{GeV}$).
  - Evaluates differential cross-sections $d\sigma_\gamma/dE_\gamma$ across representative energies (`0.3, 0.4, 0.6, 1.0, 2, 5, 10, 100, 10^3, 10^4, 10^5, 10^6 GeV`), including PRD vs. arXiv `1 GeV` branch audit and exact log-symmetry / photon-number & energy moment ledger $(M_0, M_1, R_N, K_\gamma)$.
  - Runs complete piecewise discontinuity fingerprint across $T_b \in \{0.56, 1, 2, 4, 5, 20, 50, 100\}\,\mathrm{GeV}$ and near-threshold $\sigma_{1\pi} = \sigma_{\mathrm{inel}}$ root finder.
  - Evaluates Sihver nuclear enhancement factor ($\epsilon_c, \epsilon_1, \epsilon_2$, $\epsilon(T_p)$ with/without $\mathcal{G}$, Eq. 20 vs Eq. 24 closure, low-energy divergence ledger).
  - Computes Fig. 15 astrophysical SED ($\alpha=2.0, \beta=1.0, p_p^{\max}=10^4\,\mathrm{GeV}/c$, Geant4) with exact $dp/dT_p$ Jacobian, grid-convergence sweep ($N_{\mathrm{seg}} \in \{32, 64, 128\}$), direct $p$-variable vs $T$-variable quadrature invariance, omitted-Jacobian sensitivity, explicit clamped-at-1-GeV nuclear enhancement sensitivity, and $\delta$-approximation comparison.
  - Sweeps proton spectral indices $\alpha \in \{1.5, 1.75, 2.0, 2.25, 2.5\}$ and cutoff indices $\beta \in \{0.5, 1.0, 2.0\}$ across all 4 hadronic models to fit threshold parameters $(\eta, \delta)$ (Eq. 27) and cutoff parameters $\beta'$ (Eq. 28) and benchmark directly against Table VIII's $\beta' = a\beta/(\beta+b)$!
- **`figures.py`**: 4 crisp, publication-quality multi-panel figures with direct overlays against the digitized EPS reference curves and MC points (`fig1_cross_sections_and_multiplicity.png`, `fig2_differential_spectra_and_symmetry.png`, `fig3_nuclear_enhancement_and_boundaries.png`, `fig4_astrophysical_sed_and_scaling.png`).
- **`verify.py`**: 10 independent quantitative checks (V01–V10 from Stage 1 Survey + strict JSON/NPZ hygiene & `< 2 MiB` cap), writing `outputs/verification.json` with exact `ok` and `elapsed_s` schema.
- **`meta.yaml`**: Full provenance, LaTeX-clean equations, quantitative comparison table vs. Kafexhiu et al. (2014), and honest caveats (PRD vs. arXiv 1 GeV boundary, Table I 397 MeV 9× erratum, near-threshold $\sigma_{1\pi}>\sigma_{\mathrm{inel}}$ crossing, QGSJET-I 100 GeV `+70.3%` jump, low-energy nuclear enhancement divergence, and Fig. 15 missing absolute normalization / low-energy $\epsilon$ rule).

---

## 4. Verification & Scale Targets

| Parameter | `test` | `default` | `paper` |
|---|---:|---:|---:|
| Main $T_p$ grid points | 160 | 800 | 2000 |
| Single-$T_p$ $E_\gamma$ grid | 120 | 320 | 800 |
| Fig. 15 SED $E_\gamma$ grid | 48 | 160 | 400 |
| Piecewise GL nodes/segment | 32 | 64 | 128 |
| Scaling sweep $(\alpha, \beta)$ | 2 × 2 | 5 × 3 | 5 × 5 |
| Target runtime (CPU) | ~2 s | ~12 s | ~40 s |
