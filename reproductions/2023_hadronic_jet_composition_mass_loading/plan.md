# Reproduction Plan — Kantzas et al. (2023)

- **Paper**: D. Kantzas, S. Markoff, M. Lucchini, C. Ceccobello & K. Chatterjee (2023), *"Exploring the role of composition and mass-loading on the properties of hadronic jets"*, *MNRAS* 520(4), 6017–6039 (`DOI: 10.1093/mnras/stad521`, `arXiv:2301.06382v1`).
- **Slug**: `2023_hadronic_jet_composition_mass_loading`
- **Target Evidence Level**: **L4 — Physical Admissibility** (quantitative match to lossless vector PDF benchmarks + conservation/invariance/admissibility laws + clean-room multi-zone lepto-hadronic radiative scaling check).

## 1. Scope & Explicit Boundaries

### Reproduced to L4
1. **Relativistic pair-proton plasma thermodynamics** (`astrolab/jet_thermodynamics.py`):
   - Exact Maxwell–Jüttner mean Lorentz factor $\langle\gamma\rangle(\Theta) = K_1(1/\Theta)/K_2(1/\Theta) + 3\Theta$ (evaluated in numerically stable overflow-safe form via scaled `scipy.special.kve` across $\Theta \in [10^{-4}, 10^4]$).
   - Hard-cutoff and exponential-cutoff power-law mean Lorentz factors $\langle\varepsilon\rangle(p, \varepsilon_{\min}, \varepsilon_{\max})$, including the exact logarithmic limit at $p = 1$ and $p = 2$.
   - Specific enthalpy $h(\eta_e, \langle\varepsilon_e\rangle, \langle\varepsilon_p\rangle)$ for arbitrary pair-to-proton ratio $\eta_e = n_e / n_p \ge 1$ ($\Gamma_e = 4/3$, $\Gamma_p = 5/3$), verified against 900 lossless vector vertices across 6 panels of Fig. 1 ($p=2.2$) and Fig. A1 ($p=1.7$).
   - Hot vs. cold magnetization ($\sigma$ vs. $\sigma_c$), multiplicative ($\mu = \gamma(1+\sigma)(1+h)$) vs. additive ($\mu = \gamma(\sigma+h+1)$) Bernoulli energy flux conventions, critical proton-acceleration enthalpy $h_{\rm crit}$, non-thermal proton energy density $U_p$, power-law normalization $K_p$, and lateral-escape maximum proton energy $\varepsilon_{p,\max}$.
2. **Steady-state & GRMHD-calibrated mass-loaded jet dynamics** (`astrolab/jet_mass_loading.py`):
   - Parabolic-to-conical jet geometry ($\gamma(z \le z_{\rm acc})$, $\theta = 0.15/\gamma$, $r(z)$, $n(z)$, $B(z)$) and exact coupled steady-state post-$z_{\rm acc}$ Bernoulli solver verified against the 80-point lossless vector benchmark of Fig. B4.
   - Baryonic mass-loading ($z_{\rm diss} = 100\,r_g \to z_{\rm load,end} = 10^4\,r_g$, $f_\rho = 10$, Fig. 4), raw and renormalized GRMHD B10 polynomials (Figs. 5 & 6), explicit $x=2$ discontinuity audit (`+1.1%` in $\sigma$, `-24.5%` in $h$), Appendix C artificial mass-loss guard (`constrain_h` with $\mu_{\rm B10}$ polynomial and $h \ge \sigma/100$ floor), and Discussion $f_{\rm heat}$ magnetic dissipation ramp (Fig. 9).
   - Proton energy crisis budget $(\Gamma_p U_p / \rho c^2)/\mu$ vs. $h$ across $\eta_e \in \{1, 10, 100\}$ (Fig. 10 & Fig. E1).
3. **Clean-room multi-zone lepto-hadronic SED scaling check**:
   - Feeds the solved multi-zone profiles $(r(z), B(z), n_e(z), n_p(z), \gamma(z), U_p(z), K_p(z))$ directly into existing AstroLab modules (`astrolab.jet_synchrotron`, `astrolab.leptonic_radiation`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`, `astrolab.cr_kinematics`) to compute primary electron synchrotron and $pp$ $\pi^0 \to 2\gamma$ SEDs comparing $\eta_e = 1$ vs. $\eta_e = 10^4$ and steady vs. mass-loaded jets.

### Explicitly Not Reproduced
- Unpublished internal C++ `HadJet` radiative transfer tables (multi-scattering thermal+non-thermal SSC with Klein–Nishina cutoffs, Kelner & Aharonian 2008 $p\gamma$ photopion & Bethe–Heitler secondary pair cascades, and $\gamma\gamma$ absorption).

## 2. Reference Benchmarks (`reference/`)

Pure lossless CSVs extracted directly from the paper's native vector PDFs (never read by `main.py`):
- `reference/fig1_a1_specific_enthalpy_pdf.csv`: 900 vertices (6 panels × 3 curves × 50 $\eta_e$ points) from `figs/eta/*.pdf` (Figs. 1 & A1).
- `reference/figb4_steady_mu_evolution_pdf.csv`: 80 vertices (`z_rg, mu, gamma, sigma, h`) from `figs/mu/eta_10000__geav_32__gpav_4__pspec_2.2__gacc_3__dge_1.001.pdf` (Fig. B4 bottom-right).

## 3. Orthogonal Toolkit Architecture

1. `astrolab/jet_thermodynamics.py` (+ `tests/test_jet_thermodynamics.py`):
   - `maxwell_juttner_mean_lorentz(theta)`
   - `power_law_mean_lorentz(p, eps_min, eps_max, cutoff="hard")`
   - `specific_enthalpy(eta_e, eps_e_mean, eps_p_mean=1.0, gamma_e=4/3, gamma_p=5/3)`
   - `hot_magnetization(b_field, rho, h)` and `cold_magnetization(b_field, rho)`
   - `bernoulli_mu(gamma, sigma, h, convention="multiplicative")`
   - `critical_proton_enthalpy(eta_e, eps_e_mean, gamma_e=4/3)`
   - `proton_energy_density(h, rho, u_e, gamma_e=4/3, gamma_p=5/3)`
   - `proton_power_fraction(h, eta_e, eps_e_mean, mu, gamma_e=4/3)`
   - `proton_powerlaw_normalization(u_p, p, eps_min, eps_max, cutoff="exponential")`
   - `lateral_escape_max_lorentz(b_field, radius_cm, f_sc=0.1, mass_g=M_P_CGS)`
2. `astrolab/jet_mass_loading.py` (+ `tests/test_jet_mass_loading.py`):
   - `steady_jet_lorentz_pre_acc(z_rg, z0_rg, z_acc_rg, gamma0, gamma_acc)`
   - `jet_opening_angle(gamma, coeff=0.15)` and `jet_radius_rg(z_rg, z0_rg, r0_rg, gamma, coeff=0.15)`
   - `base_lepton_density(l_jet_erg_s, r0_cm, gamma0, sigma0, eta_e, h0=0.0, convention="cold_base")`
   - `solve_steady_jet_profile(...)` (exact multiplicative Bernoulli solver with coupled post-$z_{\rm acc}$ fixed-point iteration)
   - `b10_polynomial_profiles(x)` and `b10_post_loading_extrapolation(x)` and `b10_mu_polynomial(x)`
   - `mass_loading_density_boost(z_rg, z_diss_rg, z_load_end_rg, f_rho=10.0)`
   - `solve_mass_loaded_jet_profile(..., constrain_h=False, f_heat=0.0, continuous_post_loading=True)`

## 4. Cold Reproduction, Figures & Pre-Specified Verification Gates (`V01`–`V10`)

- **Cold run (`main.py`)**: Uses `astrolab._io` (`SCALES = {"test", "default", "paper"}`); writes `outputs/results.npz` (and protects `outputs/` when `--scale test` or non-paper `run()` is invoked); NEVER opens `reference/`.
- **4 Publication Figures (`figures.py`)**:
  1. `fig1_specific_enthalpy_and_composition.png`
  2. `fig2_steady_jet_bernoulli_evolution.png`
  3. `fig3_mass_loading_dynamics_and_guards.png`
  4. `fig4_proton_energy_crisis_and_seds.png`
- **10 Independent Verification Checks (`verify.py`)**:
  - `V01`: Vector PDF $h(\eta_e)$ match across all 900 vertices of Fig. 1 & Fig. A1 (`max rel err < 5e-5`).
  - `V02`: Fig. 1 middle-row forensic discriminator (hard-cutoff $\varepsilon_{p,\max}=10^7 \Rightarrow \langle\varepsilon_p\rangle = 5.7611$ matches vector PDF `< 5e-5`, whereas caption's $\varepsilon_{p,\max}=100$ differs by `> 40%`).
  - `V03`: Fig. B4 80-point steady-state vector benchmark ($\gamma, \sigma, h, \mu$ max relative error `< 5e-3` across all 80 points + exact Bernoulli conservation `< 1e-10`).
  - `V04`: Multiplicative vs. additive $\mu$ discriminator (B4 vector PDF matches multiplicative to `< 1e-4` vs `> 50%` additive mismatch; raw B10 polynomial matches additive $\mu_{\rm B10}$ to `< 2%` vs `> 20%` multiplicative mismatch at $x = 1.5$).
  - `V05`: Mass-loading density boost $f_\rho = 10$ exact ratio for $z \ge z_{\rm load,end}$ and continuity at $z_{\rm diss}$ and $z_{\rm load,end}$ (`< 1e-12`).
  - `V06`: Raw B10 polynomial endpoints, explicit $x=2$ jump quantification (`+1.14%` in $\sigma$, `-24.5%` in $h$), and post-loading constant-$\mu$ re-acceleration (`d\gamma/dz > 0` for $z > z_{\rm load,end}$).
  - `V07`: Appendix C artificial mass-loss guard (`constrain_h`): unguarded $\mu_{\max}/\mu(z_{\rm diss}) > 1.2$ for both benchmark cases (`sigma_0=5, gacc=3` and `sigma_0=10, gacc=10`), while guarded $\mu(z)$ is strictly non-increasing and $h(z) \ge \sigma(z)/100$ everywhere.
  - `V08`: Discussion $f_{\rm heat}$ dissipation invariance: $\sigma + h$, $\mu(z)$, and $\gamma(z)$ invariant to `< 1e-12` across $f_{\rm heat} \in \{0, 0.05, 0.25, 0.50\}$ while peak $h$ increases monotonically with $f_{\rm heat}$.
  - `V09`: Proton energy crisis & critical enthalpy: exact $h_{\rm crit}(\eta_e, \langle\varepsilon_e\rangle)$ cutoff across $\eta_e \in \{1, 10, 100\}$, exact quadrature recovery of $U_p$ from $K_p$ (`< 1e-6`), and $\Gamma_p U_p / (\mu\rho c^2) < 1$ everywhere.
  - `V10`: Clean-room multi-zone radiative consistency: finite positive synchrotron and $pp$ $\gamma$-ray SEDs via existing AstroLab modules, pair-dominated ($\eta_e = 10^4$) thermal-base synchrotron boost over $\eta_e = 1$, and positive mass-loading enhancement of proton energy budget and $pp$ $\gamma$-ray luminosity.
