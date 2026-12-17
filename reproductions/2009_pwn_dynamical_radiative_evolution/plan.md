# Reproduction Plan — Gelfand, Slane & Zhang (2009)

- **Paper**: Joseph D. Gelfand, Patrick O. Slane & Weiqun Zhang (2009), *"A Dynamical Model for the Evolution of a Pulsar Wind Nebula inside a Non-Radiative Supernova Remnant"*, *The Astrophysical Journal* **703**, 2051 (`arXiv:0904.4053`).
- **Slug**: `2009_pwn_dynamical_radiative_evolution`
- **Method Target**: Merge into living playbook `methods/leptonic_1d_jet_transport.md` (`Particle Transport & Escape`).
- **Target Evidence Level**: **L4 Physical Admissibility** (bounded explicitly to all independently solved SNR interior hydrodynamics, DOP853 Sedov–Taylor self-similar profiles, moving-medium thin-shell mass/momentum/energy conservation, exact adiabatic + synchrotron + Klein–Nishina IC electron cooling, continuous-injection fast-cooling SEDs, and exact Chevalier 2005 Eq. 46 minimum-energy diagnostics), paired with **L2 Implementation Comparison** against Table 3 benchmarks and pixel-digitized curves from `arXiv:0904.4053` in `reference/*.csv`.
- **Expected Status**: `partial` (because the paper contains a factor-of-three thermodynamic inconsistency between magnetic pressure $P_B = B^2/(8\pi)$ and flux-conserving magnetic energy $E_B \propto R^{-1}$, omits relative velocity in the printed Step 4 Eq. 29 swept-mass formula, and leaves early `1–10 yr` pair-reservoir initialization, Eq. 21 synchrotron self-absorption normalization $\rho_p$, synchrotron cutoff kernel convention, and negative-acceleration Rayleigh–Taylor reset rules under-specified). Our strictly cold reproduction evaluates the full **2×2 physical-closure ablation** (`{24pi, 8pi} × {relative, stationary}`) without ever reading `reference/` in `main.py`.

---

## 1. Scope and Scientific Boundaries

### A. Reproduced Independently (L4 — Strict Cold Run)
1. **Non-Radiative SNR Interior & Dual-Shock Evolution (Appendix A)**:
   - Core-collapse $n = 9$ core-envelope homologous ejecta ($v_t = \sqrt{40 E_{\rm sn}/(18 M_{\rm ej})}$, exact mass $M_{\rm ej}$ and kinetic energy $E_{\rm sn}$ normalization).
   - Truelove & McKee (1999) forward shock $R_{\rm snr}(t), v_{\rm snr}(t)$ and reverse shock $R_{\rm rs}(t), \tilde{v}_{\rm rs}(t)$ through ejecta-dominated and Sedov–Taylor phases (for $t \ge t_{\rm core}$ where the reverse shock enters the uniform core; exterior $r > R_{\rm snr}$ returns cold unshocked ISM) up to Blondin et al. (1998) radiative onset $t_{\rm rad} = 2.9\times 10^4\,E_{\rm sn,51}^{4/17} (\rho_{\rm ISM}/m_p)^{-9/17}\,\mathrm{yr}$ ($\rho_{\rm ISM} = m_p n_{\rm ISM} \implies t_{\rm rad} \approx 98.13\,\mathrm{kyr}$).
   - High-accuracy DOP853 numerical ODE integration of the self-similar Sedov–Taylor hydrodynamic equations $(\xi, \rho/\rho_1, v/v_1, P/P_1)$ for monatomic gas $\gamma_{\rm ad} = 5/3$ ($\xi_0^5 = 2.025963$), verified against Rankine–Hugoniot jump conditions (`< 1e-10`) and Simpson global mass/energy conservation integrals (`< 1e-5`).
2. **Coupled Dynamical–Radiative PWN Thin-Shell Evolution (Secs. 2–3, Appendix B)**:
   - Pulsar spin-down $\dot{E}(t) = \dot{E}_0 (1 + t/\tau_{\rm sd})^{-(p+1)/(p-1)}$ with cancellation-free initial-energy integration (Appendix B Eqs. B3–B4) and Chevalier (1992) early expansion limit $R_{\rm pwn} \propto t^{6/5}$.
   - Moving-medium thin-shell mass accretion ($\dot{M}_{\rm sw} = 4\pi R_{\rm pwn}^2 \rho_{\rm ext}\max(v_{\rm pwn} - v_{\rm ext}, 0)$) and second-order conservative midpoint momentum integration including incoming momentum flux and mass-loading deceleration (Step 5 Eq. 30):

    $$
    \frac{d(M_{\rm sw} v_{\rm pwn})}{dt} = 4\pi R_{\rm pwn}^2 \left[P_{\rm pwn} - P_{\rm snr}(R_{\rm pwn})\right] + v_{\rm ext}\,\dot{M}_{\rm sw},
    $$

    tracking all four evolutionary phases (initial expansion $\to$ reverse-shock collision & first compression $\to$ re-expansion $\to$ second compression) plus post-collision pulsar stripping ($r_{\rm psr} > R_{\rm pwn}$) and re-entry ($r_{\rm psr} \le R_{\rm pwn}$).
   - Complete **2×2 causal attribution ablation** over `{P_B = B^2/24pi, P_B = B^2/8pi} × {relative mass flux, Step 4 Eq. 29 stationary sweep}` isolating the separate impacts of magnetic pressure closure and post-collision swept-mass flux on $M_{\rm sw}$, $t_{\rm comp1}$, $R_{\min}$, $B_{\max}$, $P_{\max}$, and mechanical $P\,dV$ work closure.
3. **Relativistic Electron Evolution, Broadband SEDs & Observational Diagnostics (Secs. 2–3)**:
   - Exact single power-law injection normalization (Eq. 16, including $\gamma = 1, 2$ limits) for Table 2 ($E_{\min} = 511\,\mathrm{keV}$, $E_{\max} = 500\,\mathrm{TeV}$, $\gamma_e = 1.6$).
   - Zero-diffusion Lagrangian characteristic packet evolution (`evolve_lagrangian_packets`, exact closed-form simultaneous solution of $\dot{E} = -\alpha E - b E^2$ with 2-stage midpoint KN IC and energy-integrated branching) paired with support-aligned continuous-injection quadrature (`continuous_injection_cooled_bins`) so fast-cooling high-energy tails ($t_{\rm cool} \ll \Delta t$ at $t = 10\text{–}100\,\mathrm{yr}$) remain exact up to $500\,\mathrm{TeV}$ with exact 0th-moment particle number conservation and zero unrecorded negative-energy truncation, restricting radiative cooling and emission consistently to the relativistic domain $E \ge m_e c^2$ while tracking adiabatically cooled sub-relativistic fractions ($E < m_e c^2$).
   - Multi-band synchrotron + CMB-IC SEDs across all four evolutionary phases (comparing full isotropic synchrotron kernel against monochromatic $\nu_{\rm crit}$ cutoff on the relativistic domain $E \ge m_e c^2$), 7-band luminosity light curves (`radio`, `mid-IR`, `NIR/optical`, `soft X-ray`, `hard X-ray`, `GeV`, `TeV`), radio/X-ray spectral indices ($\alpha, \Gamma, \Delta\alpha$, Figs. 13–15), full 8-observable Table 3 Crab-age (`950 yr`) comparison, exact Chevalier (2005) Eqs. (45–46) minimum-energy bias ($E_{\min}, B_{\min}$ vs. true $E_{\rm pwn}, B_{\rm pwn}$, Figs. 16–17), and magnetized Rayleigh–Taylor growth rates $\omega_{\rm rt}(k)$, unstable angular scales (Fig. 18), and penetration depth $h_{\rm rt}(t)$ (Eqs. 31–34, Fig. 20).

### B. Explicitly Out of Scope
- 2D/3D relativistic MHD simulations of PWN torus/jet structure, reverse-shock asymmetry, or pulsar bow-shock morphology after stripping (the "new" PWN is not modeled).
- Non-thermal ionic component ($\eta_i = 0$ in the baseline trial model; supported in toolkit API) and radiative-phase SNR internal hydrodynamics beyond $t_{\rm rad}$.
- Full multi-parameter MCMC fitting of individual observed PWNe (Crab, Vela X, G328.4+0.2) and un-normalized synchrotron self-absorption optical depth (Eq. 21).

---

## 2. Reusable Toolkit Decomposition

Three orthogonal, domain-general modules added to `astrolab/` (zero paper constants hardcoded), reusing `astrolab.leptonic_radiation`:

1. `astrolab/snr_interior.py`:
   - `sedov_taylor_profile` & `sedov_taylor_energy_constant` (DOP853 numerical ODE integration of the self-similar interior $(\xi, \rho/\rho_1, v/v_1, P/P_1)$ + energy constant $\xi_0^5(\gamma)$)
   - `ejecta_transition_velocity`, `ejecta_core_envelope_density`, `ejecta_core_envelope_enclosed_mass` (core-envelope transition velocity $v_t$, density $\rho_{\rm ej}(r, t)$, enclosed mass)
   - `tm99_scales`, `tm99_shock_state`, `blondin_radiative_time`, `snr_ambient_state` (returning unshocked cold ISM for $r > R_{\rm snr}$)
2. `astrolab/thin_shell_bubble.py`:
   - `pulsar_spindown_luminosity`, `pulsar_spindown_energy_integral`, `initial_adiabatic_bubble_energy` (cancellation-free uniformly for all $p > 1$, including $p \to 1^+$ and $p \approx 3$), `advance_flux_conserving_magnetic_energy` (second-order midpoint-radius magnetic energy update for $d(R E_B)/dt = Q_B R$)
   - `chevalier_early_pwn_radius`, `termination_shock_radius`
   - `bubble_magnetic_pressure`, `thin_shell_acceleration`, `thin_shell_step`, `thin_shell_midpoint_step` (2nd-order convergence verified on exact zero-pressure snowplow solution), `rt_critical_wavenumber`, `rt_growth_rate`, `rt_penetration_depth`
3. `astrolab/leptonic_bubble.py`:
   - `power_law_injection_norm`, `power_law_injection_packets`, `kn_ic_suppression_factor`
   - `evolve_lagrangian_packets` (exact closed-form simultaneous adiabatic + quadratic cooling with 2-stage midpoint KN IC and energy-integrated branching), `continuous_injection_cooled_bins` (exact support-aligned zero-loss-preserving continuous-injection cooling conserving both $N$ and $E$ to machine precision across all regimes), `coalesce_lagrangian_packets` (exact bin-mean coalescing with zero upward $E^2$ diffusion), `project_packets_to_bins` (strict log-grid validation + explicit below/above overflow accounting)
   - `bubble_broadband_sed` (aligned relativistic domain $E \ge m_e c^2$, Eq. 20 monochromatic kernel), `band_luminosity`, `power_law_spectral_index`, `chevalier_minimum_energy` (exact Chevalier 2005 Eqs. 45–46, strict $p_1 < 2 < p_2$ domain)

---

## 3. Reference Benchmarks (`reference/`)

Nine pure CSV files compiled from Table 3 of `ms.tex` and sub-pixel tick-calibrated digitization of the `504x360` color-coded figures in `arXiv:0904.4053`:
- `table3_crab_benchmarks.csv` (8 exact Table 3 observables at $t = 950\,\mathrm{yr}$)
- `fig2_radii.csv` (`R_snr`, `R_rs`, `R_pwn`, `r_psr`, `r_ts`)
- `fig3_pressures.csv` (`P_pwn`, `P_snr`, including exact un-aliased compression cusp vertex at $19.78\,\mathrm{kyr}, 9.17\times 10^{-8}\,\mathrm{dyn\,cm^{-2}}$)
- `fig5_mswpwn.csv` (`M_sw_pwn`)
- `fig7_epwn.csv` (`E_pwn_p`, `E_pwn_B`)
- `fig8_bpwn.csv` (`B_pwn`)
- `fig9_sigma.csv` (`sigma` early & late phases)
- `fig12_luminosities.csv` (`radio`, `soft_xray`, `hard_xray`, `tev` light curves)
- `fig20_hrt.csv` (`h_rt` Rayleigh–Taylor penetration depth, Fig. 20)

---

## 4. Planned Figures (`figures.py`)

1. `fig1_dynamical_evolution_and_pressures.png` (2×2): Radii ($R_{\rm snr}, R_{\rm rs}, R_{\rm pwn}, r_{\rm psr}, r_{\rm ts}$ with NaN breaks during stripping), pressures ($P_{\rm pwn}, P_{\rm snr}$), swept-up mass $M_{\rm sw,pwn}$ with 2×2 causal ablation summary, and magnetic field $B_{\rm pwn}$ + magnetization $\sigma$ overlaid on digitized Figs. 2, 3, 5, 8, and 9.
2. `fig2_energy_budget_and_luminosities.png` (2×2): Internal energy ledger ($E_{\rm pwn,p}, E_{\rm pwn,B}$ vs. Fig. 7), power channels ($\dot{E}, L_{\rm ad}, L_{\rm synch}, L_{\rm IC}$ with NaN breaks during stripping, Fig. 6), early `iso` 7-band light curves ($10\text{–}4500\,\mathrm{yr}$ vs. Fig. 12 top), and late `paper` reverberation 7-band light curves ($4.5\text{–}98\,\mathrm{kyr}$ vs. Fig. 12 bottom).
3. `fig3_broadband_seds_and_spectral_evolution.png` (2×2): Multi-epoch `iso` electron spectra $E^2 dN_e/dE$ across all 4 phases (Fig. 10), multi-epoch broadband synchrotron + CMB-IC SEDs $\nu L_\nu$ (isotropic vs. monochromatic cutoff), radio/X-ray spectral indices ($\alpha, \Gamma, \Delta\alpha$, Figs. 13–15, with off-scale compression-spike annotation), and Chevalier (2005) Eqs. (45–46) minimum-energy bias ($E_{\min}/E_{\rm true}$, $B_{\min}/B_{\rm true}$, Figs. 16–17, with NaN breaks outside $p_1 < 2 < p_2$).
4. `fig4_rayleigh_taylor_and_conservation_audit.png` (2×2): Rayleigh–Taylor penetration depth $h_{\rm rt}(t)$ vs. $R_{\rm pwn}(t)$ (NaN breaks during deceleration, overlaid on Fig. 20), critical & maximally unstable angular scales ($\theta_{\rm crit}, \theta_{\rm max}$, Fig. 18), exact KN IC suppression factor $f(E)$ (Fig. 1), and global conservation/convergence audit bar chart with per-check tolerance markers contrasting `iso` ($24\pi$) vs. `paper` ($8\pi$).

---

## 5. Pre-Registered Scales & Verification Criteria (`verify.py`, V01–V10)

Scales: `test` ($N_{\rm steps}=1200, N_E=160, N_{\rm sed}=32, N_\nu=180$), `default` ($N_{\rm steps}=2000, N_E=180, N_{\rm sed}=64, N_\nu=200$, yielding 65 snapshots including exact `950 yr`), `paper` ($N_{\rm steps}=5000, N_E=280, N_{\rm sed}=96, N_\nu=260$). All arrays in `results.npz` first pass a strict archive-type (`NpzFile`), schema, dtype, shape, snapshot-coverage, finiteness, and physical-domain gate (writing `verification.json` with `ok=False` on any gate failure) before V01–V10:

- **V01**: Homologous $n=9$ core-envelope ejecta exact total mass ($M_{\rm ej}$) and kinetic-energy ($E_{\rm sn}$) integrals (`< 1e-10`).
- **V02**: Truelove–McKee (1999) dual-shock transition continuity at $t_{\rm core}$ and $t_{\rm ST}$ (`< 1%`) and radiative onset $t_{\rm rad} \approx 98.13\,\mathrm{kyr}$.
- **V03**: Sedov–Taylor self-similar interior solution: Rankine–Hugoniot jump accuracy (`< 1e-10`), Simpson global mass & energy conservation (`< 1e-5`), and collision pressure $P_{\rm snr}(R_{\rm pwn})$ vs. `fig3_pressures.csv` (`< 10%`).
- **V04**: Early uncooled constant-power expansion limit ($R_{\rm pwn} \propto t^{6/5}$, slope $1.20 \pm 0.01$, Chevalier 1992 amplitude `< 3%`) and exact Appendix B Eqs. (B3–B4) initial-energy integral identity (`< 1e-12`).
- **V05**: Swept-up mass conservation: exact analytical core enclosed mass before $t_{\rm col}$ (`< 1e-3`), collision mass (`< 10%`), and post-collision `paper` plateau vs. `fig5_mswpwn.csv` (`< 10%`).
- **V06**: Independent thin-shell momentum reconstruction from raw impulse ledgers (`< 5e-3`), all-phase kinematic consistency $dR/dt = v_{\rm pwn}$ (`p95 < 5%` in every phase on both `iso` and `paper` with symmetric velocity denominator and max contiguous error run `<= 4`), and independent termination-shock radius $r_{\rm ts}$ reconstruction across all valid `psr_in` epochs (`< 3%`).
- **V07**: Independent reconstruction of $B$, $\sigma$, $P_{\rm iso}$, $P_{\rm paper}$, re-integration of all instantaneous power channels ($\dot{E}_{\rm psr}, L_{\rm syn}, L_{\rm IC}, L_{\rm ad}$) plus pointwise $\dot{E}_{\rm psr}$ checks on both `iso` and `paper` (`< 2%`), independent RT penetration depth $h_{\rm rt}$ check across all 3 growth phases from $dv_{\rm pwn}/dt$, internal energy budget closure (`< 1e-4`), and mechanical $P\,dV$ work closure (`< 1e-2`) on `iso`, with explicit separation of main-branch and fixed-flux ($8\pi/24\pi$) mechanical-work defect ratios.
- **V08**: Particle injection normalization (`< 1e-12`), standalone 3-anchor Blumenthal–Gould (1970) Eq. (2.48) KN IC oracle (`< 1%`), exact 0th-moment cumulative particle-number conservation at `10, 90, 950, 4400 yr` (`< 1e-6`), exact sub-relativistic fraction and all-snapshot Eq. (20) monochromatic SED reconstruction, `sed_n_e` energy-moment closure across all snapshots (`< 1e-4`), full 7-band luminosity recomputation on BOTH `iso` and `paper` (`< 1e-10`), standalone spectral-index recomputation (`< 1e-10`), and early + late (`35, 75 kyr`) bolometric SED closure on both branches, plus zero unrecorded negative-energy truncation (`< 1e-3`).
- **V09**: 4-phase dynamical reverberation milestones vs. digitized Figs. 2/3/8 (`t_col < 5%`, `t_comp < 10%`, $R_{\min}, B_{\max}, P_{\max} < 25\%$, $R_{\rm reexp} < 15\%$), independent `psr_in` & extrema verification, standalone Chevalier (2005) Eq. (46) oracle (`< 1e-10`), and full 2×2 causal-ablation verification across mass, timing, and $R_{\min}$.
- **V10**: Grid convergence (coarse vs. fine: event times `< 2%`, peak $R/B/P$ `< 5%`) and strict `summary.json` exact-type & cross-check audit.
