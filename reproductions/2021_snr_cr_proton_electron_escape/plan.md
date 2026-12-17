# Reproduction Plan — Cristofari, Blasi & Caprioli (2021)

- **Paper**: P. Cristofari, P. Blasi & D. Caprioli (2021), *"Cosmic ray protons and electrons from supernova remnants"*, *Astronomy & Astrophysics* **650**, A62 (`DOI: 10.1051/0004-6361/202140448`, `arXiv:2103.02375`).
- **Slug**: `2021_snr_cr_proton_electron_escape`
- **Method Target**: Merge into living playbook `methods/thin_disk_cr_transport.md` (`Galactic CR Transport`).
- **Target Evidence Level**: **L4 Physical Admissibility** (for all independently computed shock dynamics, magnetic-field amplification scalings, DSA normalizations & $p_{\max}(t)$ roots, exact characteristic maps & Jacobians, downstream particle-number conservation, upstream escape identities, and grid-convergence diagnostics), paired with **L2 Implementation Comparison** against lossless vector-extracted published curves from all 11 native Matplotlib 3.2.2 PDFs in `reference/*.csv`.
- **Expected Status**: `partial` (or `reproduced` only if all pre-registered benchmarks meet tolerances without ad-hoc parameter tuning). Because several late-time closure details—ambient CSM bubble parameters ($n_0, T_b, L_{36}, t_{\mathrm{Myr}}$ for Type II/II*), downstream parcel magnetic-field history, arbitrary-unit vertical normalizations, and $I(\alpha)$ normalization convention in Fig. 1—are under-specified in the text, our cold run explicitly evaluates pre-registered physical branches and reports exact residuals transparently without ever reading `reference/` in `main.py`.

---

## 1. Scope and Scientific Boundaries

### A. Reproduced Independently (L4 — Strict Cold Run)
1. **Magnetic Field Amplification & Vink (2012) Benchmark (Sec. 2, Fig. 1)**:
   - Evaluates all four published magnetic-field amplification prescriptions in Gaussian CGS:
     - Bell non-resonant hybrid saturation (Eqs. 6–7): $Q_2 = B_2^2 / (8\pi\rho) = \frac{1}{2}(1 + 2 r^2)\chi^{4-\alpha}(v_{\mathrm{sh}}/c)^{5-\alpha}\xi_{\mathrm{CR}} v_{\mathrm{sh}}^2 / [(\alpha - 3)I(\alpha)]$, reporting **both** the exact self-consistent pressure integral $I(\alpha)$ (`exact_I` branch) and the fixed-constant effective branch implied by Fig. 1 (`I=14` for $\alpha=4$, `I=20/3` for $\alpha=4.3$, explicitly flagging that $\max I(4.3) = \frac{1}{2}\mathrm{B}(0.35, 0.15) = 4.46774$).
     - Amato–Blasi (2006) resonant streaming instability (Eqs. 8–9): $Q_2 = \frac{1+2r^2}{12 M_A}\xi_{\mathrm{CR}} v_{\mathrm{sh}}^2 \propto v_{\mathrm{sh}}$.
     - Morlino–Caprioli (2012) / Diesing–Caprioli (2019) modified resonant prescription (Eq. 10): $Q_2 = \frac{1+2r^2}{24}\xi_{\mathrm{CR}}^2 v_{\mathrm{sh}}^2 \propto v_{\mathrm{sh}}^2$.
     - Hybrid kinetic PIC scaling (Eq. 11): $B_1^2/B_0^2 = 3 M_A \xi_{\mathrm{CR}}$.
   - Explicitly quantifies the $4\times$ printing error in Eq. (13) (`4/10` vs. exact `1/10`) and the caption swap between solid/dotted lines in Fig. 1.
2. **SNR Shock Hydrodynamic Evolution (Sec. 4, Eqs. 23–25)**:
   - **Type Ia** ($E_{\mathrm{SN}} = 10^{51}\,\mathrm{erg}$, $M_{\mathrm{ej}} = 1\,M_\odot$, $n_0 = 1\,\mathrm{cm}^{-3}$, $m = 1.27\,m_p$): Uses the mathematically corrected Truelove–McKee smooth transition $R_{\mathrm{sh}}(t) = R_0 S^{1/a}$ ($a=-5$, $\lambda_{\mathrm{FE}}=4/7$, $\lambda_{\mathrm{ST}}=2/5$) with exact analytic derivative $v_{\mathrm{sh}}(t) = dR_{\mathrm{sh}}/dt$ (explicitly auditing the three printing typos in Eq. 23: $m$ in numerator of $R_0$, $-1/a$ exponent on $R_{\mathrm{sh}}$, and non-derivative $v_{\mathrm{sh}}$). Computes the self-consistent radiative onset $t_{\mathrm{rad}} = t_{\mathrm{cool}}(t_{\mathrm{rad}}) \approx 16.465\,\mathrm{kyr}$ alongside fixed $T_{\mathrm{SN}} = 20\,\mathrm{kyr}$ and $80\,\mathrm{kyr}$ (Fig. 5).
   - **Type II** ($E_{\mathrm{SN}} = 10^{51}\,\mathrm{erg}$, $M_{\mathrm{ej}} = 5\,M_\odot$, $\dot{M} = 10^{-5}\,M_\odot\,\mathrm{yr}^{-1}$, $u_w = 10^6\,\mathrm{cm\,s}^{-1}$) and **Type II\*** ($E_{\mathrm{SN}} = 5\times 10^{51}\,\mathrm{erg}$, $M_{\mathrm{ej}} = 1\,M_\odot$, $\dot{M} = 10^{-4}\,M_\odot\,\mathrm{yr}^{-1}$, $u_w = 10^6\,\mathrm{cm\,s}^{-1}$): Solves the exact Ostriker–McKee / Ptuskin–Zirakashvili (2005) thin-shell integral (Eqs. 24–25) through the 3-zone circumstellar medium (RSG wind $\to$ hot wind-blown bubble $\to$ uniform ISM) with CSM wall boundary-layer clustering at $r_b$, capping RSG wind radius physically when wind mass exceeds a pre-registered stellar wind budget (self-similar wind ejecta-dominated-to-thin-shell stitching is deferred to future work).
3. **Time-Dependent DSA Spectra, $p_{\max}(t)$, Downstream Cooling & Upstream Escape (Secs. 2–3, Eqs. 12, 14–22)**:
   - Implicit root solve in $\ln X$ for Bell proton maximum momentum Eq. (12), and exact Bohm acceleration vs. residence-time-weighted synchrotron+IC (CMB) cooling + age balance for $p_{\max,e}(t)$ (with sensitivity check on whether $p_{\max,e} \le p_{\max,p}$ is imposed).
   - Exact Caprioli et al. (2009) free-escape boundary proton spectrum $f^p(p,t)$ (Eq. 14) and Zirakashvili–Aharonian (2007) radiative-cutoff electron spectrum $f^e(p,t)$ (Eq. 17) for both $\alpha = 4.0$ and $\alpha = 4.3$ (noting that normalizing $A(t)$ via Eq. 1 without the $\exp(-p/p_{\max})$ factor gives a free-escape CR pressure equal to `96.0%–97.8%` for $\alpha=4.0$ and `98.6%–99.8%` for $\alpha=4.3$ along the simulated SNR trajectories, and `93.4%–97.6%` on low-$p_{\max}$ test points).
   - Exact closed-form characteristic solution and Jacobian for downstream adiabatic + synchrotron/IC cooling $\dot{p} = p\dot{L}/L - b(s,t)p^2$ (explicitly fixing the flipped signs and extra factor of $c$ in Eq. 19):

    $$
    p = \frac{L p'}{1 + J p'}, \qquad p' = \frac{p}{L - J p}, \qquad \frac{\partial p'}{\partial p} = \frac{L}{(L - J p)^2},
    $$

    computed in $O(N_t)$ via exact separable suffix integrals across **all three** physical downstream magnetic-field histories: current shock field $B_d(s,t) = B_2(s)$ (baseline), flux freezing $B_d(s,t) = B_2(t) L(s,t)^2$, and frozen injection field $B_d(s,t) = B_2(t)$, cross-checked to `< 1e-10` against independent DOP853 variational ODE integration.
   - Upstream escaping flux $N_{\mathrm{esc}}^{p,e}(p)$ (Eqs. 21–22, suppressing electron upstream escape during cooling-limited phases), total liberated spectrum $N_{\mathrm{tot}} = N_{\mathrm{loss}} + N_{\mathrm{esc}}$, no-loss reference $N_{\mathrm{acc}}$, local spectral slopes $q(p) = -d\ln N/d\ln p$ (matching both continuous derivative and the paper's $h = 0.1/0.2\,\mathrm{dex}$ backward-difference diagnostic), and proton–electron slope difference $\Delta q(p) = q_e(p) - q_p(p)$ across Type Ia, II, and II\* (Figs. 2–4) plus Type Ia late-time sensitivity ($20\,\mathrm{kyr}$ vs. $80\,\mathrm{kyr}$ across `bell`, `bell_plus_resonant`, `modified_resonant`, Fig. 5).

### B. Explicitly Out of Scope
- Non-linear CR precursor / postcursor hydrodynamic feedback on shock compression $r(t)$ or CR-extended radiative-phase delay (PDS dynamics).
- Full Galactic CR propagation fits to AMS-02 / DAMPE / CALET data (paper cites Evoli et al. 2020 phenomenologically without fitting data).
- Ion-neutral damping and downstream Richtmyer–Meshkov MHD turbulence simulations.

---

## 2. Reusable Toolkit Decomposition

Three orthogonal, domain-general modules added to `astrolab/` (zero paper constants hardcoded):

1. `astrolab/spherical_blast_wave.py`:
   - `truelove_mckee_scales`, `truelove_mckee_transition`, `radiative_cooling_time`
   - `piecewise_csm_density`, `swept_mass`, `thin_shell_velocity`, `shock_age`
2. `astrolab/diffusive_shock_acceleration.py`:
   - `pressure_integral`, `pressure_normalization`
   - `bell_amplified_field`, `resonant_amplified_field`
   - `bell_max_momentum`, `bohm_acceleration_time`, `radiative_max_electron_momentum`
   - `free_escape_spectrum`, `radiative_cutoff_electron_spectrum`, `escape_kernel`
3. `astrolab/momentum_characteristics.py`:
   - `adiabatic_expansion_factor`, `synchrotron_ic_loss_coeff`
   - `linear_quadratic_loss_map`, `inverse_momentum_jacobian`
   - `separable_cooling_integral`, `accumulate_cooled_spectrum`

Existing `astrolab` modules reused directly: `cr_kinematics`, `leptonic_radiation`.

---

## 3. Lossless Reference Benchmarks (`reference/`)

Six pure CSV files extracted losslessly from the 11 native Matplotlib 3.2.2 vector PDFs in `arXiv:2103.02375` (exact axis-box & tick calibration verified to `< 1e-6`, broken segments preserved without cross-gap interpolation):
- `fig1_vink_data.csv` (6 Vink 2012 SNR measurements with bidirectional error bars)
- `fig1_vink_models.csv` (4 theoretical $B_2^2/(8\pi\rho)$ scaling curves; exact slopes `3.000000`, `2.700000`, `2.000000`, `1.000000`)
- `fig2_protons_spectra.csv` (2,008 vertices across Type Ia, II, II\*, $\alpha=4.0, 4.3$, `acc`/`loss`/`esc`/`tot`, top `p^4 N` & bottom `q`)
- `fig3_electrons_spectra.csv` (1,875 vertices across Type Ia, II, II\*, $\alpha=4.0, 4.3$, `acc`/`loss`/`esc`/`tot`, top `p^4 N` & bottom `q`)
- `fig4_slope_difference.csv` (597 vertices across Type Ia, II, II\*, $\alpha=4.0, 4.3$, `bell` vs `modified_resonant`)
- `fig5_electrons_late_time.csv` (446 vertices across Type Ia $\alpha=4.3$, 20 kyr & 80 kyr, `bell`, `bell_plus_resonant`, `modified_resonant`)

---

## 4. Planned Figures (`figures.py`)

1. `fig1_magnetic_field_and_shock_dynamics.png` (2×2): Downstream magnetization $B_2^2/(8\pi\rho)$ vs. $v_{\mathrm{sh}}$ against lossless Fig. 1 curves & Vink (2012) data (showing both exact-$I$ and Fig. 1 effective-$I$ branches); Type Ia/II/II\* shock radius $R_{\mathrm{sh}}(t)$ & velocity $v_{\mathrm{sh}}(t)$; proton & electron $p_{\max}(t)$ evolution; and $B_2(t)$ late-time decay across Bell, Bell+resonant, and modified resonant prescriptions.
2. `fig2_cumulative_proton_spectra.png` (2×3): Type Ia, II, and II\* cumulative proton spectra $p^4 N(p)$ (top) and local slopes $q(p)$ (bottom) for $\alpha = 4.0$ and $4.3$, showing `acc`, `loss`, `esc`, and `tot` directly overlaid against vector-extracted Fig. 2 curves (with transparent low-momentum normalization alignment).
3. `fig3_cumulative_electron_spectra.png` (2×3): Type Ia, II, and II\* cumulative electron spectra $p^4 N(p)$ (top) and local slopes $q(p)$ (bottom) for $\alpha = 4.0$ and $4.3$ under Bell amplification overlaid against vector-extracted Fig. 3 curves.
4. `fig4_slope_difference_and_late_time_sensitivity.png` (2×2): Proton–electron slope difference $\Delta q(p) = q_e - q_p$ for Type Ia, II, and II\* comparing Bell vs. modified resonant amplification against Fig. 4 vector curves, plus Type Ia ($\alpha=4.3$) 20 kyr vs. 80 kyr late-time electron spectrum & cooling-history sensitivity overlaid against Fig. 5.

---

## 5. Pre-Registered Scales & Verification Criteria (`verify.py`, V01–V10)

Scales: `test` $(N_t=240, N_p=160)$ (~1–2 s), `default` $(N_t=800, N_p=360)$ (~8–15 s), `paper` $(N_t=2400, N_p=720)$ (~35–60 s). All arrays in `results.npz` first pass a universal `np.isfinite` gate before V01–V10:

- **V01**: Corrected Type Ia Truelove–McKee kinematics — exact numerical derivative $dR/dt = v_{\mathrm{sh}}$ (`rel_err < 1e-5`), early/late power-law slopes $4/7$ and $2/5$ (`< 1e-3`), exact $R_0 = 1.9666\,\mathrm{pc}$, $t_c = 241.41\,\mathrm{yr}$, radiative onset $t_{\mathrm{rad}} \approx 16.465\,\mathrm{kyr}$, plus explicit audit of Eq. (23) printed errors.
- **V02**: Thin-shell shock dynamics (Eqs. 24–25) — exact self-similar verification on uniform ISM ($R \propto t^{2/5}$, $v_{\rm sh}$ exact to `< 5e-3`) and $\rho \propto r^{-2}$ stellar wind ($R \propto t^{2/3}$, `< 5e-3`), monotonic $M(R)$ and $t(R)$ across 3-zone CSM for Type II & II\*.
- **V03**: CR pressure normalization & Eq. (1) closure — exact $\frac{4\pi}{3}\int p^3 v f\,dp = \xi_{\mathrm{CR}}\rho v_{\mathrm{sh}}^2$ (`< 1e-6`), exact $I(4) = \operatorname{asinh} X - \operatorname{asinh} x_{\min}$ (`< 1e-10`), and explicit $I_{\max}(4.3) = \frac{1}{2}\mathrm{B}(0.35, 0.15) = 4.46774$ bound audit.
- **V04**: Magnetic field amplification & Fig. 1 benchmark — exact compression $B_2/B_1 = \sqrt{11}$ (`< 1e-12`), exact $v_{\mathrm{sh}}$ slopes (`3.0`, `2.7`, `2.0`, `1.0` to `< 1e-6`), `< 1%` match of Fig. 1 effective-$I$ curves vs `reference/fig1_vink_models.csv`, and exact `4.0x` audit of Eq. (13).
- **V05**: Implicit Bell $p_{\max,p}(t)$ root & electron radiative balance — Eq. (12) residual `< 1e-10`, exact $t_{\mathrm{acc}}(p_{\max,e}) = \min(t_{\mathrm{loss,eff}}, t_{\mathrm{age}})$ balance (`< 1e-8`), and electron cutoff $p_{\max,e} \le p_{\max,p}$ transition check (cooling-limited young $\to$ escape/age-limited old).
- **V06**: Exact characteristic cooling map & Jacobian vs. independent DOP853 variational ODE — forward/inverse map roundtrip `< 1e-12` and relative error vs. `scipy.integrate.solve_ivp(..., method="DOP853")` `< 1e-9` for all three $B_d$ histories (current field, flux freezing, frozen injection).
- **V07**: Downstream total particle-number conservation — $\int 4\pi p^2 N_{\mathrm{loss}}(p)\,dp + N_{\mathrm{outflow}} = \int 4\pi p^2 N_{\mathrm{acc}}(p)\,dp$ verified to `< 2e-3` for protons (pure adiabatic) and cooled electrons (explicitly tracking grid-boundary outflow).
- **V08**: Exact upstream escape identity & two-channel closure — verifies $-\partial_{\ln p}(p^\alpha N_{\mathrm{acc}}) = \alpha p^\alpha N_{\mathrm{esc}}$ to `< 1e-2` in smooth interior, $N_{\mathrm{tot}} = N_{\mathrm{loss}} + N_{\mathrm{esc}}$ to `< 1e-12`, and vector-reference closure on `reference/fig2_protons_spectra.csv` (`< 2%`).
- **V09**: Grid convergence & physical branch diagnostics — verifies time/momentum grid-doubling convergence (`< 2%` on $N_{\mathrm{tot}}$ in smooth band, `< 0.02` on $\Delta q$), verifies Bell vs. modified resonant $\Delta q(100\,m_p c)$ ordering (modified resonant produces strictly larger low-energy steepening than Bell across all SN types), and verifies 80 kyr vs. 20 kyr late-time cooling increase (Fig. 5).
- **V10**: Quantitative comparison against vector-extracted reference CSVs (`fig2`–`fig5`) & `summary.json` finiteness/consistency gate — checks median log10 spectral agreement (`< 0.10 dex` for Type Ia protons & electrons in the power-law/adiabatic band after low-momentum alignment), Bell $\Delta q(100) < 0.05$ across Ia/II/II\*, modified-resonant steepening sign & magnitude, and exact finiteness/agreement of every numeric field in `summary.json`. *(Documented `partial` outcome: all 6 Bell branches match Fig. 4 within `<= 0.027` (`0.0264`), while Type Ia $\alpha=4.3$ Bell reaches `0.0627 > 0.05` and Type II\* $\alpha=4.0$ sits pre-break near zero (`0.0051` Bell vs `0.0016` Mod); all 6/6 satisfy modified > Bell peak steepening on `[30, 2000] m_p c`, and Fig. 5 is reported under both shape-only and shared-Bell normalizations.)*
