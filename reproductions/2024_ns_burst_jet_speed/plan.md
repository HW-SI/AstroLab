# Reproduction Plan: Thermonuclear Neutron-Star Bursts & Compact Jet Speed

- **Paper**: Thomas D. Russell, Nathalie Degenaar, Jakob van den Eijnden, Thomas Maccarone, Alexandra J. Tetarenko, Celia Sánchez-Fernández, James C. A. Miller-Jones, Erik Kuulkers & Melania Del Santo (2024), *Thermonuclear explosions on neutron stars reveal the speed of their jets*, *Nature* 627(8005), 763–766 (`arXiv:2403.18135v1`, DOI `10.1038/s41586-024-07133-5`).
- **Survey**: `scouting/surveys/2024_ns_burst_jet_speed.md`
- **Target Directory**: `reproductions/2024_ns_burst_jet_speed/`
- **Planned Reusable Component**: `astrolab/jet_timing.py` (with `tests/test_jet_timing.py`)
- **Planned Method Card**: `methods/self_absorbed_jet_lag_inversion.md`
- **License Discipline**: ArXiv v1 is CC BY 4.0 (published tables and equations may be cited with attribution). The authors' external GitHub repository `russell1/jet-burst-data` carries no license, and Alexander's reference Fortran ZDCF is external code. Neither is vendored or copied; all components and scripts in `astrolab/jet_timing.py` and `reproductions/2024_ns_burst_jet_speed/` are implemented cleanly from scratch from the published equations (Blandford & Königl 1979; Rybicki & Lightman 1979; Fender 2006; Chaty et al. 2011; Alexander 2013; Tetarenko et al. 2019; Russell et al. 2020, 2024) under AstroLab's Apache-2.0 license.

## 1. Scope & Target Deliverables

### Reproduced Targets (Cold From-Scratch CPU Execution)
1. **Fig. 1 (`outputs/fig1_synthetic_burst_stack_zdcf.png`)**: Cold end-to-end synthetic 10-burst stacked light-curve & Alexander (2013) ZDCF lag-recovery benchmark (cf. Fig. 2, ED Fig. 2, ED Fig. 3):
   - Ten seeded synthetic 4U 1728-34–like thermonuclear X-ray bursts (sharp 10 s FRED pulses binned to 1 min cadence) paired with delayed, synchrotron-broadened 9 GHz and 5.5 GHz radio jet flares with known Blandford–Königl lags ($\tau_{X\to 9} = 2.5\,\mathrm{min}$, $\tau_{X\to 5.5} = 3.5\,\mathrm{min}$, $\tau_{9\to 5.5} = 1.0\,\mathrm{min}$), realistic ATCA thermal noise, 2 right-truncated bursts mimicking B3 & B11, and realistic per-burst amplitude scatter.
   - Exact Alexander (2013) uninterpolated ZDCF curves for X-ray/9 GHz, X-ray/5.5 GHz, and 9/5.5 GHz + Alexander Eq. (13) peak-likelihood $1\sigma$ intervals + linear ICCF centroid cross-check + off-burst null-control ZDCF verifying zero spurious lag.
   - Multi-seed Monte Carlo recovery benchmark (`n_mc` scaled with `--scale`) quantifying ZDCF lag bias, empirical 68% interval coverage, and pairwise rank-2 lag-closure residual $\tau_{X,5.5} - \tau_{X,9} - \tau_{9,5.5}$.
2. **Fig. 2 (`outputs/fig2_lag_frequency_and_posterior.png`)**: Multi-band lag–$\Delta\xi$ scaling fit and Bayesian jet-speed posterior from the published CC BY 4.0 ED Table 4 stacked lags ($\tau_{X,9} = 2.5^{+0.7}_{-1.1}$, $\tau_{X,5.5} = 3.5^{+1.2}_{-0.7}$, $\tau_{9,5.5} = 1.0^{+1.0}_{-0.9}\,\mathrm{min}$; cf. ED Fig. 5a–c):
   - Panel (a)–(b): Observed lags vs. $\Delta\xi = \nu_2^{-1} - \nu_1^{-1}$ with posterior median line, 68%/95% predictive envelopes, and standardized residuals $\chi$.
   - Panel (c): Independent **slope-only likelihood** $p(s \mid \text{ED Table 4})$ before imposing any $Z$ scale prior, comparing the 3-pair split-normal likelihood against a rank-2 correlated covariance control (Survey Section 7.2).
   - Panel (d): Bayesian posterior over $(\beta_{\rm jet}, \Gamma_{\rm jet})$ using exact first-principles Rybicki & Lightman (1979) / Chaty et al. (2011) one-zone equipartition $C_1$ (verified by two independent integration engines: importance-weighted Sobol/MC posterior with effective sample size diagnostic AND deterministic grid marginalization), explicitly contrasting:
     - First-principles fixed-$p=2.6$ isotropic CGS one-zone equipartition $Z$ (zero tuning),
     - Comoving Doppler-corrected one-zone equipartition $Z(\delta)$,
     - Full broad $\alpha_{\rm thin} \sim \mathcal{N}(-0.8, 0.7)$ truncated $p > 2.05$ marginalization, and
     - Conditional speed implied by the paper's prose quote $z_{\rm base} = 1.3\times 10^8\,\mathrm{cm}$ at $\nu_b = 6\times 10^{13}\,\mathrm{Hz}$ ($Z = 7.8\times 10^{21}\,\mathrm{cm\,Hz}$; Survey Section 7.1 decisive check).
3. **Fig. 3 (`outputs/fig3_systematics_and_jet_population.png`)**: Physical degeneracies, systematic budget, flare energetics, and NS vs. BH jet-speed context (cf. Fig. 3):
   - Panel (a): $(\beta_{\rm jet}, \theta)$ degeneracy curves, continuous-jet approaching/receding flux ratio $F_{\rm app}/F_{\rm rec}$ contours, and verification of the Maccarone et al. (2022) symmetric counter-jet arrival-time cancellation identity.
   - Panel (b): Systematic sensitivity comparison across prior parameterization (flat in $\Gamma$ vs. flat in $\beta$), opacity scaling exponent $q \in \{0.8, 1.0, 1.2\}$, X-ray–to–jet launch delay $\tau_0 \in \{0, 0.5, 1.0\}\,\mathrm{min}$ (cancelling in 9–5.5 GHz), and $C_1$ calibration variants, alongside the brightness-temperature / Fender (2006) minimum-energy flare diagnostics.
   - Panel (c): Literature comparison of compact-jet speeds vs. discrete ejecta / shock speeds across neutron-star and black-hole X-ray binaries (4U 1728-34 vs. Cyg X-1, MAXI J1820+070, GX 339-4, V404 Cyg, Sco X-1, Cir X-1), clearly separating measurement classes.

### Explicitly Out of Scope (`status: partial`, `evidence_level: L4`)
- Raw ATCA radio visibility calibration/imaging (`MIRIAD`/`CASA`) and raw INTEGRAL JEM-X/ISGRI event extraction (`OSA 11.2`, `XSPEC` `tbabs`/`bbodyrad` spectral fitting across 14 bursts in 4U 1728-34 and 12 bursts in 4U 1636-536).
- Re-running the unlicensed external `russell1/jet-burst-data` text light curves (documented as an unbundled rights-constrained external dataset in the survey).

## 2. Reusable Component Design (`astrolab/jet_timing.py`)

Strict physical units (`cm`, `Hz`, `s`, `rad`, `mJy`, `kpc`, `G`, `erg`, `K`) with exact `astropy.constants` constants and strict domain validation (no silent clipping, NaN rejection, explicit infeasibility errors):
1. `doppler_factor(beta, inclination_rad, *, receding=False)` — Relativistic Doppler factor $\delta = [\Gamma(1 \mp \beta\cos\theta)]^{-1}$ using cancellation-free $1 - \beta\cos\theta = (1 - \beta) + 2\beta\sin^2(\theta/2)$.
2. `two_sided_flux_ratio(beta, inclination_rad, alpha=0.0, *, discrete=False)` — Exact continuous-jet $[(1+\beta\mu)/(1-\beta\mu)]^{2-\alpha}$ and discrete-knot $3-\alpha$ flux ratio.
3. `photosphere_distance(nu_hz, z_norm_cm_hz, *, q=1.0, nu_ref_hz=1.0)` — Generalized Blandford–Königl self-absorbed photosphere $z(\nu) = z_{\rm ref}(\nu/\nu_{\rm ref})^{-q}$ (reduces to $Z\,\nu^{-1}$ for $q=1, \nu_{\rm ref}=1\,\mathrm{Hz}$).
4. `propagation_lag(z1_cm, z2_cm, beta, inclination_rad, *, receding=False, launch_offset_s=0.0)` — Signed observer propagation + photon path-saving delay $\tau_{12} = \frac{z_2 - z_1}{\beta c}(1 \mp \beta\cos\theta) + \tau_0$.
5. `jet_frequency_lag(nu1_hz, nu2_hz, z_norm_cm_hz, beta, inclination_rad, *, q=1.0, nu_ref_hz=1.0, receding=False, launch_offset_s=0.0, anchor_first_at_zero=False)` — Multi-band lag $\tau(\nu_1 \to \nu_2)$ with optional exact $z_1 = 0$ X-ray anchor.
6. `invert_jet_speed_from_lag(delta_z_cm, lag_s, inclination_rad, *, receding=False)` — Exact analytic inverse $(\beta, \Gamma)$ raising `ValueError` on acausal/infeasible delays.
7. `equipartition_jet_base(flux_mjy, dist_kpc, p, *, nu_break_hz=None, gamma_min=1.0, gamma_max=1e6, xi_eq=1.0, kinetic_energy=False, area_factor=np.pi, path_factor=1.0, tau_factor=1.0, doppler=1.0)` — First-principles Rybicki & Lightman (1979) isotropic one-zone equipartition synchrotron-break scale returning `JetBaseEquipartition(z_norm_cm_hz, r_base_cm, b_eq_g, a_p, y_integral)`.
8. `flare_brightness_and_equipartition(delta_flux_mjy, nu_ghz, dist_kpc, rise_time_s, *, eta_pe=1.0, t_ic_k=1e12)` — Causality brightness temperature $T_b$, IC radius $R_{\min}$, and Fender (2006) Eqs. 9.2–9.4 $E_{\min}, P_{\min}, B_{\rm eq}$.
9. `zdcf_fisher_moments(r, n)` — Exact Alexander (2013) Eqs. 5–8 finite-sample Fisher-$z$ bias $\bar z$, variance $s_z^2$, and vertical correlation errors $\delta r_\pm$.
10. `zdcf(t1, y1, t2, y2, *, min_pairs=11, eps_lag=0.0, lag_range=None, exclude_duplicate_indices=True)` — Exact Alexander (2013) uninterpolated ZDCF with outward-from-median equal-population binning, per-bin duplicate-index rejection, and bin provenance.
11. `zdcf_peak_likelihood(result, *, lag_window=None, grid_size=401)` — Exact Alexander (2013) Eq. (13) peak-likelihood $L_i$ and $1\sigma$ fiducial lag interval respecting finite bin widths.
12. `iccf_centroid(t1, y1, t2, y2, lags, *, threshold=0.8)` — Linear-interpolation CCF peak & centroid cross-check.

## 3. Scale Ladder (`--scale test | default | paper`)

| Scale | Synthetic ZDCF MC Trials | Bayesian Posterior Draws | Grid Marginalization Size | Expected Runtime |
|---|---:|---:|---:|---:|
| `test` | `16` | `30,000` | `80 × 60` | `< 3 s` |
| `default` | `48` | `120,000` | `120 × 80` | `< 10 s` |
| `paper` | `120` | `400,000` | `160 × 100` | `< 30 s` |

## 4. Independent Verification Plan (`verify.py`)

1. **Exact kinematics, closure & Maccarone (2022) counter-jet cancellation**: Verify lag closure $\tau_{X,5.5} = \tau_{X,9} + \tau_{9,5.5}$, antisymmetry, transverse limit $\tau = \Delta z/(\beta c)$, round-trip inversion to $< 10^{-11}$, $q=1$ ratio $9/5.5$, flux ratio $F_{\rm app}/F_{\rm rec} \in [2.5, 4.2]$ at $\beta=0.38, \theta \in [25^\circ, 53^\circ]$, and exact symmetric counter-jet cancellation $\delta_{\rm app}(1-\beta\mu) = \delta_{\rm rec}(1+\beta\mu) = \Gamma^{-1}$.
2. **Equipartition $C_1$ power-law & break-frequency invariance**: Verify $Z = C_1(S_{\nu,b} D^2)^{a_p}$ is strictly independent of $\nu_b$, recovers exact exponents $a_p = (p+6)/(2p+13)$ and $2a_p$ to $< 10^{-12}$, and matches the Rybicki & Lightman (1979) numerical scale ($Z \approx 1.893\times 10^{22}\,\mathrm{cm\,Hz}$ at $4\,\mathrm{mJy}, 5.2\,\mathrm{kpc}, p=2.6$).
3. **Alexander (2013) ZDCF & peak-likelihood unit & synthetic recovery**: Verify exact Eqs. (5–8) moments, duplicate-index exclusion per bin, unbiased recovery of injected $(2.5, 3.5, 1.0)\,\mathrm{min}$ lags on the 10-burst synthetic stack (within $0.5\,\mathrm{min}$ of truth and agreeing with ICCF), empirical MC coverage & low lag-closure residual, and null-control $|r_{\max}|$ well below burst detection.
4. **Slope-only & Bayesian speed inversion closure**: Verify stored posterior medians/intervals against an independent deterministic 2D grid marginalization (agreeing to $< 0.01$ in $\beta$ and $\Gamma$), check high effective sample size (`ESS`), confirm $S_{\nu,b}$ and $D$ posterior shifts match the published direction, and verify the Survey Section 7.1 decisive check ($\beta \approx 0.22$ under $Z = 7.8\times 10^{21}\,\mathrm{cm\,Hz}$ vs. $\beta \approx 0.37\text{–}0.43$ under first-principles $C_1$).
5. **Systematic sensitivity & flare energetics**: Verify launch-delay cancellation in radio–radio lags, flat-$\Gamma$ vs. flat-$\beta$ Jacobian shift, $q \neq 1$ scaling, and brightness temperature $T_b > 4.5\times 10^9\,\mathrm{K}$ & Fender $E_{\min} \sim 10^{37}\,\mathrm{erg}$.
6. **Complete NPZ schema & scale stability**: Verify every key in `results.npz` is finite, bounded, and checked (0 unverified arrays), and verify `test` vs. `default` posterior stability.


## Post-Audit Implementation Sync (`job_926af2f4e8`)

Following the independent `read-only` Codex audit (16 findings: 4 High, 8 Medium, 4 Low), all findings were resolved before restoring `L4` and publishing:

- **H1 & M7 (`astrolab/jet_timing.py`, `main.py`, `meta.yaml`)**: Distinguished transverse emitting radius `r_transverse_cm` from axial `r_base_cm = kappa_geom * r_transverse_cm` via explicit `radius_to_axial_factor`; switched $c_j(p), c_a(p)$ to `gammaln` (safe at `p=40`); added Gauss–Legendre ultra-narrow kinetic integral stability and `gamma_char_break` / `asymptotic_domain_valid` diagnostics; separated static total (`0.429`), static kinetic (`0.421`), continuous-jet Doppler $k=2$ (`0.426`), discrete-zone Doppler $k=3$ (`0.391`), $\kappa_{\rm geom}=2$ (`0.618`), prose-scaled (`0.220`), and prose fixed-$Z$ (`0.206`) conditional models.
- **H2 & H3 (`astrolab/jet_timing.py`, `tests/test_jet_timing.py`)**: Replaced fixed-moment Eq. (13) approximation with exact Alexander (2013) latent-$u$ integration (verified on Codex's `r=(0.69,0.70), n=(11,100)` counterexample: `L=(0.4414, 0.5586)`, ML bin 1) with `enclosed_probability`, `edge_truncated`, and `multimodal` diagnostics; guarded ZDCF and ICCF with pre-mean `np.ptp` dynamic-range check (rejecting `0.1`, `0.3`, `1e8`, and one-sided constants as `NaN`).
- **H4 (`main.py`, `figures.py`, `verify.py`)**: Corrected all Fig. 3c primary-literature speeds and classes (`Cyg X-1: 0.92 +0.03/-0.06`, `MAXI J1820+070: Gamma=6.81 -> beta=0.9892`, `GX 339-4: Gamma>2 -> beta>0.866`, `V404 Cyg: ejecta #6 0.606 +/- 0.010`, `Sco X-1: lobes 0.45 +/- 0.03`, `Cir X-1: energy-transfer signal beta>0.9978`), bounded axis to $\beta < 1$, added high-$\beta$ zoom inset, and verified all 7 points in `verify.py`.
- **M1–M6, M8 & L1–L4**: Unified 4D Gauss–Legendre quadrature support with importance MC and verified BOTH static and Doppler $k=3$; separated 4 slope-only likelihood controls; implemented explicit 1-min exposure integration of 10 s X-ray bursts and parameterized `true_lags_min`; added white and AR(1) red-noise null distributions, $\Gamma_{\max}=5$ sensitivity, rejected broad-$p$ prior mass (`39.05%`), omitted histogram tail mass, cancellation-free ultra-relativistic `invert_jet_speed_from_lag`, overflow-safe `beta_from_gamma`, float tie-block tolerance, independent single-electron Bessel $K_{5/3}$ and raw Fender (2006) checks in `verify.py` (catching **7/7** Codex source mutations + **6/6** NPZ corruptions cleanly), corrected Fig. 2a 70% credible band label, and synced `SCALES`, `plan.md`, and `meta.yaml`.
