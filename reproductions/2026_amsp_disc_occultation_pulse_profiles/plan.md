# Reproduction Plan: AMSP Pulse Profile Modelling with Disc Occultation

- **Paper**: Ying-Han Mao, Bas Dorsman, Anna L. Watts, Tuomo Salmi, Juri Poutanen & Xiang-Dong Li (2026), *Pulse profile modelling of accreting millisecond pulsars with disc occultation and its impact on parameter inference*, `arXiv:2606.14493v1` (MNRAS, DOI `10.1093/mnras/stag2157`).
- **Survey**: `scouting/surveys/2026_amsp_disc_occultation_pulse_profiles.md`
- **Target Directory**: `reproductions/2026_amsp_disc_occultation_pulse_profiles/`
- **Planned Reusable Component**: `astrolab/gr_pulse_profile.py` (with `tests/test_gr_pulse_profile.py`)
- **Planned Method Card**: `methods/gr_pulse_profile_disc_occultation.md`
- **License Discipline**: X-PSI is GPL-3.0 and MultiNest is non-commercial. All code in `astrolab/gr_pulse_profile.py` and `reproductions/2026_amsp_disc_occultation_pulse_profiles/` is implemented cleanly from scratch from the published relativistic equations (Beloborodov 2002; Poutanen & Beloborodov 2006; Ibragimov & Poutanen 2009; AlGendy & Morsink 2014; Bogdanov et al. 2019; Mao et al. 2026) under AstroLab's Apache-2.0 license.

## 1. Scope & Target Deliverables

### Reproduced Targets (Cold From-Scratch CPU Execution)
1. **Fig. 1 (`outputs/fig1_ray_trajectories.png`)**: Exact Schwarzschild curved photon trajectories emitted from $\theta = 45^\circ$ and $135^\circ$ at $\alpha = 20^\circ, 40^\circ, 60^\circ, 90^\circ$ around a $1.4\,M_\odot$, $12\,\mathrm{km}$ star with thin equatorial disc inner radius $R_{\rm in} = 24.5\,\mathrm{km}$, illustrating both blocked crossings ($r_d \ge R_{\rm in}$) and hole transmissions ($r_d < R_{\rm in}$).
2. **Fig. 2 (`outputs/fig2_cross_check_profiles.png`)**: Spherical-star pulse profile cross-check ($M = 1.4\,M_\odot$, $R = 12\,\mathrm{km}$, $f = 447.9\,\mathrm{Hz}$, $i = 58^\circ$, $\theta_{\rm p} = 14^\circ$, $\theta_{\rm s} = 166^\circ$, $\zeta = 33^\circ$, $R_{\rm in} = 24.5\,\mathrm{km}$, linear beam $I'(\mu') \propto 1 - 0.65\mu'$, phase shift $0.45$ cycles):
   - Total (With Occ), Primary (With Occ), Secondary (With Occ) and Secondary (No Occ) normalized bolometric profiles over two cycles ($0\text{–}2$).
   - Quantitative comparison between the paper's analytic Beloborodov Eq. (2) equatorial crossing formula and an independent **exact Schwarzschild null-geodesic crossing** check $\psi_d \le \Psi(R_{\rm in}; b)$, reporting signed fractional differences $\sigma_P(\Phi)$ across all four curves.
3. **Fig. 3 (`outputs/fig3_relative_obscuration.png`)**: 4D Monte Carlo corner/triangle survey of single-spot Relative Obscuration $RO = (F_{\rm no} - F_{\rm o})/F_{\rm no}$ on an oblate Schwarzschild star ($1.4\,M_\odot, R_{\rm eq} = 12\,\mathrm{km}, 447.9\,\mathrm{Hz}$) drawn uniformly in $\cos i \in (0, 1)$, $\cos\theta \in (-1, 1)$, $R_{\rm in} \in (12, 30)\,\mathrm{km}$, and $\zeta \in (0^\circ, 90^\circ)$, excluding and tracking self-eclipsed ($F_{\rm no} = 0$) geometries.
4. **Fig. 4 & Misspecification Inference Diagnostic (`outputs/fig4_scenarios_and_inference_bias.png`)**:
   - Scenario A ($\cos\theta_{\rm p} = 0.97$) and Scenario B ($\cos\theta_{\rm p} = 0.50$) oblate star bolometric pulse profiles with and without disc occultation (including `diskbb` dilution sensitivity check).
   - Controlled synthetic Poisson-likelihood misspecification & profile-likelihood / Fisher diagnostic on Scenario A and B bolometric + 2-band counts: fitting occulted synthetic data with both matched (blocked) and misspecified (unblocked) models across $(M, R_{\rm eq}, \theta_{\rm s}, \zeta_{\rm s})$ to quantify the parameter bias and bimodal degeneracy mechanism discovered by Mao et al.

### Explicitly Out of Scope (`status: partial`, `evidence_level: L4`)
- Full 19-parameter MultiNest nested sampling with `Bobrikova2023` Comptonized hot-electron slab atmosphere tables, `tbnew` ISM cross-sections, and NICER RMF/ARF calibration files (up to $64{,}000$ CPU core-hours per Snellius run; Zenodo `10.5281/zenodo.20642751` files are external and unbundled).

## 2. Reusable Component Design (`astrolab/gr_pulse_profile.py`)

Strict physical units (`km`, `s`, `rad`, `Msun`, `Hz`) with explicit docstrings and boundary validation:
1. `corotation_radius_km(mass_msun, spin_hz)` — Newtonian corotation radius $R_{\rm co} = (GM / (4\pi^2 f^2))^{1/3}$.
2. `oblate_surface(mass_msun, r_eq_km, spin_hz, theta_rad, oblate=True)` — AlGendy–Morsink (2014) oblate surface radius $R(\theta)$, slope $q$, outward unit normal $\hat{\mathbf n}$, proper static area factor, and surface rotational velocity $\beta, \gamma$.
3. `schwarzschild_ray_exact(r_s_km, r_emit_km, psi_e_rad, r_ref_km=None)` — Exact Gauss–Legendre/quadrature null-geodesic bending $\Psi(R; b) = \psi_e$, Jacobian $\mathcal{J}$, and coordinate time delay $\Delta t$ (with exact flat-space $r_s \to 0$ and radial $\psi_e \to 0$ limits).
4. `build_ray_table(r_s_km, r_emit_km, r_ref_km=None, n_alpha=256)` — Monotone `PchipInterpolator` ray lookup table over $\psi_e \in [0, \psi_{\max}]$ for fast vectorized pulse integration.
5. `equatorial_crossing(theta_rad, phi_rad, inc_rad, b_km, r_s_km, psi_e_rad, r_emit_km, r_in_km, method="beloborodov")` — Ray-plane equatorial intersection Eqs. (4)–(8) with cancellation-resistant Beloborodov Eq. (2) AND exact geodesic radius-free inequality $\psi_d \le \Psi(R_{\rm in}; b)$ (`method="exact"`), returning explicit `(has_crossing, psi_d, r_d_km, transmitted)`.
6. `exact_geodesic_crossing_radius(r_s_km, b_km, psi_d_rad)` — Exact Brent inversion of $\Psi(r_d; b) = \psi_d$ for direct validation against Eq. (2).
7. `compute_spot_pulse_profile(...)` — Vectorized oblate/spherical circular-cap quadrature with exact Doppler factor $\delta$, redshift $g = \sqrt{A_R}\delta$, aberration $\mu' = \delta\mu$, arrival-phase periodic remapping $\Phi_{\rm arr} = (\Phi_{\rm em} + f\Delta t)\bmod 1$, and simultaneous `(flux_no_occ, flux_occ)` output.

## 3. Scale Ladder (`--scale test | default | paper`)

| Scale | Fig. 2/4 Cap Mesh (`n_theta × n_phi`) | Phases | Fig. 3 MC Geometries (Cap Mesh) | Expected Runtime |
|---|---:|---:|---:|---:|
| `test` | `12 × 16` | `64` | `256` (`5 × 8`, 24 phases) | `< 3 s` |
| `default` | `20 × 24` | `128` | `2048` (`6 × 10`, 32 phases) | `< 12 s` |
| `paper` | `32 × 36` | `256` | `20000` (`6 × 10`, 32 phases) | `< 60 s` |

## 4. Independent Verification Plan (`verify.py`)

1. **Flat-space & radial geodesic limits**: $r_s \to 0$ recovers $\alpha = \psi_e$, $\mathcal{J} = 1$, $\Delta t = R(1-\cos\psi_e)/c$, $r_d = b/\sin\psi_d$; $b = 0$ gives $\Delta t = 0$.
2. **Exact Schwarzschild crossing benchmarks**: Verify Codex's 3 independent crossing controls ($\theta = 120^\circ, 135^\circ, 166^\circ$ at $i = 58^\circ, \phi = 0$) to $< 2\times 10^{-6}\,\mathrm{km}$ AND the exact edge azimuth at $\theta = 150^\circ, R_{\rm in} = 24.5\,\mathrm{km}$ ($\phi = 84.210392^\circ$ Eq. 2 vs. $84.205993^\circ$ exact) to $< 10^{-4}\,\mathrm{deg}$.
3. **Oblate surface & static-star flux closure**: Zero-spin area integrates to $4\pi R^2$; isotropic static spherical star without disc gives exact $F_{\rm bol} = \pi I'_{\rm bol} A_R (R/D)^2$; pole-on viewing gives zero modulation; identical equatorial antipodes repeat every $0.5$ cycles.
4. **Disc mask physical invariants**: Wholly northern caps are unaffected; $R_{\rm in} \to \infty$ recovers unblocked flux; $0 \le F_{\rm o} \le F_{\rm no}$ and $0 \le RO \le 1$ everywhere; $F_{\rm o}(R_{\rm in})$ is monotonically non-decreasing in $R_{\rm in}$.
5. **Beloborodov Eq. (2) vs. exact geodesic pulse cross-check (Fig. 2)**: Verify stored Fig. 2 profiles match both the independent exact-geodesic mask to $< 0.004$ fractional error AND reproduce the printed peak/trough benchmarks (total peak $\sim 1.10$, primary min $\sim 0.85$, secondary blocked peak $\sim 0.10$ vs. unblocked $\sim 0.38$).
6. **4D Relative Obscuration scan statistics (Fig. 3)**: Verify stored 4D scan arrays reproduce the $i \sim 50^\circ\text{–}60^\circ$ transition, south-pole $RO \to \sim 0.5\text{–}0.6$, monotonic decline with $R_{\rm in}$, and zero negative/out-of-bounds $RO$.
7. **Scenario A & B profiles & misspecification bias (Fig. 4)**: Verify stored Scenario A/B profiles reproduce the A broad single-peak vs. B double-peak shapes and that omitting disc blocking on occulted Poisson data produces statistically significant parameter shift / $\Delta\ln\mathcal{L}$ bias.
8. **Mesh & ray-table refinement convergence**: Independent refinement of cap mesh and phase count (`test` vs. `default`) changes Fig. 2 normalized profiles by $< 10^{-3}$ of mean flux.


## Post-Audit Implementation Sync (`job_7e848057b2`)

Following the independent `read-only` Codex audit (19 findings: 7 High, 8 Medium, 4 Low), all blocking and substantive findings were resolved before publishing:

- **H1–H3 (`astrolab/gr_pulse_profile.py`)**: Implemented escaping oblate inward turning-point branch (verified on Codex's $\theta=45^\circ, \phi=180^\circ, \alpha=92^\circ$ counterexample), added boundary-layer `sinh` regularization + exact $\mathcal{J}_{\rm limb}$ identity, replaced linear $\cos\alpha$ interpolation in `OblateRayCache` with exact-radial-limit $\sin\alpha/\psi_e$ + `atan2(|r x k|, r.k)`, and replaced finite-difference arrival weights with exact analytic $1 - \beta\cos\xi$ (M5).
- **H4–H5 & H7 (Inference diagnostic & metadata)**: Replaced unconverged single-start 4D Nelder–Mead with converged multi-start fixed-geometry Asimov + 16-trial repeated-Poisson $(M, R_{\rm eq})$ slices (`1.5e5` counts saved in `results.npz` and matched in `meta.yaml`), verifying exact `(1.400, 12.00)` matched recovery and deterministic Scenario A misspecification shift to `(1.10 Msun, 11.88 km)`.
- **H6 & M1–M8 (Verification, mutation coverage & domain guards)**: Added complete 42-key NPZ schema verification (0 unverified arrays), branch-discriminating crossing test ($\phi=84.208^\circ$), independent approaching/receding Doppler/aberration/normal unit tests, refined Fig. 2 mesh convergence below `< 1e-3` (`9.1e-4`), refined Fig. 3 quadrature (`10 x 14 x 48`) across full $\zeta \in (0.01^\circ, 90^\circ)$, and enforced cache/beam/compactness validation.
- **L1–L4 (Figures & deferred items)**: Moved all legends clear of curves, added common-normalized Scenario A/B curves, masked `<2`-draw Fig. 3 cells, annotated Fig. 1 60 km cutoff & green/blue ray outcomes, and explicitly documented deferred `diskbb` dilution / two-band / Fisher extras in `meta.yaml`.
