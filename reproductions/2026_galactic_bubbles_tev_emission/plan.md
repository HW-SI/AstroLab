# Reproduction Plan: Manami Roy (2026) — Prediction of TeV Gamma-Ray Emission from Galactic Bubbles

- **Paper**: Manami Roy, *"Prediction of TeV $\gamma$-ray Emission from galactic bubbles"*, submitted to *ApJ* (`arXiv:2612.28952v1`; shock parameters from Churazov et al. 2026, *A&A* 714, A257, `arXiv:2603.20740`).
- **Target Grade**: `partial / L4` (exact reproduction of all 3 primary vector figures to `<0.03%` on reconstructed parameters, PLUS transparent dual-branch comparison of prose $E_{\max}=20\,\mathrm{TeV}$ vs Fig. 2's $40\,\mathrm{TeV}$/no-advection curve, full Klein-Nishina IC kernel & cooling audit, and straddling vs interior spherical-shell rim projection).

## 1. Reusable Toolkit Modules (`astrolab/`)

Reuse directly:
- `astrolab.diffusive_shock_acceleration` (`bohm_acceleration_time`)
- `astrolab.leptonic_radiation` (`blackbody_photon_density`, `ic_loss_rate`, `ic_photon_kernel`, `finite_age_one_zone_spectrum`)

Extend (strictly backward-compatible):
- `astrolab/spherical_projection.py`: add `uniform_shell_path_length(b, r_inner, r_outer)` and `uniform_shell_limb_boost(r_inner, r_outer)` with exact thin-shell $\sqrt{R/(2\ell)}$ and solid-sphere `1.5` limits.

Create two new high-cohesion modules (CGS-explicit, documented units, vectorized, edge-guarded, thoroughly unit-tested):
1. `astrolab/leaky_box.py`:
   - `power_law_diffusion_escape_time(energy_erg, r_cm, d0_cm2_s, e0_erg, delta, geom_factor=4.0)`: $t_{\rm diff} = R^2 / (g D(E))$.
   - `escape_optical_depth(e_erg, e_prime_erg, b0_cgs, t_adv_s=np.inf, t_diff0_s=np.inf, e0_erg=1.0, delta=1/3)`: exact $\tau(E, E') = \tau_{\rm adv} + \tau_{\rm diff}$ with smooth cancellation-free $\delta \to 1$ logarithmic limit via `expm1`.
   - `finite_age_escape_spectrum(e_erg, q_fn, b0_cgs, t_age_s, e_max_erg, ...)`: high-order Gauss-Legendre characteristic integral for finite-age continuous injection with cooling + advective/diffusive escape, clamping $E_{\rm up}(E) = \min(E_{\max}, E/(1 - E/E_{\rm br}))$ for $E < E_{\rm br}$.
   - `leaky_box_energy_budget(e_erg, n_e, q_e, b_e, t_esc_s, t_age_s, e_min_erg, ...)`: exact conservation audit verifying injected power vs radiated + escaped + stored + low-energy-boundary flux.
2. `astrolab/shock_rim.py`:
   - `upstream_transport_length(d_cm2_s, v_sh_cm_s, t_eff_s)`: $\ell_{\rm out} = \min(D/v_{\rm sh},\; \sqrt{D t_{\rm eff}})$.
   - `downstream_transport_length(d_cm2_s, v_sh_cm_s, t_eff_s, compression_ratio=4.0)`: $\ell_{\rm in} = \max((v_{\rm sh}/r) t_{\rm eff},\; \sqrt{D t_{\rm eff}})$.
   - `cooling_limited_rim_width(...)`: returns `RimWidthResult(l_in, l_out, l_total, boost_interior, boost_straddling, angular_width_deg)` comparing both interior `[R - l, R]` and physically straddling `[R - l_in, R + l_out]` spherical shells.

## 2. Vector-Extracted Reference Benchmarks (`reference/`, strictly isolated from `main.py`)

`main.py` runs 100% cold from first-principles CGS parameters and never reads `reference/`. Benchmarks in `reference/` are consumed solely by `figures.py` and `verify.py`:
- `reference/fig1_timescales_vectors.csv`: vector-extracted curves & vertical markers from `/tmp/arxiv_2612_28952/timescales.pdf`.
- `reference/fig2_spectrum_vectors.csv` & `reference/fig2_obs_points.csv`: 174 visible vector vertices of all 4 diffusion curves + Roy's plotted Fermi/HAWC points + primary Ackermann et al. (2014) Table 2 & Abeysekara et al. (2017) 4-band HAWC Northern Bubble upper limits.
- `reference/fig3_rim_vectors.csv`: vector-extracted $\ell(E)$ and $\mathcal{B}(E)$ curves from `/tmp/arxiv_2612_28952/rim_thickness.pdf`.

## 3. Core Computation (`main.py`), Figures (`figures.py`) & Verification (`verify.py`)

- Scales: `test` (`192` electron × `64` photon × `200` rim, `<1 s`), `default` (`512` × `128` × `400`, `~1 s`), `paper` (`1024` × `256` × `800`, `~3.5 s`).
- Computes:
  1. First-principles CGS shock energetics ($U_B, B = 2.8\,\mu\mathrm{G}, b_0, f_{\rm IC}$), all 7 timescales, exact analytic vs discrete-grid $E_{\rm br}$ and $E_{\max}$ (both Thomson `21.08 TeV` and exact KN `23.38 TeV`), plus Churazov+2026 continuous-wind vs short-outburst energetics comparison.
  2. Dual-branch volume-averaged IC SEDs across all 4 diffusion models (Bohm, $D_0 = 3\times 10^{28}, 3\times 10^{29}, 10^{30}\,\mathrm{cm^2\,s^{-1}}$): (a) prose $E_{\max} = 20\,\mathrm{TeV}$ Thomson $\delta$-approximation, (b) Fig. 2 exact reconstructed $E_{\max} = 40\,\mathrm{TeV}$ / no-advection / $d^2\Omega = \pi R^2$ branch, (c) full Klein-Nishina IC kernel + exact KN cooling (`0.705x` at 20 TeV), (d) exponential vs sharp cutoff, and (e) finite advective escape sensitivity ($t_{\rm adv} = R/v_{\rm sh}, 4R/v_{\rm sh}, 7\,\mathrm{Myr}$).
  3. Rim thickness $\ell_{\rm in}, \ell_{\rm out}, \ell_{\rm tot}$ across all 4 diffusion cases (surfacing that $3\times 10^{29}$ and $10^{30}$ give `1.92 kpc` and `3.51 kpc`, exceeding the `< 1 kpc` summary) and exact spherical-shell limb boost $\mathcal{B}$ for both `[R - l, R]` and straddling `[R - l_in, R + l_out]`, plus CTAO-South angular resolvability at $10\,\mathrm{kpc}$ vs M31.
- 4 publication-quality figures (`fig1_timescales_and_emax.png`, `fig2_ic_spectrum_and_40tev_audit.png`, `fig3_rim_thickness_and_limb_boost.png`, `fig4_kn_cutoff_and_shell_audit.png`) + 10-check hardened `verify.py` covering normalization, analytic limits, $\delta \to 1$ continuity, `finite_age_one_zone_spectrum` cross-check, $p+1$ cooling slope, energy conservation closure, IC kernel vs `ic_loss_rate`, shell projection luminosity & thin/solid limits, vector benchmark match (`<0.05%` Fig. 2), and grid doubling convergence.
