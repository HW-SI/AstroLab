# Reproduction Plan — Hughes et al. (2026)

- **Paper**: A. K. Hughes, R. P. Fender, G. R. Sivakoff, F. J. Cowie, et al. (2026), *"Spectropolarimetric detection of baryonic mass loading in a transient relativistic jet: application to the black hole X-ray binary Swift J1727.8–1613"*, *MNRAS* **551**(1), stag1283 (`arXiv:2607.05182`, DOI: `10.1093/mnras/stag1283`)
- **Slug**: `2026_jet_spectropolarimetry_mass_loading`
- **Target Status / Evidence Level**: `partial / L4`
- **Method Playbook Target**: Merge into living playbook `methods/self_absorbed_jet_lag_inversion.md` (`Relativistic Jets & Radiation`)

## 1. Scientific Scope & Goals

1. **RM Synthesis, 1D RM-CLEAN & Parametric Super-Gaussian $QU$-Fitting (§2.2–2.3, §3)**:
   - Implement exact $\lambda_0^2 = 0$ RM synthesis (Rudnick & Cotton 2023), 1D RM-CLEAN with signal-weighted Faraday second moment $\sigma_{\phi,\rm SM}^2$, and super-Gaussian Faraday-thick $QU$ forward/inverse modeling (`S`, `T`, `P` components) in `astrolab.faraday_spectropolarimetry`.
   - Verify exact analytical limits ($N = 2$ Gaussian external Faraday dispersion; $N \to \infty$ Burn top-hat slab `sinc`), exact 99% containment widths $W_{\rm rm,99}(\sigma_\phi, N)$, and synthetic two-component `ST` injection-recovery (demonstrating how broad Faraday-thick components are suppressed by MeerKAT L-band $W_{\max} \approx 25\,\mathrm{rad\,m^{-2}}$ in RM-CLEAN yet recovered cleanly by parametric $QU$-fitting).
   - Run our independent RM synthesis, RM-CLEAN, and multi-component $QU$-fitting directly on the **6 real MeerKAT L-band Stokes $(I, Q, U)$ channel spectra** of Swift J1727.8–1613 (`2023-09-04`, `09-23`, `10-06`, `10-14`, `10-16`, `10-22`), verifying that Faraday-thick `T` components are overwhelmingly preferred during the flare peaks (`2023-10-06 STT`, `2023-10-14 STTT`) while pre-/post-flare epochs remain Faraday-simple (`S`).
2. **SSA-Anchored Baryonic Mass-Loading & Accretion Budget (§4.3)**:
   - Implement homogeneous SSA sphere equipartition (exact peak optical depth $\tau_{\rm peak}(p)$ and asymptotic $\tau = 1$ cross-checked against `astrolab.jet_synchrotron.equipartition_jet_base`), ordered-plus-turbulent magnetic depolarization ($\langle B_\parallel \rangle = \sqrt{\mathcal{D}}\,B_\perp \cot\theta_B$), Faraday-rotating density/mass inversion ($n_{e,\rm rot}, M_{\rm rot}$ for both cube $V = l^3$ and sphere $V = \frac{\pi}{6} l^3$ geometries), and accreted mass fraction $f_{\rm rot} = M_{\rm rot}/M_{\rm acc}$ in `astrolab.faraday_mass_loading`.
   - Run full joint Monte Carlo posterior propagation using the exact Burridge et al. (2025) bounded Beta distance distribution (`a=4.71696, b=30.0, loc=2.41143, scale=23.79047`), auditing both the paper prose priors ($\gamma_{\min}\in[3,30], \gamma_{\max}\in[10^3,10^5]$) and the companion config priors ($\gamma_{\min}\in[3,100], \gamma_{\max}\in[10^3,10^{10}]$).
3. **Relativistic Faraday Rotativity, Acceleration Efficiency & Beaming Feasibility (§4.1.2, §4.4)**:
   - Verify Jones & O'Dell (1977) Eq. (10) relativistic rotativity suppression $n_{e,\rm rel}/n_{e,\rm cold}(\gamma_{\min}, \alpha)$ and propagate the electron acceleration efficiency $\epsilon_{\rm acc} = n_{e,\rm rel}/(n_{e,\rm rel} + n_{e,\rm rot}/\kappa_M)$ across $\kappa_M \in \{1.0, 0.3, 0.1\}$ against collisionless-shock PIC expectations (`0.5–2%`).
   - Run the approaching–receding ejecta flux-ratio Monte Carlo ($R_F = [(1+\beta\cos i)/(1-\beta\cos i)]^\kappa$ under subluminal $i_{\max}(D) = 2\arctan(c/(\mu_{\max} D))$) and compare with the published Table D1 intrinsic polarization angle $\psi_0$ obliquity timeline (`figures.py` / `verify.py`).

Status is `partial / L4` because our $QU$-fitting uses two-batch multi-start Cartesian weighted least-squares + unit-hypercube Laplace evidence on the 6 staged Table 1 MeerKAT channel spectra (rather than `dynesty` nested sampling on the full Appendix D monitoring series) and because the multi-facility monitoring light curves and VLBI images are external.

## 2. Reusable Toolkit Modules

- **Reused**: `astrolab.jet_synchrotron` (`equipartition_jet_base` asymptotic $\tau=1$ cross-check & relativistic kinematics).
- **New**:
  - `astrolab.faraday_spectropolarimetry`: Ricean/Hales debiasing, $\lambda_0^2 = 0$ RM synthesis, 1D RM-CLEAN + second moment, super-Gaussian Faraday profiles & exact $W_{\rm rm,q}$, `S`/`T`/`P` $QU$ models, and multi-start Cartesian $QU$-fitting.
  - `astrolab.faraday_mass_loading`: Exact CGS Faraday constant, $n_{e,\rm rot}$ & $M_{\rm rot}$ (cube/sphere), ordered+turbulent $\langle B_\parallel \rangle$, homogeneous SSA sphere equipartition (exact $\tau_{\rm peak}$ & asymptotic $\tau=1$), $M_{\rm acc}$ & $f_{\rm rot}$, Jones & O'Dell (1977) relativistic rotativity, $\epsilon_{\rm acc}$, and subluminal $R_F$ beaming.

## 3. Data Staging & Cold-Run Separation

- Observational inputs staged in `reference/`: 6 real MeerKAT L-band channel spectra (`meerkat_20230904.txt`, `meerkat_20230923.txt`, `meerkat_20231006.txt`, `meerkat_20231014.txt`, `meerkat_20231016.txt`, `meerkat_20231022.txt`) consumed directly by `main.py`, plus the published Table 1 / Table D1 epoch summary (`table_epochs_summary.csv`) read strictly by `figures.py` and `verify.py` for external comparison.

## 4. Planned Figures (4 Publication Panels)

1. `fig1_rm_synthesis_and_supergaussian_models.png`: Super-Gaussian Faraday profiles ($N = 2..50$) + $W_{\rm rm,99}(N)$, synthetic `ST` injection-recovery ($QU$-fit vs. RM-CLEAN scale filtering), and MeerKAT L-band RMSF & scale sensitivity.
2. `fig2_meerkat_transient_faraday_complexity.png`: 6-epoch real MeerKAT L-band $(p(\lambda^2), \psi(\lambda^2), |F(\phi)|)$ spectra with our independent RM-CLEAN & selected `S`/`SS`/`STT`/`STTT` $QU$-fits (with exact analytical CDF bin-averaged coherent thick Faraday spectra).
3. `fig3_ssa_baryonic_mass_loading_posteriors.png`: Bounded Beta distance & SSA $(B_\perp, l)$ posteriors, $\langle B_\parallel \rangle$ & $M_{\rm rot}$ posteriors (cube vs. sphere geometry), and $f_{\rm rot} = M_{\rm rot}/M_{\rm acc}$ vs. downstream ejecta scale.
4. `fig4_rotativity_acceleration_and_beaming.png`: Jones & O'Dell (1977) relativistic rotativity suppression, $\epsilon_{\rm acc}(\kappa_M)$ posterior vs. PIC band, and approaching–receding $R_F$ Monte Carlo feasibility + 2023–2024 $\psi_0$ obliquity timeline.

## 5. Verification Plan (`verify.py`, 10 Independent Checks)

- **V01**: Super-Gaussian normalization, closed-form Gaussian ($N=2$) & Burn-slab ($N\to\infty$) Fourier convergence, and exact $W_{\rm rm,99}$ across all 6 Table 1 thick components.
- **V02**: RM synthesis RMSF ($\Phi_{\rm RMSF}, W_{\max}$), exact 1D RM-CLEAN peak recovery, and synthetic `ST` injection-recovery accuracy.
- **V03**: Independent raw-file Stokes $I$ power-law fits $(I_0, \alpha_\nu)$ across all 6 MeerKAT epochs vs. Table 1.
- **V04**: Real MeerKAT $QU$-fitting model comparison (`2023-09-04 S`, `2023-10-06 STT` vs `S`/`P`, `2023-10-22 S`) confirming massive preference for Faraday-thick emission during the flare peak.
- **V05**: Exact Faraday constant `K_RM`, $n_{e,\rm rot}$, $M_{\rm rot}$ (cube vs. sphere), $l_{\rm cj}$, and $M_{\rm acc}$ analytical benchmarks.
- **V06**: First-principles SSA sphere optical-depth peak & flux closure (`< 1e-12`) + cross-check with `astrolab.jet_synchrotron.equipartition_jet_base`.
- **V07**: Joint Monte Carlo posteriors ($D$, $B_\perp$, $l$, $\langle B_\parallel \rangle$, $M_{\rm rot}$, $f_{\rm rot}$) under both prose and config prior sets.
- **V08**: Jones & O'Dell (1977) relativistic rotativity ratios (`5–10` at $\gamma_{\min}=3$, `28–45` at $\gamma_{\min}=10$) and $\epsilon_{\rm acc}(\kappa_M)$ monotonicity.
- **V09**: Approaching–receding beaming ratio $R_F$ Monte Carlo ($P(R_F \ge 2) \sim 20\%$, $P(R_F \ge 6) \sim 3\%$) + $i_{\max}(D)$ subluminal bound.
- **V10**: Scale identity, JSON finiteness, complete NPZ schema/dtype audit, and cold `--scale test` convergence.
