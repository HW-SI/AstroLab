# Reproduction Plan — `2026_agn_corona_eddington_neutrinos`

- **Paper**: Yu-Jia Wei, Demma Al-Fadhel & Kohta Murase (2026), *Impacts of the Eddington Ratio Distribution on High-Energy Neutrino and Gamma-Ray Emission from Coronae of Active Galactic Nuclei*, `arXiv:2612.49088v1`.
- **Target status / evidence**: `partial` / `L4` (L4 exact first-principles reconstruction of the joint AGN population density, CERPDF/ERDF/XLF, effective Eddington ratio, cosmological emissivity integration, energy-dependent contributor decomposition, and independent steady-state Chang–Cooper turbulent-corona proton-neutrino + thermal CXB solver; primary nonthermal electron/positron injection and full `AMES` electromagnetic pair cascades for the escaping $1\text{–}100\,\mathrm{MeV}$ gamma-ray background are explicitly documented as out-of-scope external dependencies).
- **Survey**: `scouting/surveys/2026_agn_corona_eddington_neutrinos.md`

---

## 1. Upstream Provenance & Protected Cold-Run Inputs

All upstream population inputs are obtained directly from their published primary sources (zero fitting to target figure benchmarks):

1. **Duras et al. (2020) & Hopkins et al. (2007)** hybrid $2\text{–}10\,\mathrm{keV}$ bolometric correction $k_X(L_{\mathrm{bol}})$ with branch switch at $L_X = 10^{45}\,\mathrm{erg\,s^{-1}}$ (`ms.tex` Eqs. 2–3, preserving the exact $5.4\%$ discontinuity).
2. **Reines & Volonteri (2015)** + luminosity correction $\Delta M(L_X) = A_M (L_X / 10^{44}\,\mathrm{erg\,s^{-1}})^{\beta_M}$ with $A_M = 1.29\times 10^7\,M_\odot$, $\beta_M = 0.83$ (`ms.tex` Eqs. 4–5).
3. **Wright et al. (2018) Table A3** two-component Schechter SMF quadratic-$z$ regressions (`arXiv:1808.01754`).
4. **Ueda et al. (2014) Table 4** intrinsic $2\text{–}10\,\mathrm{keV}$ LDDE XLF (`arXiv:1402.1836` / `arXiv:2602.20145` Eqs. 28–30).
5. **Zou et al. (2024)** published median semiparametric broken-PL maps $(A, \lambda_c, \gamma_1, \gamma_2)$ on the $49\times 50$ $(\log_{10} M_\star, \log_{10}(1+z))$ grid, released under `CC-BY-4.0` at `doi:10.5281/zenodo.10729248`, staged compactly as `reference/zou2024_params.npz` (declared in `meta.yaml:cold_run_reference_files`).
6. **Zou et al. (2025)** Box–Cox low-$\lambda_X$ distribution ($\sigma = 1.0\,\mathrm{dex}$, $\xi = -4.67$, `arXiv:2510.05252`) with $(\mu, \text{amplitude})$ solved at each $(M_\star, z)$ to enforce continuity at $\log_{10}\lambda_X = 31.5$ and $\int_{27}^\infty p_{\mathrm{hybrid}}\,d\log_{10}\lambda_X = 1$.
7. **Murase et al. (2020; 2026)** (`arXiv:2602.20145`) turbulent magnetized corona prescriptions ($\Gamma_X, \varepsilon_{X,\mathrm{cut}}, \tau_T, B, V_A, t_{\mathrm{fall}}, t_{\mathrm{acc}}, D_R$, steady-state Fokker–Planck equation, $f_{\mathrm{inj}}^{1\,\mathrm{TeV}}$).

Vector-decoded curves from the paper's target figures are isolated strictly in `reference/paper_benchmarks.json`, read ONLY by `figures.py` and `verify.py` (never imported or read by `main.py`).

---

## 2. Computational Unit Inventory

| Unit | Classification | Module / Location | Estimated Cost (Paper Scale) |
|---|---|---|---|
| Gravitational radius $r_g = G M_{\mathrm{BH}}/c^2$, Eddington luminosity | `Reuse` | `astrolab/coronal_reconnection.py` | $<1\,\mathrm{ms}$ |
| Isotropic $p\gamma$ loss rate, Bethe–Heitler loss rate, $\pi^\pm/\mu^\pm$ synchrotron cooling suppression | `Reuse` | `astrolab/photomeson.py` | $\sim 4\,\mathrm{s}$ across $(L_X, \lambda)$ grid |
| Total $pp$ inelastic cross-section $\sigma_{\mathrm{inel}}(T_p)$ | `Reuse` | `astrolab/hadronic_pp.py` | $<5\,\mathrm{ms}$ |
| Hybrid bolometric correction $k_X$, RV15+$\Delta M$ inversion & analytic Jacobian $\mathcal{J}$, Wright+2018 SMF, Ueda+2014 LDDE XLF, Zou+2024/2025 hybrid $p_{\mathrm{hybrid}}$, sequential 8-EDF curvature-penalized cubic B-spline smoother, joint density $\tilde{\rho}_{\mathrm{AGN}}$, ERDF/XLF marginalization, $\lambda_{\mathrm{Edd}}^{\mathrm{eff}}$ mode & fits | `New component` | `astrolab/agn_population.py` | $\sim 2.5\,\mathrm{s}$ |
| Flat-$\Lambda$CDM comoving emissivity integral Eq. 17 ($\Phi(E)$ & $E^2\Phi(E)$), differential weights $\mathcal{W}_\nu$, marginal contributions with $(\ln 10)z$ Jacobian, effective source modes $(\lambda_{\mathrm{Edd}}^{\mathrm{eff}}, L_X^{\mathrm{eff}}, z^{\mathrm{eff}})(E)$ | `New component` | `astrolab/cosmological_backgrounds.py` | $\sim 0.4\,\mathrm{s}$ |
| Schwarzschild $R_{\mathrm{S}} = 2 r_g$, PL/step $\mathcal{R}(\lambda_{\mathrm{Edd}})$, coronal X-ray/disk target photon field, plasma state ($n_p, B, \sigma_p, V_A, L_B$), stochastic acceleration & spatial diffusion timescales, conservative Chang–Cooper steady-state Fokker–Planck solver, standardized source-frame neutrino & thermal X-ray SEDs | `New component` | `astrolab/turbulent_corona.py` | $\sim 6\,\mathrm{s}$ |
| Table 1 Models A′, C′, D′ orchestration, NGC 1068 diagnostic, Eddington-boundary sensitivity scan, and output serialization | `Paper-specific` | `reproductions/2026_agn_corona_eddington_neutrinos/main.py` | $\sim 12\,\mathrm{s}$ total (`default`) |

---

## 3. Scales & Runtime Targets

| Scale | $N_x$ (pop) | $N_u$ (pop) | $N_z$ (pop) | Corona $(N_{L_X} \times N_\lambda)$ | $N_E$ | Target Cold CPU Time |
|---|---:|---:|---:|---|---:|---:|
| `test` | 36 | 65 | 13 | $12 \times 18$ | 40 | $\le 6\,\mathrm{s}$ |
| `default` | 91 | 151 | 31 | $25 \times 36$ | 80 | $\le 20\,\mathrm{s}$ |
| `paper` | 161 | 241 | 61 | $41 \times 61$ | 140 | $\sim 60\,\mathrm{s}$ |

The 2D coronal spectrum table $(L_X, \lambda_{\mathrm{Edd}})$ is precomputed once per model (A′, C′, D′) and bilinearly interpolated onto the population $(x, u)$ grid inside the cosmological integral (memory $< 250\,\mathrm{MiB}$, scaling linearly with grid points).

---

## 4. Target Figures (`figures.py`)

1. `fig2_effective_eddington.png` — Effective Eddington ratio $\lambda_{\mathrm{Edd}}^{\mathrm{eff}}(L_X, z)$ at $z=0$ + $0\le z\le 4$ envelope vs. Wei+2026 Eq. 12 fit, Mayers+2018, Shen+2020, and Wei+2026 Fig. 2 vector benchmarks.
2. `fig3_erdf_xlf.png` — Side-by-side ERDF $d\rho_{\mathrm{AGN}}/d\log_{10}\lambda_{\mathrm{Edd}}$ and XLF $d\rho_{\mathrm{AGN}}/d\log_{10}L_X$ at $z = 0.3, 2.0, 3.5$ with Wei+2026 Fig. 3 vector benchmarks overlaid.
3. `fig7_diffuse_backgrounds.png` — All-sky multimessenger backgrounds ($E^2\Phi$) for Models A′, C′, D′: thermal CXB (full $\lambda_{\mathrm{Edd}}$ support) + all-flavor ENB ($3\times 10^{-3}\le\lambda_{\mathrm{Edd}}\le 10$, factor-of-2 population band) compared against Wei+2026 Fig. 7 vector benchmarks (explicitly annotating the deferred `AMES` MeV pair-cascade / primary-electron component).
4. `fig8_effective_contributors.png` — Three-panel energy-dependent effective AGN contributors $(\lambda_{\mathrm{Edd}}^{\mathrm{eff}}, L_X^{\mathrm{eff}}, z^{\mathrm{eff}})(E_\nu)$ over $10^3\text{–}10^7\,\mathrm{GeV}$ for Models A′, C′, D′ (showing both smoothed display curves and underlying unsmoothed modes) compared against Wei+2026 Fig. 8 vector benchmarks.

---

## 5. Independent Verification (`verify.py`, Evidence Level L4)

`verify.py` writes `outputs/verification.json` and enforces 10 independent checks:

- **V01 (Bolometric Correction & NGC 1068)**: Exact $k_X$ values at $4\times 10^{43}, 10^{45}, 10^{46}\,\mathrm{erg\,s^{-1}}$, $5.4\%$ discontinuity at $10^{45}$, and NGC 1068 $\lambda_{\mathrm{Edd}} = 0.457094 \pm 10^{-4}$.
- **V02 (Analytic Jacobian vs Finite Difference & Mass-Space Conservation)**: $\mathcal{J} = M_{\mathrm{BH}}/[1.05(M_{\mathrm{BH}}-\Delta M)]$ matches centered finite difference to $<10^{-7}$ and conservative mass-space remap to $<1\%$.
- **V03 (Hybrid $p_{\mathrm{hybrid}}$ Continuity & Unit Normalization)**: Continuous across $\log_{10}\lambda_X = 31.5$ to $<10^{-6}$ and integrates to $1.000 \pm 10^{-3}$ on $[27, \infty)$ across $(M_\star, z)$.
- **V04 (CERPDF Normalization & Ueda+2014 XLF Recovery)**: Marginalized XLF recovers `Ueda+2014` to $<10^{-6}$ relative error and matches Fig. 3(b) vector anchors to $<0.5\%$.
- **V05 (ERDF & Effective $\lambda_{\mathrm{Edd}}$ Benchmarks vs Figs. 2 & 3a)**: Reproduced ERDF matches Fig. 3(a) anchors within $10\%$ across $z=0.3, 2.0, 3.5$; $\lambda_{\mathrm{Edd}}^{\mathrm{eff}}(z=0)$ matches Fig. 2 anchors within $0.10\,\mathrm{dex}$ across $10^{42}\text{–}10^{46}\,\mathrm{erg\,s^{-1}}$.
- **V06 (Cosmological Integrator Exact Redshift-Factor & Equivalence Check)**: Exact agreement ($<10^{-10}$) between $\Phi(E)$ ($L_\varepsilon/\varepsilon$) and $E^2\Phi(E)$ ($S[(1+z)E]/(1+z)^2$) formulations, plus exact analytical match on a power-law source spectrum $S(\varepsilon) \propto \varepsilon^{-\gamma}$ and delta-$z$ shell; verifies restricted $\lambda_{\mathrm{Edd}}$ cut does NOT renormalize $\tilde{\rho}$.
- **V07 (Marginal Weight Closure & Redshift Jacobian)**: Integrating each of $d(E^2\Phi_\nu)/d\log_{10}\lambda_{\mathrm{Edd}}$, $d(E^2\Phi_\nu)/d\log_{10}L_X$, and $d(E^2\Phi_\nu)/d\log_{10}z$ recovers total $E^2\Phi_\nu(E)$ to $<10^{-4}$; redshift marginal matches uniform-$\log_{10}z$ quadrature.
- **V08 (Turbulent Corona Scaling, $R_{\mathrm{S}} = 2 r_g$ & Chang–Cooper Conservation)**: Explicit $\mathcal{R}=3 \Rightarrow 6 r_g$; Chang–Cooper solver guarantees strict positivity ($u \ge 0$), discrete particle conservation to $<10^{-10}$, and analytic free-acceleration slope $\varepsilon_p^2 n_{\varepsilon_p} \propto \varepsilon_p^{3-q}$ within $2\%$.
- **V09 (Diffuse Neutrino Physics & Population Trends vs Figs. 7–8)**: Ordering $E_\nu^2\Phi_\nu(1\,\mathrm{PeV})$ shows Models C′/D′ exceed Model A′ by $>2\times$; diffuse 10–100 TeV flux within factor-of-3 of Wei+2026 Fig. 7 (honest `AMES`-free single-zone neutrino kernel); effective contributors $(\lambda_{\mathrm{Edd}}^{\mathrm{eff}}, L_X^{\mathrm{eff}}, z^{\mathrm{eff}})$ decrease monotonically from $10\,\mathrm{TeV}$ to $1\,\mathrm{PeV}$.
- **V10 (Grid Resolution Convergence)**: Doubling population/energy grid spacing changes smooth integrated ENB/CXB intensities by $<3\%$ away from sharp support boundaries.

---

## 6. Target Method Playbooks

Upon Codex sign-off on Paper 2, distill two living playbooks in `methods/` and register them in `methods/INDEX.md`:
1. `methods/agn_corona_multimessenger.md` — Unified AGN corona multi-messenger playbook covering BOTH Paper 1 (relativistic reconnection + IceCube recovery statistics) and Paper 2 (turbulent stochastic acceleration + Chang–Cooper Fokker–Planck + $r_g/R_{\mathrm{S}}$ and $\lambda_{X,\mathrm{Edd}}/\lambda_{\mathrm{Edd}}$ conventions).
2. `methods/agn_population_cosmological_backgrounds.md` — Joint AGN population synthesis, Jacobian transformations, penalized B-spline smoothing, cosmological background integration, and energy-dependent contributor attribution.
