# Reproduction Plan — Kantzas & Calore (2024)

- **Paper**: Dimitrios Kantzas & Francesca Calore (2024), *"Quiescent black hole X-ray binaries as multi-messenger sources"*, *Astronomy & Astrophysics* **690**, A87 (`DOI: 10.1051/0004-6361/202450122`, `arXiv:2406.11981`).
- **Slug**: `2024_quiescent_bhxb_multimessenger`
- **Target Evidence Level**: **L4 Physical Admissibility** (for all independently computed population normalizations, relativistic beaming/selection transforms, multi-band cumulative observables, and Galactic CR transport bounds), paired with **L2 Implementation Comparison** against lossless vector-extracted published curves in `reference/*.csv`.

## 1. Scope and Scientific Boundaries

### A. Reproduced Independently (L4 — Cold Run)
1. **Appendix B 3D Galactic Population Normalizations & Sampling**:
   - Exact analytic and finite-volume (`R <= 12 kpc, |z| <= 4 kpc` and `R <= 20 kpc, |z| <= 2 kpc`) normalizations for all four spatial models: Lorimer disc (Eq. B.3–B.4), Galactic Centre Gaussian (Eq. B.5), spherical Gaussian bulge (Eq. B.6–B.7), and Cao-style triaxial boxy bulge $K_0(r_s)$ (Eq. B.8).
   - Explicit preservation of `printed` (literal Appendix B equations), `quoted` (paper numbers $N_{0,c}=98040$, $N_{0,\mathrm{BB}}=7420$), and `normalized` (exact physical 3D integrals) branches so every discrepancy is transparently quantified rather than silently hidden.
   - Exact rejection-free Gamma/Laplace disc sampling, exact inverse-CDF + angular boxy-bulge $K_0(r_s)$ sampling, Galactocentric-to-heliocentric $(l, b, d)$ coordinate transformation, and empirical multi-modal BH mass sampling matched to the Olejak et al. (2019/2020) disc/bulge mass range.
2. **A0620-00 Quiescent Jet Energetics Audit & Semi-Analytic Broadband SED Surrogate**:
   - Independent computation of $r_g$, $L_{\mathrm{Edd}}$, $P_{\mathrm{jet}}$, thermal base $\Theta_e$, and energy-closure ratios $(P_p + P_e)/P_{\mathrm{jet}}$ for Table 1 and Table 2 (`BHJet` and `MLJet`), reusing `astrolab.jet_thermodynamics`.
   - Semi-analytic quiescent jet broadband SED surrogate (optically thick-to-thin Blandford-Königl / broken-synchrotron leptonic jet + thermal jet-base synchrotron + pair-scaled SSC/IC + optically thin $pp \to \pi^0 \to 2\gamma$ via `astrolab.hadronic_pp` & `astrolab.hadronic_radiation` + approximate charged-pion neutrino counterpart) driven purely by Table 1 & Table 2 parameters (zero reads of `reference/`), quantitatively compared in `verify.py` and `figures.py` against the vector-extracted Fig. 2 `BHJet` and `MLJet` curves.
3. **Galactic Multi-Messenger Population Synthesis & Survey Selection**:
   - Parameterized single-source rescaling $S(\nu) = (d_{\mathrm{ref}}/d)^2 (M/M_{\mathrm{ref}})^a (\delta/\delta_{\mathrm{ref}})^k S_{\mathrm{ref}}(\nu/[(\delta/\delta_{\mathrm{ref}})(M/M_{\mathrm{ref}})^b])$ with approaching + receding two-sided jets (`astrolab.jet_synchrotron.doppler_factor`), cleanly distinguishing `continuous` ($k=3$) vs `moving_blob` ($k=4$) beaming.
   - Cumulative ROI-integrated fluxes across NuSTAR ($1^\circ \le |l|,|b| \le 3^\circ$), INTEGRAL/SPI ($|l|,|b| \le 47.5^\circ$), Fermi-LAT (centre $|l|\le 80^\circ,|b|\le 8^\circ$ plus intermediate, ridge, off-plane), H.E.S.S. ($|l|\le 1^\circ,|b|\le 5^\circ$), HAWC ($43^\circ\le l\le 73^\circ$, $|b|\le 2^\circ$ and $|b|\le 4^\circ$, compared directly against the exact analytic Nayerhoda et al. 2021 power laws), LHAASO (inner $15^\circ\le l\le 125^\circ$, outer $125^\circ\le l\le 235^\circ$, $|b|\le 5^\circ$), CTAO ($|l|\le 60^\circ,|b|\le 3^\circ$), 1.28 GHz radio $\log N$–$\log S$, and Galactic diffuse neutrinos (compared to IceCube $\pi^0$, $\mathrm{KRA}_\gamma^5$, $\mathrm{KRA}_\gamma^{50}$).
   - **Paired Orientation-Prior Systematics**: identical positions and BH masses evaluated under both the paper's uniform viewing angle $\theta \sim U(1^\circ, 90^\circ)$ and the physically isotropic prior $\cos\theta \sim U(0, 1)$ across multiple realizations (`test`: 10, `default`: 50, `paper`: 250) and 13 sky masks (12 survey ROIs plus full sky) to quantify exact small-angle over-weighting ($4.1143\times$ for $\theta < 17^\circ$), Doppler moment inflation, and CTAO/INTEGRAL detectability bias.
4. **Independent Galactic Cosmic-Ray Injection & Thin-Disc Transport Benchmark**:
   - Exact energy-weighted proton injection normalization $Q_0(p) = \langle f_{\mathrm{esc}} \rangle P_p / \int E f(E,p)\,dE$ (quantifying the missing factor of $E$ in Eq. B.12).
   - Independent steady-state axisymmetric Galactic proton propagation via `astrolab.cr_transport.solve_thin_disk_density` + leaky-box benchmark across Table 2 `BHJet`, Table 2 `MLJet`, and Appendix B parameters, scanning $f_{\mathrm{esc}} \in [10^{-10}, 1]$ to independently test the paper's $\lesssim 10^{-10}$ proton CR claim.

### B. Not Reproduced (Explicitly Out of Scope)
- `ISIS` detector-space forward-folding X-ray spectral fits and raw `EMCEE` posterior chains for A0620-00.
- Full proprietary hadronic `BHJet` / `MLJet` C++ multi-zone solver (and unpublished exact per-source SED rescaling table used by the authors).
- Raw `Olejak et al. (2019/2020)` binary population synthesis tables and full 3D `DRAGON2` secondary-electron propagation with spatially varying interstellar gas/ISRF templates.
- Full instrument response function (IRF) detection likelihoods for CTAO and INTEGRAL/SPI.

## 2. Reusable Toolkit Decomposition

Three orthogonal, domain-general toolkit modules will be added to `astrolab/` (zero paper constants hardcoded):

1. `astrolab/galactic_population.py`:
   - `lorimer_disk_density`, `lorimer_disk_volume`, `sample_lorimer_disk`
   - `gc_gaussian_volume_cylindrical`, `spherical_gaussian_volume`
   - `boxy_radius`, `boxy_k0_density`, `boxy_k0_volume_exact`, `boxy_k0_volume_cylindrical`, `sample_boxy_k0`
   - `galactocentric_to_galactic` (Galactocentric Cartesian $(x,y,z)$ $\to$ heliocentric $(l,b,d)$ with wrap convention choice)
2. `astrolab/relativistic_spectra.py`:
   - `sample_inclination_angle` (`"isotropic"` vs `"uniform"`)
   - `small_angle_probability`, `doppler_moment_analytic`
   - `transform_log_sed` (strict log-log frequency-shift & amplitude-scaling operator with explicit `bounds` handling)
   - `boost_two_sided_jet_sed` (approaching + receding Doppler-boosted $\nu F_\nu$ using `astrolab.jet_synchrotron.doppler_factor`, explicitly distinguishing `"continuous"` $\delta^3$ vs `"moving_blob"` $\delta^4$)
3. `astrolab/survey_selection.py`:
   - `rectangular_sky_mask` (supports wrapped Galactic longitudes in $[-180^\circ, 180^\circ]$ and $[0^\circ, 360^\circ)$)
   - `rectangular_solid_angle_sr` ($\Delta\Omega = \Delta l\,(\sin b_{\max} - \sin b_{\min})$)
   - `flux_to_intensity`, `intensity_to_flux`
   - `accumulate_region_spectra` (memory-safe chunked spectral accumulation over arbitrary ROI masks)
   - `sensitivity_crossing_ratio`, `cumulative_source_counts`

Existing `astrolab` modules reused directly: `jet_thermodynamics`, `jet_synchrotron`, `hadronic_pp`, `hadronic_radiation`, `cr_kinematics`, `cr_transport`.

## 3. Reference Benchmarks (`reference/`)

Pure CSV files extracted losslessly from the native Matplotlib vector PDFs in arXiv `2406.11981` and published tables in `source.tex` (all vector component sums verified to `total / (Lorimer + BoxyBulge) = 1.00000`):
- `fig2_a0620_bhjet_sed.csv`, `fig2_a0620_mljet_sed.csv`
- `fig5_nustar_curves.csv`, `fig6_integral_curves.csv`, `fig7_fermi_centre_curves.csv`, `fig8_tev_curves.csv`
- `fig6_fig8_sensitivities.csv`, `observed_diffuse_data.csv`, `published_benchmarks.csv`

## 4. Planned Figures (`figures.py`)

1. `fig1_galactic_population_normalizations.png` (2×3): Lorimer radial PDF & MC sampling, Boxy Bulge projected $(x,z)$ density, Galactic sky distribution, heliocentric distance histograms, Appendix B `printed` vs `quoted` vs `normalized` ratios, and finite-boundary volume convergence.
2. `fig2_a0620_jet_energetics_sed.png` (2×2): Semi-analytic BHJet & MLJet broadband SED surrogates vs vector-extracted published Fig. 2 curves (with radio-to-X-ray & sensitivity overlays), hadronic $pp \to \pi^0 \to 2\gamma$ + $\nu$ comparison, and Table 1 vs Table 2 jet power closure audit (`13.76x` BHJet, `2.58x` MLJet).
3. `fig3_multimessenger_diffuse_emission.png` (2×3): NuSTAR (keV), INTEGRAL/SPI (hard X-ray/MeV), Fermi-LAT (GeV), H.E.S.S./HAWC/LHAASO (TeV), IceCube Galactic diffuse neutrinos (all-flavour `3x` per-flavour conversion), and broadband fractional contribution summary across all bands (surrogate envelope vs lossless vector-extracted published curves and observations).
4. `fig4_detectability_orientation_cr_budget.png` (2×2): Radio 1.28 GHz cumulative $\log N$–$\log S$, paired orientation-prior systematics (uniform $\theta$ vs isotropic $\cos\theta$ Doppler moments & CTAO/INTEGRAL detection counts across realizations), $(d, \theta)$ CTAO detectability plane, and independent thin-disc Galactic proton CR fraction vs $f_{\mathrm{esc}}$ against the $10^{-10}$ reference level.

## 5. Verification Criteria (`verify.py`, V01–V10)

All numeric arrays in `results.npz` first pass a universal `np.isfinite` gate before V01–V10:
- **V01**: Lorimer disc analytic vs adaptive quadrature volume (`rel_err < 1e-8`) and exact factor-of-2 recovery of Eq. (B.4).
- **V02**: GC Gaussian one-sided convention recovery of quoted `98040` (`rel_err < 1e-5`) and spherical bulge exact $(2\pi)^{3/2} r_b^3$ vs Eq. (B.7) `4.5135x` discrepancy (`rel_err < 1e-8`).
- **V03**: Boxy bulge closed-form $\frac{3\pi^2}{4}\mathrm{B}(\tfrac{1}{4},\tfrac{3}{2})x_0 y_0 z_0$ vs independent numerical quadrature (`rel_err < 1e-7`), finite-volume convergence, and explicit 3.4%–3.7% offset vs quoted `7420`.
- **V04**: Population sampling marginals, angular uniformity, and exact Galactocentric-to-heliocentric coordinate identities (`coord_err = 0.0`, KS tests on disc $R, z, \phi$ and boxy-bulge $r_s$).
- **V05**: Semi-analytic BHJet & MLJet A0620-00 SED surrogates vs vector-extracted Fig. 2 curves (`10 keV`, `10 GeV`), `0.5x/2x` radiative-efficiency sensitivity scan, and approximate neutrino scaling closure (`two-sided` beaming identities tested directly in `tests/test_relativistic_spectra.py`).
- **V06**: A0620-00 Table 1/Table 2 energetics closure ($r_g, L_{\mathrm{Edd}}, P_{\mathrm{jet}}$ exact to `< 1e-6`, explicit audit ratios `13.76` and `2.58`).
- **V07**: Multi-band ROI positivity, upper/lower ordering & additive closure across all 13 sky masks (both BHJet and MLJet, uniform and isotropic), exact HAWC analytic 7 TeV pivot recovery (`< 1e-6`), and all-vertex vector PDF `total = Lorimer + BoxyBulge` closure (`< 2e-3`).
- **V08**: Orientation-prior systematics (exact $P_{\mathrm{uni}}(<17^\circ)/P_{\mathrm{iso}}(<17^\circ) = 4.1143$ to `< 1e-8`, analytic $\Gamma=3$ Doppler moment ratios to `< 1e-6`), IceCube (2023) Table 1 all-flavour (`3x` per-flavour) 100 TeV template verification, and isotropic neutrino additive closure (`< 1e-12`).
- **V09**: Radio $\log N$–$\log S$ non-increasing monotonicity and $10\,\mu\mathrm{Jy}$ consistency, piecewise SPI/CTAO sensitivity accuracy vs Fig. 6/8 (`< 15%`), non-negative paired SPI & CTAO detection counts (positive isotropic suppression at `default` scale), pooled CTAO distance/angle integrity, and full `summary.json` finiteness & exact cross-check against `results.npz`.
- **V10**: Independent Galactic CR power quadrature ($\int T\,q(p)\,dp = P_p$ to `< 1e-10`), exact Eq. (B.12) missing-$E$ factor (`10.49 GeV`), independent `J_thin / J_obs` and escape-fraction curve checks across all three models (`bhjet`, `mljet`, `appb`), independent `f_esc = 1e-4` solver linearity (`< 1e-10`), and thin-disc vs local 1D slab agreement (`0.8–1.35`).
