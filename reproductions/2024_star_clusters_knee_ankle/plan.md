# Reproduction Plan: Bhadra et al. (2024) — Star Clusters Between the Cosmic-Ray Knee and Ankle

- **Target Paper**: Sourav Bhadra, Satyendra Thoudam, Biman B. Nath & Prateek Sharma (2024), *ApJ* 961(2), 215, `arXiv:2312.06992`, `DOI: 10.3847/1538-4357/ad1605`
- **Survey Reference**: `scouting/surveys/2024_star_clusters_knee_ankle.md`
- **Reproduction Folder**: `reproductions/2024_star_clusters_knee_ankle/`
- **Planned Method Card (post-review)**: `methods/thin_disk_cr_transport.md`

---

## 1. Scope & Scientific Decisions

This reproduction targets the core Galactic star-cluster cosmic-ray (CR) acceleration and diffusive-halo transport methodology of Bhadra et al. (2024). Following the Codex deep survey, four published gaps/ambiguities are handled transparently rather than silently tuned:

1. **Off-axis Cylindrical Green's Function Kernel (Eq. 4)**:
   - The printed kernel $J_0[k(r-r')]$ is logarithmically UV-divergent at Earth ($r = 8.5\text{ kpc} \neq 0$) because $k S(k) \to 2 r \nu(r) \approx 46.83570\text{ kpc}^{-1}$ as $k \to \infty$.
   - **Primary production kernel**: exact azimuthally-averaged 2D Hankel kernel $K(k,r,r') = J_0(kr)J_0(kr')$, which converges cleanly in $k$.
   - **Diagnostic branch**: implement the literal printed kernel as an explicit diagnostic mode to reproduce and verify the exact $2r\nu(r)$ divergence quantitatively.
2. **Eight-Species Injection Normalization ($Q_{0,i}$)**:
   - The paper states $Q_0 \propto f$ ($f \simeq 0.05$) and Table 1 fractional abundances $f_i$ (summing to $0.9943669$), without giving an explicit formula mapping $f_i$ and unequal slopes $q_i$ onto $Q_{0,i}$.
   - **Primary baseline (Mode B — per-nucleon number-injection weighting)**: inject species with particle-number fractions proportional to $f_i$ above $p_0$ ($\int_{p_0}^\infty Q_i(p)\,dp \propto f_i$, where $Q_i(p) = Q_{0,i}(A_i p)^{-q_i}\exp[-A_i p/(Z_i p_{\max})]$) and fix the single overall normalization constant so total CR kinetic power across the 8 species satisfies $\sum_i \int_{p_0}^\infty A_i T_n(p) Q_i(p)\,dp = f \langle L_w \rangle$ (using both quoted $\langle L_w \rangle = 4.5\times 10^{37}\text{ erg s}^{-1}$ as nominal and reporting the exact $4.6517\times 10^{37}\text{ erg s}^{-1}$ moment). Pre-plan scaling checks confirm Mode B reproduces the Fig. 3 elemental hierarchy (`p ~ He > C > O > Fe > Ne > Si > Mg`) and relative ratios at $10^4\text{ GeV}$ (`C/p ~ 0.22`, `O/p ~ 0.07`, `Fe/p ~ 0.02`).
   - **Diagnostic comparison (Mode A — direct energy-fraction weighting)**: $\int_{p_0}^\infty A_i T_n(p) Q_i(p)\,dp = f_i f \langle L_w \rangle$, retained as a diagnostic curve to document the $15\text{–}45\times$ heavy-element suppression difference transparently.
3. **Inelastic Nuclear Destruction Cross-Sections ($\sigma_i(p)$)**:
   - Protons: Kelner et al. (2006) Eq. (79) with threshold factor $[1 - (E_{\rm th}/E_p)^4]^2$ for total proton energy $E_p > E_{\rm th} = 1.22\text{ GeV}$ (0 below threshold).
   - Heavier nuclei ($A > 1$): Letaw et al. (1983) Eq. (1)–(2) proton-nucleus inelastic cross-section (the standard prescription used in Thoudam et al. 2016), explicitly noted as a documented reconstruction choice since Bhadra et al. only cite Kelner et al. (2006) for protons.
4. **Honest Status & External Backgrounds**:
   - Because Bhadra et al. omit machine-readable extragalactic (EG-UFA / EG-MPCS) per-species fluxes and full Fig. 4–6 experimental overlays, the reproduction is honestly labeled `status: "partial"` and targets **`evidence_level: "L4"`** (complete analytic limits, conservation checks, numerical convergence, and quantitative comparison against Fig. 2 & Fig. 3).
   - We additionally reconstruct the ordinary Galactic SNR component from Thoudam et al. (2016) Table 1 (uniform disk, $E_{c,p} = 2.5\times 10^6\text{ GeV}$) as a separate diagnostic figure showing the Galactic SNR + Star Cluster synthesis and Galactic $\langle \ln A \rangle(E)$.

---

## 2. Computational Unit Inventory

Checked `astrolab/` (currently only `astrolab/_io.py`), `methods/INDEX.md` (empty), and installed `scipy.special` (`j0`, `j1`, `erf`), `scipy.integrate` (`trapezoid`, `cumulative_trapezoid`, `simpson`, `quad`), and `astropy.constants` / `astropy.units`.

| Computational Unit | Class | Target Module / API | Cost at Paper Scale |
|---|---|---|---|
| Relativistic nuclear kinematics ($p$ per nucleon $\leftrightarrow$ $E_{\rm tot}, T, \rho, \beta$) & differential spectrum Jacobian $N_E = N_p / (A v)$ | **New component** | `astrolab/cr_kinematics.py` | $O(N_p)$, $<1\text{ ms}$ |
| Truncated power-law injection spectrum with rigidity cutoff & luminosity-function power-law moment | **New component** | `astrolab/cr_kinematics.py` | $O(N_p)$, $<1\text{ ms}$ |
| Axisymmetric surface-source Hankel transform $S(k) = \int_0^R r'\nu(r') K(k,r,r')\,dr'$ (`azimuthal_average` & `printed_difference` kernels) | **New component** | `astrolab/cr_transport.py` | $O(N_r N_k) \approx 4\times 10^6$ ops (default), ~0.1 s |
| Thin-disk halo escape operator $2 D k \coth(k H)$ (exact small-$kH$ stability) | **New component** | `astrolab/cr_transport.py` | $O(N_k N_p)$, $<0.05\text{ s}$ |
| Causal weak-shock re-acceleration momentum integrator $\mathcal{B}_k(p)$ via factored cumulative log-grid exponential | **New component** | `astrolab/cr_transport.py` | $O(8 N_k N_p) \approx 1.7\times 10^7$ ops (default), ~1–3 s chunked |
| Multi-species all-particle spectral sum, flux-weighted $\langle\ln A\rangle(E)$, and $X_{\max} \to \ln A$ mapping | **New component** | `astrolab/cr_composition.py` | $O(8 N_E)$, $<1\text{ ms}$ |
| Bessel $J_0, J_1$, error function, numerical integration | **Reuse (upstream)** | `scipy.special`, `scipy.integrate` | Vectorized C/Fortran |
| CLI `--scale` / `--out` output protection | **Reuse (`astrolab`)** | `astrolab._io` | Negligible |
| Bronfman Gaussian OB-association profile, Table 1 parameters, WTS & internal-SNR $E_{\max}$ benchmarks (Eqs. 8–12), Kelner/Letaw $\sigma_i(p)$, Thoudam (2016) SNR baseline, output serialization | **Paper-specific** | `reproductions/2024_star_clusters_knee_ankle/main.py` | ~2–10 s (default), ~15–40 s (paper) |

---

## 3. Target New Components in `astrolab/`

All public functions take explicit SI/cgs/GeV unit conventions documented in docstrings and validate physical boundaries (positive masses/charges/radii/energies, non-negative fluxes, valid kernel names) while keeping inner array math clean `float64`:

1. **`astrolab/cr_kinematics.py`** (`tests/test_cr_kinematics.py`):
   - Constants: `M_PROTON_GEV = 0.93827208816`, `GEV_TO_ERG = 1.602176634e-3`, `C_CGS = 2.99792458e10`, `KPC_TO_CM = 3.085677581491367e21`, `MB_TO_CM2 = 1.0e-27`.
   - `kinetic_energy_per_nucleon(p_gev_c, m_n_gev=M_PROTON_GEV)`
   - `total_energy_nucleus(p_gev_c, mass_number, m_n_gev=M_PROTON_GEV)`
   - `momentum_per_nucleon_from_kinetic(t_n_gev, m_n_gev=M_PROTON_GEV)`
   - `momentum_per_nucleon_from_total_energy(e_tot_gev, mass_number, m_n_gev=M_PROTON_GEV)`
   - `rigidity_gv(p_gev_c, mass_number, charge)` ($\rho = A p c / (Z e)$ in GV)
   - `beta_from_momentum(p_gev_c, m_n_gev=M_PROTON_GEV)`
   - `convert_density_dp_to_de(n_p, p_gev_c, mass_number, m_n_gev=M_PROTON_GEV)` ($N_E = N_p / (A \beta)$ in consistent GeV / GeV/$c$ coordinates)
   - `rigidity_cutoff_power_law(p_gev_c, mass_number, charge, index, p_max_proton_gev_c)` -> $(A p)^{-q} \exp[-A p / (Z p_{\max})]$
   - `power_law_mean(x_min, x_max, alpha)` (analytic $\langle x \rangle$ for $\phi(x) \propto x^{-\alpha}$, handling exact $\alpha = 1, 2$ logarithmic limits cleanly)

2. **`astrolab/cr_transport.py`** (`tests/test_cr_transport.py`):
   - `thin_disk_escape_rate(diffusion_cgs, k_cgs, halo_height_cgs)` -> $2 D k \coth(k H)$ in $\text{cm s}^{-1}$ (exact series expansion when $k H < 10^{-4}$ so $k \to 0$ cleanly returns $2 D / H$).
   - `axisymmetric_source_transform(r_grid, nu_r, k_grid, r_obs, kernel="azimuthal_average")` -> $S(k) = \int r' \nu(r') K(k, r_{\rm obs}, r')\,dr'$ supporting `kernel="azimuthal_average"` ($J_0(k r_{\rm obs}) J_0(k r')$) and `kernel="printed_difference"` ($J_0[k(r_{\rm obs} - r')]$).
   - `reacceleration_source_term(p_grid, q_p, loss_rate_kp, zeta_cgs, reaccel_index)` -> computes $\mathcal{B}_k(p)$ on a log-spaced momentum grid in $O(N_k N_p)$ via log-space / locally-rescaled cumulative exponent $C_k(p) = \zeta s \int_{p_0}^p A_k(u)\,du$ where $A_k(p) = 1 / [p L_k(p)]$ (with consistent units where `zeta_cgs` and `loss_rate_kp` share $\text{cm s}^{-1}$, so $A_k(p) \zeta s\,dp = (\zeta s / L_k(p))\,d\ln p$ is manifestly dimensionless!).
   - `solve_thin_disk_density(r_grid, nu_r, k_grid, r_obs, p_grid, q_p, diffusion_cgs, halo_height_cgs, loss_rate_disk_cgs, zeta_cgs, reaccel_index, kernel="azimuthal_average", k_chunk_size=128)` -> computes steady-state disk density $N(r_{\rm obs}, z=0, p)$ in $\text{cm}^{-3}\,(\text{GeV}/c)^{-1}$ (takes surface density $\nu(r)$ in $\text{kpc}^{-2}$, $r, k, H$ with explicit unit conversion to cgs inside the solver!).

3. **`astrolab/cr_composition.py`** (`tests/test_cr_composition.py`):
   - `combine_all_particle_spectrum(energy_grid, species_intensities)`
   - `mean_log_mass(species_intensities, mass_numbers)` -> $\langle \ln A \rangle(E) = \sum_i I_i \ln A_i / \sum_i I_i$ (validates non-negative intensities and strictly positive total flux)
   - `ln_a_from_xmax(xmax, xmax_p, xmax_fe, a_fe=56.0)` -> Eq. (18)

---

## 4. Scales & Target Outputs

`SCALES` in `reproductions/2024_star_clusters_knee_ankle/main.py`:
- `test`: `n_r=256, n_k=256, n_p=256, k_max_kpc_inv=24.0` (target: < 15 s on CPU, runs cold in `scripts/run_reproductions.py`)
- `default`: `n_r=2048, n_k=1024, n_p=768, k_max_kpc_inv=48.0` (target: < 30 s on CPU; generates all figures in `outputs/` and `outputs/results.npz` + `outputs/summary.json`)
- `paper`: `n_r=4096, n_k=2048, n_p=1536, k_max_kpc_inv=96.0` (refinement scale verifying < 1% convergence)

Target outputs declared in `meta.yaml`:
1. `outputs/fig2_cluster_distribution.png` — **Figure 2 (bottom)**: Galactocentric OB-association surface density $\nu(r)/\Sigma_0$ ($0$–$15\text{ kpc}$, $0$–$1.05$), marking peak at $4.675\text{ kpc}$ and Earth at $8.5\text{ kpc}$.
2. `outputs/fig3_cluster_spectrum.png` — **Figure 3**: Star-cluster $E^3 I(E)$ ($\mathrm{GeV^2\,cm^{-2}\,sr^{-1}\,s^{-1}}$) over $E \in [1, 3\times 10^{11}]\text{ GeV}$, $E^3 I \in [0.02, 10^3]$, showing thick maroon total + all 8 elemental curves styled after the published figure.
3. `outputs/fig_diagnostics.png` — **Diagnostic Supplement** (separate file from paper figures):
   - Panel (a): Eq. (4) off-axis kernel convergence diagnostic ($k S(k)$ for printed $J_0[k(r-r')]$ approaching $2r\nu(r) = 46.83570\text{ kpc}^{-1}$ vs. decaying exact $J_0(kr)J_0(kr')$).
   - Panel (b): Galactic two-component synthesis (Thoudam et al. 2016 SNR + Star Clusters) and Galactic $\langle \ln A \rangle(E)$.
   - Panel (c): Species-weighting sensitivity (Mode B per-nucleon number weighting vs. Mode A direct energy weighting).
4. `outputs/results.npz` & `outputs/summary.json` — compact numerical results for `verify.py` and future reruns.

---

## 5. Independent Verification (`verify.py`)

`verify.py` runs on CPU in < 30 s (accepting `--out DIR`) and asserts all 7 independent hooks:
1. **Analytic cluster census**: closed-form `erf` integral gives $N_c = 2191.48$ agreeing with quadrature to $<10^{-5}$; peak at $4.675\text{ kpc}$, $dN_c/dr$ peak at $5.4941\text{ kpc}$, $\nu(8.5)/\Sigma_0 = 0.196789$.
2. **Power budget & linearity**: exact luminosity moment $4.651687\times 10^{37}\text{ erg s}^{-1}$ vs quoted $4.5\times 10^{37}\text{ erg s}^{-1}$; pre-propagation $\sum_i \int A_i T_n Q_i\,dp = f\langle L_w\rangle$ to $<10^{-4}$; doubling $f$ doubles propagated flux to $<10^{-12}$.
3. **Shock $E_{\max}$ & rigidity cutoff limits**: Eqs. (9)–(12) numerical benchmarks ($B_c = 315.25\,\mu\text{G}$, WTS $5.84\text{ PeV}$, internal SNR $4.31\text{–}8.08\text{ PeV}$ for $R_{\rm WTS}/R_c = 5\text{–}30$); $Q_i(Ap)/Q_{i,\rm uncut} = e^{-1}$ at $Ap = Z p_{\max}$.
4. **Spatial response & UV divergence**: uniform disk $\int_0^R r' J_0(kr')\,dr' = R J_1(kR)/k$ to $<10^{-4}$; infinite uniform sheet limit $N(0) = Q_{\rm area} H / (2 D)$ to $<10^{-3}$; printed difference kernel $k S(k) \to 2 r \nu(r) = 46.83570\text{ kpc}^{-1}$ at high $k$ while azimuthally-averaged kernel decays $<10^{-3}$.
5. **Re-acceleration & loss limits**: $\zeta = 0$ reproduces exact loss-only mode; cumulative log-grid integrator matches direct nested quadrature on a trial spectrum to $<10^{-3}$.
6. **High-energy spectral slope & composition bounds**: in the diffusion-dominated sub-cutoff window ($10^4\text{–}10^5\text{ GeV}$), proton slope approaches $-(q_p + \delta) = -2.58$; $\langle \ln A \rangle \in [0, \ln 56]$ everywhere; Eq. (18) endpoints exact.
7. **Resolution & cutoff convergence**: refining $(N_r, N_k, N_p)$ and doubling $k_{\max}$ changes well-resolved $10^7\text{–}10^9\text{ GeV}$ fluxes by $<1\%$ and $\langle \ln A \rangle$ by $<0.02$.
