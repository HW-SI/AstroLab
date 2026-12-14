# Reproduction Plan: H.E.S.S. Collaboration (2024) — Relativistic Electron Acceleration and Transport in the Jets of SS 433

- **Target Paper**: H.E.S.S. Collaboration (F. Aharonian et al., lead Laura Olivera-Nieto), *Science* 383(6681), 402–406 (2024), `arXiv:2401.16019`, `DOI: 10.1126/science.adi2048`
- **Survey Reference**: `scouting/surveys/2024_ss433_jet_electron_transport.md`
- **Reproduction Folder**: `reproductions/2024_ss433_jet_electron_transport/`
- **Planned Method Card (post-review)**: `methods/leptonic_1d_jet_transport.md`

---

## 1. Scope & Scientific Decisions

This reproduction distills and independently verifies the core leptonic radiation and 1D finite-age advection–diffusion–cooling jet transport methodology of H.E.S.S. Collaboration (2024) under AstroLab's Apache-2.0 license. No code, pickles, or precomputed curves from the GPL-3.0 companion repository (`LauraOlivera/particle-transport-1D`) are imported or copied.

Following the Codex deep survey and direct inspection of the TeX source and figure PDFs (`FigS9.pdf`, `FigS10.pdf`, `FigS13.pdf`, `FigS14.pdf`, `Figure4.pdf`), five modeling boundaries are specified transparently:

1. **Deterministic Conservative PDE vs. Paper's Finite-Age Monte Carlo**:
    - The paper advances discrete electron packets over $T = 10^4\,\mathrm{yr}$ with local drift $v(z)$, isotropic Gaussian step $\sqrt{2D(E)\Delta t}$, and continuous radiative cooling $b(E) = b_{\rm syn}(E,B) + b_{\rm IC}(E)$.
    - We solve the exact continuum Fokker–Planck conservation law for line density $N(E,z,t) = d^2N_e / (dz\,dE)$ ($\mathrm{cm^{-1}\,erg^{-1}}$),

        $$
        \partial_t N + \partial_z(v(z)N - D(E)\partial_z N) + \partial_E(-b(E)N) = q(E)\,\delta_{\rm D}(z)\,\mathbf{1}_{(0,T)}(t)
        $$

        using **Strang operator splitting**:
        - Spatial advection–diffusion step: implicit backward-Euler finite-volume discretization with **Scharfetter–Gummel (exponentially fitted)** face fluxes $J_{j+1/2} = (D/\Delta z)[B(-\mathrm{Pe}_{j+1/2})N_j - B(+\mathrm{Pe}_{j+1/2})N_{j+1}]$, pre-factorized once per run with `scipy.sparse.linalg.splu`. This yields an unconditional M-matrix for all Péclet numbers $\mathrm{Pe} = v\Delta z/D$ (centered 2nd-order for $\mathrm{Pe}\ll 1$, monotone upwind for $\mathrm{Pe}\gg 1$, strictly non-negative, zero spurious oscillation, exact boundary escape flux accounting).
        - Energy cooling step: **exact conservative semi-Lagrangian characteristic remap** using the precomputed cooling-time coordinate $\tau(E) = \int_E^{E_{\rm top}} dE'/b(E')$, mapping each log-energy cell $[E_{i-1/2}, E_{i+1/2}]$ exactly along $\tau \mapsto \tau + \Delta t$ via a precomputed non-negative sparse column-stochastic matrix $\mathbf{R}(\Delta t)$. This handles arbitrarily stiff cooling ($C_E = b\Delta t/(E\Delta\ln E) > 1$ at multi-PeV energies) with exact particle conservation and tracks low-energy cooling outflow below $E_{\min}$ explicitly.
    - Open distant spatial boundaries at $z \in [-z_{\rm up}, +z_{\rm down}]$ allow upstream diffusion past $z=0$ (matching the paper's unrestricted two-sided steps) while tracking upstream and downstream escape separately.

2. **Ambient Galactic Radiation Field (Fig. S9 Approximation)**:
   - The exact Popescu et al. (2017) numerical table is external to the TeX and distributed on the H.E.S.S. auxiliary page without an explicit redistribution license.
   - To keep the reproduction 100% self-contained, transparent, and Apache-2.0 clean, we model the SS 433 ambient radiation field with a **4-component thermal/greybody Galactic ISRF** calibrated directly to the four physical spectral bumps visible in `FigS9.pdf` (total $U_{\rm rad} \simeq 2.18\,\mathrm{eV\,cm^{-3}}$):
     - **CMB**: $T = 2.725\,\mathrm{K}$, exact Planck $U = a_R T^4 \simeq 0.260\,\mathrm{eV\,cm^{-3}}$ ($\epsilon^2 n$ peak $\simeq 3.0\times 10^{-13}\,\mathrm{erg\,cm^{-3}}$ at $1.5\times 10^{-15}\,\mathrm{erg}$).
     - **Cold Galactic FIR dust**: $T = 34\,\mathrm{K}$, $U = 0.65\,\mathrm{eV\,cm^{-3}}$ ($\epsilon^2 n$ peak $\simeq 7.5\times 10^{-13}\,\mathrm{erg\,cm^{-3}}$ at $1.8\times 10^{-14}\,\mathrm{erg}$).
     - **Warm MIR/PAH dust**: $T = 350\,\mathrm{K}$, $U = 0.12\,\mathrm{eV\,cm^{-3}}$ ($\epsilon^2 n$ peak $\simeq 1.4\times 10^{-13}\,\mathrm{erg\,cm^{-3}}$ near $2\times 10^{-13}\,\mathrm{erg}$).
     - **Galactic NIR/Optical starlight**: $T = 3300\,\mathrm{K}$, $U = 1.15\,\mathrm{eV\,cm^{-3}}$ ($\epsilon^2 n$ peak $\simeq 1.3\times 10^{-12}\,\mathrm{erg\,cm^{-3}}$ at $1.8\times 10^{-12}\,\mathrm{erg}$).
   - For the east/west spatial gradient shown in Fig. S9B, the non-CMB Galactic components scale by $0.94$ (east) and $1.06$ (west) relative to central SS 433, keeping CMB identical ($1.00$). This reproduces the Fig. S13 Thomson ratio $t_{\rm IC}/t_{\rm syn} = U_B/U_{\rm rad} \simeq 4.5$ at $B = 19.5\,\mu\mathrm{G}$ and the KN turnover near $200\text{–}300\,\mathrm{TeV}$ transparently.

3. **Jet Velocity Profile $\Lambda(z)$ (Fig. S14 Approximation + Exact Constant-Speed Benchmark)**:
   - Because the raw X-ray width arrays are external, we evaluate **three flow configurations** on equal footing:
     1. **Decelerating baseline (analytic smooth approximation to Fig. S14)**: $v(z) = v_0 \Lambda(z)$ with $\Lambda(z) = \Lambda_\infty + (1 - \Lambda_\infty) / [1 + (z / z_0)^p]$ for $z \ge 0$ and $\Lambda(z) = 1$ for $z < 0$ (matching the companion's endpoint clamp upstream of injection), using Table S5 + fixed-SED fit $v_0 = 0.083c$, $D_{100} = 2.3\times 10^{28}\,\mathrm{cm^2\,s^{-1}}$ with side-specific smooth S14 parameters:
        - East (base offset $s_{b,\rm E} = 26.4\,\mathrm{pc} \simeq 0.275^\circ$): $\Lambda_{\infty,\rm E} = 0.115$, $z_{0,\rm E} = 17.5\,\mathrm{pc}$ ($0.182^\circ$), $p_{\rm E} = 2.6$.
        - West (base offset $s_{b,\rm W} = 23.6\,\mathrm{pc} \simeq 0.246^\circ$): $\Lambda_{\infty,\rm W} = 0.045$, $z_{0,\rm W} = 12.2\,\mathrm{pc}$ ($0.127^\circ$), $p_{\rm W} = 2.5$.
        Incompressible continuity $A(z) v(z) = \mathrm{const}$ gives $\nabla\cdot\mathbf{v} = 0$ (zero adiabatic loss).
     2. **Constant-speed, constant-area published benchmark** (zero external geometry table needed): $\Lambda(z) \equiv 1$, $v_0 = 0.061c$, $D_{100} = 4.7\times 10^{27}\,\mathrm{cm^2\,s^{-1}}$.
     3. **Pure-diffusion null hypothesis**: $v_0 = 0$, $D_{100} = 2.3\times 10^{28}\,\mathrm{cm^2\,s^{-1}}$ (demonstrates why symmetric diffusion around the base cannot reproduce the downstream peak shifts!).

4. **Shared Electron Injection Parameters & Cut-off Convention**:
   - Table S5 gives $\Gamma_e = 2$, $\alpha = 1.287\times 10^{-3}$ ($L_e = \alpha L_{\rm jet} = 1.287\times 10^{36}\,\mathrm{erg\,s^{-1}}$ per jet above $E_{\min} = 10\,\mathrm{MeV}$), $B_{\rm E} = 19.5\,\mu\mathrm{G}$, $B_{\rm W} = 21.1\,\mu\mathrm{G}$, $T = 10^4\,\mathrm{yr}$, and $E_{\rm cut} > 200\,\mathrm{TeV}$ ($68\%$ lower limit).
   - Following the companion forward-model example documented in the survey, we adopt $E_{\rm cut} = 630.957\,\mathrm{TeV}$ ($10^{2.8}\,\mathrm{TeV}$) as the nominal forward choice, and explicitly verify sensitivity at $E_{\rm cut} = 200\,\mathrm{TeV}$ in diagnostics/summary.
   - Energy bands: Low `0.8–2.5 TeV`, Mid `2.5–10 TeV`, High `10–100 TeV`, with the survey-documented Gaussian PSF $\sigma$ widths `(0.05051, 0.04927, 0.064235) deg` (East) and `(0.05064, 0.04881, 0.067575) deg` (West), integrated over exact $0.14^\circ$ extraction bins using `scipy.special.ndtr`.

5. **Honest Status & Evidence Level**:
   - Because the exact Popescu (2017) radiation-field table, raw X-ray width arrays, and H.E.S.S. event/likelihood products are external (not bundled), the reproduction is honestly labeled `status: "partial"` and targets **`evidence_level: "L4"`** (exact analytic limits, radiative closure, strict number/energy ledger conservation, grid/step convergence, and quantitative comparison against Table S2/S4/S5 and Figs. S13, S10, and 4).

---

## 2. Computational Unit Inventory

Inspected all existing modules in `astrolab/` (`cr_kinematics.py`, `cr_transport.py`, `cr_composition.py`, `_io.py`), `methods/INDEX.md`, and upstream packages (`scipy.special.kve`, `scipy.special.ndtr`, `scipy.special.exp1`, `scipy.sparse.diags`, `scipy.sparse.linalg.splu`, `scipy.integrate.quad`, `scipy.integrate.trapezoid`, `scipy.integrate.cumulative_trapezoid`, `astropy.constants`).

| Computational Unit | Class | Target Module / API | Cost at Paper Scale |
|---|---|---|---|
| Blackbody / diluted greybody & composite thermal seed photon field $n(\epsilon)$ | **New component** | `astrolab/leptonic_radiation.py` | $O(N_\epsilon)$, $<1\,\mathrm{ms}$ |
| Isotropic pitch-angle synchrotron loss rate $b_{\rm syn}(E,B)$ & exact Crusius–Schlickeiser emissivity kernel $R_{\rm syn}(k,E)$ via `scipy.special.kve` | **New component** | `astrolab/leptonic_radiation.py` | $O(N_k N_E)$, $\sim 5\,\mathrm{ms}$ |
| Blumenthal–Gould (1970) Klein–Nishina IC photon kernel $R_{\rm IC}(k,E)$ & $q$-quadrature net loss rate $b_{\rm IC}(E)$ for arbitrary $n(\epsilon)$ | **New component** | `astrolab/leptonic_radiation.py` | $O(N_k N_E N_\epsilon)$, $\sim 0.2\,\mathrm{s}$ |
| Power-law exponential-cutoff injection normalization $q(E)$ & exact finite-age one-zone cooled electron spectrum $N_{\rm tot}(E,T)$ | **New component** | `astrolab/leptonic_radiation.py` | $O(N_E)$, $<2\,\mathrm{ms}$ |
| Scharfetter–Gummel implicit 1D advection–diffusion spatial operator + exact characteristic conservative energy remap + Strang-split finite-age PDE solver with number/energy ledgers | **New component** | `astrolab/transport_1d.py` | $O(N_t N_E N_z)$ via pre-factorized `splu`: $\sim 7\,\mathrm{s}$/jet at `800×256×2500` |
| Flux-conserving 1D Gaussian PSF convolution & exact bin-integrated profile (`ndtr`) + spatial moments (mean, std, mode, downstream $1/e$ scale) | **New component** | `astrolab/transport_1d.py` | $O(N_{\rm bin} N_z)$, $<5\,\mathrm{ms}$ |
| Exponentially scaled Bessel `kve`, Gaussian CDF `ndtr`, sparse LU `splu`, quadrature | **Reuse (upstream)** | `scipy.special`, `scipy.sparse.linalg`, `scipy.integrate` | Vectorized C/Fortran |
| CLI `--scale` / `--out` output protection | **Reuse (`astrolab`)** | `astrolab._io` | Negligible |
| SS 433 4-component ISRF approximation, analytic S14 $\Lambda(z)$ profiles, Table S2/S4/S5 benchmarks, DSA shock timescale $t_{\rm acc}$ & Hillas bound, East+West signed sky projection, scale-separation diagnostic $2D/(t_{\rm cool}v^2)$, output serialization | **Paper-specific** | `reproductions/2024_ss433_jet_electron_transport/main.py` | $\sim 12\text{–}20\,\mathrm{s}$ (`default`), $<5\,\mathrm{s}$ (`test`) |

*Component extraction justification*: Both `astrolab/leptonic_radiation.py` and `astrolab/transport_1d.py` are small, clean, domain-general astrophysics primitives (standard cgs radiative kernels and conservative 1D Fokker–Planck advection–diffusion–cooling transport + PSF projection) with zero SS 433-specific constants and comprehensive independent unit tests (`tests/test_leptonic_radiation.py`, `tests/test_transport_1d.py`). They transfer directly to relativistic jets, PWNe, SNRs, blazars, and future AstroLab papers (including Paper #4 on XRB jets).

---

## 3. Target New Components in `astrolab/`

All public functions use **strict Gaussian cgs units** (`erg`, `cm`, `s`, `G`, `K`) with total ultrarelativistic electron energy $E = \gamma m_e c^2$ (`erg`), explicitly validate physical boundaries (positive energies, non-negative fields/densities, valid monotone grids), and keep inner numerical cores clean `float64`:

1. **`astrolab/leptonic_radiation.py`** (`tests/test_leptonic_radiation.py`):
   - Physical constants: `C_CGS`, `M_E_ERG`, `E_CHARGE_ESU`, `H_PLANCK_ERG_S`, `K_B_ERG_K`, `SIGMA_T_CM2`, `A_RAD_CGS`, `EV_TO_ERG`, `KEV_TO_ERG`, `MEV_TO_ERG`, `GEV_TO_ERG`, `TEV_TO_ERG`, `PC_TO_CM`, `YR_TO_S`.
   - `blackbody_photon_density(photon_energy_erg, temperature_k, energy_density_erg_cm3=None)` -> $n(\epsilon)$ in $\mathrm{cm^{-3}\,erg^{-1}}$. Overflow-safe at large $\epsilon/(k_B T)$.
   - `composite_thermal_field(photon_energy_erg, components)` -> sums `[(T_K, U_erg_cm3_or_None), ...]` into total $n(\epsilon)$ ($\mathrm{cm^{-3}\,erg^{-1}}$).
   - `synchrotron_loss_rate(electron_energy_erg, b_gauss)` -> $b_{\rm syn}(E,B) = \frac{4}{3}\sigma_T c (B^2/8\pi) \gamma^2 \beta^2$ ($\mathrm{erg\,s^{-1}}$).
   - `synchrotron_isotropic_g(x)` -> exact Crusius & Schlickeiser (1986) pitch-angle average $G_{\rm iso}(x) = \frac{x^2}{2} e^{-x}[e^{x/2}K_{4/3}(x/2)\,e^{x/2}K_{1/3}(x/2) - \frac{3}{5}\frac{x}{2}((e^{x/2}K_{4/3})^2 - (e^{x/2}K_{1/3})^2)]$ using `scipy.special.kve`, returning `0.0` cleanly for $x > 650$.
   - `synchrotron_kernel_isotropic(photon_energy_erg, electron_energy_erg, b_gauss)` -> $R_{\rm syn}(k, E) = \frac{\sqrt{3} e^3 B}{m_e c^2 h k} G_{\rm iso}(k / k_{c,\max})$ in $\mathrm{s^{-1}\,erg^{-1}}$ per electron, shape `(N_k, N_E)`, where $k_{c,\max} = h\nu_{c,\max} = \frac{3 e h B}{4\pi m_e c}\gamma^2$.
   - `ic_photon_kernel(photon_energy_erg, electron_energy_erg, seed_energy_erg, seed_density_cgs)` -> Blumenthal & Gould (1970) KN photon rate $R_{\rm IC}(k, E)$ in $\mathrm{s^{-1}\,erg^{-1}}$ per electron, shape `(N_k, N_E)`. Integrates over seed $\ln\epsilon$ with exact support mask $k < E$ and $1/(4\gamma^2) \le q \le 1$.
   - `ic_loss_rate(electron_energy_erg, seed_energy_erg, seed_density_cgs, n_q=64)` -> exact KN net electron energy loss $b_{\rm IC}(E) = \iint (k-\epsilon) H(k,\epsilon,E)\,dk\,d\epsilon$ ($\mathrm{erg\,s^{-1}}$) computed via Gauss–Legendre quadrature in $q \in [q_{\min}, 1]$ and trapezoidal integration in $\ln\epsilon$.
   - `cutoff_power_law_injection(energy_erg, index, e_cut_erg, total_power_erg_s, e_min_erg)` -> $q(E) = K E^{-\Gamma}\exp(-E/E_{\rm cut})$ ($\mathrm{s^{-1}\,erg^{-1}}$) for $E \ge E_{\min}$ normalized so $\int_{E_{\min}}^\infty E q(E)\,dE = L_e$.
   - `finite_age_one_zone_spectrum(energy_erg, q_erg_s, loss_rate_erg_s, age_s)` -> exact characteristic integral $N_{\rm tot}(E, T) = b(E)^{-1} \int_E^{E_u(E,T)} q(E')\,dE'$ ($\mathrm{erg^{-1}}$).

2. **`astrolab/transport_1d.py`** (`tests/test_transport_1d.py`):
   - `bernoulli_function(x)` -> overflow/cancellation-safe $B(x) = x / (e^x - 1)$ using Taylor expansion for $|x| < 10^{-4}$ and asymptotic handling for $|x| > 500$.
   - `build_cooling_remap_matrix(energy_edges_erg, loss_rate_erg_s, dt_s)` -> builds exact conservative sparse `(N_E, N_E)` column-stochastic remap matrix $\mathbf{R}(\Delta t)$ and low-energy outflow fraction vector `outflow_frac` of length `N_E` using the cumulative cooling time $\tau(E) = \int_E^{E_{\rm top}} dE'/b(E')$ evaluated on fine log-energy sub-intervals. Each column `i` satisfies `sum(R[:, i]) + outflow_frac[i] == 1.0` to machine precision.
   - `solve_advection_diffusion_cooling_1d(z_edges_cm, energy_edges_erg, velocity_faces_cm_s, diffusion_cm2_s, loss_rate_edges_erg_s, source_rate_per_cell, total_time_s, n_steps, z_boundary="open", splitting="strang")` -> returns a structured dict containing:
     - `density` (`N_E, N_z`): final cell-averaged line density $N(E, z, T)$ in $\mathrm{cm^{-1}\,erg^{-1}}$,
     - `cell_number` (`N_E, N_z`): final particle number per `(E, z)` cell,
     - `z_centers_cm`, `energy_centers_erg`,
     - `ledger`: exact particle-number and energy conservation audit (`n_injected`, `n_stored`, `n_escaped_left`, `n_escaped_right`, `n_cooled_below_emin`, `relative_number_error`, `e_injected`, `e_stored`, `e_radiated_est`, `e_escaped_spatial`, `e_cooled_below_emin`, `relative_energy_balance_error`).
   - `convolve_profile_gaussian_bins(x_edges, profile_density, bin_edges, sigma_psf)` -> flux-conserving exact bin integral $\int_{b_k^-}^{b_k^+} (G_\sigma * p)(x)\,dx$ computed via analytical overlap of `profile_density` piecewise-constant cells with Gaussian CDF differences `scipy.special.ndtr`! (Conserves total flux to machine precision when `bin_edges` covers support; handles $\sigma_{\rm PSF} = 0$ cleanly.)
   - `profile_spatial_moments(x_centers, profile_density, x_ref=0.0)` -> returns `total_flux`, `centroid`, `std`, `mode`, `downstream_e_fold` (first crossing of `peak / e` outward from mode, or `None` if truncated before crossing, plus `n_e_fold_crossings` to flag multi-modal profiles transparently).

---

## 4. Scales & Target Outputs

`SCALES` in `reproductions/2024_ss433_jet_electron_transport/main.py` (identical PDE & radiation code path across all scales):

| Scale | `n_z` (spatial cells on $[-40, +160]\,\mathrm{pc}$) | `n_e` (log energy cells, $10\,\mathrm{MeV}$–$6\,\mathrm{PeV}$) | `n_steps` (over $10^4\,\mathrm{yr}$) | `n_seed` / `n_k_sed` | Target Wall Time |
|---|---|---|---|---|---|
| `test` | `160` ($\Delta z = 1.25\,\mathrm{pc}$) | `84` | `200` ($\Delta t = 50\,\mathrm{yr}$) | `120` / `140` | **< 10 s** cold CPU |
| `default` | `400` ($\Delta z = 0.50\,\mathrm{pc}$) | `160` | `800` ($\Delta t = 12.5\,\mathrm{yr}$) | `200` / `220` | **< 25 s** CPU |
| `paper` | `800` ($\Delta z = 0.25\,\mathrm{pc}$) | `256` | `2000` ($\Delta t = 5.0\,\mathrm{yr}$) | `300` / `300` | **< 90 s** CPU |

*(Note: The spatial domain $z \in [-40, +160]\,\mathrm{pc}$ covers $-0.42^\circ$ upstream to $+1.67^\circ$ downstream of each jet base, easily accommodating the full Fig. 4 window $[-0.8^\circ, +0.8^\circ]$ and open escape accounting without artificial reflection bias.)*

Target outputs declared in `meta.yaml`:
1. **`outputs/figS13_timescales.png`** — **Figure S13**: Eastern jet ($B = 19.5\,\mu\mathrm{G}$) electron timescales $t_{\rm syn}$, $t_{\rm IC}$ (exact KN + dashed Thomson reference), $t_{\rm cool} = (t_{\rm syn}^{-1} + t_{\rm IC}^{-1})^{-1}$, DSA acceleration $t_{\rm acc} = 8 D_{\rm Bohm}/(\eta u_1^2)$ at $u_1 = 0.26c$ for $\eta = 0.01, 0.1, 1$, and characteristic advection timescales $R/v_0$ ($R \simeq 10\,\mathrm{pc}$ scale guide) for $v_0/c = 0.01, 0.1, 0.26$, highlighting the $E > 200\,\mathrm{TeV}$ attainment zone.
2. **`outputs/figS10_mwl_sed.png`** — **Figure S10 (A–B) + S11 Age Sensitivity**: Multi-wavelength $E_\gamma^2 d\Phi/dE_\gamma$ ($\mathrm{TeV\,cm^{-2}\,s^{-1}}$) from $10^{-17}$ to $10^3\,\mathrm{TeV}$ for East ($B=19.5\,\mu\mathrm{G}$) and West ($B=21.1\,\mu\mathrm{G}$) comparing the exact finite-age one-zone cooled SED against the spatially integrated 1D PDE SED, with Table S2 H.E.S.S. power-law bands, Effelsberg $11\,\mathrm{cm}$ upper limits, and an inset/lower row showing the Fig. S11 injection-duration sweep ($T = 1, 3, 10, 30, 100\,\mathrm{kyr}$).
3. **`outputs/fig4_gamma_profiles.png`** — **Figure 4 (A–C)**: Three-panel 1D $\gamma$-ray photon flux profiles (`0.8–2.5 TeV`, `2.5–10 TeV`, `10–100 TeV`) on signed binary distance $-0.8^\circ$ to $+0.8^\circ$ (top axis in pc) in units of $10^{-14}\,\mathrm{cm^{-2}\,s^{-1}}$ per $0.14^\circ$ box, plotting:
   - Decelerating baseline ($v_0 = 0.083c$, $D_{100} = 2.3\times 10^{28}\,\mathrm{cm^2\,s^{-1}}$),
   - Constant-speed benchmark ($v_0 = 0.061c$, $D_{100} = 4.7\times 10^{27}\,\mathrm{cm^2\,s^{-1}}$),
   - Pure-diffusion null model ($v_0 = 0$, $D_{100} = 2.3\times 10^{28}\,\mathrm{cm^2\,s^{-1}}$),
   - Vertical markers for `w2`, `w1`, `e1`, `e2` and Table S4 band-fitted centroid positions with error bars.
4. **`outputs/fig_diagnostics.png`** — **Diagnostic Supplement** (2×2 panel):
   - (a) Ambient 4-component Galactic ISRF $\epsilon^2 n(\epsilon)$ vs. $\epsilon$ (matching Fig. S9A bumps) and analytic deceleration shapes $\Lambda(z)$ (matching Fig. S14).
   - (b) Energy-dependent centroid & mode shift vs. photon energy (comparing East/West PDE profiles against Table S4 / Fig. S6 measured distances).
   - (c) Transport regime scale-separation diagnostic: $2 D(E) / [t_{\rm cool}(E) v(z)^2]$ across electron energies $1\text{–}300\,\mathrm{TeV}$ (directly testing the paper's L1495 claim $D \ll t_{\rm cool} v_0^2 / 2$, showing it is $O(0.75\text{–}1)$ at $100\,\mathrm{TeV}$!).
   - (d) Particle-number & energy ledger balance + one-zone vs. spatially integrated PDE spectrum agreement check.
5. **`outputs/results.npz`**, **`outputs/summary.json`**, **`outputs/verification.json`**.

---

## 5. Independent Verification (`verify.py`)

`verify.py` accepts `--out DIR`, runs on CPU in $< 30\,\mathrm{s}$, writes `outputs/verification.json`, and asserts 8 independent checks:

1. **Analytic pure advection + quadratic cooling**: Solve $D=0$, $b=aE^2$ with non-uniform decelerating $v(z)$ and continuous injection; verify $N(E, z, T) = q(E_i)/[v(z)(1 - aE\tau(z))^2]$ (where $\tau(z) = \int_0^z dz'/v(z')$, $E_i = E/(1 - aE\tau)$) to $< 3\%$ inside the causal support, and verify $v(z)N(z) = \mathrm{const}$ with cooling disabled to $< 10^{-3}$.
2. **Analytic pure diffusion + cooling variance**: Impulsive monoenergetic source with $v=0$, $D(E)=D_*(E/E_*)^\delta$, $b=aE^2$; verify Gaussian spatial variance matches $\frac{1}{2}\lambda^2(E,E_i) = \frac{2D_*}{a E_*^\delta (1-\delta)}(E^{\delta-1} - E_i^{\delta-1})$ to $< 3\%$ (and constant-$D$ loss-free variance $2Dt$ to $< 1\%$).
3. **Finite-age one-zone cooling integral & spectral break**: Verify spatially integrated 1D PDE electron spectrum $\int N(E,z,T)\,dz$ (in wide-box no-escape limit) agrees with the independent characteristic integral `finite_age_one_zone_spectrum` to $< 2\%$, and verify synchrotron cooling break $E_b = 1/(aT) \simeq 3.13\,\mathrm{TeV}$ at $B=20\,\mu\mathrm{G}$, $T=10^4\,\mathrm{yr}$ with steepening $\Delta\Gamma = 1.0 \pm 0.05$ above $E_b$.
4. **Synchrotron & Klein–Nishina radiative closure**:
   - $\int_0^\infty k R_{\rm syn}(k, E)\,dk = b_{\rm syn}(E, B)$ to $< 10^{-3}$, and $t_{\rm syn}(100\,\mathrm{TeV}, 20\,\mu\mathrm{G}) \simeq 313\,\mathrm{yr}$ to $< 1\%$.
   - In Thomson limit ($\xi \ll 1$), recover $b_{\rm IC}/b_{\rm syn} = U_{\rm ph}/U_B$ to $< 10^{-3}$ and mean scattered photon energy $\langle k\rangle = \frac{4}{3}\gamma^2\epsilon$ (for monochromatic seed) to $< 1\%$.
   - Deep in Klein–Nishina ($\xi \gg 1$), verify strict kinematic cutoff $k \le E\xi/(1+\xi)$, strong suppression $b_{\rm IC} \ll b_{\rm IC,Thomson}$, and agreement between `ic_loss_rate` and independent photon-moment quadrature $\iint (k-\epsilon) H\,dk\,d\epsilon$ to $< 1\%$.
5. **Strict particle-number & energy ledger conservation**: For both East and West SS 433 default runs, verify $|N_{\rm stored} + N_{\rm esc,z} + N_{\rm cooled} - N_{\rm inj}| / N_{\rm inj} < 10^{-10}$, strict non-negativity $\min(N) \ge 0$, and energy budget consistency $|W_{\rm stored} + W_{\rm rad} + W_{\rm esc} - W_{\rm inj}| / W_{\rm inj} < 2\%$.
6. **PSF flux conservation & Gaussian variance addition**: Verify `convolve_profile_gaussian_bins` conserves unit-impulse total flux to $< 10^{-10}$ and maps a Gaussian of width $\sigma_0$ to exact mean and variance $\sigma_0^2 + \sigma_{\rm PSF}^2$ to $< 10^{-4}$.
7. **Resolution & time-step convergence**: Compare `test` vs. `default` (and a doubled-step / refined-grid check on a representative band) and verify well-resolved band peak fluxes change by $< 3\%$ and band centroids shift by $< 0.015^\circ$.
8. **Physical observables & published benchmark consistency**:
   - Verify continuous injection luminosity normalization $L_e = \int_{E_{\min}}^\infty E q(E)\,dE = \alpha L_{\rm jet}$ to $< 10^{-5}$.
   - Verify energy-dependent inward shift: High-band (`10–100 TeV`) centroid/mode lies closer to the injection base than Low-band (`0.8–2.5 TeV`) on both East and West sides under advection, whereas pure diffusion ($v_0=0$) remains centered at the base ($|\bar{z}| < 0.02^\circ$).
   - Verify East/West TeV IC fluxes at $1\text{–}10\,\mathrm{TeV}$ lie within order-unity / Table S2 band consistency, Effelsberg $11\,\mathrm{cm}$ radio upper limits are not violated, and the L1495 scale-separation diagnostic $2 D_{100} / (t_{\rm syn} v_0^2) \simeq 0.75$ at $100\,\mathrm{TeV}, 20\,\mu\mathrm{G}, v_0 = 0.083c$.

---

## 6. Target Method Card (Post-Review)

After Codex's independent `read-only` review and resolution of all findings, create:
- **`methods/leptonic_1d_jet_transport.md`** — *Finite-Age 1D Leptonic Advection–Diffusion–Cooling Transport & Energy-Dependent $\gamma$-Ray Morphology Inversion* (indexed in `methods/INDEX.md`, cross-linked to `methods/thin_disk_cr_transport.md`, `astrolab.leptonic_radiation`, and `astrolab.transport_1d`).

---

## 7. Implementation Execution Plan (Split into 2 Clean Phases)

To avoid long single-shot timeouts, implementation is split cleanly into two scoped phases:
- **Phase A (Toolkit Components & Unit Tests)**: Implement `astrolab/leptonic_radiation.py`, `astrolab/transport_1d.py`, `tests/test_leptonic_radiation.py`, `tests/test_transport_1d.py`, and run `pytest`, `black --check`, `ruff check`.
- **Phase B (SS 433 Reproduction, Figures & Verification)**: Implement `reproductions/2024_ss433_jet_electron_transport/{main.py,figures.py,verify.py,meta.yaml}`, run `main.py` (`default`), `verify.py`, `scripts/check_lab.py`, `scripts/run_reproductions.py`, and inspect all generated figures visually.
