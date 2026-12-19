# Reproduction Plan: Tank, Crocker & Krumholz (2025/2026) — Spatio-Spectral Morphology of the Fermi Bubbles

- **Paper**: Ami Tank, Roland M. Crocker, Mark R. Krumholz, *"Analysis and implications of the spatio-spectral morphology of the Fermi Bubbles"*, *Open Journal of Astrophysics* (DOI: `10.33232/001c.164086`, `arXiv:2511.07066v2`, Zenodo `10.5281/zenodo.19675422` CC-BY-4.0).
- **Target Grade**: `partial / L4` (full 20,736-pixel energy/mask/morphology/cooling audit + independent forward hadronic/leptonic radiation modeling and PL/EPL/BPL spectral re-fitting at benchmark pixels `a` and `b` + calibrated Popescu+2017-like spatial ISRF & axisymmetric 3D geometry; full 20,736-pixel raw Platz+2023 2.9 GB M2 HEALPix re-fitting and VizieR binary ISRF table ingestion remain outside lightweight single-CPU repository scope).

## 1. Reusable Toolkit Modules (`astrolab/`)

Reuse directly without modification:
- `astrolab.hadronic_pp` (Kafexhiu+2014 `Pythia8` / `Geant4` differential $pp \to \gamma$ cross-section)
- `astrolab.hadronic_radiation` (singularity-free proton spectrum convolution)
- `astrolab.nuclear_enhancement` (nuclear enhancement vs pure-hydrogen audit)
- `astrolab.leptonic_radiation` (exact Klein-Nishina `ic_photon_kernel`, `ic_loss_rate`, `blackbody_photon_density`)

Create three new high-cohesion, domain-general modules (CGS/eV-explicit, documented units, vectorized, edge-guarded, thoroughly unit-tested):
1. `astrolab/axisymmetric_geometry.py`:
   - `AxisymmetricSurface`: axisymmetric surface of revolution $R(z)$ (supports separate North $z > 0$ and South $z < 0$ profiles).
   - `galactic_ray_direction(lon_rad, lat_rad)`: unit vector $\hat{n} = (-\cos\ell\cos b,\; \sin\ell\cos b,\; \sin b)$ from Sun at $(R_0, 0, 0)$ toward GC.
   - `ray_axisymmetric_intersections(surface, lon_rad, lat_rad, r_sun_kpc=8.2, ...)`: finds entry/exit distances $(s_-, s_+)$, chord depth $d = s_+ - s_-$, midpoint distance $D_{\rm mid}$, and entry/exit cylindrical $(r, z)$ along arbitrary Galactic sightlines.
   - `line_of_sight_average(field_fn, surface, lon_rad, lat_rad, ...)`: Gauss-Legendre path-averaged scalar or spectral field $\langle f \rangle(\ell, b) = d^{-1} \int_{s_-}^{s_+} f(r(s), z(s))\,ds$.
   - `pixel_prism_volume_cm3(depth_kpc, distance_kpc, solid_angle_sr)`: physical volume $V = \Omega D^2 d$ for converting pixel CR energy $W_i$ into local energy density $u_{\rm CR}$.
2. `astrolab/radiation_fields.py`:
   - `SpatialISRFGrid`: cylindrical $(r, z)$ spectral energy density grid $u_\lambda(r, z, \lambda)$ (`eV cm^-3 um^-1`) with bilinear interpolation inside $(r, z)$, power-law long-wavelength starlight extrapolation, large-$z$ extrapolation ($r < r_{\rm split}$ power-law vs $r \ge r_{\rm split}$ $z^{-1}$ scaling), exact wavelength-to-energy conservation $u_\epsilon = \lambda^2 u_\lambda / (h c)$ and photon number density $n(\epsilon) = u_\epsilon / \epsilon$ (`cm^-3 erg^-1` / `cm^-3 eV^-1`).
   - `blackbody_u_lambda(wavelength_um, temp_k)` and `composite_isrf_grid(...)`: builds a calibrated multi-component Galactic halo ISRF (UV/optical/NIR starlight $< 3\,\mu\mathrm{m}$, warm+cold dust $3\text{–}300\,\mu\mathrm{m}$, and uniform $2.73\,\mathrm{K}$ CMB) calibrated to Popescu et al. (2017) Galactic Center $(0, 0)$ and halo $(0, 8\,\mathrm{kpc})$ spectra.
   - `split_isrf_components(wavelength_um, u_lambda, ...)`: splits total ISRF into starlight ($< 3\,\mu\mathrm{m}$), dust ($3\text{–}300\,\mu\mathrm{m}$), and CMB ($2.73\,\mathrm{K}$) with energy-weighted mean photon energies.
3. `astrolab/spectral_inversion.py`:
   - `power_law_spectrum`, `exponential_cutoff_power_law`, `broken_power_law_spectrum`: continuous parametric particle distributions $N(E)$ (`eV^-1` or `GeV^-1`) anchored at arbitrary $E_0$.
   - `cr_total_energy_erg(model, params, e_min_gev, e0_gev=10.0, ...)`: exact Gauss-Legendre (EPL) and exact piecewise-analytic (BPL, PL) total energy integral $W(>E_{\min})$ in `erg`, with safe handling of degenerate huge $E_{\rm cut}$ and steep $\alpha_2$ without silent dropping.
   - `profile_amplitude_fit(y_obs, sigma, basis_flux)` & `fit_spectral_model(...)`: variable-projection weighted nonlinear least squares analytically eliminating linear normalization $A_*$ for PL, EPL, and BPL models against multi-bin $\gamma$-ray SEDs, returning best-fit parameters, $\chi^2$, $\chi^2_{\rm red}$, and degeneracy flags.

## 2. Staged Real Data & Provenance (`reference/`)

- `reference/zenodo_fits.npz` (`1.80 MiB`, CC-BY-4.0, DOI `10.5281/zenodo.19675422`): lossless byte-shuffled float64 encoding of all 20,736 shared non-zero HEALPix `NSIDE=128` RING pixels (`lat_deg, lon_deg`, `proton_EPL`, `electron_EPL`, `proton_BPL`, `electron_BPL`, `row_index_u16`, SHA-256 verified bit-for-bit against original Zenodo `.npy` files). Consumed by `main.py` as real published catalog input (`cold_run_reference` declared in `meta.yaml`).
- `reference/point_ab_sed.csv`: 10-bin observed Platz+2023 M2 non-dust $\gamma$-ray SED data points ($1.33\text{–}237\,\mathrm{GeV}$) at benchmark pixels `a` ($b=44.99^\circ, \ell=0.38^\circ$) and `b` ($b=1.19^\circ, \ell=1.05^\circ$) extracted from Tank+2025 Fig. 4 & Fig. 8, consumed by `main.py` for independent PL/EPL/BPL re-fitting.
- `reference/external_benchmarks.json`: strictly isolated to `figures.py` and `verify.py` — published prose energy budgets, Fig. 8 starlight/dust/CMB component reference points, Fig. 9 LOS depths at `a`/`b`, Fig. 11 cooling times at `a`/`b`, and Fig. 1 inner hand-drawn contour polygon for the 20,736-vs-14,161 mask audit.

## 3. Core Computation (`main.py`) & Scales

- `test` (`~2 s`): 4,000-pixel deterministic stratified subsample for 3D geometry/cooling maps + full 20,736-pixel exact energy moments + full point `a`/`b` PL/EPL/BPL spectral re-fitting + hadronic luminosity integration.
- `default` (`~10 s`): full 20,736-pixel energy budgets ($>1\,\mathrm{GeV}$ and $>5.6\,\mathrm{GeV}$), inner-contour vs full non-zero mask comparison, degenerate pixel audit (`E_cut > 10 TeV`, extreme `alpha_2`), full 20,736-pixel axisymmetric 3D $R(z)$ ray intersection & LOS depth map, calibrated Popescu-like spatial ISRF & path-averaged ISRF, 3D CR energy density maps $u_{\rm CRe}(\ell, b)$ and $u_{\rm CRp}(\ell, b)$ + latitude/edge profiles, independent point `a`/`b` PL/EPL/BPL re-fits (pure-H vs Naima-style nuclear enhancement; CMB + dust + starlight IC decomposition), full-bubble hadronic in-band luminosity ($1\text{–}316.23\,\mathrm{GeV}$), and full Klein-Nishina IC cooling-time map $t_{\rm IC}(E_{\rm cut})$ auditing the CMB-only upper limit (`0.537 Myr` at point `a` vs Fig. 11 `~0.94 Myr`).
- `paper` (`~25 s`): doubled quadrature/energy grids verifying $<0.2\%$ numerical convergence.

## 4. Figures (`figures.py`) & Verification (`verify.py`, 10 Checks)

Four publication-quality figures (`<= 1.5 MiB` each):
1. `outputs/fig1_spatio_spectral_maps_and_hardening.png`: 20,736-pixel Galactic sky maps of EPL $\alpha$, $E_{\rm cut}$, latitude-binned southern-tip hardening profiles, and BPL $\Delta\alpha = \alpha_2 - \alpha_1 \lesssim 0.5 < 1$.
2. `outputs/fig2_point_ab_sed_inversion_and_isrf.png`: Independent PL/EPL/BPL fits to points `a` and `b`, pure-H vs nuclear-enhanced hadronic spectra, and dust/starlight/CMB IC decomposition vs Fig. 8 benchmarks.
3. `outputs/fig3_3d_geometry_and_energy_density.png`: Axisymmetric 3D $R(z)$ geometry & LOS depth map, inferred $u_{\rm CRe}$ (rising toward bubble caps & edges) and $u_{\rm CRp}$ maps, and total energy budget closure (full 20,736 non-zero vs inner contour).
4. `outputs/fig4_kn_cooling_timescale_audit.png`: Spatial full-KN IC cooling-time map $t_{\rm IC}(E_{\rm cut})$, KN/Thomson loss ratios across starlight/dust/CMB, CMB-only upper-limit audit vs Fig. 11 (`0.537 Myr` vs `0.94 Myr` at point `a`), and hadronic vs leptonic transport timescale comparison.

Hardened `verify.py` (`V01`–`V10`, supporting `--skip-cold-test`):
- `V01`: Bit-for-bit lossless Zenodo unpack + 20,736 shared non-zero mask & anomaly preservation audit.
- `V02`: Independent Gauss-Legendre/analytic integration of all 5 total energy budgets (`1.72e57`, `1.57e57`, `3.57e53`, `3.33e53`, `7.87e56 erg`) within `<2%` of prose + inner-contour energy difference audit.
- `V03`: Analytic sphere chord & tangent verification of `axisymmetric_geometry` + bubble LOS depth consistency against Fig. 9 at points `a` & `b`.
- `V04`: Wavelength-to-energy conservation & blackbody Stefan-Boltzmann closure of `radiation_fields` + Popescu GC/halo ISRF benchmarks.
- `V05`: Independent forward CMB-only IC spectra at points `a` & `b` matching Fig. 8 benchmarks (`<3%`) + KN/Thomson suppression ratios (`0.0031, 0.121, 0.346, 0.950`).
- `V06`: Independent hadronic forward spectra at points `a` & `b` (pure-H vs Naima-style nuclear enhancement) + full-bubble in-band luminosity (`6.54e37` pure-H / `1.16e38` enhanced) & $t_{\rm had} \approx 104\,\mathrm{Gyr}$ arithmetic.
- `V07`: Independent variable-projection PL/EPL/BPL spectral re-fitting at points `a` & `b` confirming EPL/BPL strongly beat PL while hadronic & leptonic are comparable, plus southern-tip hardening & $\Delta\alpha < 1$.
- `V08`: Limb/latitude rising $u_{\rm CRe}$ verification (outer-edge / high-$|b|$ median exceeds low-latitude interior) and CR vs thermal gas pressure comparison.
- `V09`: First-principles CMB-only KN cooling upper-limit inequality $t_{\rm IC,total} \le t_{\rm IC,CMB}$ at every pixel + quantitative audit at point `a` (`0.537 Myr` CMB-only vs `0.943 Myr` Fig. 11).
- `V10`: Strict pre-flight JSON/NPZ schema/dtype/finiteness/`< 2 MiB` contract + full cold `--scale test` convergence check.
