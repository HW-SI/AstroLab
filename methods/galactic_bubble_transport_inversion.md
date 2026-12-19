# Galactic Bubble Transport & Inversion

- **Domain**: `Particle Transport & Escape`
- **Tags**: `cosmic-rays`, `galactic-astrophysics`, `particle-acceleration`, `particle-transport`, `radiative-processes`, `statistical-inference`
- **Source Reproduction(s)**: `reproductions/2025_fermi_bubbles_spatio_spectral/`, `reproductions/2026_galactic_bubbles_tev_emission/`
- **Primary Reference(s)**: Tank, Crocker & Krumholz (2025/2026, *Open Journal of Astrophysics*, DOI `10.33232/001c.164086`, `arXiv:2511.07066v2`); Roy (2026, *ApJ* submitted, `arXiv:2612.28952v1`)
- **Linked Toolkit Components**: `astrolab.axisymmetric_geometry`, `astrolab.radiation_fields`, `astrolab.spectral_inversion`, `astrolab.leaky_box`, `astrolab.shock_rim`, `astrolab.spherical_projection`, `astrolab.diffusive_shock_acceleration`, `astrolab.leptonic_radiation`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`, `astrolab.nuclear_enhancement`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

Giant Galactic outflow bubbles—such as the GeV Fermi Bubbles and the enveloping X-ray eROSITA Bubbles—span $>10\,\mathrm{kpc}$ above and below the Galactic plane, where seed radiation fields, gas densities, and line-of-sight depths vary by orders of magnitude. Interpreting their multi-wavelength $\gamma$-ray morphology requires two complementary tools:

1. **Spatio-spectral parent-CR inversion & 3D deprojection**: converting pixel-resolved $\gamma$-ray spectra into underlying hadronic ($pp$) or leptonic (IC) cosmic-ray distributions, 3D line-of-sight chord depths, path-averaged interstellar radiation fields (ISRF), local energy densities, and model-independent Klein–Nishina (KN) cooling bounds.
2. **Forward shock-rim leptonic transport & limb-brightening prediction**: evolving shock-accelerated electrons under simultaneous radiative cooling and diffusive/advective escape over a finite bubble age $t_{\rm age}$, then projecting the resulting cooling-limited rim thickness $\Delta R(E)$ onto the sky to predict TeV limb-brightening factors for next-generation Cherenkov arrays (e.g., CTAO-South).

Together, these methods bridge empirical GeV catalog inversion and forward TeV transport forecasting inside a single unit-consistent framework.

## 2. Mathematical & Physical Formulation

### 2.1 Axisymmetric 3D Geometry & Path-Averaged Spatial ISRF

In Galactocentric cylindrical coordinates $(r, z)$ with the Sun at $(R_\odot, 0, 0)$, a sightline at Galactic longitude and latitude $(\ell, b)$ follows $\mathbf{x}(s) = (R_\odot - s\cos b\cos\ell,\, s\cos b\sin\ell,\, s\sin b)$ for distance $s \ge 0$, so

$$
r^2(s) = R_\odot^2 - 2 R_\odot s \cos b \cos\ell + s^2 \cos^2 b, \qquad z(s) = s \sin b.
$$

For a closed surface of revolution $r = R(z)$, the entry and exit distances $(s_-, s_+)$ solve $r(s) = R(z(s))$, yielding chord depth $d(\ell, b) = s_+ - s_-$, pixel prism volume $V = \Omega_{\rm pix} D^2 d$, and Gauss–Legendre sightline-averaged radiation field:

$$
\langle u_\lambda \rangle(\ell, b) = \frac{1}{d(\ell, b)} \int_{s_-}^{s_+} u_\lambda\bigl(r(s), \lvert z(s)\rvert, \lambda\bigr)\,ds.
$$

Wavelength-space spectral energy density $u_\lambda$ ($\mathrm{eV\,cm^{-3}\,\mu m^{-1}}$) converts exactly to differential photon number density $n(\epsilon)$ ($\mathrm{cm^{-3}\,erg^{-1}}$) via $\epsilon = hc/\lambda$ and the Jacobian

$$
n(\epsilon) = \frac{u_\lambda\,\lambda^3}{(hc)^2}, \qquad \int \epsilon\,n(\epsilon)\,d\epsilon = \int u_\lambda\,d\lambda.
$$

### 2.2 Variable-Projection Spectral Inversion & Exact Energy Moments

Given a binned observed spectrum $y_j \pm \sigma_j$ and a linear radiative response matrix $R_{jk}$ (differential emissivity kernel times log-grid quadrature weight $w_k$, mapping particle $dN/dE$ to $E_\gamma^2\,d\Phi/dE_\gamma$), any parametric parent spectrum $N(E; A, \boldsymbol{\theta}) = A\,f(E; \boldsymbol{\theta})$ (PL, EPL, or continuous BPL anchored at $E_0$) admits exact analytical elimination of the linear amplitude $A \ge 0$:

$$
A_*(\boldsymbol{\theta}) = \max\!\left(0,\, \frac{\sum_j y_j F_j / \sigma_j^2}{\sum_j F_j^2 / \sigma_j^2}\right), \qquad F_j(\boldsymbol{\theta}) = \sum_k R_{jk} f(E_k; \boldsymbol{\theta}),
$$

reducing non-linear fitting strictly to the 1–3 dimensionless shape parameters $\boldsymbol{\theta}$ explored via separated multi-start search (`astrolab.spectral_inversion`). Total cosmic-ray energy above $E_{\min}$ is $W(>E_{\min}) = \int_{E_{\min}}^\infty E\,N(E)\,dE$, evaluated piecewise analytically for PL/BPL and via composite logarithmic Gauss–Legendre quadrature for EPL.

### 2.3 Model-Independent Full-KN Cooling Ceiling

For an electron of energy $E_e$ scattering on an isotropic photon field $n_{\rm tot}(\epsilon) = n_{\rm CMB}(\epsilon) + n_{\rm ISRF}(\epsilon)$ with $n_{\rm ISRF} \ge 0$, the exact Blumenthal–Gould inverse-Compton energy-loss rate $b_{\rm IC}(E_e) = -\dot{E}_{\rm IC}$ is strictly additive and monotonic in the seed field:

$$
b_{\rm IC,total}(E_e) = b_{\rm IC,CMB}(E_e) + b_{\rm IC,ISRF}(E_e) \ge b_{\rm IC,CMB}(E_e) \implies t_{\rm IC,total}(E_e) = \frac{E_e}{b_{\rm IC,total}(E_e)} \le t_{\rm IC,CMB}(E_e).
$$

Here the Klein–Nishina parameter $\Gamma_e = 4\epsilon E_e / (m_e c^2)^2$ governs suppression relative to the Thomson rate $b_{\rm Th} = \frac{4}{3}\sigma_T c (E_e/m_e c^2)^2 U_{\rm ph}$.

### 2.4 Finite-Age Leaky-Box Transport & Shock-Rim Limb Brightening

For electrons continuously injected at rate $Q(E)$ into a shock-bounded bubble over age $t_{\rm age}$ subject to total cooling rate $b(E) = b_{\rm syn}(E) + b_{\rm IC}(E)$ and energy-dependent escape time $\tau_{\rm esc}(E)$, the leaky-box transport equation

$$
\frac{\partial N}{\partial t} - \frac{\partial}{\partial E}\bigl[b(E)\,N\bigr] + \frac{N}{\tau_{\rm esc}(E)} = Q(E)
$$

admits an exact characteristic Green's-function solution (`astrolab.leaky_box`):

$$
N(E, t_{\rm age}) = \frac{1}{b(E)} \int_E^{E_u(E, t_{\rm age})} Q(E')\,\exp\!\left[-\int_E^{E'} \frac{dE''}{b(E'')\,\tau_{\rm esc}(E'')}\right] dE',
$$

where the finite-age horizon $E_u(E, t_{\rm age})$ solves $\int_E^{E_u} dE'' / b(E'') = t_{\rm age}$. Energy conservation closes instantaneously as

$$
P_{\rm inj} = P_{\rm rad} + P_{\rm esc} + P_{\rm bdy} + \frac{dW}{dt}, \qquad W(t) = \int E\,N(E, t)\,dE.
$$

Behind an expanding forward shock of speed $v_s$ and radius $R$, downstream advection ($v_d = v_s / 4$) and diffusion ($D(E)$) yield an energy-dependent cooling-limited rim thickness (`astrolab.shock_rim`):

$$
\Delta R(E) = \sqrt{2 D(E)\,t_{\rm cool}(E)} + v_d\,t_{\rm cool}(E) \quad (\text{or } \sqrt{2 D\,t_{\rm cool} + (v_d t_{\rm cool})^2}\text{ in quadrature}).
$$

Projecting a uniform spherical shell of outer radius $R_o$ and thickness $\Delta R$ (inner radius $R_i = R_o - \Delta R$) onto a sightline at impact parameter $p$, the chord length peaks at the inner tangent $p = R_i$ (`astrolab.spherical_projection`), producing a tangent-to-disc-average brightness boost relative to $I_{\rm ref} = L / (4\pi^2 R_o^2)$:

$$
B_{\rm ref} = \frac{I_{\rm shell}(R_i)}{I_{\rm ref}} = \frac{\sqrt{R_o^2 - R_i^2}}{\frac{2}{3} R_o \bigl(1 - (R_i/R_o)^3\bigr)} \xrightarrow{\Delta R \ll R_o} \sqrt{\frac{R_o}{2\,\Delta R}}.
$$

## 3. Assumptions & Failure Boundaries

- **Physical regimes where these methods hold**:
  - Optically thin GeV–TeV $\gamma$-ray bubbles with isotropic seed radiation fields ($u_{\rm CMB} + u_{\rm ISRF}$) and non-relativistic bulk shock speeds ($v_s \ll c$).
  - Single-segment convex or star-shaped axisymmetric cavities ($n_{\rm segments} \le 1$) and thin-to-moderate shock rims ($\Delta R \ll R_o$ for strong limb brightening).
  - Quasi-stationary 1-zone cooling-escape balance when shock radius $R$ and magnetic field $B$ vary slowly compared to the TeV electron cooling time $t_{\rm cool}(E)$.
- **Asymptotic & analytic limits verified in `verify.py`**:
  - Centred and off-centre sphere chords match analytic $2\sqrt{a^2 - p^2}$ to $<10^{-9}$; Stefan–Boltzmann and $\lambda \to \epsilon$ Jacobian conservation hold to $<10^{-3}$.
  - Leaky-box Green's function reproduces exact power-law steady states, finite-age cooling breaks, and closes instantaneous energy budgets (radiation + escape + boundary + finite-difference $dW/dt$) to $<10^{-4}$.
  - Exact spherical-shell limb boost recovers $B_{\rm ref} \to \sqrt{R_o/(2\Delta R)}$ in the thin-shell limit down to 1-ULP shell thickness without catastrophic cancellation, and $B_{\rm ref} = 3/2$ for a filled sphere ($R_i = 0$).
- **Regimes where the methods break down or become biased**:
  - **Smooth axisymmetric profiles near pinched waists**: A smooth Beta-teardrop $R(z)$ matching mid/high latitudes ($\lvert b\rvert \ge 15^\circ$) to $\le 2.01\%$ can over-predict the pinched Galactic-plane waist ($b \approx 1.2^\circ$) by $+51\%$, diluting path-averaged ISRF and local energy density ($u \propto 1/d$).
  - **Correlated sky-decomposition errors & weak cutoffs**: Diagonal $\chi^2$ ranks models relative to one another but cannot define absolute frequentist goodness-of-fit; near the Galactic plane, leptonic EPL cutoffs can hit upper bounds and BPL breaks become multimodal.
  - **Thomson-only cooling at TeV energies**: For $E_e \gtrsim 1\,\mathrm{TeV}$, starlight ($\Gamma_e \sim 57$, $b_{\rm KN}/b_{\rm Th} = 0.0031$) and even warm/FIR dust ($\Gamma_e \sim 1\text{–}3.6$, $b_{\rm KN}/b_{\rm Th} = 0.12\text{–}0.35$) are strongly KN-suppressed; at $20\,\mathrm{TeV}$, KN suppression on the CMB alone ($b_{\rm KN}/b_{\rm Th} = 0.705$) extends the DSA maximum energy from $20.0$ to $23.38\,\mathrm{TeV}$.
  - **Fast-diffusion thick rims**: When $D(E) \gtrsim 3\times 10^{29}\,\mathrm{cm^2\,s^{-1}}$ at $10\,\mathrm{TeV}$, the diffusion length $\sqrt{2 D t_{\rm cool}}$ reaches $1.9\text{–}3.5\,\mathrm{kpc}$, erasing thin-rim limb brightening ($B_{\rm ref} \sim 1.7\text{–}2.0$) and invalidating a $\Delta R \ll R$ thin-shell approximation.
  - **Single-zone spatial homogenization**: Path-averaging the ISRF before fitting or using a spatially uniform bubble leaky box neglects 3D radial/vertical gradients of $B$, $n_{\rm H}$, and $N_e(\mathbf{x}, E)$.

## 4. Implementation Pitfalls & Paper Omissions

- **Nuclear enhancement vs. pure-H normalization (`1.79x` offset)**: Even when prose footnotes state heavy nuclei are neglected, radiative wrappers such as Naima `PionDecay` enable Kafexhiu+2014 nuclear enhancement (`1.37/0.29/0.10`) by default; pure-H re-fits require $1.79\times$ higher proton amplitude to match the same $\gamma$-ray flux. Always audit both conventions explicitly.
- **Unweighted discrete ISRF bins vs. continuum integration**: Passing discrete $\lambda u_\lambda$ wavelength tables (e.g., 120 dust bins + 15 starlight bins) to an IC solver without $\Delta\ln\lambda$ integration weights inflates dust IC by $\sim 1/\Delta\ln\lambda \approx 20.5\times$; checking high-latitude CMB-anchored flux ratios alongside low-latitude sightlines separates true continuum behavior from discretization artifacts.
- **Model-independent CMB cooling audit**: Always verify $t_{\rm IC,total}(E_{\rm cut}) \le t_{\rm IC,CMB}(E_{\rm cut})$ across every pixel—this inequality requires zero assumptions about the ISRF model or 3D geometry and immediately flags cooling-time discrepancies (such as $+75.5\%$ excess above the $0.537\,\mathrm{Myr}$ CMB limit at $E_{\rm cut} = 2.32\,\mathrm{TeV}$).
- **Consistent distance convention in $W/V$**: Mixing plane-of-sky distance $D_{\rm plane} = R_\odot/(\cos b\cos\ell)$ in radiative normalization ($W \propto D^2$) with chord midpoint $D_{\rm mid}$ in prism volume ($V = \Omega D^2 d$) introduces a latitude-dependent bias that can flip the sign of the inferred high-to-low latitude $u_{\rm CRe}$ gradient (`0.77x` unified vs. `1.15x` fixed-$W$ $D_{\rm mid}$). Always separate genuine spatial gradients (such as outer-limb brightening, robust at `2.0–2.9x`) from distance-convention artifacts.
- **Flux solid-angle normalization & branch discrepancies**: For a spherical bubble of radius $R$ at distance $d$, total emission distributed over its projected disc area has solid angle $\Omega_{\rm disc} = \pi R^2 / d^2$ (giving $d^2 \Omega = \pi R^2$, not $4\pi R^2$), and an omitted advection term ($t_{\rm adv} = R/v_s$) or shifted $E_{\max}$ ($40\,\mathrm{TeV}$ vs. $20\,\mathrm{TeV}$) can move TeV fluxes by factors of several.
- **High-optical-depth leaky-box quadrature & thin-shell cancellation**: Truncating the optical depth integral $\int_E^{E'} dE''/(b\tau_{\rm esc})$ at a fixed $\tau_{\max}$ silently clips high-energy injection peaks; split the domain at $\tau = 45$ instead of truncating, and evaluate $\sqrt{R_o^2 - R_i^2} = \sqrt{\Delta R (2 R_o - \Delta R)}$ and $1 - (R_i/R_o)^3 = x(3 - 3x + x^2)$ with $x = \Delta R / R_o$ to avoid 1-ULP subtraction loss.
- **Scale-invariant amplitude projection & separated multi-start fitting**: Forming $1/\sigma^2$ directly overflows/underflows float64 at extreme flux scales ($10^{\pm 160}$); normalize $y/\sigma$ and basis vectors first, keep converged and unconverged `least_squares` starts strictly separated, and seed distinct break-energy slices for BPL fits.

## 5. Transferable Use Cases (Where Else This Applies)

- **Galactic and extragalactic outflow bubbles & superbubbles**: eROSITA/Fermi Bubbles, Cygnus Cocoon, M82/NGC 253 starburst wind halos, and radio/X-ray AGN cavities in galaxy clusters.
- **Extended leptonic TeV halos & SNR shells**: Pulsar halos, relic PWNe, and limb-brightened SNR shells observed by Fermi-LAT, H.E.S.S., HAWC, LHAASO, and CTAO.
- **Spatially resolved diffuse $\gamma$-ray catalog inversion**: Any pixel-by-pixel or ROI-binned spectral catalog requiring exact CR energy budgets, spatial ISRF path-averaging, and multi-model (PL/EPL/BPL) inversion with degeneracy diagnostics.

## 6. Minimal Usage Example

```python
import numpy as np

from astrolab.axisymmetric_geometry import AxisymmetricSurface, ray_axisymmetric_intersections
from astrolab.leaky_box import finite_age_escape_spectrum
from astrolab.radiation_fields import blackbody_u_lambda, photon_number_density
from astrolab.shock_rim import cooling_limited_rim_width
from astrolab.spectral_inversion import cr_total_energy_erg
from astrolab.spherical_projection import uniform_shell_limb_boost

# 1. Axisymmetric bubble chord depth & CMB photon field conversion
bubble = AxisymmetricSurface.sphere(radius_kpc=4.0, center_z_kpc=5.0)
inter = ray_axisymmetric_intersections(bubble, lon_rad=0.0, lat_rad=np.deg2rad(35.0), r_sun_kpc=8.2)
lam_um = np.geomspace(100.0, 1.0e4, 200)
eps_erg, n_cmb = photon_number_density(lam_um, blackbody_u_lambda(lam_um, 2.73), energy_unit="erg")

# 2. Exact CR total energy above 1 GeV for an EPL proton population
w_erg = float(cr_total_energy_erg("EPL", [9.3e43, 2.39, 2800.0], e_min_gev=1.0, e0_gev=10.0))

# 3. Finite-age leptonic leaky-box spectrum & cooling-limited TeV shock-rim limb boost
e_erg = np.geomspace(1.0e-3, 30.0, 200)  # ~0.6 GeV to 19 TeV in erg
n_e = finite_age_escape_spectrum(
    e_erg,
    q_fn=lambda e: 1.0e38 * (e / 1.0) ** (-2.2),
    b0_cgs=1.0e-16,
    t_age_s=4.4e14,
    e_max_erg=32.0,
    t_diff0_s=3.0e14,
    e0_erg=1.0,
    delta=0.5,
)
r_shock = 2.16e22  # 7 kpc in cm
rim = cooling_limited_rim_width(
    d_cm2_s=1.0e28, v_sh_cm_s=5.0e7, t_cool_s=5.0e12, t_age_s=4.4e14, r_shock_cm=r_shock
)
boost = float(uniform_shell_limb_boost(r_inner_cm=r_shock - rim.l_total_cm, r_outer_cm=r_shock))
print(f"depth={float(inter.depth_kpc):.2f} kpc, W={w_erg:.2e} erg, N_mid={n_e[100]:.2e}, B_ref={boost:.2f}")
```
