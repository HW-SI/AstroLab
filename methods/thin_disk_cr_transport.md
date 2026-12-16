# Galactic CR Transport

- **Domain**: Particle Transport & Escape
- **Tags**: `cosmic-rays`, `particle-transport`, `particle-acceleration`, `galactic-astrophysics`, `differential-equations`, `compact-objects`
- **Source Reproduction(s)**: `reproductions/2024_star_clusters_knee_ankle/`, `reproductions/2025_microquasar_cr_diffusion_halo/`
- **Primary Reference(s)**: Bhadra, Thoudam, Nath & Sharma (2024), *ApJ* 961(2), 215 (`arXiv:2312.06992`); Thoudam & Hörandel (2014), *A&A* 567, A33; Ohira (2025), *MNRAS* 541(3), 2434 (`arXiv:2410.22976`); Ohira, Murase & Yamazaki (2011), *MNRAS* 410, 1577
- **Linked Toolkit Components**: `astrolab.cr_kinematics`, `astrolab.cr_transport`, `astrolab.cr_composition`, `astrolab.cr_diffusion_3d`, `astrolab.spherical_projection`
- **Verification Level**: `L4` (analytic limits, global conservation and second moments, three-way quadrature/closed-form equivalence, 2D-to-3D projection closure, resolution/cutoff convergence)

## 1. Core Idea (What Problem It Solves)

Unifies two complementary semi-analytic cosmic-ray (CR) diffusive transport regimes across Galactic and local-source scales:

$$\text{Observed CR / }\gamma\text{-ray spectrum} = \text{Injection} \otimes \text{Diffusive Transport} \otimes \text{Spatial Selection}.$$

1. **Global Steady Galactic Thin-Disk Transport** (`astrolab.cr_transport`, `astrolab.cr_composition`): Computes the steady-state Galactic CR spectrum and elemental mass composition $\langle \ln A \rangle(E)$ at an arbitrary off-axis Galactic radius $r_{\rm obs}$ from an axisymmetric disk population of sources (supernova remnants, massive star clusters, pulsar wind nebulae), including cylindrical halo diffusion bounded at $z = \pm H$, catastrophic nuclear destruction in the thin gas disk ($z = 0$), and distributed weak-shock re-acceleration. A 2D Hankel transform reduces the 2D spatial + 1D momentum PDE to uncoupled 1D causal momentum integrals with $O(N_r N_k + N_s N_k N_p)$ complexity.
2. **Local Finite-Age 3D Source-Escape Diffusion & Halo Projection** (`astrolab.cr_diffusion_3d`, `astrolab.spherical_projection`): Computes the time-dependent 3D spatial distribution $f(t, r, p)$, volume-integrated regional spectrum $F(t, p) = Q_{\rm esc}(p)\,t\,M(t, p)$ inside a finite emission shell $R_1 \le r \le R_2$, and optically thin 2D line-of-sight surface brightness $I_\gamma(E_\gamma, b)$ around individual Galactic accelerators (microquasars, SNRs, wind bubbles) injecting particles instantaneously or continuously from a finite bubble radius $R_1$.

| Regime Property | Galactic Thin-Disk Transport (Bhadra et al. 2024) | Finite-Age 3D Escape Halo (Ohira 2025) |
|---|---|---|
| Spatial scale & geometry | Galactic axisymmetric disk + cylindrical halo $\lvert z \rvert \le H$ | Local spherical 3D source + shell $R_1 \le r \le R_2$ |
| Time dependence | Steady state | Finite injection age $t$ (instantaneous or continuous) |
| Injection & boundary | Distributed disk $\nu(r) Q(p) \delta(z)$; escape at $z = \pm H$ | Point, thin shell $\delta(r - R_1)/(4\pi r^2)$, or solid ball in infinite space |
| Mathematical kernel | 2D Hankel transform $J_0(k r_{\rm obs}) J_0(k r')$ + causal recurrence | 3D Gaussian Green kernel + exact closed-form $\mathcal{H}(x)$ / $\mathcal{J}_{0,1}(x)$ |
| Primary observables | Local CR all-particle flux $I_{\rm all}(E)$ and $\langle \ln A \rangle(E)$ | Regional CR breaks $M(t, p)$, hadronic $\gamma$-ray SEDs, halo $I_\gamma(E_\gamma, b)$ |
| Spectral modification | Halo escape ($\Delta s = \delta$) + weak-shock re-acceleration | Geometry + finite age ($\Delta s = 0, \delta/2, \delta$ cont.; $3\delta/2$ imp.) |

## 2. Mathematical & Physical Formulation

### 2.1 Steady Galactic Thin-Disk Transport

In cylindrical coordinates $(r, z)$ with sources, gas column density $n$ ($\text{cm}^{-2}$), and weak shocks confined to $z = 0$:

$$\nabla \cdot (D \nabla N) - [n v \sigma(p) + \zeta]\,\delta(z)\,N + \left[\zeta s\, p^{-s} \int_{p_0}^{p} N(u)\,u^{s-1}\,du\right]\delta(z) = -\nu(r) Q(p)\,\delta(z)$$

where $p$ is momentum **per nucleon** ($\text{GeV}/c$), $N(r, z, p)$ is differential number density ($\text{cm}^{-3}\,(\text{GeV}/c)^{-1}$), $\nu(r)$ is source surface density ($\text{kpc}^{-2}$), $D(\rho) = D_0 \beta (\rho / \rho_0)^\delta$ ($\text{cm}^2\,\text{s}^{-1}$) with rigidity $\rho = A p c / (Z e)$, and $\zeta = \eta V \nu_{\rm SN}$ ($\text{cm s}^{-1}$).

Applying the exact axisymmetric 2D Hankel transform at $z = 0$ yields:

$$N(r_{\rm obs}, p) = \frac{1}{\text{kpc}^2} \int_0^\infty k\,dk\, \frac{S(k)}{L_k(p)}\,\mathcal{B}_k(p), \qquad S(k) = \int_0^R r'\,\nu(r')\,J_0(k r_{\rm obs})\,J_0(k r')\,dr'$$

with disk response rate $L_k(p) = 2 D(\rho)\,k\coth(k H) + n v \sigma(p) + \zeta$ ($\text{cm s}^{-1}$) and causal re-acceleration source:

$$\mathcal{B}_k(p) = Q(p) + \zeta s\, p^{-s} \int_{p_0}^{p} p'^s Q(p') A_k(p') \exp\!\left(\zeta s \int_{p'}^{p} A_k(u)\,du\right) dp', \qquad A_k(p) = \frac{1}{p\,L_k(p)}.$$

Converting to differential intensity per **kinetic energy per nucleus** $E = A T_n(p)$ (`astrolab.cr_kinematics`):

$$\frac{dE}{dp} = A\beta, \qquad N_E = \frac{N_p}{A\beta}, \qquad I(E) = \frac{v}{4\pi} N_E = \frac{c}{4\pi A} N_p, \qquad I_{\rm all}(E) = \sum_i I_i(E), \qquad \langle \ln A \rangle(E) = \frac{\sum_i I_i(E)\,\ln A_i}{\sum_i I_i(E)}.$$

### 2.2 Finite-Age 3D Diffusion from Point, Shell, and Volume Sources

For lossless isotropic 3D diffusion $\partial_t f = D_{xx}(p)\nabla^2 f + q_s(t, r, p)$ in an infinite homogeneous medium with diffusion length $R_d(\tau, p) = \sqrt{4 D_{xx}(p)\tau}$, the unit-normalized point-source Green function is:

$$G(\tau, \lvert \mathbf{r} - \mathbf{r}' \rvert, p) = \frac{\exp\!\left(-\lvert \mathbf{r} - \mathbf{r}' \rvert^2 / R_d^2\right)}{\pi^{3/2} R_d^3}, \qquad \int_0^\infty 4\pi r^2 G\,dr = 1, \qquad \langle r^2 \rangle_{\rm pt} = \frac{3}{2} R_d^2 = 6 D_{xx}\tau.$$

Angle-averaging over an impulsive thin spherical shell $q_s(r) = \delta(r - R_1)/(4\pi r^2)$ gives the overflow- and cancellation-free shell Green kernel ($\langle r^2 \rangle_{\rm sh} = R_1^2 + 6 D_{xx}\tau$):

$$K_{\rm sh}(r, R_1; R_d) = \frac{e^{-((r - R_1)/R_d)^2} - e^{-((r + R_1)/R_d)^2}}{4\pi^{3/2} R_1 r R_d} = \frac{e^{-((r - R_1)/R_d)^2}}{\pi^{3/2} R_d^3}\,\frac{-\mathrm{expm1}(-4 r R_1 / R_d^2)}{4 r R_1 / R_d^2}.$$

Integrating continuously over $t' \in [0, t]$ with constant rate $Q_{\rm esc}(p)$ removes the integrable $t' \to t$ singularity analytically via $\mathcal{H}(x) = e^{-x^2}/\sqrt{\pi} - x\,\mathrm{erfc}(x)$:

$$f(t, r, p) = \frac{Q_{\rm esc}(p)\,t}{2\pi R_1 r R_d(t, p)}\left[\mathcal{H}\!\left(\frac{\lvert r - R_1 \rvert}{R_d(t, p)}\right) - \mathcal{H}\!\left(\frac{r + R_1}{R_d(t, p)}\right)\right], \qquad f(t, 0, p) = \frac{Q_{\rm esc}(p)}{4\pi D_{xx} R_1}\mathrm{erfc}\!\left(\frac{R_1}{R_d}\right).$$

For a uniform solid ball $q_{\rm ball}(r') = 3 Q_{\rm esc}/(4\pi R_1^3)\,\Theta(R_1 - r')$, the solution integrates concentric thin shells over $r' \in [0, R_1]$.

### 2.3 Regional Spectra, Diffusion Breaks, and Hadronic Radiation Interface

Integrating $f(t, r, p)$ over a spherical emission shell $R_1 \le r \le R_2$ gives $F(t, p) = \int_{R_1}^{R_2} 4\pi r^2 f\,dr = Q_{\rm esc}(p)\,t\,M(t, p)$, where the dimensionless modification factor $M(t, p)$ depends only on $R_1 / R_d(t, p)$ and $R_2 / R_1$:

- **Confined regime** ($R_d \ll R_2 - R_1 \lesssim R_1$): $M(t, p) = \tfrac{1}{2} + \frac{R_d}{3\sqrt{\pi} R_1} + \cdots$ for a thin escape shell ($\Delta s = 0$), contrasting sharply with a uniform solid ball where $M_{\rm ball} \sim R_d/(\sqrt{\pi} R_1) \to 0$.
- **Intermediate 1D shell regime** ($R_2 - R_1 \ll R_d \ll R_1$, requiring $R_2 / R_1 \sim 1$): $M(t, p) \approx \frac{R_2^2 - R_1^2}{2 R_1 \sqrt{\pi D_{xx} t}} \propto D_{xx}^{-1/2} \implies \Delta s = \delta / 2$.
- **Steady 3D regime** ($R_d \gg R_2$): $f \to Q_{\rm esc}/(4\pi D_{xx} \max(r, R_1))$ and $M(t, p) \approx \frac{R_2^2 - R_1^2}{2 D_{xx} t} \propto D_{xx}^{-1} \implies \Delta s = \delta$ (whereas impulsive injection steepens by $\Delta s = 3\delta/2$).

For Bohm diffusion $D_B(p) = \beta c r_g / 3 = \beta c (p c)/(3 Z e B)$ ($\delta = 1$), the break condition $R_d(t, p_b) = R$ defines $c p_b \approx 0.2037\,\mathrm{PeV}\,(B/10\,\mu\mathrm{G})(R/30\,\mathrm{pc})^2(t/10^5\,\mathrm{yr})^{-1}$. Linking to hadronic $\gamma$-ray emission (detailed in [Hadronic Gamma-Ray Emission](hadronic_pp_gamma_emission.md)): converting $F_p(p) = dN/dp$ via $F_T(T_p) = F_p(p(T_p))/\beta_p$ gives $v_p F_T(T_p) = c F_p(p(T_p))$ (exact $\beta_p$ cancellation) for convolution with `astrolab.hadronic_radiation`. Optically thin line-of-sight projection onto impact parameter $b$ (`astrolab.spherical_projection`) evaluates

$$I_\gamma(E_\gamma, b) = \frac{1}{2\pi}\int_{z_{\min}(b)}^{z_{\max}(b)} q_\gamma\!\left(E_\gamma, \sqrt{b^2 + z^2}\right) dz, \qquad 8\pi^2 \int_0^{R_2} I_\gamma(E_\gamma, b)\,b\,db = 4\pi \int_{R_1}^{R_2} r^2 q_\gamma(E_\gamma, r)\,dr,$$

eliminating the Abel $1/\sqrt{r^2 - b^2}$ singularity directly in the path coordinate $z$.

## 3. Assumptions & Failure Boundaries

- **Physical regimes where these models hold**:
  - Hadronic nuclei above $\sim 1\,\text{GeV/n}$ where continuous radiative losses are negligible compared to diffusive escape.
  - Global disk model: steady axisymmetric halo diffusion ($h_{\rm disk} \ll H$), catastrophic spallation only.
  - Local 3D halo model: homogeneous isotropic diffusion $D_{xx}(p)$ around a fixed escape radius $R_1$ with negligible advection, adiabatic cooling, and energy losses over age $t$.
- **Analytic limits verified (`verify.py` + `tests/`)**:
  - Disk model: $k H \to 0$ leaky-box limit $2 D/H$; infinite uniform sheet $N(0) = Q_{\rm area} H / (2 D)$ to $1.1\times 10^{-6}$; discrete Fourier–Bessel wall vs. unbounded radial halo agrees to $0.07\%$ at $r_{\rm obs} = 8.5\,\text{kpc}$.
  - 3D halo model: unit normalization and exact $\langle r^2 \rangle$ to $< 10^{-15}$; three-way equivalence (`time_u` / `radial` / `analytic`) to $1.84\times 10^{-15}$; exact uniform-shell ($\sqrt{3}$) and steady-$1/r$ ($\mathrm{arcosh}(2)/\ln 2$) limb brightening to $< 5\times 10^{-15}$; full-$pp$ 2D-to-3D ($4.3\times 10^{-13}$) and 3D-to-SED ($3.7\times 10^{-15}$) luminosity closure.
- **Failure boundaries (when these methods break)**:
  - **Leptons / electrons**: radiative synchrotron and inverse-Compton cooling ($b(E) \propto E^2$) invalidate lossless diffusion; see [1D Leptonic Transport](leptonic_1d_jet_transport.md).
  - **Secondary species (B, Be, Li, $\bar{p}$)**: thin-disk formulation omits coupled parent-to-daughter fragmentation networks.
  - **Trans-ballistic / free-streaming transition**: isotropic diffusion breaks down once $r_g(E/Z)$ approaches the turbulence coherence length or source distance ($c t \lesssim 3 D / c$).
  - **Age–diffusion–radius degeneracy & inhomogeneous gas**: $M(t, p)$ depends only on $R_1/R_d$ and $R_2/R_1$, making $(t, D_{xx}, R_1)$ degenerate in spectral shape alone; uniform-shell gas ($[30, 60]\,\text{pc}$) produces strongly limb-brightened halos ($R_{39} \approx 33.4\,\text{pc}$) that exceed compact LHAASO angular bounds for MAXI J1820+070 and Cygnus X-1 unless emission radii are smaller or target gas is localized.
  - **PeV $pp$ cross-section extrapolation**: gamma-rays at $100\,\text{TeV}$–$1\,\text{PeV}$ draw $44\%$–$100\%$ of their flux from $T_p > 1\,\text{PeV}$, beyond the primary calibration ceiling of Kafexhiu et al. (2014).

## 4. Implementation Pitfalls & Paper Omissions Uncovered

1. **Off-Axis Bessel Kernel UV Divergence (Disk Model)**: Carrying over the on-axis expression $J_0[k(r_{\rm obs} - r')]$ to off-axis observers ($r_{\rm obs} > 0$) violates Graf's addition theorem ($J_0(k r_{\rm obs}) J_0(k r')$), yielding $k S(k) \to 2 r_{\rm obs} \nu(r_{\rm obs}) \neq 0$ and a logarithmic UV divergence $\int dk/k$ that inflates flux by $14\text{–}20\times$.
2. **Low-$k$ Quadrature Clustering & Overflow-Free Re-Acceleration (Disk Model)**: Quadratic clustering `k = k_max * linspace(0, 1, n_k + 1)**2` cuts trapezoid errors by $>10^4\times$ to $\sim 10^{-6}$, while locally rescaled recurrence in $x = \ln p$ keeps all exponentials in $(0, 1]$ with $O(N_k N_p)$ cost.
3. **Printed Green Function Exponent Typo (Ohira 2025 Eq. 2)**: Eq. (2) prints $\exp(-(\lvert\mathbf{r}-\mathbf{r}'\rvert^2 / R_d)^2)$ with an extra square in the numerator (dimensionally inconsistent); the corrected Gaussian $\exp(-\lvert\mathbf{r}-\mathbf{r}'\rvert^2 / R_d^2)/(\pi^{3/2} R_d^3)$ is required to derive Eqs. (5) and (9) and preserve particle conservation.
4. **Cancellation in Large-$R_d$, Thin-Shell, and Near-Origin Diffusion Integrals**: Direct evaluation of `erf`/`erfc` differences loses all precision when $R_d \gg R_1$ or $\Delta R \ll R_d$, and direct `erfc(x)` underflows prematurely into zero above $x \approx 26.5$. Evaluating $\mathcal{H}, \mathcal{J}_0, \mathcal{J}_1$ via `erfcx` + 12-term asymptotic expansions (preserving subnormals via `exp(-x^2) * erfcx(x)`), switching to positive-integrand radial Gauss–Legendre quadrature when $\Delta R < 0.25 R_d$ or $R_d > 2 \max(r_{\max}, R_1)$, and anchoring boundary-layer splits to both $r_{\min}$ and $r_{\max}$ yields $< 10^{-12}$ relative accuracy even at $R_d/R_1 = 10^{\pm 4}$ and $\Delta R/R_1 = 10^{-4}$.
5. **Bohm Gyroradius Rounding & High-Energy $T_{p,\max}$ Truncation**: Rounding $r_g(1\,\text{PeV}, 10\,\mu\text{G})$ from exact $0.1081\,\text{pc}$ to $0.1\,\text{pc}$ shifts $D_B$ by $-7.5\%$ (`0.0268 dex` -> `0.0045 dex` on Ohira Fig. 1). For $1\,\text{PeV}$ gamma-rays, truncating proton integration at $T_{p,\max} = 10^8\,\text{GeV}$ still misses `1.57%` of the tail ($10^7\,\text{GeV}$ misses `34.1%`); converging cutoff-free PeV SEDs requires $T_{p,\max} \ge 10^9\,\text{GeV}$.
6. **Piecewise-Cubic Inversion for 2D Containment Radii**: Linearly interpolating cumulative enclosed flux against $b$ incurs up to $50\%$ radius error on coarse grids (even for constant brightness $I(b)=1$); solving the exact cell cubic $b_i I_i x + \tfrac{1}{2}(I_i + b_i k) x^2 + \tfrac{k}{3} x^3 = \Delta F/(2\pi)$ via Brent root-finding recovers $R_f = \sqrt{b_0^2 + f(b_{\max}^2 - b_0^2)}$ to machine precision.
7. **Species Injection Weighting & He Cross-Section (Disk Model)**: Weighting injected particle numbers vs. mass-to-number $f_i/A_i$ vs. kinetic energy changes heavy-nucleus amplitudes by $15\text{–}45\times$, and Letaw (1983) cross-sections require the `0.8` Helium factor (Thoudam & Hörandel 2013).

## 5. Transferable Use Cases

- Testing axisymmetric Galactic CR source populations (star clusters, superbubbles, PWNe, microquasars) against all-particle spectra and $\langle \ln A \rangle(E)$.
- Modeling energy-dependent spectral breaks and hadronic gamma-ray halos around individual Galactic PeVatron candidates (microquasars, SNRs, stellar wind bubbles, molecular clouds illuminated by escaping CRs).
- Fast semi-analytic benchmarks verifying 3D finite-difference or Monte Carlo CR propagation codes and optically thin spherical Abel projection pipelines.

## 6. Minimal Usage Examples

### Steady Galactic Thin-Disk Spectrum

```python
import numpy as np
from astrolab import cr_kinematics as ck
from astrolab import cr_transport as ct

r = np.linspace(0.0, 20.0, 1024)
nu = 14.0 * np.exp(-((r - 4.675) / 3.0) ** 2)        # kpc^-2
k = 48.0 * np.linspace(0.0, 1.0, 513) ** 2           # kpc^-1 (low-k clustered)
p = np.geomspace(0.44458, 1.0e10, 512)               # GeV/c per nucleon
q_p = ck.rigidity_cutoff_power_law(p, 1.0, 1.0, 2.25, 5.0e7)
diff = 9.0e28 * ck.beta_from_momentum(p) * (p / 3.0) ** 0.33

n_p = ct.solve_thin_disk_density(
    r, nu, k, r_obs_kpc=8.5, p_grid_gev_c=p, q_p=q_p,
    diffusion_cgs=diff, halo_height_kpc=5.0,
    disk_loss_rate_cgs=0.0, zeta_cgs=1.0444e7, reaccel_index=4.5,
)
n_e = ck.convert_density_dp_to_de(n_p, p, mass_number=1.0)
```

### Finite-Age 3D Shell Escape & Spherical Halo Projection

```python
import numpy as np
from astrolab import cr_diffusion_3d as cd3
from astrolab import spherical_projection as sp

r1 = 30.0 * cd3.PC_TO_CM
r2 = 60.0 * cd3.PC_TO_CM
t_s = 1.0e5 * cd3.YEAR_TO_S
p_gev = np.geomspace(1.0e3, 1.0e7, 100)              # 1 TeV - 10 PeV
d_bohm = cd3.bohm_diffusion_coefficient(p_gev, b_gauss=10.0e-6)

# Regional modification factor M(t, p) in [R1, R2]
m_factor = cd3.continuous_shell_region_fraction(r1, r2, r1, d_bohm, t_s, method="analytic")

# Optically thin 2D surface brightness and 39% containment radius at 1 PeV
b_pc = np.linspace(0.0, 60.0, 241)
d_1pev = float(cd3.bohm_diffusion_coefficient(1.0e6, b_gauss=10.0e-6))
sb = sp.project_spherical_emissivity(
    b_pc * cd3.PC_TO_CM,
    lambda r_cm: cd3.continuous_shell_density(r_cm, r1, d_1pev, t_s),
    r_max_cm=r2,
    r_min_cm=r1,
)
r39_pc = sp.projected_containment_radius(b_pc, sb, fraction=0.39)
```
