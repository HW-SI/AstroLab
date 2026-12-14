# Method: Oblate Schwarzschild Pulse Profile Modelling & Thin-Disc Geometric Occultation

- **Tags**: `compact-objects`, `accretion-physics`, `statistical-inference`, `numerical-methods`
- **Source Reproduction(s)**: `reproductions/2026_amsp_disc_occultation_pulse_profiles/`
- **Primary Reference(s)**: Mao, Dorsman, Watts, Salmi, Poutanen & Li (2026), *MNRAS* 554(1), `arXiv:2606.14493`; AlGendy & Morsink (2014); Bogdanov et al. (2019); Beloborodov (2002); Ibragimov & Poutanen (2009)
- **Linked Toolkit Components**: `astrolab.schwarzschild_rays`, `astrolab.pulse_profile`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

In accreting millisecond X-ray pulsars (AMXPs), gravitational light bending around the neutron star lets photons emitted from the southern hotspot reach a northern observer even when the spot would be geometrically self-eclipsed in flat space—but those bent rays cross the equatorial plane at finite radius $r_d$ and are blocked whenever an optically thick inner accretion disc extends inward to $R_{\rm in} \le r_d$. Coupling an oblate Schwarzschild (OS) ray-bending and relativistic surface-transfer integrator with a fast ray-plane equatorial-intersection visibility mask captures this phase-selective occultation, preventing systematic mass–radius biases and spurious posterior modes that arise when a steady disc spectrum is modelled without geometric blocking.

## 2. Mathematical & Physical Formulation

All formulas use consistent geometric units (`km`, `s`, `rad`, `Hz`, $M_\odot$) with $r_{\rm s} = 2GM/c^2$ and $A(r) = 1 - r_{\rm s}/r$, as implemented in `astrolab.schwarzschild_rays` (oblate surface, null geodesics & disc crossings) and `astrolab.pulse_profile` (hotspot quadrature, two-spot transfer & Asimov bias grids).

### Oblate Schwarzschild Surface & Local Kinematics

Following AlGendy & Morsink (2014), rapid rotation flattens the neutron star radius $R(\theta)$ while keeping a spherical Schwarzschild exterior:

$$
x = \frac{GM}{c^2 R_{\rm eq}}, \qquad \bar\Omega^2 = \frac{\Omega^2 R_{\rm eq}^3}{GM}, \qquad o_2 = \bar\Omega^2(-0.788 + 1.030 x), \qquad R(\theta) = R_{\rm eq}(1 + o_2\cos^2\theta).
$$

The local surface slope $q$, outward unit normal $\hat{\mathbf n}$, static proper area element $dS$, and rotational velocity $\beta$ are:

$$
q = \frac{dR/d\theta}{R\sqrt{A_R}}, \qquad \hat{\mathbf n} = \frac{\hat{\mathbf r} - q\hat{\boldsymbol\theta}}{\sqrt{1 + q^2}}, \qquad dS = R^2\sin\theta\sqrt{1 + q^2}\,d\theta\,d\phi, \qquad \beta = \frac{\Omega R\sin\theta}{c\sqrt{A_R}}.
$$

### Singularity-Free Null Geodesics (Outward & Oblate Inward Branches)

A photon launched at local static-frame radial angle $\alpha$ carries conserved impact parameter $b = R\sin\alpha / \sqrt{A_R}$. Substituting $t = R/r = 1 - s^2$ cancels the limb square-root singularity $(1 - t)^{-1/2}$ identically:

$$
\Psi_{\rm out}(R; b) = \frac{2\sin\alpha}{\sqrt{1 - u}}\int_0^1 \frac{s\,ds}{\sqrt{\cos^2\alpha + \sin^2\alpha\, s^2 P(1 - s^2)}}, \qquad P(t) = 1 + t - \frac{u t^2}{1 - u}, \qquad u = \frac{r_{\rm s}}{R}.
$$

For near-tangential rays ($0 < \cos\alpha < 0.15$), the boundary-layer substitution $s = c_0\sinh\eta$ with $c_0 = \cos\alpha / (\sin\alpha\sqrt{P(1)})$ resolves the narrow peak near $s = 0$ to $< 10^{-13}$ using fixed 48-point Gauss–Legendre quadrature, and the tangential Jacobian matches the exact analytic limit $\mathcal{J}_{\rm limb} = (2 - 3u)/[2\sqrt{1-u}\sin\Psi_{\max}]$. On an oblate star, elements with $q \ne 0$ can emit escaping inward rays ($\alpha > \pi/2, \mu = \hat{\mathbf n}\cdot\hat{\mathbf p} > 0$) that pass an outer turning point $r_t \in (1.5 r_{\rm s}, R)$ with total deflection $\Psi_{\rm in} = 2\Psi(r_t; b) - \Psi_{\rm out}(R; b)$.

### Ray-Plane Equatorial Disc Crossing & Visibility Mask

For an observer along $\hat{\mathbf k} = (\sin i, 0, \cos i)$ ($0 \le i < \pi/2$) and southern-hemisphere emitter $\hat{\mathbf r}$ ($\cos\theta < 0$), the direct ray plane intersects $z = 0$ along $\hat{\mathbf d} = (\cos i\,\hat{\mathbf r} - \cos\theta\,\hat{\mathbf k}) / H$ with $H = \sqrt{\cos^2 i + \cos^2\theta - 2\cos i\cos\theta\,C}$, $C = \hat{\mathbf r}\cdot\hat{\mathbf k}$, and crossing angle $\cos\psi_d = (\cos i\,C - \cos\theta)/H$ ($0 \le \psi_d \le \psi_e$). Blocking occurs if $r_d \ge R_{\rm in}$, tested either via the cancellation-resistant Beloborodov (2002) closed form or the exact radius-free outgoing geodesic inequality $\psi_d \le \Psi(R_{\rm in}; b)$:

$$
B(\psi_d) = \frac{r_{\rm s}(1 - \cos\psi_d)}{2(1 + \cos\psi_d)}, \qquad r_d(\psi_d) = \frac{b^2/\sin^2\psi_d}{\sqrt{B^2 + b^2/\sin^2\psi_d} + B}.
$$

### Relativistic Surface Transfer & Arrival-Phase Mapping

With static-frame velocity cosine $\cos\xi = -(\sin\alpha/\sin\psi_e)\sin i\sin\phi$, Doppler factor $\delta = [\gamma(1 - \beta\cos\xi)]^{-1}$, aberration $\mu' = \delta\mu$, and comoving area $dS' = \gamma\,dS$, the instantaneous bolometric flux element mapped to arrival phase $\Phi_{\rm arr} = (\Phi_{\rm em} + f\Delta t)\bmod 1$ is:

$$
dF_{\rm bol}(\Phi_{\rm arr}) = A_R\,\delta^4\,I'_{\rm bol}(\mu')\,\mu'\,\mathcal{J}\,\mathcal{T}_d\,\frac{dS'}{D^2}.
$$

For phase-integrated total flux (e.g., 4D Relative Obscuration scans), changing integration variable from $\Phi_{\rm arr}$ to $\Phi_{\rm em}$ introduces the exact analytic arrival-phase Jacobian $d\Phi_{\rm arr}/d\Phi_{\rm em} = 1 - \beta\cos\xi = (\gamma\delta)^{-1}$ (using $d\Delta t/d\psi_e = b/c$).

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**: Axisymmetric Schwarzschild exterior (no frame dragging or exterior mass quadrupole), geometrically thin, opaque, aligned equatorial disc extending from $R_{\rm in} > r_{\rm s}$ to infinity, single-image direct ray regime ($\Psi_{\max} < \pi$, i.e. $R \gtrsim 1.76\,r_{\rm s}$), and sub-luminal surface speed ($\beta < 1$).
- **Asymptotic / analytic limits verified in `verify.py`, `tests/test_schwarzschild_rays.py`, and `tests/test_pulse_profile.py`**:
  - Flat-space ($r_{\rm s} \to 0$) recovers $\alpha = \psi_e$, $\mathcal{J} = 1$, $\Delta t = R(1-\cos\psi_e)/c$, and exact Cartesian line-plane intercepts.
  - Static isotropic spherical star integrates to exact $F_{\rm bol} D^2 = \pi I'_{\rm bol} A_R R^2$ ($< 10^{-4}$ error).
  - Exact Schwarzschild crossings match independent 8-digit geodesic solutions to $4\times 10^{-7}\,\mathrm{km}$; Beloborodov Eq. (2) vs. exact geodesic masks agree to $1.2\times 10^{-4}$ of mean flux on Mao et al. Fig. 2 and separate cleanly at the exact edge ($\phi = 84.208^\circ$).
  - Oblate inward turning-point branch reproduces the exact escaping ray at $\theta = 45^\circ, \phi = 180^\circ, \alpha = 92^\circ$ ($\mu = +0.0222$, $\Psi_{\rm in} = 125.238^\circ$).
- **Regimes where it breaks down or becomes biased**:
  - Extreme compactness ($\Psi_{\max} \ge \pi$, multiple gravitational images) or ultra-fast spins approaching mass shedding where AlGendy–Morsink oblateness and Schwarzschild exterior lose accuracy.
  - Non-aligned, warped, finite-thickness, or partially transparent/reflecting inner accretion discs and accretion funnels.
  - Edge-on viewing ($i \to \pi/2$), where a zero-thickness plane has a singular limit.

## 4. Implementation Pitfalls & Paper Omissions

- **Near-limb boundary layer in fixed quadrature**: Standard Gauss–Legendre on $t = 1 - s^2$ loses accuracy for $0 < \cos\alpha \lesssim 10^{-3}$ and corrupts finite-difference $\mathcal{J}$ near $\alpha = \pi/2$ by orders of magnitude. Regularizing $s = c_0\sinh\eta$ and enforcing the exact $\mathcal{J}_{\rm limb}$ identity eliminates this completely.
- **Small-angle impact parameter cancellation in ray caches**: Interpolating $\cos\alpha(\psi_e)$ linearly and taking $\sin\alpha = \sqrt{1 - \cos^2\alpha}$ inflates $b$ by $\sim 100\times$ at $\psi_e \sim 10^{-6}$ and flips disc-crossing decisions. Always interpolate the smooth ratio $\sin\alpha / \psi_e$ (whose $\psi_e \to 0$ limit is $\sqrt{1 - u}$) and compute $\psi_e$ via `atan2(|r x k|, r.k)`.
- **Eq. (6) sign convention in prose vs. equation**: Mao et al. L267 names $\mathbf{N} \times \hat{\mathbf z}$, which points opposite to their printed Eq. (6) $\hat{\mathbf d} = (\cos i\,\hat{\mathbf r} - \cos\theta\,\hat{\mathbf k})/H$; always use the printed Eqs. (6) and (8) and verify $0 \le \psi_d \le \psi_e$.
- **Eclipse-boundary continuity for arrival-phase remapping**: Zeroing $\Delta t$ on invisible phases breaks monotonicity of $\Phi_{\rm arr}(\Phi_{\rm em})$ across eclipse edges; clamping $\Delta t$ continuously at $\Psi_{\max}$ preserves exact circular interpolation.
- **Discrete occultation edge convergence**: A sharp binary mask ($r_d \ge R_{\rm in}$) introduces $O(1 / N_{\rm cells})$ step ripples in pulse profiles; achieving $< 10^{-3}$ peak convergence requires dense cap quadrature ($\ge 44 \times 52$ cells) or boundary-refined integration.

## 5. Transferable Use Cases (Where Else This Applies)

- Pulse profile modelling and mass–radius inference for NICER, eXTP, and STROBE-X observations of accreting millisecond pulsars, burst oscillations, and rotation-powered millisecond pulsars.
- Relativistic ray-bending and equatorial-plane shadow/echo calculations for inner accretion discs, boundary layers, and thermonuclear X-ray burst reflection.
- Fast synthetic forward-model bias and Asimov/Monte Carlo misspecification audits before committing HPC core-hours to high-dimensional nested sampling.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import pulse_profile as pp

# Paired unblocked vs. disc-occulted pulse profile for a southern hotspot (Mao et al. Fig. 2)
prof = pp.compute_spot_pulse_profile(
    mass_msun=1.4,
    r_eq_km=12.0,
    spin_hz=447.9,
    inc_rad=np.radians(58.0),
    theta_spot_rad=np.radians(166.0),
    phi_spot_rad=np.pi,
    zeta_rad=np.radians(33.0),
    r_in_km=24.5,
    n_phases=128,
    oblate=False,
    beam_h=-0.65,
    crossing_method="exact",
)
ro = 1.0 - float(np.mean(prof["flux_occ"]) / np.mean(prof["flux_no_occ"]))
```
