# Galactic CR Transport

- **Domain**: Particle Transport & Escape
- **Tags**: `cosmic-rays`, `particle-transport`, `particle-acceleration`, `galactic-astrophysics`, `differential-equations`
- **Source Reproduction(s)**: `reproductions/2024_star_clusters_knee_ankle/`
- **Primary Reference(s)**: Bhadra, Thoudam, Nath & Sharma (2024), *ApJ* 961(2), 215 (`arXiv:2312.06992`); Thoudam & Hörandel (2014), *A&A* 567, A33
- **Linked Toolkit Components**: `astrolab.cr_kinematics`, `astrolab.cr_transport`, `astrolab.cr_composition`
- **Verification Level**: `L4` (analytic limits, conservation laws, independent quadrature + ODE cross-check, resolution/cutoff convergence)
- **Planned Extensions (Queue Merges)**: Time-dependent SNR proton/electron escape (Cristofari et al. 2021) and finite-region 3D microquasar diffusion halos (Ohira 2025) will merge into this playbook as new regimes rather than separate 1:1 method cards.

## 1. Core Idea (What Problem It Solves)

Computes the steady-state Galactic cosmic-ray (CR) spectrum and elemental mass composition $\langle \ln A \rangle(E)$ at an arbitrary off-axis Galactic radius $r_{\rm obs}$ from an arbitrary axisymmetric disk population of sources (supernova remnants, massive star clusters, pulsar wind nebulae, etc.), including:

1. Spatial diffusion in a cylindrical halo bounded by vertical escape planes $z = \pm H$,
2. Catastrophic nuclear destruction in the thin Galactic gas disk ($z = 0$), and
3. Distributed weak-shock re-acceleration in the disk.

Using a 2D Hankel transform in the plane reduces the 2D spatial + 1D momentum integro-differential PDE into uncoupled 1D causal momentum integrals per radial wavenumber $k$, solvable in seconds on a laptop CPU with $O(N_r N_k + N_s N_k N_p)$ complexity.

## 2. Mathematical & Physical Formulation

In cylindrical coordinates $(r, z)$ with sources, gas column density $n$ ($\text{cm}^{-2}$), and weak shocks confined to $z = 0$:

$$\nabla \cdot (D \nabla N) - [n v \sigma(p) + \zeta]\,\delta(z)\,N + \left[\zeta s\, p^{-s} \int_{p_0}^{p} N(u)\,u^{s-1}\,du\right]\delta(z) = -\nu(r) Q(p)\,\delta(z)$$

where $p$ is momentum **per nucleon** ($\text{GeV}/c$), $N(r, z, p)$ is differential number density ($\text{cm}^{-3}\,(\text{GeV}/c)^{-1}$), $\nu(r)$ is source surface density ($\text{kpc}^{-2}$), $D(\rho) = D_0 \beta (\rho / \rho_0)^\delta$ ($\text{cm}^2\,\text{s}^{-1}$) with rigidity $\rho = A p c / (Z e)$, and $\zeta = \eta V \nu_{\rm SN}$ ($\text{cm s}^{-1}$).

Applying the exact axisymmetric 2D Hankel transform at $z = 0$ yields:

$$N(r_{\rm obs}, p) = \frac{1}{\text{kpc}^2} \int_0^\infty k\,dk\, \frac{S(k)}{L_k(p)}\,\mathcal{B}_k(p), \qquad S(k) = \int_0^R r'\,\nu(r')\,J_0(k r_{\rm obs})\,J_0(k r')\,dr'$$

with disk response rate $L_k(p) = 2 D(\rho)\,k\coth(k H) + n v \sigma(p) + \zeta$ ($\text{cm s}^{-1}$) and causal re-acceleration source:

$$\mathcal{B}_k(p) = Q(p) + \zeta s\, p^{-s} \int_{p_0}^{p} p'^s Q(p') A_k(p') \exp\!\left(\zeta s \int_{p'}^{p} A_k(u)\,du\right) dp', \qquad A_k(p) = \frac{1}{p\,L_k(p)}.$$

Converting to differential intensity per **kinetic energy per nucleus** $E = A T_n(p)$:

$$\frac{dE}{dp} = A\beta, \qquad N_E = \frac{N_p}{A\beta}, \qquad I(E) = \frac{v}{4\pi} N_E = \frac{c}{4\pi A} N_p.$$

All-particle spectrum and flux-weighted mean logarithmic mass follow directly:

$$I_{\rm all}(E) = \sum_i I_i(E), \qquad \langle \ln A \rangle(E) = \frac{\sum_i I_i(E)\,\ln A_i}{\sum_i I_i(E)}.$$

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**:
  - Steady-state, azimuthally symmetric, homogeneous isotropic halo diffusion with thin-disk sources ($h_{\rm disk} \ll H$) and no continuous energy losses (valid for hadronic nuclei above $\sim 1\text{ GeV/n}$).
  - Primary nuclei with catastrophic losses only (no secondary spallation production network from heavier parents).
- **Analytic limits verified (`verify.py` + `tests/`)**:
  - $k H \to 0$: $2 D k \coth(k H) \to 2 D / H$ (1D leaky-box escape rate).
  - Infinite uniform sheet ($\nu = \text{const}, R \to \infty$, $\sigma = \zeta = 0$): $N(0) = Q_{\rm area} H / (2 D)$ to $1.1\times 10^{-6}$.
  - High-energy diffusion-dominated slope: $I_i(E) \propto E^{-(q_i + \delta)}$ well below $E_c(Z)$.
  - Finite radial absorbing wall $N(R) = 0$ (discrete Fourier–Bessel $k_n = j_{0,n}/R$) vs. unbounded radial halo with truncated source disk ($R = 20\text{ kpc}, H = 5\text{ kpc}$): differs by only $0.07\%$ at $r_{\rm obs} = 8.5\text{ kpc}$.
- **Failure boundaries (when this method breaks)**:
  - **Leptons / electrons**: radiative synchrotron & IC cooling ($b(E) \propto E^2$) is absent; requires adding a continuous energy-loss operator.
  - **Secondary species (B, Be, Li, $\bar{p}$)**: requires coupled parent-to-daughter fragmentation source terms.
  - **Anisotropy or stochastic nearby sources**: smooth steady-state axisymmetric sources over-predict TeV–PeV dipole anisotropy and miss discrete local bursts.
  - **Trans-ballistic regime**: diffusive propagation breaks down once Larmor radius $r_g(E/Z)$ approaches the turbulence coherence length or halo height $H$.

## 4. Implementation Pitfalls & Paper Omissions Uncovered

1. **CRITICAL — Off-Axis Bessel Kernel UV Divergence**: Several papers carry over the on-axis expression $J_0[k(r_{\rm obs} - r')]$ to off-axis observers ($r_{\rm obs} > 0$). By Graf's addition theorem, the true azimuthal average of $J_0(k|\mathbf{x}-\mathbf{x}'|)$ is $J_0(k r_{\rm obs}) J_0(k r')$. Using $J_0[k(r_{\rm obs} - r')]$ off-axis yields $k S(k) \to 2 r_{\rm obs} \nu(r_{\rm obs}) \neq 0$, causing a **logarithmic UV divergence** $\int dk/k$ that inflates flux by $14\text{–}20\times$ as $k_{\max}$ grows!
2. **Trapezoid Quadrature Sensitivity Near $k = 0$**: Uniform $k$-grids waste $>90\%$ of nodes in the dead high-$k$ tail while starving $k \in [0, 4]\text{ kpc}^{-1}$, creating $O(dk^2 R^2/12)$ errors ($\sim 1.5\%$). Quadratic low-$k$ clustering (`k = k_max * linspace(0, 1, n_k + 1)**2`) drops the error by $>10^4\times$ to $\sim 10^{-6}$ at the same node count!
3. **Overflow-Free $O(N_k N_p)$ Re-Acceleration Recurrence**: Writing $x = \ln p$ and $a_k = \zeta s / L_k \le s$ guarantees $\Phi_k(x) = \int a_k dx - s x$ is non-increasing. Evaluating each step via the locally rescaled recurrence $J_{j+1} = e^{\Delta \Phi_j} J_j + \Delta x_j \,\mathrm{logmean}(\dots)$ keeps all exponentials in $(0, 1]$, eliminates $O(N_p^2)$ nested loops, and reproduces pure power laws to machine precision.
4. **Species Injection Weighting Ambiguity**: Wind-evolution tables typically report *mass* fractions $f_i$, whereas weighting injected particle numbers $\int Q_i\,dp \propto f_i$ vs. mass-to-number $f_i/A_i$ vs. energy fractions $\int A_i T_n Q_i\,dp \propto f_i$ changes heavy-nucleus (C, Fe) amplitudes at high energy by factors of $15\text{–}45\times$. Always document and audit the total kinetic power budget $\sum_i \int A_i T_n Q_i\,dp$ explicitly.
5. **He Inelastic Cross-Section Factor**: Standard Letaw et al. (1983) proton-nucleus cross-sections require the extra `0.8` multiplicative correction for Helium ($A=4$, per Thoudam & Hörandel 2013), shifting 10 GeV He flux by ~7%.

## 5. Transferable Use Cases

- Testing any new axisymmetric Galactic CR source class (star clusters, superbubbles, PWNe, microquasar populations, Galactic-center outflows) against all-particle spectra and $\langle \ln A \rangle(E)$.
- Fast semi-analytic forward models for parameter scans and degeneracy exploration ($D_0, \delta, H, \eta, E_{\max}(Z), f_{\rm CR}$) before running heavy 3D Monte Carlo or finite-difference codes.
- Independent analytic/semi-analytic verification benchmarks for 3D CR propagation solvers.

## 6. Minimal Usage Example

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
