# 1D Leptonic Transport

- **Domain**: Particle Transport & Escape
- **Tags**: `relativistic-jets`, `particle-transport`, `radiative-processes`, `compact-objects`
- **Source Reproduction(s)**: `reproductions/2024_ss433_jet_electron_transport/`
- **Primary Reference(s)**: H.E.S.S. Collaboration / Laura Olivera-Nieto et al. (2024), *Science* 383, 402 (`arXiv:2401.16019`); Blumenthal & Gould (1970), *Rev. Mod. Phys.* 42, 237; Crusius & Schlickeiser (1986), *A&A* 164, L16
- **Linked Toolkit Components**: `astrolab.leptonic_radiation`, `astrolab.transport_1d`
- **Verification Level**: `L4`
- **Planned Extensions (Queue Merges)**: Time-dependent dynamical–radiative PWN evolution inside an SNR reverse shock (Gelfand, Slane & Zhang 2009) will merge into this leptonic evolution & radiation family.

## 1. Core Idea (What Problem It Solves)

In extended non-thermal outflows (microquasar jets, pulsar wind nebulae, supernova remnant shells), synchrotron X-ray knots conflate electron density with local magnetic-field amplification ($j_{\mathrm{syn}} \propto n_e B^{(\Gamma+1)/2}$), whereas inverse-Compton (IC) $\gamma$-rays illuminate the same electrons against a much smoother ambient photon field. By evolving a localized relativistic electron accelerator forward in time under 1D advection $v(z)$, energy-dependent diffusion $D(E)$, and continuous synchrotron + Klein–Nishina (KN) IC cooling $b(E)$, and projecting the resulting multi-band IC intensity through instrument PSFs, the energy-dependent spatial shrinkage of $\gamma$-ray emission directly separates advection from pure diffusion and constrains the downstream flow speed.

Replacing noisy Monte Carlo packet pushing with a deterministic, conservative operator-split PDE combining an implicit **Scharfetter–Gummel** spatial solver and a **second-order TVD slope-limited cooling-time ($\tau$) remap** eliminates sampling noise, preserves strict non-negativity and particle conservation ($< 10^{-13}$) at arbitrary Péclet and cooling Courant numbers, and runs in seconds on CPU.

## 2. Mathematical & Physical Formulation

All public primitives in `astrolab.leptonic_radiation` and `astrolab.transport_1d` operate in **Gaussian cgs** (`erg`, `cm`, `s`, `G`, `K`) using total ultrarelativistic electron energy $E = \gamma m_e c^2$.

### 2.1 Governing 1D Conservation Law

For cross-section-integrated electron line density $N(E, z, t) = d^2 N_e / (dz\,dE)$ ($\mathrm{cm}^{-1}\,\mathrm{erg}^{-1}$) and continuous loss rate $b(E) = -\dot{E} > 0$:

$$
\partial_t N + \partial_z\!\left(v(z)N - D(E)\,\partial_z N\right) + \partial_E\!\left(-b(E)N\right) = q(E)\,\delta_{\mathrm{D}}(z)\,\mathbf{1}_{(0,T)}(t)
$$

with power-law diffusion $D(E) = D_*(E/E_*)^\delta$ and exponential-cutoff injection $q(E) = K E^{-\Gamma_e}\exp(-E/E_{\mathrm{cut}})$ normalized above $E_{\min}$ so $\int_{E_{\min}}^\infty E q(E)\,dE = L_e$.

For an incompressible variable-width channel ($A(z)v(z) = \mathrm{const}$), $\nabla\cdot\mathbf{v} = A^{-1}d(Av)/dz = 0$ yields zero adiabatic loss; only expanding non-decelerating channels add $\dot{E}_{\mathrm{ad}} = -(E/3)\nabla\cdot\mathbf{v}$.

### 2.2 Isotropic Synchrotron & Klein–Nishina Inverse Compton

- **Synchrotron**: Isotropic pitch-angle loss rate $b_{\mathrm{syn}}(E,B) = \frac{4}{3}\sigma_T c (B^2/8\pi)\gamma^2\beta^2$ and exact Crusius–Schlickeiser photon rate per electron ($\mathrm{s}^{-1}\,\mathrm{erg}^{-1}$):

$$
R_{\mathrm{syn}}(k, E) = \frac{\sqrt{3}\,e^3 B}{m_e c^2 h k}\,G_{\mathrm{iso}}\!\left(\frac{k}{k_{c,\max}}\right), \qquad k_{c,\max} = \frac{3 e h B}{4\pi m_e c}\gamma^2
$$

$$
G_{\mathrm{iso}}(x) = \frac{x^2}{2}\!\left[K_{4/3}\!\left(\frac{x}{2}\right)K_{1/3}\!\left(\frac{x}{2}\right) - \frac{3}{5}\frac{x}{2}\!\left(K_{4/3}^2\!\left(\frac{x}{2}\right) - K_{1/3}^2\!\left(\frac{x}{2}\right)\right)\right]
$$

- **Klein–Nishina IC (Blumenthal & Gould 1970)**: For differential seed photon density $n(\epsilon)$ ($\mathrm{cm}^{-3}\,\mathrm{erg}^{-1}$), $\xi = 4\gamma\epsilon/(m_e c^2)$, and $q = k / [\xi(E - k)] \in [1/(4\gamma^2), 1]$ ($0 < k < E$):

$$
R_{\mathrm{IC}}(k, E) = \frac{3\sigma_T c}{4\gamma^2}\int \frac{n(\epsilon)}{\epsilon}\,G(q,\xi)\,d\epsilon, \qquad G(q,\xi) = 2q\ln q + (1+2q)(1-q) + \frac{(\xi q)^2(1-q)}{2(1+\xi q)}
$$

$$
b_{\mathrm{IC}}(E) = \iint (k - \epsilon)\,\frac{3\sigma_T c}{4\gamma^2}\frac{n(\epsilon)}{\epsilon}G(q,\xi)\,dk\,d\epsilon
$$

- **Finite-age one-zone benchmark** (spatially integrated no-escape limit):

$$
N_{\mathrm{tot}}(E, T) = \frac{1}{b(E)}\int_E^{E_u(E, T)} q(E')\,dE', \qquad \int_E^{E_u}\frac{dE'}{b(E')} = T
$$

### 2.3 Conservative Operator-Split Numerics & PSF Projection

1. **Spatial advection–diffusion (Scharfetter–Gummel)**: Face flux between cells $j$ and $j+1$ with local Péclet number $\mathrm{Pe} = v\Delta z/D$ uses the Bernoulli function $B(x) = x/(e^x - 1)$:

    $$
    J_{j+1/2} = \frac{D}{\Delta z}\!\left[B(-\mathrm{Pe}_{j+1/2}) N_j - B(+\mathrm{Pe}_{j+1/2}) N_{j+1}\right]
    $$

    Pre-factorizing the block-diagonal backward-Euler matrix $(I + \Delta t \mathcal{L}_z)$ once with `scipy.sparse.linalg.splu` guarantees an M-matrix (strict non-negativity, exact boundary escape flux accounting, 2nd-order centered when $\mathrm{Pe}\ll 1$, exact upwind as $D\to 0$).

2. **Continuous cooling (second-order TVD $\tau$-remap)**: Transforming energy to the cooling-time coordinate $\tau(E) = \int_E^{E_{\mathrm{top}}} dE'/b(E')$ converts $\partial_t N + \partial_E(-bN) = 0$ into unit-speed translation $\tau \mapsto \tau + \Delta t$. Applying van Leer slope-limited piecewise-linear reconstruction with positivity cap $|s_i|\Delta\tau_i/2 \le \bar{u}_i$ onto exact multi-cell $\tau$-overlaps (`M_new = R_const @ M + R_slope @ slope`) eliminates first-order donor-cell dissipation and has zero CFL restriction.
3. **Flux-conserving PSF bin projection**: Piecewise-constant angular flux density integrated against a Gaussian PSF $G_\sigma$ over finite extraction bins $[c_k, d_k]$ evaluates in closed form via $H(\delta;\sigma) = \sigma[u\,\Phi(u) + \phi(u)]$ (`scipy.special.ndtr`), conserving total flux to machine precision.

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**: Relativistic leptons ($\gamma \gg 1$) in optically thin, mildly relativistic or non-relativistic flows ($\Gamma_{\mathrm{bulk}} \approx 1$, negligible relativistic Doppler beaming and light-travel delay), isotropic pitch angles and seed photons, negligible synchrotron self-Compton (SSC), and 1D longitudinal dominance.
- **Analytic limits verified in `verify.py` and `tests/`**:
  - Pure advection + quadratic cooling $N(E,z) = q(E_i)/[v(z)(1-aE\tau(z))^2]$ (`0.48%`) and loss-free $v_{j+1/2}N_j = q$ (`1.2e-14`).
  - Pure diffusion variance $2Dt$ (`0.00%`) and cooled variance $\frac{1}{2}\lambda^2(E,E_i)$ (`0.21%`).
  - Radiative closure $\int k R_{\mathrm{syn}}\,dk = b_{\mathrm{syn}}$ (`2.9e-5`), Thomson $b_{\mathrm{IC}}/b_{\mathrm{syn}} = U_{\mathrm{ph}}/U_B$ (`2e-5`), and deep-KN photon-moment closure (`4.1e-3`).
  - Exact finite-age one-zone match (`0.19%` cooled, `1.35%` across the $3.13\,\mathrm{TeV}$ cooling break), particle conservation (`2.3e-14`), continuous energy balance (`0.05%`), and full-domain PSF box-flux closure (`0.18%`).
- **Regimes where it breaks down**:
  - Relativistic jets with strong bulk Doppler boosting ($\Gamma_{\mathrm{bulk}} \gtrsim 2$) require co-moving/observer frame transformations and light-travel retardation.
  - High compactness (blazar cores, inner microquasar jets) requires self-consistent SSC and $\gamma\gamma$ pair attenuation.
  - Spatially varying $B(z)$ or $n_{\mathrm{seed}}(\epsilon, z)$ requires generalizing $b(E) \to b(E, z)$ (no longer a single spatially uniform remap matrix).
  - Three energy-band 1D profiles alone cannot uniquely break degeneracies among $v(z)$, $B$, $D(E)$, and injection location without external multi-wavelength anchors.

## 4. Implementation Pitfalls & Paper Omissions

1. **First-order donor-cell cooling bias**: Repeated tiny piecewise-constant remaps in $\ln E$ or $\tau$ accumulate $O(\Delta\ln E)$ numerical dissipation ($\sim 5\%$ at $N_E = 220$) that **grows** as $N_t$ increases. Upgrading to van Leer TVD slope-limited $\tau$-remap drops the high-energy error $87\times$ (to $0.06\text{–}0.19\%$) and converges cleanly as $N_t$ increases.
2. **Spurious adiabatic heating in decelerating channels**: Using $dv/dz < 0$ alone for $\nabla\cdot\mathbf{v}$ artificially heats electrons in an incompressible widening jet ($A v = \mathrm{const} \implies \nabla\cdot\mathbf{v} = 0$).
3. **Deep-KN recoil peak quadrature**: For $\xi \gg 1$, $k R_{\mathrm{IC}}(k, E)$ spikes sharply near $k \to E\xi/(1+\xi)$; uniform log-$k$ grids miss the peak by $>10\%$ unless nodes are clustered near $E$ (or `ic_loss_rate` uses the exact $q$-substitution $q = q_{\min} + (1-q_{\min})u^2$).
4. **Right-tail cancellation in closed-form Gaussian PSF integrals**: Evaluating $H(d-a) - H(c-a) - H(d-b) + H(c-b)$ for $c \ge b$ cancels large linear $\delta$ terms to $\pm 10^{-16}$; substituting $H(\delta) = \delta + H(-\delta)$ when $c \ge b$ cancels $\delta$ algebraically and keeps tails strictly non-negative to $10^{-119}$.
5. **Half-cell point-source bias & finite-volume moments**: Depositing a point source at $z=0$ via `argmin` onto a face-centered grid introduces a resolution-dependent $-\Delta z/2$ shift; linear 2-cell deposition preserves both 0th and 1st moments strictly. Similarly, computing spatial moments of binned fluxes requires exact cell widths (`cell_widths`) rather than trapezoidal endpoint halving.
6. **External-input sensitivity vs. numerical error**: Analytic approximations to tabulated Galactic ISRF (Fig. S9) and X-ray deceleration shapes (Fig. S14) shift 10 TeV IC SEDs by $\sim 10\%$ and low-band peaks by $\sim 20\%$—much larger than our $< 0.3\%$ numerical grid error—and must be reported separately.

## 5. Transferable Use Cases (Where Else This Applies)

- **Pulsar Wind Nebulae (PWNe) & TeV halos**: Energy-dependent X-ray and TeV $\gamma$-ray radial shrinkage around pulsars (synchrotron + IC against CMB/ISRF with advection + Bohm/Kolmogorov diffusion).
- **Microquasar & AGN large-scale jets**: Multi-wavelength SED modeling and knot/lobe morphology inversion (testing shock vs. distributed acceleration and advection vs. diffusion).
- **Supernova remnant (SNR) leptonic shells & runaway electron halos**: Finite-age cooling breaks ($E_b \propto B^{-2}T^{-1}$), escape budgets, and spatially resolved X-ray/$\gamma$-ray profiles.
- **Complementary to `methods/thin_disk_cr_transport.md`**: While thin-disk CR transport solves steady-state axisymmetric nuclear diffusion without radiative cooling, this method handles finite-age leptonic radiative losses, Klein–Nishina emission, and 1D morphological projection.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import leptonic_radiation as lr
from astrolab import transport_1d as t1d

# 1. Build composite ambient radiation field (CMB + FIR) & total cooling rate at B = 20 uG
seed_e = np.geomspace(1e-16, 2e-11, 200)
n_seed = lr.composite_thermal_field(seed_e, [(2.725, None), (34.0, 0.65 * lr.EV_TO_ERG)])
e_edges = np.geomspace(10.0 * lr.MEV_TO_ERG, 6e3 * lr.TEV_TO_ERG, 221)
e_centers = np.sqrt(e_edges[:-1] * e_edges[1:])
b_edges = lr.synchrotron_loss_rate(e_edges, 20e-6) + lr.ic_loss_rate(e_edges, seed_e, n_seed)

# 2. Solve conservative 1D finite-age advection-diffusion-cooling PDE (10 kyr)
z_edges = np.linspace(-40.0, 160.0, 401) * lr.PC_TO_CM
z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
q_e = lr.cutoff_power_law_injection(e_centers, 2.0, 631.0 * lr.TEV_TO_ERG, 1.287e36, 10.0 * lr.MEV_TO_ERG)
src = np.zeros((e_centers.size, z_centers.size))
j = int(np.searchsorted(z_centers, 0.0))
src[:, j - 1] = 0.5 * q_e * np.diff(e_edges)
src[:, j] = 0.5 * q_e * np.diff(e_edges)

sol = t1d.solve_advection_diffusion_cooling_1d(
    z_edges_cm=z_edges,
    energy_edges_erg=e_edges,
    velocity_faces_cm_s=np.full(z_edges.size, 0.061 * lr.C_CGS),
    diffusion_cm2_s=4.7e27 * (e_centers / (100.0 * lr.TEV_TO_ERG)) ** (1.0 / 3.0),
    loss_rate_edges_erg_s=b_edges,
    source_rate_per_cell=src,
    total_time_s=1e4 * lr.YR_TO_S,
    n_steps=800,
)
print("Number conservation error:", sol["ledger"]["relative_number_error"])
```
