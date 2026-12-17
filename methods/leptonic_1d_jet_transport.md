# Leptonic Transport & Dynamical-Radiative Bubbles

- **Domain**: Particle Transport & Escape
- **Tags**: `relativistic-jets`, `supernova-remnants`, `particle-transport`, `radiative-processes`, `compact-objects`
- **Source Reproduction(s)**: `reproductions/2024_ss433_jet_electron_transport/`, `reproductions/2009_pwn_dynamical_radiative_evolution/`
- **Primary Reference(s)**: H.E.S.S. Collaboration / Laura Olivera-Nieto et al. (2024), *Science* 383, 402 (`arXiv:2401.16019`); Gelfand, Slane & Zhang (2009), *ApJ* 703, 2051 (`arXiv:0904.4053`); Truelove & McKee (1999), *ApJS* 120, 299; Chevalier (2005), *ApJ* 619, 839; Blumenthal & Gould (1970), *Rev. Mod. Phys.* 42, 237; Crusius & Schlickeiser (1986), *A&A* 164, L16
- **Linked Toolkit Components**: `astrolab.leptonic_radiation`, `astrolab.transport_1d`, `astrolab.snr_interior`, `astrolab.thin_shell_bubble`, `astrolab.leptonic_bubble`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

Relativistic electron populations in extended high-energy outflows evolve under two closely linked regimes—**spatially resolved 1D transport** (microquasar and AGN jets) and **coupled 0D dynamical–radiative confinement** (pulsar wind nebulae and magnetized wind bubbles expanding inside supernova remnants):

1. **1D advection–diffusion–cooling transport**: In extended jets, synchrotron X-ray knots conflate electron density with local magnetic-field amplification ($j_{\mathrm{syn}} \propto n_e B^{(\Gamma+1)/2}$), whereas inverse-Compton (IC) $\gamma$-rays illuminate the same electrons against a much smoother ambient photon field. Evolving a localized accelerator under 1D advection $v(z)$, energy-dependent diffusion $D(E)$, and continuous synchrotron + Klein–Nishina (KN) IC cooling $b(E)$, then projecting multi-band IC intensity through instrument PSFs, separates advection from diffusion via energy-dependent spatial shrinkage. Using a deterministic, conservative operator-split PDE (implicit **Scharfetter–Gummel** spatial solver + **second-order TVD slope-limited cooling-time $\tau$-remap**) eliminates Monte Carlo noise and preserves strict non-negativity and conservation ($< 10^{-13}$) at arbitrary Péclet and cooling Courant numbers.
2. **Coupled 0D dynamical–radiative bubble evolution**: Inside a host supernova remnant (SNR), a magnetized relativistic pair bubble exchanges mechanical $P\,dV$ work with a swept-up thin shell of ejecta and shocked ISM, transitioning through four dynamical phases—free expansion, reverse-shock collision, reverberation compression (spiking $B_{\mathrm{pwn}}$ and burning off high-energy electrons), and re-expansion. Coupling a self-similar Sedov–Taylor + Truelove–McKee (TM99) SNR interior to a second-order thin-shell integrator and an exact simultaneous adiabatic–radiative Lagrangian packet solver reproduces broadband radio-to-TeV SEDs and dynamical milestones with machine-precision particle conservation and zero rebinning $E^2$ diffusion.

## 2. Mathematical & Physical Formulation

All public primitives in `astrolab.leptonic_radiation`, `astrolab.transport_1d`, `astrolab.snr_interior`, `astrolab.thin_shell_bubble`, and `astrolab.leptonic_bubble` operate in **Gaussian cgs** (`erg`, `cm`, `s`, `G`, `K`) using total relativistic electron energy $E = \gamma m_e c^2$.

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

### 2.3 Conservative 1D Operator-Split Numerics & PSF Projection

1. **Spatial advection–diffusion (Scharfetter–Gummel)**: Face flux between cells $j$ and $j+1$ with local Péclet number $\mathrm{Pe} = v\Delta z/D$ uses the Bernoulli function $B(x) = x/(e^x - 1)$:

    $$
    J_{j+1/2} = \frac{D}{\Delta z}\!\left[B(-\mathrm{Pe}_{j+1/2}) N_j - B(+\mathrm{Pe}_{j+1/2}) N_{j+1}\right]
    $$

    Pre-factorizing the block-diagonal backward-Euler matrix $(I + \Delta t \mathcal{L}_z)$ once with `scipy.sparse.linalg.splu` guarantees an M-matrix (strict non-negativity, exact boundary escape flux accounting, 2nd-order centered when $\mathrm{Pe}\ll 1$, exact upwind as $D\to 0$).

2. **Continuous cooling (second-order TVD $\tau$-remap)**: Transforming energy to the cooling-time coordinate $\tau(E) = \int_E^{E_{\mathrm{top}}} dE'/b(E')$ converts $\partial_t N + \partial_E(-bN) = 0$ into unit-speed translation $\tau \mapsto \tau + \Delta t$. Applying van Leer slope-limited piecewise-linear reconstruction with positivity cap $\lvert s_i\rvert\Delta\tau_i/2 \le \bar{u}_i$ onto exact multi-cell $\tau$-overlaps (`M_new = R_const @ M + R_slope @ slope`) eliminates first-order donor-cell dissipation and has zero CFL restriction.
3. **Flux-conserving PSF bin projection**: Piecewise-constant angular flux density integrated against a Gaussian PSF $G_\sigma$ over finite extraction bins $[c_k, d_k]$ evaluates in closed form via $H(\delta;\sigma) = \sigma[u\,\Phi(u) + \phi(u)]$ (`scipy.special.ndtr`), conserving total flux to machine precision.

### 2.4 Coupled Dynamical–Radiative Magnetized Bubble inside an SNR

1. **SNR ambient background (`astrolab.snr_interior`)**: Homologous core–envelope ejecta ($v = r/t$, flat core inside $v_t$ and power-law envelope $\rho \propto r^{-n}$ outside, $n = 9$) transitions at the reverse shock $R_{\mathrm{rs}}(t)$ (TM99 unified ejecta-dominated to Sedov–Taylor trajectory) to a shocked Sedov–Taylor interior obtained by integrating the self-similar $\gamma = 5/3$ hydrodynamic ODEs with `DOP853` from exact Rankine–Hugoniot jump conditions at $R_{\mathrm{snr}}(t)$.
2. **Conservative thin-shell dynamics (`astrolab.thin_shell_bubble`)**: A spherical wind bubble of radius $R_{\mathrm{pwn}}$ and swept-up shell mass $M_{\mathrm{sw}}$ satisfies

    $$
    \frac{dM_{\mathrm{sw}}}{dt} = 4\pi R_{\mathrm{pwn}}^2 \rho_{\mathrm{snr}}(R_{\mathrm{pwn}}, t)\,\max\!\left(v_{\mathrm{pwn}} - v_{\mathrm{snr}}(R_{\mathrm{pwn}}, t), 0\right)
    $$

    $$
    \frac{d}{dt}\!\left(M_{\mathrm{sw}} v_{\mathrm{pwn}}\right) = 4\pi R_{\mathrm{pwn}}^2 \left(P_{\mathrm{pwn}} - P_{\mathrm{snr}}(R_{\mathrm{pwn}}, t)\right) + v_{\mathrm{snr}}(R_{\mathrm{pwn}}, t)\,\frac{dM_{\mathrm{sw}}}{dt}
    $$

    integrated with a second-order midpoint scheme (`thin_shell_midpoint_step`) alongside the flux-conserving magnetic energy balance (`advance_flux_conserving_magnetic_energy`):

    $$
    \frac{dE_B}{dt} = \eta_B \dot{E}(t) - \frac{E_B}{R_{\mathrm{pwn}}}\frac{dR_{\mathrm{pwn}}}{dt}, \qquad P_{\mathrm{pwn}} = P_B + P_e = \frac{E_B + E_e}{3 V_{\mathrm{pwn}}}, \qquad V_{\mathrm{pwn}} = \frac{4\pi}{3} R_{\mathrm{pwn}}^3
    $$

    Here $P_B = E_B/(3V_{\mathrm{pwn}}) = B^2/(24\pi)$ (isotropic tangled field) satisfies the exact adiabatic work identity $dE_B = -P_B\,dV_{\mathrm{pwn}}$ under $E_B \propto R_{\mathrm{pwn}}^{-1}$.
3. **Exact simultaneous adiabatic–radiative lepton evolution (`astrolab.leptonic_bubble`)**: For a bubble changing radius from $R_0$ to $R_1$ over $\Delta t$ ($\alpha = \ln(R_1/R_0)/\Delta t$), each relativistic electron packet obeys the exact Riccati ODE $\dot{E} = -\alpha E - b(E) E^2$ with closed-form solution and exact radiative shutoff at $E = m_e c^2$:
   - **Downward crossing** ($E_0 > m_e c^2$, $E_{\mathrm{raw}} \le m_e c^2$): solves analytically for the exact crossing time $s_* \in [0, \Delta t]$; under expansion/fixed radius it stops radiating at $s_*$, whereas under compression ($b m_e c^2 \ge \lvert\alpha\rvert$) it remains in the exact time-step-invariant Filippov sliding mode $E(t) = m_e c^2$ with $W_{\mathrm{ad}} = x_2 m_e c^2$ and $E_{\mathrm{rad}} = -x_2 m_e c^2$.
   - **Upward crossing** ($E_0 < m_e c^2$, $\alpha < 0$, $E_0 e^{-\alpha\Delta t} > m_e c^2$): integrates purely adiabatically to $s_\uparrow = \Delta t\ln(E_0/m_e c^2)/(\alpha\Delta t)$, then hands the remainder at $E = m_e c^2$ to the radiative branch.
   - **Zero-diffusion Lagrangian cohorts**: Newly injected power-law electrons are evolved via composite cooling-age Gauss–Legendre quadrature (`continuous_injection_cooled_bins`) and coalesced onto log-energy bins by number- and energy-conserving bin means (`coalesce_lagrangian_packets`), eliminating fixed-grid rebinning $E^2$ diffusion while retaining machine-precision particle and energy ledgers.
   - **Minimum-energy inversion**: For a broken synchrotron spectrum $(\nu_b, L_{\nu_b}, \alpha_{\mathrm{low}}, \alpha_{\mathrm{high}})$ with $\alpha_{\mathrm{high}} < -0.5 < \alpha_{\mathrm{low}}$, `chevalier_minimum_energy` implements Chevalier (2005) Eqs. (45–46) to invert $(E_{\min}, B_{\min})$ directly.

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**:
  - *1D transport*: Relativistic leptons ($\gamma \gg 1$) in optically thin, mildly relativistic or non-relativistic flows ($\Gamma_{\mathrm{bulk}} \approx 1$, negligible Doppler beaming and light-travel delay), isotropic pitch angles and seed photons, negligible synchrotron self-Compton (SSC), and 1D longitudinal dominance.
  - *0D dynamical–radiative bubble*: Spherically symmetric thin swept-up shell, uniform internal magnetic field $B_{\mathrm{pwn}}$ and relativistic pressure $P_{\mathrm{pwn}}$ (sound-crossing time $\ll$ expansion age), non-radiative host SNR ($t < t_{\mathrm{rad}}$), optically thin radiation (with optional synchrotron self-absorption cut), and negligible 2D/3D Rayleigh–Taylor mixing or spatial particle escape.
- **Analytic limits verified in `verify.py` and `tests/`**:
  - *1D transport*: Pure advection + quadratic cooling $N(E,z) = q(E_i)/[v(z)(1-aE\tau(z))^2]$ (`0.48%`), loss-free $v_{j+1/2}N_j = q$ (`1.2e-14`), pure diffusion variance $2Dt$ (`0.00%`), cooled variance $\frac{1}{2}\lambda^2(E,E_i)$ (`0.21%`), radiative closure $\int k R_{\mathrm{syn}}\,dk = b_{\mathrm{syn}}$ (`2.9e-5`), Thomson $b_{\mathrm{IC}}/b_{\mathrm{syn}} = U_{\mathrm{ph}}/U_B$ (`2e-5`), deep-KN photon-moment closure (`4.1e-3`), finite-age one-zone match (`0.19%` cooled, `1.35%` across $3.13\,\mathrm{TeV}$ break), particle conservation (`2.3e-14`), energy balance (`0.05%`), and PSF box-flux closure (`0.18%`).
  - *0D PWN/bubble*: $n=9$ ejecta integrals (`1.45e-16` mass, `0.0` energy), Sedov–Taylor Rankine–Hugoniot jump (`1.48e-16`) & mass/energy integrals (`2.1–4.6e-6`), Chevalier early expansion slope (`1.19988`, amplitude `0.041%`), isolated thin-shell momentum (`1.40e-15`) & internal-energy conservation (`1.75e-15`), Lagrangian particle conservation (`3.64e-16`), Chevalier (2005) Eq. (46) inversion (`5.9e-16`), and 4-phase SNR–PWN milestones ($t_{\mathrm{col}}, t_{c1}, R_{\min}, B_{\max}, P_{\max}, R_{\mathrm{re}}$).
- **Regimes where it breaks down**:
  - Relativistic bulk flows ($\Gamma_{\mathrm{bulk}} \gtrsim 2$) require co-moving/observer frame Doppler transformations and light-travel retardation.
  - High compactness (blazar cores, inner microquasar jets, very young Crab-like PWNe at $\lesssim 100\,\mathrm{yr}$) requires self-consistent SSC and $\gamma\gamma$ pair attenuation.
  - Spatially varying $B(z)$ or $n_{\mathrm{seed}}(\epsilon, z)$ in 1D jets requires generalizing $b(E) \to b(E, z)$ beyond a spatially uniform remap matrix; asymmetric pulsar kicks, SNR radiative cooling ($t \gtrsim t_{\mathrm{rad}}$), or strong post-collision Rayleigh–Taylor disruption break the 0D thin-shell bubble approximation.
  - Limited spectral or spatial observables alone cannot break all degeneracies among flow speed, $B$, $D(E)$, and injection cutoffs without external multi-wavelength anchors.

## 4. Implementation Pitfalls & Paper Omissions

1. **First-order donor-cell cooling bias (1D PDE)**: Repeated tiny piecewise-constant remaps in $\ln E$ or $\tau$ accumulate $O(\Delta\ln E)$ numerical dissipation ($\sim 5\%$ at $N_E = 220$) that **grows** as $N_t$ increases. Upgrading to van Leer TVD slope-limited $\tau$-remap drops the high-energy error $87\times$ (to $0.06\text{–}0.19\%$) and converges cleanly as $N_t$ increases.
2. **Spurious adiabatic heating in decelerating 1D channels**: Using $dv/dz < 0$ alone for $\nabla\cdot\mathbf{v}$ artificially heats electrons in an incompressible widening jet ($A v = \mathrm{const} \implies \nabla\cdot\mathbf{v} = 0$).
3. **Deep-KN recoil peak quadrature**: For $\xi \gg 1$, $k R_{\mathrm{IC}}(k, E)$ spikes sharply near $k \to E\xi/(1+\xi)$; uniform log-$k$ grids miss the peak by $>10\%$ unless nodes are clustered near $E$ (or `ic_loss_rate` uses the exact $q$-substitution $q = q_{\min} + (1-q_{\min})u^2$).
4. **Right-tail cancellation in closed-form Gaussian PSF integrals**: Evaluating $H(d-a) - H(c-a) - H(d-b) + H(c-b)$ for $c \ge b$ cancels large linear $\delta$ terms to $\pm 10^{-16}$; substituting $H(\delta) = \delta + H(-\delta)$ when $c \ge b$ cancels $\delta$ algebraically and keeps tails strictly non-negative to $10^{-119}$.
5. **Half-cell point-source bias & finite-volume moments**: Depositing a point source at $z=0$ via `argmin` onto a face-centered grid introduces a resolution-dependent $-\Delta z/2$ shift; linear 2-cell deposition preserves both 0th and 1st moments strictly.
6. **External-input sensitivity vs. numerical error**: Analytic approximations to tabulated Galactic ISRF and X-ray deceleration profiles shift 10 TeV IC SEDs by $\sim 10\%$ and low-band peaks by $\sim 20\%$—much larger than $< 0.3\%$ numerical grid error—and must be reported separately.
7. **Fixed-grid rebinning $E^2$ diffusion & rest-energy borrowing (0D bubble)**: Repeatedly re-projecting a cooled electron spectrum onto fixed log-energy bins spreads particles upward across the steep cooling cutoff, biasing $P_{\mathrm{syn}} \propto E^2$ and bolometric closure; near $E = m_e c^2$, projecting floor-cooled particles onto straddling bin centers ($c_j < m_e c^2 < c_{j+1}$) re-injects weight above $m_e c^2$ and repeatedly radiates rest energy across steps. Using Lagrangian packets with bin-mean coalescing (`evolve_lagrangian_packets`, `coalesce_lagrangian_packets`) eliminates upward $E^2$ diffusion, and carrying an explicit rest-energy reservoir (`n_rest_res` in `evolve_electron_population_step`) guarantees strict call-grouping invariance (`1x100 == 2x50 == 100x1`) with zero rest-energy radiation.
8. **Magnetic pressure EOS vs. flux-conservation work ($B^2/8\pi$ vs. $B^2/24\pi$)**: Pairing flux-conserving magnetic evolution $E_B \propto R^{-1}$ with a $P_B = B^2/(8\pi) = E_B/V$ pressure term violates $dE_B = -P_B\,dV$ by a factor of 3 and creates a $22\text{–}49\times$ larger non-conservative mechanical work defect across PWN expansion and reverberation; isotropic tangled fields require $P_B = E_B/(3V) = B^2/(24\pi)$ for thermodynamic closure.
9. **Moving-medium swept-mass rate and kinematic closure**: Replacing the relative-velocity flux $\max(v_{\mathrm{pwn}} - v_{\mathrm{snr}}, 0)$ by $v_{\mathrm{pwn}}$ overestimates swept ejecta mass in the expanding homologous wind ($v_{\mathrm{ej}} = R_{\mathrm{pwn}}/t$); similarly, updating $R_{\mathrm{pwn}}$ independently of the momentum-conserving velocity $v_{\mathrm{pwn}}$ breaks kinematic closure.
10. **Simultaneous cooling–compression boundary at $E = m_e c^2$**: Operator-splitting radiative cooling and adiabatic compression across the radiative floor $E = m_e c^2$ causes step-size-dependent oscillations and missed upward crossings. Exact analytical downward and upward crossing times plus the Filippov sliding mode $E(t) = m_e c^2$ ensure machine-precision (`< 1e-14`) 1-step vs. 100-substep invariance across both strong and weak magnetic fields.
11. **Monochromatic vs. isotropic synchrotron SED kernel**: Monochromatic $\delta(\nu - \nu_c)$ approximations sharpen high-energy cutoffs and shift broadband spectral breaks relative to the exact isotropic Crusius–Schlickeiser kernel; bolometric closure against instantaneous $\sum N_i P_{\mathrm{syn}}(E_i)$ should always be checked explicitly.

## 5. Transferable Use Cases (Where Else This Applies)

- **Pulsar Wind Nebulae (PWNe), composite SNRs & TeV halos**: Full lifetime dynamical–radiative evolution from free expansion through reverse-shock reverberation and re-expansion (radio-to-PeV SEDs, magnetic-field evolution, and energy-dependent spatial shrinkage).
- **Microquasar & AGN large-scale jets**: Multi-wavelength SED modeling and knot/lobe morphology inversion (testing shock vs. distributed acceleration and advection vs. diffusion).
- **Stellar-wind bubbles, magnetar-powered supernovae & jet cocoons**: Any pressure-driven magnetized relativistic thin shell sweeping up a stratified or self-similar ambient medium while cooling via synchrotron and KN IC.
- **Complementary to `methods/thin_disk_cr_transport.md`**: While thin-disk and SNR shock CR transport focus on diffusive acceleration and lossless hadronic propagation, this playbook covers radiative leptonic cooling, Klein–Nishina emission, 1D morphological projection, and coupled 0D dynamical–radiative bubble evolution.

## 6. Minimal Usage Examples

### 6.1 1D Finite-Age Advection–Diffusion–Cooling Transport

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
print("1D number conservation error:", sol["ledger"]["relative_number_error"])
```

### 6.2 Coupled 0D Dynamical–Radiative PWN Bubble Step

```python
import numpy as np
from astrolab import leptonic_bubble as lb
from astrolab import snr_interior as snr
from astrolab import thin_shell_bubble as tsb

# 1. Initialize thin-shell PWN inside an n = 9 core-envelope SNR (1e51 erg, 8 Msun, n_ISM = 0.1 cm^-3)
m_sun_g, pc_to_cm = 1.98847e33, 3.085677581491367e18
e_sn, m_ej, rho_ism = 1.0e51, 8.0 * m_sun_g, 0.1 * snr.M_P_G
edot0, tau_sd, eta_b = 1.0e40, 500.0 * snr.YR_TO_S, 1.0e-3
t0, dt = 10.0 * snr.YR_TO_S, 1.0 * snr.YR_TO_S

r0_arr, v0_arr = tsb.chevalier_early_pwn_radius(t0, e_sn, m_ej, edot0)
r0, v0 = float(r0_arr), float(v0_arr)
m_sw0 = float(snr.ejecta_core_envelope_enclosed_mass(r0, t0, e_sn, m_ej, outer_index=9.0))
e_pwn0 = tsb.initial_adiabatic_bubble_energy(t0, edot0, tau_sd)
e_b0, e_e0 = eta_b * e_pwn0, (1.0 - eta_b) * e_pwn0

# 2. Advance thin shell & flux-conserving magnetic energy across one step
amb = snr.snr_ambient_state(r0, t0, e_sn, m_ej, rho_ism)
p_pwn0 = float(tsb.bubble_magnetic_pressure(e_b0, r0)) + e_e0 / (4.0 * np.pi * r0**3)
r1, v1, m_sw1, _, _ = tsb.thin_shell_step(
    r0, v0, m_sw0, p_pwn0, amb["rho_g_cm3"], amb["v_cm_s"], amb["p_dyn_cm2"], dt
)
de_inj = tsb.pulsar_spindown_energy_integral(t0, t0 + dt, edot0, tau_sd)
e_b1, _ = tsb.advance_flux_conserving_magnetic_energy(e_b0, eta_b * de_inj, r0, r1)
b_mid = float(tsb.bubble_magnetic_field(0.5 * (e_b0 + e_b1), 0.5 * (r0 + r1)))

# 3. Continuous-injection cooled Lagrangian cohort + broadband synchrotron/IC SED
edges, _ = lb.build_log_energy_bins(1.0e-11, 2.0e3, 140)
cohort = lb.continuous_injection_cooled_bins(
    edges,
    (1.0 - eta_b) * de_inj,
    511.0 * lb.KEV_TO_ERG,
    500.0e9 * lb.KEV_TO_ERG,
    1.6,
    r0,
    r1,
    b_mid,
    dt,
)
n_bin, _, _ = lb.project_packets_to_bins(cohort["pkt_e_erg"], cohort["pkt_n"], edges)
nu = np.geomspace(1.0e8, 1.0e27, 200)
syn, ic, tot = lb.bubble_broadband_sed(edges, n_bin, b_mid, nu)
print(f"R1 = {r1 / pc_to_cm:.4f} pc, B = {b_mid * 1e6:.1f} uG, peak nuLnu = {tot.max():.2e} erg/s")
```
