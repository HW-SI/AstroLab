# Method: Higher-Form (One-Form Symmetry) Resistive Relativistic MHD without Ampère's Law

- **Tags**: `magnetohydrodynamics`, `plasma-physics`, `numerical-methods`, `differential-equations`
- **Source Paper(s)**:
  - Lier, Jain, Armas & Porth (2025), *Resistive relativistic magnetohydrodynamics without Ampère's Law*, *Phys. Rev. D* 112, 083059 (`arXiv:2501.04638v2`)
  - Grozdanov, Hofman & Iqbal (2017), *Generalized global symmetries and dissipative magnetohydrodynamics*, *Phys. Rev. D* 95, 096003 (one-form formulation)
  - Bemfica, Disconzi & Noronha (2018); Kovtun (2019) (BDNK first-order causal hydrodynamic frames)
  - Tóth (2000), *J. Comput. Phys.* 161, 605 (cell-centered Flux-Constrained Transport)
- **Linked Reproduction(s)**: `reproductions/2025_resistive_rmhd_without_ampere/`
- **Linked `astrolab/` Component(s)**:
  - `astrolab.fv_schemes` (`koren_reconstruct_1d`, `hll_flux`, `toth_fct_corner_emf`, `toth_fct_update_b`, `corner_div_b`, ARS(2,2,2) IMEX constants)
  - `astrolab.rmhd_constitutive` (`lorentz_from_u`, `magnetic_four_vector`, `ideal_stress_energy`, `one_form_current`, `magnetic_source_matrix`, `solve_magnetic_time_derivative`, `primitive_to_conserved`, `conserved_to_primitive_3dui`, `conserved_to_primitive_scalar`)
  - `astrolab.rmhd_waves` (`telegraph_modes`, `telegraph_amplitude`, `boosted_telegraph_1d`, `rotated_boosted_telegraph_2d`, `alfven_dispersion_roots`, `magnetosonic_front_speeds`, `linearized_front_eigenvalues`, `evolve_telegraph_1d`, `evolve_telegraph_2d_fct`, `evolve_brio_wu_ideal`, `evolve_brio_wu_oneform`, `evolve_brio_wu_imex`)

## 1. Core Idea & Physical Picture

Traditional resistive relativistic MHD evolves both the magnetic field $\mathbf{B}$ and electric field $\mathbf{E}$ via Maxwell's equations, where the Ampère–Ohm source term $-\sigma \Gamma [\mathbf{E} + \mathbf{v}\times\mathbf{B} - (\mathbf{E}\cdot\mathbf{v})\mathbf{v}]$ becomes arbitrarily stiff as conductivity $\sigma = 1/\eta \to \infty$ in near-ideal astrophysical plasmas. Standard codes must therefore solve coupled nonlinear implicit-explicit (IMEX) updates at every stage.

The **higher-form (one-form symmetry) formulation** eliminates the dynamical electric field and Ampère's law altogether by treating magnetic flux conservation $\partial_\mu J^{\mu\nu} = 0$ as the fundamental hydrodynamic conservation law paired with $\partial_\mu T^{\mu\nu} = 0$ and $\partial_\mu (\rho u^\mu) = 0$. In Minkowski signature $(-, +, +, +)$ and Heaviside–Lorentz units ($c = 1$, $p_{\rm mag} = b^2/2$), the antisymmetric two-form current $J^{\mu\nu}$ is expanded to first order in gradients around the ideal field $J_{(0)}^{\mu\nu} = u^\mu b^\nu - u^\nu b^\mu$ (with $u_\mu b^\mu = 0$) and stabilized causally via a **BDNK relaxation frame** parameter $\tau > 0$:

$$
J^{\mu\nu} = J_{(0)}^{\mu\nu} - r\,P^{\mu\rho} P^{\nu\sigma}\!\left(\partial_\rho b_\sigma - \partial_\sigma b_\rho - b_\sigma \partial_\rho \ln T + b_\rho \partial_\sigma \ln T\right) - \tau\!\left(u^\mu \partial_\lambda J_{(0)}^{\nu\lambda} - u^\nu \partial_\lambda J_{(0)}^{\mu\lambda}\right)
$$

Because $\partial_t b^k$ enters $J^{tk} = B^k$ linearly through a local $3\times 3$ relaxation matrix $M$, the entire system casts into an **11-component balance law** $\partial_t \mathbf{U} + \partial_i \mathbf{F}^i = \mathbf{S}$ with $\mathbf{U} = (D, m^k, \mathcal{E}, B^k, b^k)^{\mathsf{T}}$ and $\mathbf{S} = (0, 0, 0, 0, \dot{b}^k)^{\mathsf{T}}$—requiring **no stiff electric-field solve** and **no Ampère source term**, while preserving $\partial_i B^i = 0$ through standard Flux-Constrained Transport (FCT).

## 2. Mathematical Formulation & Algorithm

### 2.1 Explicit Magnetic Source via Analytic Sherman–Morrison Inversion

Separating all terms in $J^{ti}$ independent of $\dot{\mathbf{b}}$ into $J'^{ti}$ gives $B^i = J'^{ti} + M^i{}_j \dot{b}^j$, where

$$
M = \bigl[\tau + (\tau - r)\mathbf{u}^2\bigr] I + (r - \tau)\mathbf{u}\mathbf{u}^{\mathsf{T}}, \qquad
M^{-1} = \frac{1}{\tau + (\tau - r)\mathbf{u}^2}\!\left(I + \frac{\tau - r}{\tau}\mathbf{u}\mathbf{u}^{\mathsf{T}}\right)
$$

with longitudinal eigenvalue $\lambda_\parallel = \tau$ and transverse eigenvalue $\lambda_\perp = \tau + (\tau - r)\mathbf{u}^2$ (multiplicity 2). The explicit magnetic evolution $\dot{\mathbf{b}} = M^{-1}(\mathbf{B} - \mathbf{J}'^{\,t})$ is strictly nonsingular whenever $\tau > 0$ and $\tau + (\tau - r)\mathbf{u}^2 > 0$.

### 2.2 Instantaneous Coupled Auxiliary Time Derivatives (Second-Order RK2)

In full nonlinear evolution, $J'^{ti}$ and $J^{ij}$ depend on fluid time derivatives $\dot{u}^k$ and $\partial_t \ln T = \dot{p}/p - \dot{\rho}/\rho$. Using backward step differences $(u^n - u^{n-1})/\Delta t$ degrades coupled smooth evolution to first order in time ($p_t = 1.00$). Because the hydrodynamic fluxes $\mathbf{F}^i_{(D, m, \mathcal{E})}$ depend only on instantaneous $(\rho, p, u^k, b^k)$, solving the exact local linear system coupling $\partial_t (D, m^k, \mathcal{E}) = -\partial_i \mathbf{F}^i_{\rm hydro}$ with $B^k = J'^{tk} + M^k{}_j \dot{b}^j$ at each RK stage eliminates history lag and restores clean second-order temporal convergence ($p_t \approx 2.0$).

### 2.3 Scale-Invariant Appendix F Conservative-to-Primitive Recovery

Holding comoving $\mathbf{b}$ fixed, the preferred `3Dui` solver (Eqs. F5–F6) eliminates pressure analytically via

$$
p(\mathbf{u}) = \frac{\mathcal{E} - \Gamma D - (\Gamma^2 - \tfrac{1}{2})K_b + (\Gamma^2 + \tfrac{1}{2})b_t^2}{a_g \Gamma^2 - 1}, \qquad
\mathbf{R}(\mathbf{u}) = \bigl[D + \Gamma(a_g p + K_b - b_t^2)\bigr]\mathbf{u} - b_t \mathbf{b} - \mathbf{m} = \mathbf{0}
$$

with $a_g = \hat{\gamma}/(\hat{\gamma} - 1)$, $K_b = \mathbf{b}^2$, and $b_t = \mathbf{u}\cdot\mathbf{b}/\Gamma$, cross-checked against the independent 3-scalar `3D-Gamma-xi-bt` solver (Eqs. F1–F4). Production inversions must:

1. Normalize residuals strictly by local physical scales ($\max(\|\mathbf{m}\|, |\mathcal{E}|)$ without an absolute floor of `1.0`) to preserve exact scale invariance across arbitrary density/pressure units.
2. Independently reconstitute $(D, \mathbf{m}, \mathcal{E})$ from the recovered primitives and evaluate the Jacobian-propagated thermal-pressure condition number $\kappa_p = \|(\nabla_{\mathbf{u}} p) J^{-1}\| \cdot s_m / p$ so float64 cancellation in extreme $\Gamma \gg 1, \sigma_M \gg 1$ states is explicitly flagged rather than reported as `converged=True`.

### 2.4 Linearized Dispersion & Density-Consistent Appendix B Causality Audit

Linearizing around a static uniform background $(\rho, p, \mathbf{b}_0)$ yields:

- **Alfvén cubic**: $(1 + \tau s)(s^2 + a \kappa^2) + r \kappa^2 s = 0$ with $a = v_A^2 \cos^2\theta$, transitioning from ideal $v_A\cos\theta$ at low $\kappa$ through an overdamped 3-real-root propagation gap to the BDNK front speed $\sqrt{a + r/\tau}$ at high $\kappa$.
- **Magnetosonic wavefront cubic (density-consistent correction inferred from the linearized equations, Appendix B Eq. B9d)**: Replacing the printed unit factor in Eq. (B9d) by $\chi = \rho$ restores exact consistency (residual $\sim 10^{-14}$) with the independent 6-variable (and reduced 3-variable $W^2$) generalized eigenproblems and fixes the field-free ($H = 0, \rho \neq 1$) complex-root failure. Note that this density factor is inferred from the linearized PDEs rather than an official author erratum.

## 3. When to Use & When Not to Use

| Use When | Avoid / Caution When |
|---|---|
| Modeling relativistic magnetized plasmas (jets, black-hole accretion disks, neutron-star magnetospheres, magnetic reconnection) at moderate-to-low resistivity where eliminating Ampère stiffness simplifies explicit/GPU FVM solvers | Entering the vacuum or near-vacuum electrodynamic limit ($\eta \to \infty$): traditional Maxwell–Ohm approaches electrovacuum whereas one-form fields remain hydrodynamically coupled |
| Auditing causality, hyperbolicity, and thermal-gradient coupling ($\partial_\mu \ln T$) in BDNK-regularized relativistic MHD closures | Requiring $\Delta t \gg \tau$ in ultra-low-resistivity regimes ($\eta \lesssim 10^{-4}$): explicit evolution of $\dot{\mathbf{b}} = M^{-1}(\mathbf{B} - \mathbf{J}'^{\,t})$ still requires $\Delta t \lesssim O(\tau)$, whereas L-stable IMEX retains $\Delta t \propto \Delta x$ |
| Validating relativistic shock-capturing codes with exact Lorentz-boosted 1D/2D analytic telegraph solutions and Tóth cell-centered FCT | Assuming the Alfvén bound $\tau/r \ge 1 + \sigma_M$ guarantees magnetosonic causality: perpendicular magnetosonic fronts can exceed $c$ even when Alfvén modes are causal (e.g., Brio–Wu right state at $\tau = 2r$ gives $1.323c$, cured to $0.935c$ at $\tau = 4r$) |

## 4. Key Failure Modes & Practical Safeguards

1. **Superluminal high-frequency wavefronts & HLL speed bounds**: Always run `magnetosonic_front_speeds` across $\theta \in [0, \pi/2]$ on all initial/boundary states before fixing $\tau/r$. At $\tau = 2r$ on the Brio–Wu right state ($\max|W| = 1.323c$), $30\%$–$35\%$ of cells exceed $c$ and light-speed HLL ($s_{\max} = 1$) does not strictly bracket characteristic speeds (shifting $B^y$ by up to $0.024$ relative to $s_{\max} = 1.4$).
2. **RK2 boundary order reduction in 2D FCT**: Setting Stage-2 analytic ghost cells directly to $U_{\rm exact}(t + \Delta t)$ creates an $O(\Delta t^2/\Delta x)$ jump across the boundary face against the Stage-1 Euler interior predictor, degrading $L_\infty(B^x)$ at high resolution ($512\times 256$). Using Carpenter–Kennedy Stage-1 ghost compatibility $U_{\rm ghost}^{(1)} = U_{\rm exact}(t) + \Delta t\,\partial_t U_{\rm exact}(t)$ and side-local cell-centered dissipative gradients restores clean second-order convergence across all norms ($L_1, L_\infty$ on both $\mathbf{b}$ and $B^x$).
3. **Thermal-gradient omission**: Dropping $\partial_\mu \ln T$ from $J_{(1)}^{\mu\nu}$ shifts high-resistivity ($\eta = 10^{-2}$) one-form shocks by $\Delta B^y \approx 0.24$, collapsing the solution toward traditional Maxwell–Ohm RMHD.
4. **Overdamped Alfvén root tracking**: Inside the finite-$\kappa$ 3-real-root window, sorting by $|\mathrm{Im}\,s|$ misassigns identical roots to two branches; always track all three roots continuously by $\mathrm{Re}\,s$ and mask the propagation gap explicitly.
5. **Ill-conditioned high-$\Gamma$/high-$\sigma_M$ primitive recovery**: In float64, magnetic-energy dominance ($\sigma_M \sim 10^6, \Gamma \sim 100$) amplifies machine-epsilon residuals into $O(10\text{–}100)$ relative pressure errors; always enforce independent $T^{t\mu}$ reconstitution and $\kappa_p \varepsilon_{\rm mach}$ rejection.

## 5. Verification Benchmarks & Quick Recipe

Verified in `reproductions/2025_resistive_rmhd_without_ampere/` (`10/10` independent checks + `8/8` mutation catches):

- **Analytic telegraph & boosted PDE**: Matrix-exponential agreement $\le 1.2\times 10^{-15}$ (overdamped, critical $k = 5$, near-critical, oscillatory); boosted 1D/2D PDE residuals $\le 1.7\times 10^{-10}$.
- **Rotated 2D Tóth FCT**: Second-order convergence across $64\times 32 \to 512\times 256$ ($p_{L_1(\mathbf{b})} \approx 1.93\text{–}1.97$, $p_{L_\infty(B^x)} \approx 1.85\text{–}2.00$) with all-stage per-corner discrete $\nabla\cdot\mathbf{B}$ drift $\le 6\times 10^{-12}$.
- **Transverse Brio–Wu shock tube**: Reproduces Lier et al. Fig. 3 across $\eta \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ with reconstructed flux-compensated conservation $\le 1.1\times 10^{-14}$, IMEX stage residual $\le 7.2\times 10^{-13}$, zero silent clips, and smooth periodic One-Form temporal order $\approx 2.0$.
- **Quick usage**:

```python
import numpy as np
from astrolab.rmhd_constitutive import (
    conserved_to_primitive_3dui,
    one_form_current,
    primitive_to_conserved,
    solve_magnetic_time_derivative,
)
from astrolab.rmhd_waves import magnetosonic_front_speeds

# 1. Audit causality before choosing tau / r
wf = magnetosonic_front_speeds(rho=0.125, p=0.1, b0=-0.5, cos_theta=0.0, gamma_hat=2.0, r=0.01, tau=0.04)
assert wf.is_causal  # 0.9354c <= c (whereas tau=2r gives 1.3229c > c)

# 2. Compute explicit magnetic source b_dot = M^{-1}(B - J'^{t}) on a uniform state
u_vec = np.array([[0.3, 0.0, 0.0]])
b_vec = np.array([[0.0, 0.5, 0.0]])
B_lab = np.array([[0.0, 0.55, 0.0]])
du_dmu = np.zeros((1, 4, 3))
db_dmu_zero_dt = np.zeros((1, 4, 3))
dlnT_dmu = np.zeros((1, 4))
J_prime = one_form_current(u_vec, b_vec, du_dmu, db_dmu_zero_dt, dlnT_dmu, r=0.01, tau=0.04)
b_dot = solve_magnetic_time_derivative(u_vec, B_lab - J_prime[..., 0, 1:], r=0.01, tau=0.04)

# 3. Scale-invariant primitive recovery with T^{t mu} closure & conditioning diagnostics
U_cons = primitive_to_conserved(np.array([1.0]), np.array([1.0]), u_vec, B_lab, b_vec, gamma_hat=2.0)
rec = conserved_to_primitive_3dui(U_cons[:, 0], U_cons[:, 1:4], U_cons[:, 4], b_vec, gamma_hat=2.0)
assert np.all(rec.converged)
```
