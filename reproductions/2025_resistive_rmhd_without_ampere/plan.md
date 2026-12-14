# Reproduction Plan: Resistive Relativistic MHD without Ampère's Law

- **Paper**: Ruben Lier, Akash Jain, Jay Armas & Oliver Porth (2025), *Resistive relativistic magnetohydrodynamics without Ampère's Law*, *Phys. Rev. D* 112, 083059 (`arXiv:2501.04638v2`, DOI `10.1103/stvc-tzfh`).
- **Survey**: `scouting/surveys/2025_resistive_rmhd_without_ampere.md`
- **Target Directory**: `reproductions/2025_resistive_rmhd_without_ampere/`
- **Planned Reusable Component**: `astrolab/resistive_rmhd.py` (with `tests/test_resistive_rmhd.py`)
- **Planned Method Card**: `methods/resistive_rmhd_higher_form.md`
- **License Discipline**: The preprint (`arXiv:2501.04638v2`) and Zenodo dataset (`10.5281/zenodo.17303431`) are CC BY 4.0, whereas BHAC is GPL-3.0-or-later and no separate Apache-compatible one-form solver source is released. All code in `astrolab/resistive_rmhd.py` and `reproductions/2025_resistive_rmhd_without_ampere/` is implemented cleanly from scratch in pure NumPy/SciPy from the published equations under AstroLab's Apache-2.0 license.

## 1. Scope & Target Deliverables

### Reproduced Targets (Cold From-Scratch CPU Execution)
1. **Fig. 1 (`outputs/fig1_boosted_telegraph_1d.png`)**: Direct reproduction of Paper Fig. 1 (`b2-128.pdf`) — boosted 1D one-form telegraph wave ($u^x = 1, \Gamma = \sqrt{2}, k = 2\pi, r = \tau = 0.1, x \in [-0.5, 0.5], N_x = 128, \mathrm{CFL} = 0.3, t_{\rm end} = 0.4$) evolved via second-order TVD RK2 + Koren face reconstruction + centered dissipative interface gradients + exact Lorentz-boosted analytic ghost cells, overlaid with exact analytic solution at $t = 0.0, 0.4$, pointwise residual panel, and 1D mesh convergence ($N_x = 32, 64, 128, 256$).
2. **Fig. 2 (`outputs/fig2_rotated_telegraph_2d_convergence.png`)**: Direct reproduction of Paper Fig. 2 (`Telegraph2DboostedConvergence.pdf`) — rotated, boosted 2D one-form telegraph wave ($\tan\alpha = 2, u^y = 0.5, \Gamma = \sqrt{1.25}, k = 2\pi, r = \tau = 0.2, x \in [-0.5, 0.5], y \in [-0.25, 0.25], \mathrm{CFL} = 0.3, t_{\rm end} = 0.8$) with Tóth cell-centered Flux-Constrained Transport (FCT):
   - Log–log $L_1$ and $L_\infty$ error convergence across $N_x \times N_y$ grids confirming second-order accuracy ($p \approx 2.0$), alongside the paper's digitized vector error curve for reference.
   - 2D field snapshot and discrete FCT $\max|\nabla\cdot\mathbf{B}|$ history confirming machine-precision divergence-free preservation ($\sim 10^{-15}$).
3. **Fig. 3 (`outputs/fig3_brio_wu_shock_comparison.png`)**: Direct reproduction of Paper Fig. 3 (`BriuWu.pdf`) — transverse relativistic Brio–Wu shock tube ($\hat\gamma = 2, B^x = 0, x \in [-0.5, 0.5], t_{\rm end} = 0.4$, Left $(\rho, p, B^y) = (1, 1, 0.5)$, Right $(0.125, 0.1, -0.5)$) across all three resistivities $\eta = r \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ comparing three independently implemented solvers:
   - Explicit **One-form RMHD** ($\tau = 2r$ for $10^{-2}, 10^{-3}$ and $\tau = 4r$ for $10^{-4}$; no stiff Ampère solve),
   - **Traditional Maxwell–Ohm Resistive RMHD** using SSP2-IMEX2 implicit electric-field relaxation,
   - **Ideal RMHD** ($\eta = 0$) reference,
   with exact flux-compensated conservation checks for mass $D$, momentum $m^x$, energy $\mathcal{E}$, and magnetic flux $B^y$.
4. **Fig. 4 (`outputs/fig4_dispersion_causality_audit.png`)**: Linearized dispersion, Appendix B Eq. (B9d) causality audit, and conservative-to-primitive inversion stress test:
   - Finite-$\kappa$ Alfvén cubic dispersion transitioning from ideal $v_A\cos\theta$ to high-$\kappa$ wavefront $\sqrt{v_A^2\cos^2\theta + r/\tau}$.
   - Angular magnetosonic wavefront speeds $|W_{\rm ms}(\theta)|$ verifying the repaired Appendix B cubic ($\chi = \rho$) against the independent 6-variable generalized eigenproblem to $< 10^{-12}$, flagging the superluminal right-tube ($\tau = 2r \Rightarrow 1.3229c$) and blast-exterior ($\tau = 5r \Rightarrow 1.0300c$) states, and showing restoration of causality at $\tau = 4r$ ($0.9354c$).
   - Causality stability map in the $(\tau/r, b^2/w)$ plane and cross-check of the two Appendix F primitive inversions (`3Dui` vs. `3D-Gamma-xi-bt`) across magnetization and Lorentz factor.

### Explicitly Out of Scope (`status: partial`, `evidence_level: L4`)
- 2D AMR Komissarov cylindrical explosion at effective $512^2$ (`Fig. 4`, $2.24\times 10^8$ cell updates, with unresolved taper discontinuity in L385) and full $1024^2$ late-time Orszag–Tang plasmoid turbulence (`Figs. 5, 6, 8, 9`, $2.56\times 10^{10}$ cell updates across 3 solvers; note we still verify the Survey Section 4.5 initial energy-fraction normalization analytically in unit/verification checks).

## 2. Reusable Component Design (`astrolab/resistive_rmhd.py`)

Minkowski signature $(-, +, +, +)$, Heaviside–Lorentz units ($c = 1$, $p_{\rm mag} = b^2/2$):
1. `telegraph_modes(k, r, tau)` & `telegraph_amplitude(t, k, r, tau, f0=1.0, g0=0.0)` — Exact rest-frame telegraph eigenvalues and real amplitude across overdamped, critical ($4 r \tau k^2 = 1$), and oscillatory branches.
2. `boosted_telegraph_1d(x, t, ...)` & `rotated_boosted_telegraph_2d(x, y, t, ...)` — Exact Lorentz-boosted 1D and rotated 2D one-form telegraph solutions with consistent $(b^\mu, B^i, J^{xy})$.
3. `magnetic_four_vector(u_vec, b_vec)` & `ideal_stress_energy(rho, p, u_vec, b_vec, gamma_hat)` — Orthogonal $b^t = \mathbf{u}\cdot\mathbf{b}/\Gamma$, $b^2$, enthalpy $w$, and symmetric $T^{\mu\nu}$.
4. `magnetic_source_matrix(u_vec, r, tau)` & `solve_magnetic_time_derivative(u_vec, rhs, r, tau)` — Exact $3\times 3$ relaxation matrix $M = [\tau + (\tau - r)\mathbf{u}^2]I + (r - \tau)\mathbf{u}\mathbf{u}^{\mathsf{T}}$ and Sherman–Morrison analytic inverse.
5. `primitive_to_conserved(...)`, `conserved_to_primitive_3dui(...)`, `conserved_to_primitive_scalar(...)` — Full 11-component balance-law map and both independent Appendix F Newton–Raphson inversions (`3Dui` Eqs. F5–F6 and `3D-Gamma-xi-bt` Eqs. F1–F4).
6. `alfven_dispersion_roots(...)`, `magnetosonic_front_speeds(...)`, `linearized_front_eigenvalues(...)` — Companion-matrix Alfvén cubic, repaired vs. printed Appendix B magnetosonic cubic, and independent 6-variable generalized eigenproblem.
7. `koren_reconstruct_1d(q, axis=-1)` & `hll_flux(U_L, U_R, F_L, F_R, s_L=-1.0, s_R=1.0)` — Second-order TVD Koren face reconstruction and HLL / Lax–Friedrichs numerical flux.

## 3. Scale Ladder (`--scale test | default | paper`)

| Scale | Fig. 1 1D Grids | Fig. 2 2D Grids | Fig. 3 Brio–Wu $N_x$ | Expected Runtime |
|---|---|---|---|---:|
| `test` | `32, 64` | `16×8, 32×16` ($t=0.4$) | `64` ($t=0.15$) | `< 3 s` |
| `default` | `32, 64, 128` | `32×16, 64×32, 128×64` ($t=0.8$) | `256` ($t=0.4$) | `< 15 s` |
| `paper` | `32, 64, 128, 256` | `64×32, 128×64, 256×128` ($t=0.8$) | `512` ($t=0.4$) | `< 60 s` |

## 4. Independent Verification Plan (`verify.py`)

1. **Exact analytic telegraph & boosted PDE residuals**: Verify `telegraph_amplitude` against `scipy.linalg.expm` across overdamped, critical, and oscillatory regimes to $< 10^{-14}$; verify exact boosted 1D & rotated 2D one-form PDE residuals ($\partial_x B^x + \partial_y B^y = 0$, $\partial_t B^x - \partial_y J^{xy} = 0$, $\partial_t B^y + \partial_x J^{xy} = 0$) via complex-step derivatives to $< 10^{-13}$.
2. **Tensor algebra, source matrix & dual primitive inversions**: Verify $u_\mu b^\mu = 0$, $T^{\mu\nu}$ symmetry, $M$ analytic eigenvalues & Sherman–Morrison inverse, and cross-validate `3Dui` vs. `3D-Gamma-xi-bt` round-trips across moving, oblique, strongly magnetized, and Brio–Wu states to $< 10^{-11}$.
3. **Alfvén cubic & repaired Appendix B magnetosonic wavefronts**: Verify repaired Eq. (B9) ($\chi = \rho$) against the independent 6-variable generalized eigenproblem to $< 10^{-12}$, verify printed typo ($\chi = 1$) fails the $H = 0, \rho = 2$ control, and reproduce exact superluminal fronts $1.32288c$ (tube right, $\tau = 2r$), $0.93541c$ ($\tau = 4r$), and $1.02995c$ (blast exterior, $\tau = 5r$).
4. **Fig. 1 & Fig. 2 numerical convergence & FCT $\nabla\cdot\mathbf{B} = 0$**: Verify 1D boosted wave matches exact minimum $-6.904$ at $t=0$ and evolves accurately to $t=0.4$; verify 2D rotated boosted wave achieves second-order convergence ($p > 1.85$ in both $L_1$ and $L_\infty$) and preserves FCT $\max|\nabla\cdot\mathbf{B}| < 10^{-13}$.
5. **Fig. 3 Brio–Wu conservation, resistivity convergence & IMEX comparison**: Verify exact flux-compensated conservation of mass, momentum, energy, and $B^y$ to $< 10^{-12}$; verify both one-form and traditional IMEX converge toward the ideal RMHD profile as $\eta$ decreases from $10^{-2} \to 10^{-4}$ while remaining pressure-positive with zero inversion failures.
6. **Complete NPZ schema & Orszag–Tang energy-budget control**: Verify every array in `results.npz` is finite, shape-checked, and consistent, plus confirm the Survey Section 4.5 inferred Orszag–Tang initial energy split $(0.01085, 0.00605, 0.98310)$.

## 5. Implemented Deviations & Audit Hardening

The following adjustments were made during implementation and independent Codex audit hardening (preserving the original plan above as historical record):

- **Traditional IMEX integrator**: Replaced non-stiffly-accurate SSP2-IMEX2 assembly with L-stable stiffly accurate **ARS(2,2,2)** IMEX-RK2 (Ascher, Ruuth & Spiteri 1997) with monitored stage residual $< 10^{-12}$ and zero silent energy/momentum clipping, preventing stiff blow-up at $\eta = 10^{-4}$ ($\sigma = 10^4$).
- **One-Form temporal accuracy (H2)**: Replaced step-lagged $(u^n - u^{n-1})/\Delta t$ auxiliary derivatives (which gave 1st-order temporal convergence $p_t = 1.00$ on smooth periodic tests) with an exact local $4\times 4$ linear solve for instantaneous $(\dot{\rho}, \dot{p}, \dot{u}, \dot{b})$ from the hydrodynamic flux divergence at every RK2 stage, restoring $p_t \approx 2.0$ (`[1.90, 2.26]`) verified explicitly in `verify.py`.
- **2D FCT grids, boundary compatibility & divergence metric (H4)**: Expanded `default` to `64×32, 128×64, 256×128` and `paper` to the full 4-level paper ladder `64×32, 128×64, 256×128, 512×256`; used side-local cell-centered dissipative gradients and Carpenter–Kennedy RK2 Stage-1 ghost compatibility to eliminate boundary-ripple degradation in $L_\infty(B^x)$ through $512\times 256$; tracked exact all-stage per-corner drift $\max_{n,\mathrm{stage}} \|D_h B^{n,\mathrm{stage}} - D_h B^0\|_\infty$ separately from the $O(\Delta x^2)$ initial cell-centered sampling divergence.
- **Scale & verification details (M1–M7, L2–L5)**: `test` uses `t_bw = 0.16` (exact multiple of coarse $\Delta t$); PDE residual checks use 2nd-order central finite differences ($\le 1.7\times 10^{-10}$) alongside exact matrix-exponential checks ($\le 1.2\times 10^{-15}$); Fig. 4 focuses on the independent linearized Alfvén 3-root dispersion, repaired Eq. (B9d) wavefronts, and 31-angle $p/w = 1/3$ causality slice while the 64-state inversion stress test and Orszag–Tang audit are verified in `results.npz` and `verify.py`; digitized CC BY 4.0 paper targets live in `reference/paper_targets.json` rather than embedded in `main.py`; an HLL wave-speed sensitivity control ($s_{\max} = 1.4$ at $\eta = 10^{-2}$) is stored and overlaid in Fig. 3.
