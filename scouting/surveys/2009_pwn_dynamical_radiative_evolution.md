# Stage 1 Survey — Gelfand, Slane & Zhang (2009)

- **Paper**: Joseph D. Gelfand, Patrick O. Slane & Weiqun Zhang (2009), *"A Dynamical Model for the Evolution of a Pulsar Wind Nebula inside a Non-Radiative Supernova Remnant"*, *ApJ* **703**, 2051 (`arXiv:0904.4053`)
- **Slug**: `2009_pwn_dynamical_radiative_evolution`
- **Source Material**: `arXiv:0904.4053` LaTeX source (`ms.tex`, 1,811 lines, Tables 1–3, Appendices A & B) + 31 figure files (`504x360` color-coded dynamical/luminosity plots and SED panels).
- **Target Scope**: `partial / L4` (exact self-similar Sedov–Taylor + Truelove–McKee SNR interior, coupled dynamical-radiative PWN thin-shell evolution through all 4 evolutionary phases—initial expansion, reverse-shock collision & first compression, re-expansion, and second compression—with explicit `paper` vs. thermodynamically consistent `isotropic` magnetic-pressure branches, full broadband synchrotron + CMB-IC SED evolution, and Rayleigh–Taylor instability diagnostics).

---

## 1. Core 4-Phase Physical Picture & Baseline Trial Parameters (Table 2)

A newly born pulsar injects relativistic electrons/positrons ($\eta_e$) and magnetic field ($\eta_B$) at spin-down rate $\dot{E}(t) = \dot{E}_0 (1 + t/\tau_{\rm sd})^{-(p+1)/(p-1)}$ into a uniform magnetized PWN surrounded by a thin swept-up ejecta shell of radius $R_{\rm pwn}(t)$, mass $M_{\rm sw,pwn}(t)$, and velocity $v_{\rm pwn}(t)$ inside an expanding core-collapse SNR:

| Parameter | Symbol | Baseline Value (Table 2) | Units |
|---|---|---:|---|
| Supernova kinetic energy | $E_{\rm sn}$ | $10^{51}$ | erg |
| Ejecta mass | $M_{\rm ej}$ | $8$ | $M_\odot$ |
| Ambient ISM number density | $n_{\rm ism}$ ($\rho_{\rm ISM} = m_p n_{\rm ism}$) | $0.1$ | $\mathrm{cm}^{-3}$ |
| Pulsar braking index | $p$ | $3.00$ | — |
| Spin-down timescale | $\tau_{\rm sd}$ | $500$ | yr |
| Initial spin-down luminosity | $\dot{E}_0$ | $10^{40}$ | $\mathrm{erg\,s^{-1}}$ |
| Pulsar space velocity | $v_{\rm psr}$ | $120$ | $\mathrm{km\,s^{-1}}$ |
| Electron / ion / magnetic injection fractions | $\eta_e, \eta_i, \eta_B$ | $0.999, 0, 0.001$ | — |
| Injected electron energy bounds & index | $E_{e,\min}, E_{e,\max}, \gamma_e$ | $511\,\mathrm{keV}, 500\,\mathrm{TeV}, 1.6$ | — |

The trial model evolves through four distinct phases until SNR radiative onset ($t_{\rm rad} \approx 98.1\,\mathrm{kyr}$):
1. **Initial free expansion** ($t < t_{\rm col} \approx 4.5\,\mathrm{kyr}$): PWN expands into cold unshocked homologous core ejecta ($P_{\rm snr} = 0$), decelerated slightly at $t \lesssim 1\,\mathrm{kyr}$ by early synchrotron losses; $B_{\rm pwn} \propto t^{-1.7}$.
2. **Reverse-shock collision & first compression** ($t_{\rm col} \approx 4.5\,\mathrm{kyr} \to \sim 20\,\mathrm{kyr}$): Reverse shock hits the PWN shell ($R_{\rm pwn} = R_{\rm rs} \approx 10.2\,\mathrm{pc}$); shocked SNR pressure $P_{\rm snr} \approx 1.2\times 10^{-9}\,\mathrm{dyn\,cm^{-2}}$ decelerates and compresses the PWN to $R_{\min} \approx 0.6\,\mathrm{pc}$ ($B_{\max} \approx 700\,\mu\mathrm{G}$, $P_{\max} \approx 10^{-7}\,\mathrm{dyn\,cm^{-2}}$); pulsar leaves the PWN at $\sim 17\,\mathrm{kyr}$.
3. **Re-expansion** ($\sim 20\,\mathrm{kyr} \to \sim 56\,\mathrm{kyr}$): High compressed PWN pressure drives re-expansion to $\sim 9.5\,\mathrm{pc}$; pulsar re-enters the relic PWN at $\sim 30\,\mathrm{kyr}$, creating a two-component ("old" + "new") electron spectrum and four-feature broadband SED.
4. **Second compression** ($\sim 56\,\mathrm{kyr} \to t_{\rm rad} \approx 98.1\,\mathrm{kyr}$): $P_{\rm pwn}$ drops below $P_{\rm snr}$ again; pulsar leaves a second time at $\sim 70\,\mathrm{kyr}$.

---

## 2. Independent Physics & Equation Audit (Codex Stage 1 Findings)

### 2.1 Magnetic Pressure Factor-of-Three Inconsistency (Eq. 12 vs. Step 2)
At first compression peak ($B \approx 700\,\mu\mathrm{G}$, $P_{\rm tot} \approx 10^{-7}\,\mathrm{dyn\,cm^{-2}}$):

| Magnetic Pressure Closure | $P_B$ ($\mathrm{dyn\,cm^{-2}}$) | $P_B / P_{\rm tot}$ | Inferred $E_B / E_p$ |
|---|---:|---:|---:|
| Paper Eq. (12): $P_B = B^2/(8\pi) = E_B/V$ | $1.950\times 10^{-8}$ | $19.5\%$ | $0.0807$ |
| Thermodynamically consistent isotropic $\gamma=4/3$: $P_B = B^2/(24\pi) = E_B/(3V)$ | $6.499\times 10^{-9}$ | $6.50\%$ | $0.0695$ |

Magnetic flux conservation gives $E_B \propto R^{-1} \propto V^{-1/3} \implies -dE_B/dV = E_B/(3V) = B^2/(24\pi)$, whereas Eq. (12) writes $P_{\rm pwn,B} = B_{\rm pwn}^2/(8\pi)$. Both branches must be evaluated explicitly: the thermodynamically consistent `isotropic` branch ($24\pi$, exact energy ledger closure for L4) alongside the `paper` fidelity branch ($8\pi$, explicitly quantifying the magnetic work defect).

### 2.2 Swept-Up Mass & Momentum Flux (Step 4 vs. Appendix B Eq. B6)
For the core-collapse $n=9$ core-envelope ejecta profile ($v_t = \sqrt{40 E_{\rm sn} / (18 M_{\rm ej})} = 3737.6\,\mathrm{km\,s^{-1}}$), exact relative mass flux in the uniform core is:

$$\dot{M}_{\rm sw} = 4\pi R_{\rm pwn}^2 \rho_{\rm ej}\max(v_{\rm pwn} - v_{\rm ej}, 0) \implies M_{\rm sw}(R, t) = \frac{2}{3} M_{\rm ej}\left(\frac{R_{\rm pwn}}{v_t t}\right)^3 \quad (R_{\rm pwn} < v_t t).$$

Cross-check against `radii.gif` and `mswpwn.gif`:
- $t = 100\,\mathrm{yr}$, $R_{\rm pwn} \approx 0.122\,\mathrm{pc}$: relative flux gives $0.17\,M_\odot$ (`mswpwn.gif`: $\approx 0.15\,M_\odot$).
- $t = 1000\,\mathrm{yr}$, $R_{\rm pwn} \approx 1.55\text{–}1.70\,\mathrm{pc}$: relative flux gives $0.36\text{–}0.47\,M_\odot$ (`mswpwn.gif`: $\approx 0.45\text{–}0.52\,M_\odot$).
- $t = 4500\,\mathrm{yr}$, $R_{\rm pwn} \approx 10.09\,\mathrm{pc}$: relative flux gives **$1.076\,M_\odot$** (`mswpwn.gif`: **$1.08\,M_\odot$**).

By contrast, the printed Step 4 expression $\Delta M_{\rm sw} = \frac{4}{3}\pi(R_{n+1}^3 - R_n^3)\rho_{\rm ej}$ ignores ejecta expansion and overpredicts swept mass by $\alpha/(\alpha-1) = 6\times$ during $R \propto t^{6/5}$ ($\sim 5.6\,M_\odot$ by $4500\,\mathrm{yr}$). Likewise, momentum conservation for accreting moving ejecta requires the incoming momentum flux term:

$$\frac{d(M_{\rm sw} v_{\rm pwn})}{dt} = 4\pi R_{\rm pwn}^2 [P_{\rm pwn} - P_{\rm snr}(R_{\rm pwn})] + v_{\rm ej}\,\dot{M}_{\rm sw},$$

which is algebraically equivalent to Appendix B Eq. (B6) (and appears in Step 5 Eq. 21 despite being omitted from the differential Eq. 2 in §2.1).

### 2.3 Appendix A SNR Kinematics & Exact Sedov–Taylor Interior Verification
Using $\rho_{\rm ISM} = m_p n_{\rm ISM}$ ($\mu = 1.0$, matching $t_{\rm rad} = 98.1\,\mathrm{kyr}$ to the plot right boundary):
- $R_{\rm ch} = 14.793\,\mathrm{pc}$, $t_{\rm ch} = 5769.1\,\mathrm{yr}$, $t_{\rm core} = 0.25\,t_{\rm ch} = 1442.3\,\mathrm{yr}$, $t_{\rm ST} = 0.52\,t_{\rm ch} = 2999.9\,\mathrm{yr}$.
- Continuity checks at transitions: $R_{\rm rs}/R_{\rm ch}$ at $t_{\rm core}$ jumps by only $-0.27\%$ ($0.37351 \to 0.37250$); $R_{\rm snr}/R_{\rm ch}$ at $t_{\rm ST}$ is exact ($0.72425$); $v_{\rm snr}/v_{\rm ch}$ jumps by $-0.52\%$ ($0.92852 \to 0.92374$).
- **Exact $\gamma = 5/3$ Sedov–Taylor interior solution at $t = 4500\,\mathrm{yr}$**: $R_{\rm snr} = 13.641\,\mathrm{pc}$, $R_{\rm rs} = 10.175\,\mathrm{pc}$, $v_{\rm snr} = 1612\,\mathrm{km\,s^{-1}}$, $x = R_{\rm rs}/R_{\rm snr} = 0.74591$, yielding $\rho/\rho_{\rm ISM} = 0.42277$, $v/v_{\rm snr} = 0.46661$, $P/(\rho_{\rm ISM} v_{\rm snr}^2) = 0.26973$, and **$P_{\rm snr}(R_{\rm pwn}) = 1.173\times 10^{-9}\,\mathrm{dyn\,cm^{-2}}$** (within **$-2.3\%$** of the blue curve in `pressures.gif`, vs. $4.4\times$ too low if reverse-shock jump pressure were used).

### 2.4 Catalogue of Printing Typos & Under-Specified Closure Details
1. §2.1 pulsar escape condition prints $r_{\rm psr} > R_{\rm psr}$ instead of $r_{\rm psr} > R_{\rm pwn}$ (after collision).
2. §2.1 Eq. (2) omits incoming momentum flux $v_{\rm ej}\dot{M}_{\rm sw}$ (restored in Step 5 Eq. 21 and Appendix B Eq. B6).
3. Step 1 writes $r_{\rm psr}(t+\Delta t) = v_{\rm psr}(t+\Delta t)\times(t+\Delta t)$ (should be constant $v_{\rm psr}(t+\Delta t)$).
4. Step 3 says *"calculated in Step 3"* instead of *"calculated in Step 2"*, and explicit Euler subtraction clamped at $E \ge 0$ loses energy accuracy if $\Delta t$ is not sub-stepped on the synchrotron cooling timescale.
5. Step 4 writes $P_{\rm snr}(R_{\rm snr}, t+\Delta t)$ instead of $P_{\rm snr}(R_{\rm pwn}, t+\Delta t)$ and omits the relative velocity factor $(v_{\rm pwn} - v_{\rm ej})/v_{\rm pwn}$ in $\Delta M_{\rm sw}$.
6. Eq. (12) magnetic pressure $B^2/(8\pi)$ conflicts with $\gamma = 4/3$ flux freezing $E_B \propto R^{-1}$ by a factor of $3$.
7. Eq. (16) prose writes *"electrons and ions"* instead of *"electrons and positrons"*.
8. Eq. (20) SSA optical depth $4.2\times 10^7 (B\sin\theta)^{3/2}\nu_{\rm crit}^{-5/2}\rho_p R_{\rm pwn} K(1)$ omits explicit unit specification and whether $\rho_p$ is total number density or power-law normalization; visual inspection of `photspec1.gif` also indicates a sharp upper cutoff consistent with a monochromatic/truncated synchrotron kernel (requiring comparison against full isotropic synchrotron emission).
9. RT Eqs. (23)–(26) mix symbols $\rho_{\rm ms,pwn}$ and $\rho_{\rm sw,pwn}$, leave negative-acceleration reset rules for $h_{\rm rt}$ unspecified, and `pressures.gif` labels the vertical axis `dynes` instead of `dyn cm^-2`.
10. Table 2 $E_{e,\min} = 511\,\mathrm{keV}$ is at $\gamma = 1$ (rest mass) if total energy, or $\gamma = 2$ if kinetic energy; ultra-relativistic $E = p c$ breaks down at $511\,\mathrm{keV}$.

---

## 3. Reusable Toolkit Decomposition (`astrolab/`)

Reuse existing `astrolab.leptonic_radiation` (`blackbody_photon_density`, `synchrotron_loss_rate`, `synchrotron_kernel_isotropic`, `ic_photon_kernel`, `ic_loss_rate`) and add three orthogonal, paper-agnostic modules:

1. **`astrolab/snr_interior.py`**:
   - Exact closed-form parametric Sedov–Taylor self-similar interior profiles $(\xi, \rho/\rho_1, v/v_1, P/P_1)$ for arbitrary $\gamma_{\rm ad}$.
   - Core-envelope homologous ejecta density, velocity, and exact mass/kinetic-energy normalization (`ejecta_core_envelope_profile`).
   - Truelove–McKee (1999) non-radiative dual-shock evolution (`tm99_scales`, `tm99_shock_state`, `snr_ambient_state`, `blondin_radiative_time`).
2. **`astrolab/thin_shell_bubble.py`**:
   - Moving-medium thin-shell ODE/step integrator with exact relative mass-flux accretion $\dot{M} = 4\pi R^2 \rho_{\rm ext}\max(v - v_{\rm ext}, 0)$, incoming momentum flux $F_{\Delta P} + v_{\rm ext}\dot{M}$, selectable magnetic-pressure closure (`isotropic` $B^2/24\pi$ vs. `full_magnetic` $B^2/8\pi$), and exact analytic initial-energy solution (Appendix B Eqs. B4–B5).
   - Magnetized Kruskal–Schwarzschild / Rayleigh–Taylor dispersion relation (`rt_growth_rate`, `rt_critical_wavenumber`, `rt_penetration_depth`).
3. **`astrolab/leptonic_bubble.py`**:
   - Exact power-law particle injection rate normalization (Eq. 16, including $\gamma = 1, 2$ limits).
   - Exact sub-stepped / analytic characteristic step for one-zone relativistic electron evolution under time-varying adiabatic expansion/compression $R(t)$ + synchrotron + Klein–Nishina IC cooling (zero unrecorded negative-energy truncation).
   - Multi-band synchrotron (full isotropic & monochromatic comparison) + CMB-IC SED, band-luminosity, spectral-index ($\alpha, \Gamma, \Delta\alpha$), and Chevalier (2005) equipartition bias evaluator reusing `astrolab.leptonic_radiation`.

---

## 4. Pre-Registered Verification Suite (V01–V10) & Method Playbook Target

- **V01**: Homologous $n=9$ core-envelope ejecta exact mass ($M_{\rm ej}$) and kinetic-energy ($E_{\rm sn}$) integrals (`< 1e-10`).
- **V02**: Truelove–McKee (1999) forward & reverse shock transition continuity (`< 1%`) and $t_{\rm rad}$ benchmark (`98.1 kyr`).
- **V03**: Exact Sedov–Taylor interior solution verification: Rankine–Hugoniot jump conditions (`< 1e-10`), global mass & energy conservation integrals (`< 1e-5`), and collision pressure $P_{\rm snr}(R_{\rm pwn})$ vs. digitized `pressures.gif` (`< 10%`).
- **V04**: Uncooled constant-power early expansion limit: exact $R_{\rm pwn} \propto t^{6/5}$ slope (`1.20 ± 0.01`) and Chevalier (1992) amplitude (`< 3%`), plus exact Appendix B initial-energy ODE identity (`< 1e-12`).
- **V05**: Swept-up mass conservation: exact analytical core mass $M_{\rm enc}(R, t)$ match (`< 1e-3`) before $t_{\rm col}$, and collision mass vs. digitized `mswpwn.gif` (`< 10%`).
- **V06**: Thin-shell momentum integral conservation including incoming ejecta momentum flux (`< 5e-3`).
- **V07**: Global energy conservation ledger ($\Delta E_{\rm pwn} = E_{\rm inj} - W_{\rm ad} - E_{\rm rad}$) to `< 1e-2` on the thermodynamically consistent `isotropic` ($24\pi$) branch, with explicit audit of the magnetic-work defect on the `paper` ($8\pi$) branch.
- **V08**: Particle injection normalization (`< 1e-12`), exact KN IC cooling factor $f(E)$ against Thomson/KN limits, adiabatic-only particle-number & spectral-shape conservation (`< 1e-4`), and zero unrecorded negative-energy truncation.
- **V09**: 4-phase dynamical reverberation & multi-band radiative milestones vs. digitized `radii.gif`, `bpwn.gif`, `pressures.gif`, `mswpwn.gif`, `sigma1/2.gif`, and Table 3 (`t_col` within `< 5%`, `t_comp` within `< 10%`, `R_min`, `B_max`, `P_max` within `< 25%`, plus exact pulsar strip/re-entry sequence and Chevalier 2005 minimum-energy bias direction).
- **V10**: Grid convergence (time-step halving & energy-bin doubling: event times `< 2%`, peak $R/B/P$ `< 5%`) + strict `results.npz` schema/non-negativity and `summary.json` cross-check.
- **Method Playbook Merge**: Merge into `methods/leptonic_1d_jet_transport.md` (broadening its scope naturally to cover both 1D steady/finite-age leptonic jet transport and coupled 0D dynamical–radiative leptonic bubble/PWN evolution).
