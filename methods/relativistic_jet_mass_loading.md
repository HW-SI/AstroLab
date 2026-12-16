# Relativistic Jet Mass-Loading & Enthalpy

- **Domain**: Relativistic Jets & Radiation
- **Tags**: `relativistic-jets`, `radiative-processes`, `particle-acceleration`, `magnetohydrodynamics`, `compact-objects`
- **Source Reproduction(s)**: `reproductions/2023_hadronic_jet_composition_mass_loading/`
- **Primary Reference(s)**: Kantzas, Markoff, Lucchini, Ceccobello & Chatterjee (2023), *MNRAS* 520(4), 6017–6039 (`DOI: 10.1093/mnras/stad521`, `arXiv:2301.06382`)
- **Linked Toolkit Components**: `astrolab.jet_thermodynamics`, `astrolab.jet_mass_loading`, `astrolab.cr_kinematics`, `astrolab.jet_synchrotron`, `astrolab.leptonic_radiation`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`
- **Verification Level**: `L4`
- **Related Playbooks**: [Compact-Jet Synchrotron & Lags](self_absorbed_jet_lag_inversion.md), [Hadronic Gamma-Ray Emission](hadronic_pp_gamma_emission.md)

---

## 1. Problem & Physical Setting

Semi-analytical models of magnetized relativistic jets from accreting black holes traditionally assume a cold electron-proton plasma ($\eta_e = n_e / n_p = 1$, specific enthalpy $h \ll 1$) whose Bernoulli invariant simplifies to $\mu \simeq \gamma(1 + \sigma_c)$. Two astrophysical effects break that approximation:

1. **Finite specific enthalpy in pair-dominated or lepto-hadronic flows**: When jets launch with a large pair-to-proton ratio ($\eta_e \gtrsim m_p/m_e \simeq 1836$) or accelerate relativistic protons ($\langle\varepsilon_p\rangle > 1$), the dimensionless gas specific enthalpy $h = (\Gamma_e U_e + \Gamma_p U_p)/(\rho c^2)$ reaches $h \sim 1$–$10^3$, directly reshaping the required base magnetization $\sigma_0$ and downstream bulk Lorentz factor $\gamma(z)$.
2. **External baryonic mass entrainment**: Pinch instabilities at the jet–disc-wind interface (typically $z_{\rm diss} \sim 10^2\,r_g$ to $z_{\rm load,end} \sim 10^4\,r_g$) entrain neutral electron-proton wind material into the jet, lowering $\mu(z)$, diluting an initially pair-dominated composition $\eta_e(z) \to 1$, heating the plasma, and supplying target protons and internal energy for non-thermal particle acceleration without exceeding the local jet enthalpy budget.

This playbook provides a reusable, self-contained framework for relativistic pair-proton jet thermodynamics, steady-state finite-enthalpy Bernoulli kinematics, GRMHD-calibrated baryonic mass loading with grid-independent conservation guards, and particle-number/enthalpy-consistent non-thermal proton normalization.

---

## 2. Governing Equations & Unit Conventions

All dimensional expressions use Gaussian CGS units (`cm`, `s`, `g`, `erg`, `G`, `cm^-3`, `erg cm^-3`, `erg s^-1`); axial distances $z$ and radii $r$ are parameterized in gravitational radii $r_g = G M_{\rm BH}/c^2$.

### 2.1 Pair-Proton Plasma Specific Enthalpy & Moments

For a plasma with lepton density $n_e$, proton density $n_p = n_e / \eta_e$ ($\eta_e \ge 1$ for charge neutrality), rest-mass density $\rho = n_p m_p + n_e m_e$, and adiabatic indices $\Gamma_e = 4/3$ and $\Gamma_p = 5/3$:

$$
h(\eta_e, \langle\varepsilon_e\rangle, \langle\varepsilon_p\rangle)
= \frac{\Gamma_e U_e + \Gamma_p U_p}{\rho c^2}
= \frac{\Gamma_e(\langle\varepsilon_e\rangle - 1) + \Gamma_p(\langle\varepsilon_p\rangle - 1)(m_p/m_e)/\eta_e}{1 + (m_p/m_e)/\eta_e}.
$$

Thermal base leptons follow a Maxwell–Jüttner distribution with dimensionless temperature $\Theta = k_B T_e / (m_e c^2)$ and exact mean Lorentz factor

$$
\langle\gamma\rangle(\Theta) = \frac{K_1(1/\Theta)}{K_2(1/\Theta)} + 3\Theta,
$$

evaluated via exponentially scaled modified Bessel functions `scipy.special.kve` (and the 3rd-order non-relativistic expansion $1 + \frac{3}{2}\Theta + \frac{15}{8}\Theta^2 - \frac{15}{8}\Theta^3$ for $\Theta < 10^{-4}$). Non-thermal power laws $dn/d\varepsilon \propto \varepsilon^{-p}$ use either analytic hard-cutoff moments (`astrolab.cr_kinematics.power_law_mean`, continuous through $p = 1, 2$) or adaptive peak-tracking Gauss–Legendre quadrature for exponential cutoffs $e^{-\varepsilon/\varepsilon_{\max}}$.

### 2.2 Hot vs. Cold Magnetization & Bernoulli Conservation

Two algebraically equivalent forms of the relativistic Bernoulli energy-to-mass flux ratio $\mu = \gamma \omega / (\rho c^2)$ appear in the literature depending on whether magnetization is normalized to total enthalpy or rest mass:

| Convention | Magnetization Definition | Bernoulli Invariant $\mu$ | Equivalence |
|---|---|---|---|
| **Hot $\sigma$ (multiplicative)** | $\sigma = B^2 / [4\pi\rho c^2(1 + h)]$ | $\mu = \gamma(1 + \sigma)(1 + h)$ | Exact when $\sigma_c = (1 + h)\sigma$ |
| **Cold $\sigma_c$ (additive)** | $\sigma_c = B^2 / (4\pi\rho c^2)$ | $\mu = \gamma(\sigma_c + h + 1)$ | Identical $\mu$ under $\sigma_c = (1 + h)\sigma$ |

**Critical pitfall**: Mixing the numerical curve of hot $\sigma$ into the additive formula (or cold $\sigma_c$ into the multiplicative formula) produces errors of $25\%$–$80\%$ whenever $h \gtrsim 1$. Always declare `convention="multiplicative"` or `"additive"` explicitly.

### 2.3 Steady-State Parabolic-to-Conical Acceleration

Between $z_0 = 6\,r_g$ ($\gamma_0 = (1 - 0.43^2)^{-1/2} = 1.10763$) and $z_{\rm acc}$ ($\gamma_{\rm acc}$), the flow accelerates parabolically:

$$
\gamma(z \le z_{\rm acc}) = \gamma_0 + (\gamma_{\rm acc} - \gamma_0)\frac{z^{1/2} - z_0^{1/2}}{z_{\rm acc}^{1/2} - z_0^{1/2}},
\qquad
\theta(z) = \frac{0.15}{\gamma(z)},
\qquad
r(z) = r_0 + (z - z_0)\tan\theta(z).
$$

With particle-flux conservation $n(z) = n_0 (\gamma\beta / \gamma_0\beta_0)^{-1}(r/r_0)^{-2}$ and toroidal field scaling $B(z > z_{\rm acc}) = B_{\rm acc}(z/z_{\rm acc})^{-1}$, the post-acceleration equations

$$
\sigma(z) = \sigma_{\rm acc}\frac{\rho_{\rm acc}(1 + h_{\rm acc})}{\rho(z)(1 + h(z))}\left(\frac{z}{z_{\rm acc}}\right)^{-2},
\qquad
\gamma(z) = \frac{\mu}{(1 + \sigma(z))(1 + h(z))}
$$

are weakly coupled through $\gamma\beta r^2$; fixed-point iteration converges to $10^{-12}$ in $< 15$ steps and naturally reproduces the asymptotic plateau of $\sigma(z)$ at large $z$ when $r_0$ is finite.

### 2.4 GRMHD-Calibrated Baryonic Mass Loading, Guards & Magnetic Heating

Across the entrainment zone $z_{\rm diss} \le z \le z_{\rm load,end}$ ($x = \log_{10}(z/z_{\rm diss}) \in [0, 2]$), mass density rises by $f_\rho = 10$ via neutral electron-proton wind entrainment, diluting the local pair ratio from $\eta_{e,0}$ toward unity:

$$
\eta_e(z) = \frac{\eta_{e,0} + \Delta n_{ep}/n_{p,0}}{1 + \Delta n_{ep}/n_{p,0}},
\qquad
\frac{\Delta n_{ep}}{n_{p,0}} = (f_\rho(z) - 1)\frac{m_p + \eta_{e,0} m_e}{m_p + m_e}.
$$

Rescaled GRMHD B10 polynomials prescribe $(\sigma_c, \gamma, h)$ on $x \in [0, 2]$ in the additive Bernoulli convention, followed by $C^0$-continuous constant-$\mu$ re-acceleration for $z > z_{\rm load,end}$ ($\sigma_c \propto z^{-0.097}$, $h \propto z^{-0.245}$, $\gamma = \mu/(\sigma_c + h + 1)$). Two controls stabilize and extend this parameterization:

1. **Grid-independent Appendix C artificial mass-loss guard (`constrain_h=True`)**: For high-$h_0$ or high-$\gamma_{\rm acc}$ jets where rescaling $h_{\rm B10}(x)$ causes $\mu(x)$ to rise unphysically above $\mu(z_{\rm diss})$, evaluate the **exact continuous running minimum** $\mu_{\rm env}(x) = \min_{t \in [0, x]} \mu_{\rm B10}(t)$ using the analytical real stationary points of the degree-5 $\log_{10}\mu_{\rm B10}$ polynomial ($x_{\rm crit} \approx 0.2413, 0.6924, 1.9220$), invert $h = \mu_{\rm target}/\gamma - \sigma_c - 1$, floor $h \ge \sigma_c/100$, and reduce $\gamma = \mu_{\rm target}/(\sigma_c + h + 1)$ wherever the floor binds. Using the exact continuous envelope eliminates discrete grid dependence (`< 1e-14` cross-grid discrepancy vs. `~4%` with point-wise `minimum.accumulate`).
2. **Magnetic-to-particle heating ramp (`f_heat`)**: Transferring $\Delta(z) = f_{\rm heat}\,\sigma_c(z)\tanh^2((z - z_{\rm diss})/z_{\rm diss})$ from $\sigma_c$ to $h$ for $z \ge z_{\rm diss}$ increases peak enthalpy by $> 10\times$ while conserving $\sigma_c + h$, $\gamma$, and $\mu$ identically.

### 2.5 Proton Enthalpy Threshold & Joint Number–Energy Normalization

Solving $h\rho c^2 = \Gamma_e U_e + \Gamma_p U_p$ for $U_p > 0$ yields the exact critical enthalpy threshold

$$
h_{\rm crit}(\eta_e, \langle\varepsilon_e\rangle) = \frac{\Gamma_e(\langle\varepsilon_e\rangle - 1)}{1 + (m_p/m_e)/\eta_e}.
$$

Note the distinction between the normalized comoving proton enthalpy $(h - h_{\rm crit})/\mu = \Gamma_p U_p / (\mu\rho c^2)$ (plotted in Figs. 10 & E1 of Kantzas et al. 2023) and the physical lab-frame proton enthalpy flux fraction $\gamma(h - h_{\rm crit})/\mu \in [0, 1)$, which is strictly bounded below unity whenever Bernoulli admissibility $\mu = \gamma(\sigma_c + h + 1) > \gamma h$ holds.

When normalizing an exponentially cut-off non-thermal proton spectrum $dn_p/d\varepsilon = K_p \varepsilon^{-p} e^{-\varepsilon/\varepsilon_{\max}}$ against $U_p$, naively fixing $\varepsilon_{p,\min} = 1$ in high-$h$, pair-dominated zones can yield $n_{p,\rm NT} > n_p$ (unphysical $>100\%$ proton extraction). `solve_consistent_proton_powerlaw` enforces **both** exact kinetic energy conservation $K_p m_p c^2 \int_{\varepsilon_{\min}}^\infty (\varepsilon - 1)\varepsilon^{-p} e^{-\varepsilon/\varepsilon_{\max}} d\varepsilon = U_p$ and particle-number admissibility $0 \le n_{p,\rm NT} \le f_{\max} n_p$ (default $f_{\max} = 0.5$, reserving $n_{p,\rm cold} = n_p - n_{p,\rm NT}$ cold targets for $pp$ collisions) by raising $\varepsilon_{p,\min}$ monotonically via `brentq` when needed, or reporting `feasible=False` if no physical solution exists.

---

## 3. Workflow & API Recipe

```python
import numpy as np
from astrolab.jet_thermodynamics import (
    ME_C2_KEV,
    maxwell_juttner_mean_lorentz,
    specific_enthalpy,
    proton_energy_density,
    solve_consistent_proton_powerlaw,
)
from astrolab.jet_mass_loading import solve_mass_loaded_jet_profile

z = np.geomspace(6.0, 1.0e8, 240)
ge0 = maxwell_juttner_mean_lorentz(200.0 / ME_C2_KEV)
h0 = specific_enthalpy(eta_e=1.0e4, eps_e_mean=ge0, eps_p_mean=1.0)

prof = solve_mass_loaded_jet_profile(
    z, sigma0=40.0, gamma_acc=3.0, h0=h0, eta_e0=1.0e4, constrain_h=True,
    m_bh_msun=10.0, l_jet_erg_s=1.26e36,
)
# Local proton kinetic energy & number-conserving normalization at zone i
u_e_i = (ge0 - 1.0) * prof.n_e_cm3[80] * 8.1871e-7
u_p_i = proton_energy_density(prof.h[80], prof.rho_g_cm3[80], u_e_i)
sol = solve_consistent_proton_powerlaw(u_p_i, prof.n_p_cm3[80], p=2.2, eps_max=1.0e5)
```

For stationary multi-zone optically thin emission, always transform angle-integrated comoving emissivity $q'_{\nu'}$ with fixed lab-frame cylindrical slice volume $V_{\rm lab} = \pi r^2 dz_{\rm lab}$ using $\nu F_\nu = \delta^3 V_{\rm lab} (\nu' q'_{\nu'}) / (4\pi d^2)$ rather than moving-blob $\delta^4 V'$, which overcounts stationary flux by $\gamma \delta = (1 - \beta \cos i)^{-1}$.

---

## 4. Failure Boundaries & Numerical Pitfalls

| Pitfall / Boundary | Quantitative Impact | Required Safeguard |
|---|---|---|
| **Discrete `minimum.accumulate` on Eq. (C1)** | Up to `3.95%` discrepancy at $z = 10^4\,r_g$ between sparse and dense grids and $\Delta\mu \sim 6.7\times 10^{-9}$ jumps | Use `b10_mu_running_min` based on exact derivative roots of the degree-5 $\mu_{\rm B10}$ polynomial |
| **Raw B10 polynomial-to-linear join at $x = 2$** | Jumps of `+1.16%` in $\sigma$ and `-24.49%` in $h$ across $z = 10^4\,r_g$ | Expose `continuous_post_loading=True` ($C^0$ value-matched) vs. `False` (raw Eqs. 20–24) explicitly |
| **Open external-wind energy flux in B10** | Implied total energy-flux ratio $L_{\rm end}/L_0 = f_\rho \mu_{\rm end}/\mu_0$ reaches `1.41` ($\eta_{e,0}=1$), `4.90` (unguarded $10^4$), `2.53` (guarded $10^4$) | Inspect `mass_flux_ratio` and `energy_flux_ratio`; do not treat empirical B10 fits as a closed wind-energy equation |
| **Guard-policy sensitivity of TeV reversal** | At 1 TeV, $F_{pp}(10^4)/F_{pp}(1)$ is `846x` (both unguarded), `128x` (conditional guard), but **`0.760x`** (`0.751x` at 10 TeV) when `constrain_h=True` is applied symmetrically to both runs | Always run a symmetric guard control; never compare guarded numerator against unguarded denominator without declaring the conditional trigger rule |
| **Naive fixed-$\varepsilon_{\min}=1$ proton normalization** | Can extract $n_{p,\rm NT}/n_p \approx 3$ in pair-dominated zones; total-energy $\varepsilon$ vs. kinetic $(\varepsilon-1)$ differs by `~19%` at $p=2.2$ | Use `solve_consistent_proton_powerlaw` enforcing both $n_{p,\rm NT} \le f_{\max} n_p$ and exact kinetic energy $U_p$, and pass $n_{p,\rm cold} = n_p - n_{p,\rm NT}$ as $pp$ target |
| **Moving-blob $\delta^4 V'$ on stationary zones** | Overcounts stationary continuous-jet flux by $\gamma\delta \approx 2.3$–$3.3\times$ at $i = 45^\circ$ | Use $\nu F_\nu = \delta^3 V_{\rm lab} \nu' q'_{\nu'} / (4\pi d^2)$ with lab-frame $V_{\rm lab} = \pi r^2 dz_{\rm lab}$ |
| **Non-cooling optically thin multi-zone synchrotron** | Re-instantiating local $dn/d\gamma$ from $h(z)$ without longitudinal radiative cooling or SSA yields $L_{\rm syn,lab}/L_{\rm base,lab} \approx 3$–$38$ in pair-dominated jets | Treat uncooled multi-zone SEDs as emissivity scaling diagnostics only; couple longitudinal cooling and SSA before claiming global radiative energy closure |
| **Thermal grid discretization & exponential cutoff tail** | Coarse single-band log grids introduce `>1%` error on Maxwell–Jüttner kinetic energy; fixed $45\varepsilon_{\max}$ truncations fail for very hard/inverted $p < 0$ | Use a two-band thermal-peak + tail electron grid with enthalpy-limited $\Theta_{\rm loc}$ and peak-tracking adaptive Gauss–Legendre upper bounds |
