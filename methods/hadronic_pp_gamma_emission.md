# Hadronic Gamma-Ray Emission

- **Domain**: `Relativistic Jets & Radiation`
- **Tags**: `radiative-processes`, `cosmic-rays`, `numerical-methods`
- **Source Reproduction(s)**: `reproductions/2014_hadronic_pp_gamma_parametrization/`
- **Primary Reference(s)**: Kafexhiu, Aharonian, Taylor & Vila (2014), *Phys. Rev. D* 90(12), 123014 (`arXiv:1406.7369`)
- **Linked Toolkit Components**: `astrolab.two_body_decay`, `astrolab.hadronic_pp`, `astrolab.nuclear_enhancement`, `astrolab.hadronic_radiation`, `astrolab.cr_kinematics`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

Interpreting MeV–PeV $\gamma$-ray spectra from supernova remnants, molecular clouds, Galactic cosmic-ray halos, and hadronic jets requires accurate differential cross-sections $d\sigma_\gamma/dE_\gamma(T_p, E_\gamma)$ spanning the entire range from the $pp \to pp\pi^0$ kinematic threshold ($T_p^{\mathrm{th}} \approx 0.28\,\mathrm{GeV}$) up to PeV proton energies, together with fast, singularity-free convolution over arbitrary non-thermal proton distributions and nucleus–nucleus corrections. Older high-energy parametrizations (e.g., Kelner et al. 2006) break down below $\sim 100\,\mathrm{GeV}$, while older all-energy fits (e.g., Kamae et al. 2006) violate both the exact kinematic endpoint $E_\gamma^{\max}(T_p)$ and the exact $\pi^0 \to 2\gamma$ logarithmic symmetry about $E_\gamma = m_{\pi^0}/2 \approx 67.49\,\mathrm{MeV}$.

Factorizing the differential cross-section into a proton-energy-only peak amplitude $A_{\max}(T_p)$ and a dimensionless shape $F(T_p, X_\gamma) \in [0, 1]$ expressed in the symmetric kinematic variable $X_\gamma \in [0, 1]$ guarantees exact kinematic support and exact $\ln E_\gamma$ symmetry by construction, while allowing clean switching across four hadronic interaction models (`Geant 4.10.0`, `Pythia 8.18`, `SIBYLL 2.1`, `QGSJET-I`) to bracket hadronic modeling uncertainty at TeV–PeV energies.

## 2. Mathematical & Physical Formulation

Natural units ($\hbar = c = k_B = 1$) are used internally with energies in $\mathrm{GeV}$ and cross-sections in $\mathrm{mb}$ ($1\,\mathrm{mb} = 10^{-27}\,\mathrm{cm}^2$, $1\,\mathrm{fm}^2 = 10\,\mathrm{mb}$), with $m_p = 0.93827208816\,\mathrm{GeV}$ (`astrolab.cr_kinematics.M_PROTON_GEV`) and $m_{\pi^0} = 0.1349768\,\mathrm{GeV}$.

### 2.1 Fixed-Target Kinematics & Exact Two-Photon Decay

For a beam proton of laboratory kinetic energy $T_p$ striking a stationary proton, $s = 2 m_p (T_p + 2 m_p)$ and the single-$\pi^0$ production threshold is exact:

$$
T_p^{\mathrm{th}} = 2 m_{\pi^0} + \frac{m_{\pi^0}^2}{2 m_p} = 0.27966226\,\mathrm{GeV}.
$$

With $D = 2 m_p (T_p - T_p^{\mathrm{th}})$, the maximum center-of-mass pion momentum $P_\pi^{*,\max} = \sqrt{D(D + 8 m_p m_{\pi^0})} / (2\sqrt{s})$ boosts to maximum laboratory pion energy $E_\pi^{\max,\mathrm{LAB}} = \gamma_{\mathrm{CM}}(E_\pi^{\max,\mathrm{CM}} + \beta_{\mathrm{CM}} P_\pi^{*,\max})$. Isotropic $\pi^0 \to 2\gamma$ decay maps a laboratory pion spectrum $d\sigma_\pi/dE_\pi$ to a photon spectrum via

$$
\frac{d\sigma_\gamma}{dE_\gamma} = 2 \int_{Y_\gamma}^{E_\pi^{\max,\mathrm{LAB}}} \frac{d\sigma_\pi}{dE_\pi} \frac{dE_\pi}{\sqrt{E_\pi^2 - m_{\pi^0}^2}}
= 2 \int_{\operatorname{arcosh}(Y_\gamma / m_{\pi^0})}^{\operatorname{arcosh}(E_\pi^{\max,\mathrm{LAB}} / m_{\pi^0})} \left.\frac{d\sigma_\pi}{dE_\pi}\right|_{E_\pi = m_{\pi^0}\cosh u} du,
$$

where $Y_\gamma = E_\gamma + m_{\pi^0}^2/(4E_\gamma)$ is strictly invariant under $E_\gamma \leftrightarrow (m_{\pi^0}^2 / 4)/E_\gamma$, and the photon energy window satisfies $E_\gamma^{\min} E_\gamma^{\max} = m_{\pi^0}^2/4$ and $E_\gamma^{\min} + E_\gamma^{\max} = E_\pi^{\max,\mathrm{LAB}}$.

### 2.2 Total Inelastic, Inclusive Pion & Factorized Differential Cross-Sections

1. **Total inelastic cross-section** (valid $T_p \ge T_p^{\mathrm{th}}$, $\ln$ natural logarithm):

$$
\sigma_{\mathrm{inel}}(T_p) = \left[30.7 - 0.96 \ln\left(\frac{T_p}{T_p^{\mathrm{th}}}\right) + 0.18 \ln^2\left(\frac{T_p}{T_p^{\mathrm{th}}}\right)\right] \left[1 - \left(\frac{T_p^{\mathrm{th}}}{T_p}\right)^{1.9}\right]^3\;\mathrm{mb}.
$$

2. **Inclusive $\pi^0$ cross-section** $\sigma_\pi(T_p)$: sums experimental one-pion Breit–Wigner resonance ($\sigma_{1\pi}$) and two-pion logistic ($\sigma_{2\pi}$, active for $T_p \ge 0.56\,\mathrm{GeV}$) fits for $T_p^{\mathrm{th}} \le T_p < 2\,\mathrm{GeV}$, switching to $\sigma_{\mathrm{inel}}(T_p)\langle n_{\pi^0}\rangle(T_p)$ using Geant 4.10.0 on $[2, T_{\mathrm{tran}}]$ and the selected high-energy generator (`Geant4`, `Pythia 8`, `SIBYLL 2.1`, `QGSJET-I`) above $T_{\mathrm{tran}} \in \{10^5, 50, 100, 100\}\,\mathrm{GeV}$.
3. **Differential cross-section**:

$$
\frac{d\sigma_\gamma}{dE_\gamma}(T_p, E_\gamma) = A_{\max}(T_p)\,F(T_p, E_\gamma), \qquad
F(T_p, E_\gamma) = \frac{\left(1 - X_\gamma^{\alpha(T_p)}\right)^{\beta(T_p)}}{\left(1 + X_\gamma / C\right)^{\gamma(T_p)}}, \qquad
C = \frac{\lambda m_{\pi^0}}{E_\pi^{\max,\mathrm{LAB}}},
$$

where the cancellation-free symmetric coordinate is

$$
X_\gamma = \frac{Y_\gamma - m_{\pi^0}}{E_\pi^{\max,\mathrm{LAB}} - m_{\pi^0}} = \frac{(E_\gamma - m_{\pi^0}/2)^2}{E_\gamma\,(E_\pi^{\max,\mathrm{LAB}} - m_{\pi^0})} \in [0, 1].
$$

### 2.3 Glauber Wounded-Nucleon Nuclear Enhancement

For projectile abundances $Y_p^i = (n_i / n_p)_{\mathrm{proj}}$ and target ISM abundances $Y_t^j = (n_j / n_{\mathrm{H}})_{\mathrm{targ}}$ (number ratios relative to hydrogen, $Y_{\mathrm{H}} = 1$), the wounded-nucleon enhancement factor decomposes into energy-independent constants $(\epsilon_c, \epsilon_1, \epsilon_2)$ using Sihver (1993) reaction cross-sections $\sigma_R(p, A)$ and high-energy logarithmic growth $\mathcal{G}(T_p) = 1 + \ln\max[1, \sigma_{\mathrm{inel}}(T_p)/\sigma_{\mathrm{inel}}(10^3\,\mathrm{GeV})]$:

$$
\epsilon(T_p) = \epsilon_c + (\epsilon_1 + \epsilon_2)\,\frac{\sigma_R^{pp}\,\mathcal{G}(T_p)}{\sigma_{\mathrm{inel}}(T_p)}, \qquad \sigma_R^{pp} = 10\pi\,\mathrm{mb}.
$$

### 2.4 Volumetric Emissivity & Singularity-Free Delta Approximation

For target hydrogen density $n_{\mathrm{H}}$ ($\mathrm{cm}^{-3}$) and proton kinetic-energy intensity $J(T_p)$ ($\mathrm{cm}^{-2}\,\mathrm{s}^{-1}\,\mathrm{sr}^{-1}\,\mathrm{GeV}^{-1}$), the volumetric emissivity ($\mathrm{cm}^{-3}\,\mathrm{s}^{-1}\,\mathrm{GeV}^{-1}$) is

$$
\Phi_\gamma(E_\gamma) = 4\pi n_{\mathrm{H}} \int_{T_p^{\min}(E_\gamma)}^{T_p^{\max}} \epsilon(T_p)\,\frac{d\sigma_\gamma}{dE_\gamma}(T_p, E_\gamma)\,J(T_p)\,dT_p.
$$

If the proton distribution is given per unit momentum $J_p(p_p)$, the exact relativistic Jacobian $J(T_p) = J_p(p_p(T_p))\,(dp_p/dT_p) = J_p(p_p)/\beta_p$ must be included; if given as number density $N_p(T_p) = dn_p/dT_p$, $J(T_p) = (\beta_p c / 4\pi)\,N_p(T_p)$. For the diagnostic $\delta$-approximation ($E_\pi = K_\pi T_p$, $K_\pi = 0.17$), substituting $K_\pi T_p = m_{\pi^0}\cosh u$ eliminates the integrable inverse-square-root singularity at $T_p = m_{\pi^0}/K_\pi$ identically:

$$
\Phi_{\gamma,\delta}(E_\gamma) = 4\pi n_{\mathrm{H}} \frac{2}{K_\pi} \int_{\lvert\ln(2E_\gamma/m_{\pi^0})\rvert}^{\operatorname{arcosh}(K_\pi T_p^{\max}/m_{\pi^0})} \sigma_{\mathrm{inel}}(T_p(u))\,J(T_p(u))\,du.
$$

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**: Fixed-target $pp \to \gamma$ collisions across $0.3\,\mathrm{GeV} \lesssim T_p \le 1\,\mathrm{PeV}$ (`Geant 4.10.0` natively valid up to $10^5\,\mathrm{GeV}$; `Pythia 8`, `SIBYLL 2.1`, `QGSJET-I` up to $\ge 1\,\mathrm{PeV}$), and Glauber nuclear enhancement for $T_p \gtrsim 1\,\mathrm{GeV/nucleon}$.
- **Verified analytical & numerical limits**:
  - Kinematic identities $4 E_\gamma^{\min} E_\gamma^{\max}/m_{\pi^0}^2 = 1$ and $E_\gamma^{\min} + E_\gamma^{\max} = E_\pi^{\max,\mathrm{LAB}}$ hold to machine precision (`0.00e+00`).
  - Exact logarithmic symmetry about $m_{\pi^0}/2 = 67.4884\,\mathrm{MeV}$ holds to $2.05\times 10^{-16}$ across all four models.
  - Exact $\pi^0 \to 2\gamma$ decay (`astrolab.two_body_decay`) conserves photon number ($M_0 = 2 N_\pi$) to $1.44\times 10^{-15}$ and total energy ($M_1 = E_\pi$) to $8.88\times 10^{-16}$.
  - Decomposed nuclear enhancement Eq. (24) matches the explicit double sum Eq. (20) to $6.66\times 10^{-16}$ and reproduces `Fig. 14` Sihver curves within `0.0006`.
  - Piecewise Gauss–Legendre proton convolution converges to $2.64\times 10^{-11}$ (`64 -> 128` nodes/segment, matching `Fig. 15` EPS to `0.24%`), and the hyperbolic $\delta$-approximation converges to $7.89\times 10^{-14}$.
- **Where it breaks down or becomes biased**:
  - **Extreme near-threshold inconsistency ($T_p^{\mathrm{th}} < T_p < 0.28326\,\mathrm{GeV}$)**: $\sigma_{\mathrm{inel}} \propto (T_p - T_p^{\mathrm{th}})^3$ drops faster than $\sigma_{1\pi} \propto (T_p - T_p^{\mathrm{th}})^{0.975}$, causing $\sigma_{1\pi} > \sigma_{\mathrm{inel}}$ and unphysical photon inelasticity $K_\gamma > 1$ (`31.1` at $0.28\,\mathrm{GeV}$).
  - **Low-energy nuclear enhancement divergence ($T_p < 1\,\mathrm{GeV/n}$)**: Eq. (24) scales as $(T_p - T_p^{\mathrm{th}})^{-3}$ and makes $\epsilon(T_p) A_{\max}(T_p)$ non-integrable down to threshold; subthreshold nucleus–nucleus pion production requires dedicated $pA/AA$ models rather than a multiplicative factor.
  - **Piecewise boundary discontinuities**: Independent fits create finite step jumps at model switch points, notably $\Delta A_{\max} = +30.9\%$ at $1\,\mathrm{GeV}$, $+11.5\%$ at $5\,\mathrm{GeV}$, and $+70.3\%$ ($\Delta\sigma_\pi = +63.9\%$) when `QGSJET-I` takes over above $100\,\mathrm{GeV}$.
  - **Empirical moment non-unitarity**: Because $A_{\max}$ and $F$ are fitted separately (and high-energy $\gamma$-rays include $\eta$ and heavier decays), $R_N = M_0/(2\sigma_\pi)$ varies across `~0.87–1.21` rather than identically `1.0`. Do not renormalize $A_{\max}$ if paper-faithful evaluation is desired.
  - **No secondary leptons or neutrinos**: Neutrinos, electrons, and muons require separate secondary interaction kernels (e.g., Kelner et al. 2006 or `AAfrag`).

## 4. Implementation Pitfalls & Paper Omissions

1. **Natural logarithm vs. base-10 logarithm**: All `\log` terms in Eqs. (1), (12), and (19) are natural logarithms (`np.log`); misreading them as $\log_{10}$ underestimates $\sigma_{\mathrm{inel}}(1\,\mathrm{PeV})$ by `43.8%` and corrupts $A_{\max}$ by a factor of `~5.6`.
2. **Table V `T_p = 1.0 GeV` boundary discrepancy**: `arXiv:1406.7369v2` Table V writes $T_p^{\mathrm{th}} \le T_p \le 1\,\mathrm{GeV}$ for the low-energy shape, conflicting with Eq. (12) and `Geant4Tp1GeV.eps` (`+28.8%` error at $0.2\,\mathrm{GeV}$); assigning $T_p = 1.0\,\mathrm{GeV}$ to Geant4 (`boundary_convention="prd"`) matches the published figure to `1.10%`.
3. **Omitting the relativistic momentum-to-kinetic Jacobian**: Eq. (26) defines $J_p(p_p)$ per unit momentum while Eq. (25) integrates over $dT_p$; omitting $dp_p/dT_p = 1/\beta_p$ underestimates the $\pi^0$ peak by `5.7%` (at $\alpha_p = 2$).
4. **Singularity and moving lower bound in the $\delta$-approximation**: Feeding the raw top-hat kernel $2\sigma_{\mathrm{inel}}/\sqrt{(K_\pi T_p)^2 - m_{\pi^0}^2}$ into a generic fixed-breakpoint quadrature produces up to `18.5%` oscillatory error because of the moving lower bound $T_{\min}^\delta = Y_\gamma/K_\pi$ and inverse-square-root singularity; always use the hyperbolic substitution `gamma_emissivity_delta_approx`.
5. **Quadrature splitting across breakpoints & cusp sampling**: Splitting $\ln T_p$ Gauss–Legendre quadrature at $T_b \in \{0.56, 1, 2, 4, 5, 20, 50, 100\}\,\mathrm{GeV}$ and splitting $\ln E_\gamma$ moment integrals at $m_{\pi^0}/2$ (where $\alpha = 0.5$ produces a non-differentiable cusp) eliminates Gibbs ringing and achieves $10^{-11}$–$10^{-14}$ accuracy.
6. **Dynamic cutoff window & Geant4 native upper bound**: Slow proton cutoffs ($\beta = 0.5$) extend well past $25\,\mathrm{TeV}$; always locate the $10^{-3} E_\gamma^2\Phi_\gamma(10\,\mathrm{GeV})$ crossing dynamically and enable `allow_extrapolation=True` explicitly if integrating `Geant4` past $10^5\,\mathrm{GeV}$.

## 5. Transferable Use Cases (Where Else This Applies)

- **Galactic PeVatron & SNR $\gamma$-ray modeling**: Computing broadband MeV–PeV hadronic SEDs from transported proton spectra (plugging directly into `astrolab.cr_transport` outputs) with rigorous cross-model (`Geant4`/`Pythia 8`/`SIBYLL`/`QGSJET`) systematics.
- **Microquasar & X-ray binary hadronic jets / halos**: Computing $pp$ $\gamma$-ray emission from mass-loaded baryonic jets or cosmic-ray diffusion halos interacting with ambient ISM or stellar winds.
- **Sub-GeV pion-bump identification**: Testing hadronic vs. leptonic (bremsstrahlung / IC) interpretations of Fermi-LAT sub-GeV spectral turn-overs using exact $\pi^0$-decay symmetry and threshold slope diagnostics.
- **General isotropic two-photon meson decay**: Using `astrolab.two_body_decay` for $\pi^0 \to 2\gamma$, $\eta \to 2\gamma$, or dark-sector scalar $X \to 2\gamma$ decay integrals with exact photon-number and energy conservation.

## 6. Minimal Usage Example

```python
from functools import partial
import numpy as np

from astrolab.hadronic_pp import pp_gamma_differential_cross_section, pp_inelastic_cross_section
from astrolab.hadronic_radiation import gamma_emissivity_from_momentum_intensity
from astrolab.nuclear_enhancement import (
    nuclear_enhancement_coefficients,
    nuclear_enhancement_factor,
)

# 1. Single-energy pp -> gamma differential cross-section at T_p = 1 TeV across models
eg_gev = np.geomspace(1e-2, 5e2, 200)
ds_pythia = pp_gamma_differential_cross_section(1e3, eg_gev, model="pythia8")

# 2. Local ISM nuclear enhancement factor (Gaisser 2002 CR + Meyer 1985 ISM)
coeffs = nuclear_enhancement_coefficients(
    [1, 4, 14, 25, 56], [1.0, 5.51e-2, 3.25e-3, 1.61e-3, 3.68e-4],
    [1, 4, 12, 14, 16, 20, 24, 28, 32, 56],
    [1.0, 9.59e-2, 4.65e-4, 8.3e-5, 8.3e-4, 1.2e-4, 3.87e-5, 3.69e-5, 1.59e-5, 3.25e-5],
)
eps_10gev = nuclear_enhancement_factor(10.0, coeffs, pp_inelastic_cross_section)

# 3. Volumetric gamma-ray emissivity from a cutoff power-law proton momentum spectrum
phi_gamma = gamma_emissivity_from_momentum_intensity(
    eg_gev,
    lambda p: (p ** -2.0) * np.exp(-p / 1e4),
    hydrogen_density_cm3=1.0,
    dsigma_fn=partial(pp_gamma_differential_cross_section, model="geant4"),
    tp_max_gev=1e5,
)
```
