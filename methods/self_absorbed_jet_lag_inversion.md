# Compact-Jet Synchrotron & Lags

- **Domain**: Relativistic Jets & Radiation
- **Tags**: `relativistic-jets`, `compact-objects`, `radiative-processes`, `statistical-inference`
- **Source Reproduction(s)**: `reproductions/2024_ns_burst_jet_speed/`
- **Primary Reference(s)**: Russell, Degenaar et al. (2024), *Nature* 627, 763 (`arXiv:2403.18135`); Blandford & Königl (1979); Rybicki & Lightman (1979); Fender (2006); Chaty et al. (2011); Alexander (2013); Tetarenko et al. (2019); Russell et al. (2020); Maccarone et al. (2022)
- **Linked Toolkit Components**: `astrolab.jet_synchrotron`, `astrolab.time_series_ccf`
- **Verification Level**: `L4`
- **Planned Extensions (Queue Merges)**: Multi-wavelength jet spectral-break inversion (Russell et al. 2013 / 2023) and internal Faraday spectropolarimetry for baryonic mass loading (Hughes et al. 2026) will merge into this unified compact-jet diagnostics playbook.

## 1. Core Idea (What Problem It Solves)

In a partially self-absorbed, conical relativistic jet (Blandford & Königl 1979), higher frequencies emerge from unit optical depth closer to the compact object while lower frequencies emerge farther downstream ($z_{\rm phot}(\nu) \propto \nu^{-q}$, canonically $q = 1$). When an impulsive perturbation (such as a thermonuclear Type I X-ray burst on a neutron star or an accretion flare around a black hole) propagates down the jet at speed $v = \beta c$, measuring multi-band arrival-time delays $\tau_{12}$ across unevenly sampled light curves via Alexander's uninterpolated z-transformed discrete correlation function (ZDCF) directly constrains the propagation slope $s = \tau / \Delta\nu^{-1}$, which—once calibrated by a synchrotron-break size scale $Z = z_{\rm base}\nu_{\rm base}$—inverts to the compact jet bulk speed $\beta_{\rm jet}$ and Lorentz factor $\Gamma_{\rm jet}$.

## 2. Mathematical & Physical Formulation

All internal formulas use CGS units (`cm`, `Hz`, `s`, `rad`, `G`, `erg`, `K`), with astrophysical boundaries in `mJy`, `kpc`, and `GHz`, as implemented in `astrolab.jet_synchrotron` (jet lags, equipartition $C_1$ & flare energetics) and `astrolab.time_series_ccf` (Alexander ZDCF, Eq. 13 peak likelihood, ICCF & AR(1) nulls).

### Self-Absorbed Photosphere, Relativistic Lag & Exact Inversion

For a generalized photosphere scaling $z(\nu) = (Z / \nu_{\rm ref})(\nu / \nu_{\rm ref})^{-q}$ (reducing to $z(\nu) = Z\,\nu^{-1}$ for $q = 1$, where $Z$ has units of $\mathrm{cm\,Hz}$), an approaching disturbance viewed at inclination $\theta$ produces a signed observer lag (travel time minus photon path-saving, plus optional launch delay $\tau_0$):

$$
\tau_{12} = \frac{z_2 - z_1}{\beta c}(1 - \beta\cos\theta) + \tau_0, \qquad
1 - \beta\cos\theta = (1 - \beta) + 2\beta\sin^2\!\left(\frac{\theta}{2}\right).
$$

For positive separation $\Delta z = z_2 - z_1 > 0$ and $\tau_0 = 0$, evaluating the excess inverse speed $\epsilon = \beta^{-1} - 1$ directly avoids catastrophic cancellation as $\beta \to 1, \theta \to 0$:

$$
\epsilon = \frac{c\tau_{12}}{\Delta z} - 2\sin^2\!\left(\frac{\theta}{2}\right) > 0, \qquad
\beta = \frac{1}{1 + \epsilon}, \qquad
\Gamma = \frac{1 + \epsilon}{\sqrt{\epsilon(2 + \epsilon)}}.
$$

For symmetric constant-speed approaching and receding jets with $q = 1$ in the comoving frame ($\nu' = \nu/\delta_{\rm app,rec}$, $z_{\rm app,rec} \propto \delta_{\rm app,rec}/\nu$), the Doppler factor $\delta_{\rm app,rec} = [\Gamma(1 \mp \beta\cos\theta)]^{-1}$ cancels the travel-time factor $1 \mp \beta\cos\theta$ identically ($\tau_{\rm app} = \tau_{\rm rec}$; Maccarone et al. 2022), while the steady continuous-jet flux ratio is $F_{\rm app}/F_{\rm rec} = [(1 + \beta\cos\theta)/(1 - \beta\cos\theta)]^{2 - \alpha}$ ($S_\nu \propto \nu^\alpha$).

### One-Zone Equipartition Jet-Base Scale Calibration ($C_1$)

Equating non-thermal electron energy density $U_e = K m_e c^2 Y(\gamma_{\min}, \gamma_{\max}, p)$ to $\xi_{\rm eq} B'^2 / (8\pi)$ and enforcing unit synchrotron self-absorption optical depth $\alpha'_{\nu'}(\nu'_b)(f_\ell R') = 1$ together with the thick–thin break flux $S'_{\nu',b} D^2 = f_A R'^2 (j'_{\nu'}/\alpha'_{\nu'}) f_\tau$ (Rybicki & Lightman 1979 isotropic pitch-angle averages) eliminates $B'$ and makes the scale $Z_{\rm axial} = \kappa_{\rm geom} \delta R' \nu'_b$ strictly independent of $\nu_b$ at fixed $\delta$:

$$
Z_{\rm axial} = \kappa_{\rm geom}\,C_1(p, \gamma_{\min}, \gamma_{\max}, \xi_{\rm eq})\,(S_{\nu,b} D^2)^{a_p}\,\delta^{1 - k a_p}, \qquad
a_p = \frac{p + 6}{2p + 13}, \qquad p = 1 - 2\alpha_{\rm thin},
$$

where $\kappa_{\rm geom} = z_{\rm base}/R'$ explicitly maps the transverse emitting-zone radius $R'$ to axial distance $z_{\rm base}$, and $k$ is the break-flux Doppler exponent ($k = 0$ static, $k = 2$ steady continuous jet, $k = 3$ isotropic discrete zone).

### Alexander (2013) Uninterpolated ZDCF & Exact Eq. (13) Peak Likelihood

Given two unevenly sampled light curves $(t_1, y_1)$ and $(t_2, y_2)$, pairwise lags $\tau_{ij} = t_{2j} - t_{1i}$ are sorted and binned outward from the median (keeping central tie blocks intact) with at least $n_{\min} \ge 11$ independent pairs per bin (rejecting duplicate $i$ or $j$ indices inside each bin). With local sample Pearson correlation $r_k$ and $m = n_k - 1$, Fisher-$z$ finite-sample moments (Alexander Eqs. 5–8) are:

$$
\bar z(\rho, n) \simeq \operatorname{atanh}\rho + \frac{\rho}{2m}\!\left(1 + \frac{5+\rho^2}{4m} + \frac{11+2\rho^2+3\rho^4}{8m^2}\right), \qquad
s_z^2(\rho, n) \simeq \frac{1}{m}\!\left(1 + \frac{4-\rho^2}{2m} + \frac{22-6\rho^2-3\rho^4}{6m^2}\right).
$$

Peak-lag uncertainty (Alexander Eq. 13) holds each observed $z_i = \operatorname{atanh} r_i$ fixed and integrates over the latent population Fisher-$z$ coordinate $u = \operatorname{atanh}\rho$:

$$
g_i(u) = \frac{1}{\sqrt{2\pi}\,s_z(\tanh u, n_i)} \exp\!\left[-\frac{\left(z_i - \bar z(\tanh u, n_i)\right)^2}{2 s_z^2(\tanh u, n_i)}\right], \qquad
L_i = \int_{-\infty}^{\infty} g_i(u)\prod_{j \ne i}\left[\int_{-\infty}^{u} g_j(v)\,dv\right]du.
$$

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**: Steady conical self-absorbed jet with constant bulk speed $\beta$ between the X-ray/break anchor and the radio photospheres, power-law electron spectrum with break-radiating Lorentz factor $\gamma_{\rm char} = \sqrt{\nu'_b / (1.5\nu'_L)}$ strictly inside $[\gamma_{\min}, \gamma_{\max}]$, and optically thin/thick break near equipartition.
- **Asymptotic / analytic limits verified in `verify.py`, `tests/test_jet_synchrotron.py`, and `tests/test_time_series_ccf.py`**:
  - Exact lag closure $\tau_{X,5.5} = \tau_{X,9} + \tau_{9,5.5}$, antisymmetry, transverse limit $\tau = \Delta z/(\beta c)$, cancellation-free ultra-relativistic inversion up to $\beta = \mathrm{nextafter}(1, 0)$, and exact Maccarone (2022) counter-jet cancellation ($6.5\times 10^{-16}$).
  - Independent single-electron Bessel $K_{5/3}$ numerical integration recovers $\tau(\nu_b) = 1.00000000$ and $S_{\rm thick}(\nu_b) = 4.000000\,\mathrm{mJy}$ to $< 10^{-6}$, exact scaling exponents $a_p, 2a_p$ to $< 10^{-12}$, and strict $\nu_b$ invariance.
  - Exact Alexander Eq. (13) reproduces the decisive heteroscedastic benchmark $r = (0.69, 0.70), n = (11, 100) \Rightarrow L = (0.4414, 0.5586)$ (picking bin 2, whereas fixed-moment approximations wrongly pick bin 1).
  - Unified 4D deterministic Gauss–Legendre quadrature matches importance-sampled MC posteriors to $< 0.005$ across both static ($p=2.6$) and Doppler ($k=3$, kinetic) models.
- **Regimes where it breaks down or becomes biased**:
  - **Calibration dominance ($C_1$, $\kappa_{\rm geom}$, $k$, $q$)**: Multi-band lags directly constrain only the slope $s \propto Z(1/\beta - \cos\theta)$; changing $\kappa_{\rm geom}$ from $1$ to $2$ shifts $\beta$ from $0.39$ to $0.62$, and a $\pm 5\%$ shift in $q \in [0.95, 1.05]$ over four frequency decades shifts $\beta$ across $0.31$–$0.58$.
  - **Prior upper-bound sensitivity**: A flat-in-$\Gamma$ prior induces $\pi(\beta) \propto \beta\Gamma^3$ and becomes improper as $\Gamma_{\max} \to \infty$ because $\tau(\beta)$ approaches a finite limit; correlated 2-pair or nonzero launch-delay posteriors depend materially on $\Gamma_{\max}$.
  - **Pulse-shape skewness & finite response**: Cross-correlating a narrow trigger (10 s X-ray burst) with a right-skewed radio flare shifts the CCF peak relative to the flare peak by $\sim 0.3$–$0.5\,\mathrm{min}$; this bias largely cancels between two similarly shaped radio bands.

## 4. Implementation Pitfalls & Paper Omissions

- **Fixed-moment bug in Alexander Eq. (13)**: Freezing $\bar z(r_i, n_i)$ and $s_z(r_i, n_i)$ outside the integral replaces Alexander Eq. (13) with a normal-order-statistic approximation that can invert the maximum-likelihood bin when bin occupancies $n_i$ differ strongly. Always evaluate $\bar z(\tanh u, n_i)$ and $s_z(\tanh u, n_i)$ inside the $u$ integral.
- **Constant-sequence floating-point trap**: Non-binary-exact constants (e.g. `np.full(20, 0.1)`) yield tiny nonzero residuals after `y - np.mean(y)`, producing spurious $r = 1.0$ correlations in both ZDCF and ICCF unless `np.ptp(y) <= 1e-13 * scale` is checked *before* mean subtraction.
- **Central tie-block splitting on regular grids**: Starting outward-from-median binning at `mid = N // 2` splits the $\tau = 0$ tie block in half on regular cadences, creating a spurious zero-lag dip. Always locate the left edge of the central tie block with a floating-point tie tolerance (`max(eps_lag, 1e-12 * time_scale)`).
- **Unpublished $C_1$ normalization & prose summary mismatch**: Multiplying separately quoted summary values ($z_{\rm base} = 1.3\times 10^8\,\mathrm{cm}$ and $\nu_b = 6\times 10^{13}\,\mathrm{Hz} \Rightarrow Z = 7.8\times 10^{21}\,\mathrm{cm\,Hz}$) yields $\beta \approx 0.21$–$0.22$, whereas first-principles Rybicki & Lightman one-zone equipartition gives $Z = 1.893\times 10^{22}\,\mathrm{cm\,Hz}$ ($\beta = 0.429$ static; $0.391$ with $k=3$ kinetic Doppler). Always report the exact $C_1$, $\kappa_{\rm geom}$, energy convention, and Doppler exponent alongside any inferred jet speed.
- **Pairwise covariance & arrival-time rank**: Linear arrival-time differences across three bands have rank at most 2, whereas empirical peak maxima of three separate CCFs can be full-rank (MC closure RMS $\approx 0.52\,\mathrm{min}$); always inspect the scale-free slope likelihood under both 3-pair and correlated 2-pair controls before imposing a $Z$ prior.

## 5. Transferable Use Cases (Where Else This Applies)

- Compact-jet speed measurements in black-hole and neutron-star X-ray binaries (X-ray/O-IR/sub-mm/radio lags during hard-state flares or Type I bursts).
- Core-shift and multi-frequency radio/mm flare lag inversions in active galactic nuclei (blazars, LLAGN, tidal disruption events) and microquasars.
- Irregularly sampled multi-wavelength reverberation mapping (AGN broad-line region, X-ray/UV/optical disc lags) requiring uninterpolated ZDCF + exact Eq. (13) peak likelihood + white/red-noise null significance floors.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import jet_synchrotron as js
from astrolab import time_series_ccf as ccf

# 1. First-principles one-zone equipartition jet-base scale (4 mJy, 5.2 kpc, p = 2.6)
base = js.equipartition_jet_base(
    flux_mjy=4.0, dist_kpc=5.2, p=2.6, nu_break_hz=6.0e13, check_asymptotic_domain=True
)
print(f"Z = {float(base.z_norm_cm_hz):.3e} cm Hz, R_trans = {float(base.r_transverse_cm):.3e} cm")

# 2. Predict observer lag between 9 GHz and 5.5 GHz and invert speed cleanly
th = np.deg2rad(40.0)
tau_s = js.jet_frequency_lag(9.0e9, 5.5e9, float(base.z_norm_cm_hz), beta=0.38, inclination_rad=th)
dz_cm = js.photosphere_distance(5.5e9, float(base.z_norm_cm_hz)) - js.photosphere_distance(9.0e9, float(base.z_norm_cm_hz))
beta_rec, gamma_rec = js.invert_jet_speed_from_lag(dz_cm, tau_s, th)

# 3. Uninterpolated Alexander (2013) ZDCF & exact Eq. (13) peak likelihood
rng = np.random.default_rng(0)
t = np.sort(rng.uniform(0.0, 50.0, 80))
y1 = np.exp(-0.5 * ((t - 18.0) / 2.0) ** 2) + rng.normal(0.0, 0.05, len(t))
y2 = np.exp(-0.5 * ((t - 21.0) / 2.0) ** 2) + rng.normal(0.0, 0.05, len(t))
zres = ccf.zdcf(t, y1, t, y2, min_pairs=11, lag_range=(-10.0, 10.0))
peak = ccf.zdcf_peak_likelihood(zres, lag_window=(-8.0, 8.0))
print(f"Recovered lag: {peak.peak_lag:.2f} +{peak.err_plus:.2f}/-{peak.err_minus:.2f}")
```
