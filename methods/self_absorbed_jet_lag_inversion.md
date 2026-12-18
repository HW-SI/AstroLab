# Compact-Jet Synchrotron & Lags

- **Domain**: Relativistic Jets & Radiation
- **Tags**: `relativistic-jets`, `compact-objects`, `radiative-processes`, `accretion-physics`, `statistical-inference`
- **Source Reproduction(s)**: `reproductions/2013_bhxb_jet_spectral_breaks/`, `reproductions/2024_ns_burst_jet_speed/`, `reproductions/2026_jet_spectropolarimetry_mass_loading/`
- **Primary Reference(s)**: Russell et al. (2013), *MNRAS* 429, 815 (`arXiv:1211.1655`); Russell, Degenaar et al. (2024), *Nature* 627, 763 (`arXiv:2403.18135`); Hughes et al. (2026), *MNRAS* 551, stag1283 (`arXiv:2607.05182`); Blandford & Königl (1979); Rybicki & Lightman (1979); Jones & O'Dell (1977); Burn (1966); Brentjens & de Bruyn (2005); Heald et al. (2009); Falcke & Biermann (1995); Granot & Sari (2002); Heinz & Sunyaev (2003); Markoff et al. (2003); Buxton & Bailyn (2004); Fender (2006); Chaty et al. (2011); Alexander (2013); Tetarenko et al. (2019); Russell et al. (2020); Maccarone et al. (2022)
- **Linked Toolkit Components**: `astrolab.broken_powerlaw_sed`, `astrolab.scale_invariant_jet`, `astrolab.jet_synchrotron`, `astrolab.time_series_ccf`, `astrolab.faraday_spectropolarimetry`, `astrolab.faraday_mass_loading`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

Partially self-absorbed conical relativistic jets (Blandford & Königl 1979) exhibit a flat-to-inverted optically thick radio–infrared spectrum ($F_\nu \propto \nu^{\alpha_{\rm thick}}$, $\alpha_{\rm thick} \sim 0\text{–}0.5$) transitioning at the synchrotron self-absorption **jet spectral break** $\nu_{\rm b}$ to an optically thin synchrotron power law ($F_\nu \propto \nu^{\alpha_{\rm thin}}$, $\alpha_{\rm thin} = -(p-1)/2 \approx -0.7\text{ to }-0.9$). Because higher frequencies emerge from unit optical depth closer to the compact object ($z_{\rm phot}(\nu) \propto \nu^{-q}$, canonically $q = 1$), two complementary multi-wavelength diagnostics unlock the inner-jet physics:

1. **Spectral-break & cooling-break inversion** (`astrolab.broken_powerlaw_sed`, `astrolab.scale_invariant_jet`, `astrolab.jet_synchrotron`): Isolating the non-thermal jet excess via soft-state exponential disc decay subtraction, locating $(\nu_{\rm b}, F_{\nu,\rm b})$ from broken power-law intersections, testing scale-invariant Heinz & Sunyaev (2003) scaling laws across luminosity and mass, inverting first-principles one-zone equipartition magnetic fields $B_{\rm eq}$ and first-acceleration-zone radii $R_{\rm FAZ}$, and bounding the high-energy synchrotron cooling break $E_{\rm cool}$ from X-ray observations.
2. **Multi-band arrival-time lag & jet speed inversion** (`astrolab.jet_synchrotron`, `astrolab.time_series_ccf`): Measuring multi-band propagation delays $\tau_{12}$ across unevenly sampled flare light curves via Alexander's uninterpolated z-transformed discrete correlation function (ZDCF) and converting the lag slope $s = \tau / \Delta\nu^{-1}$—once calibrated by the synchrotron-break size scale $Z = z_{\rm base}\nu_{\rm base}$—into the compact jet bulk speed $\beta_{\rm jet}$ and Lorentz factor $\Gamma_{\rm jet}$.
3. **Broadband Faraday spectropolarimetry & baryonic mass-loading inversion** (`astrolab.faraday_spectropolarimetry`, `astrolab.faraday_mass_loading`): Fitting multi-component Stokes $(q, u)$ spectra directly in $\lambda^2$-space with generalized super-Gaussian Faraday-thick and Faraday-thin components—bypassing the maximum-scale filter $W_{\max} \approx \pi / \lambda_{\min}^2$ of RM synthesis / RM-CLEAN—and pairing the recovered internal Faraday depth width $W_{99}$ with one-zone synchrotron self-absorption (SSA) equipartition $(B_\perp, R)$ and relativistic rotativity limits (Jones & O'Dell 1977) to bound the cold/thermal rotating electron density $n_{e,\rm rot}$, entrained baryonic mass $M_{\rm rot}$, and electron acceleration efficiency $\varepsilon_{\rm acc}$.

## 2. Mathematical & Physical Formulation

All internal formulas use CGS units (`cm`, `Hz`, `s`, `rad`, `G`, `erg`, `K`), with astrophysical boundaries in `mJy`, `kpc`, `GHz`, `keV`, and `days`, following the spectral-index convention $F_\nu \propto \nu^{+\alpha}$.

### Multi-Wavelength Broken Power-Law SEDs & Disc Subtraction (`astrolab.broken_powerlaw_sed`)

- **Orthogonal-pivot log–log fitting**: Centering both $x = \log_{10}\nu$ and $y = \log_{10}F_\nu$ at their inverse-variance weighted means $(\bar x, \bar y)$ eliminates intercept–slope covariance and avoids catastrophic cancellation over narrow frequency baselines; custom reference pivots $\nu_{\rm ref}$ are obtained via the exact Jacobian transform $J = [[1, x_{\rm ref} - \bar x], [0, 1]]$.
- **Overflow-safe smooth turnover**: The concave Granot & Sari (2002) / Beuermann broken power law with asymptotic normalization and sharpness $s > 0$ is evaluated identically without overflow up to arbitrarily large $s$ via $u = \ln\nu - \ln\nu_{\rm b}$ and $d = (\alpha_{\rm thick} - \alpha_{\rm thin})|u| \ge 0$:

$$
\ln F_\nu(\nu) = \ln F_{\rm b} + \min(\alpha_{\rm thick} u,\; \alpha_{\rm thin} u) - \frac{\ln\!\left(1 + e^{-s d}\right)}{s}.
$$

- **Soft-state exponential thermal disc subtraction**: An exponentially decaying thermal disc $F_{\rm disc}(t) = F_0 e^{-(t-t_0)/\tau}$ is linear in magnitude, $m_{\rm disc}(t) = m_0 + k(t - t_{\rm ref})$ with $k = 2.5 / (\tau \ln 10)$. Extrapolating $m_{\rm disc}(t_{\rm target})$ into a hard-state epoch yields the disc fraction $f_{\rm disc} = 10^{-0.4(m_{\rm extrap} - m_{\rm obs})}$ and non-thermal jet excess $1 - f_{\rm disc}$.
- **Exact synchrotron band extrapolation & cooling-break inversion**: Integrating $L_\nu(\nu) = L_{\nu,\rm b}(\nu/\nu_{\rm b})^{\alpha_{\rm thin}}$ (with steepening $\Delta\alpha_{\rm cool} < 0$ above $\nu_{\rm cool} \ge \nu_{\rm b}$) over $[E_{\min}, E_{\max}]$ uses `expm1` near the $\alpha = -1$ singularity and inverts $\nu_{\rm cool}$ monotonically via `brentq`, cleanly distinguishing three physical regimes: finite allowed upper bound $\nu_{\rm cool} \in [\nu_{\rm b}, \nu_{\max}]$, no cooling solution at $\nu_{\rm cool} \ge \nu_{\rm b}$ (`NaN`, requiring a steeper $\alpha_{\rm thin}$ or high-energy cutoff), and no upper bound required below $E_{\max}$ (`+inf`).

### Scale-Invariant Conical-Jet Scaling Laws (`astrolab.scale_invariant_jet`)

In a scale-invariant self-absorbed conical jet with Eddington-scaled accretion rate $\dot m = \dot M / \dot M_{\rm Edd}$, $B \propto M_{\rm BH}^{-1/2}\dot m^{1/2}$, $n_e \propto B^2$, and $R \propto M_{\rm BH}$ (Heinz & Sunyaev 2003 Eqs. 10b, 12b, 14):

$$
\nu_{\rm b} \propto \dot{m}^{\frac{p+6}{2(p+4)}}\,M_{\rm BH}^{-\frac{p+2}{2(p+4)}}, \qquad
L_\nu \propto \dot{m}^{\frac{2p+13 - (p+6)\alpha_{\rm thick}}{2(p+4)}}\,M_{\rm BH}^{\frac{2p+13 + (p+2)\alpha_{\rm thick}}{2(p+4)}}.
$$

At $p = 2$ (the fixed-$p$ monochromatic luminosity form adopted in Russell et al. 2013 Eq. 7), $L_\nu \propto \dot m^{17/12 - 2\alpha_{\rm thick}/3} M_{\rm BH}^{17/12 + \alpha_{\rm thick}/3}$. Generalized scalings incorporate inflow radiative efficiency $L_{\rm X} \propto \dot m^q$ ($q = 2$ ADAF/RIAF; $q = 1$ radiatively efficient), variable jet efficiency $\eta \propto \dot m^\beta$, and truncated-disc anchoring $R_{\rm FAZ} \propto L_{\rm X}^\zeta$, yielding:

$$
\left.\frac{\partial \ln \nu_{\rm b}}{\partial \ln L_\nu}\right|_{M} = \frac{a_{\dot m} - q\zeta}{b_{\dot m} + \beta}, \qquad
\left.\frac{\partial \ln \nu_{\rm b}}{\partial \ln L_\nu}\right|_{\dot m} = \frac{a_M}{b_M}, \qquad
\frac{\partial \ln \nu_{\rm b}}{\partial \ln L_{\rm X}} = \frac{a_{\dot m} - q\zeta}{q}.
$$

### One-Zone Equipartition Jet-Base Scale Calibration ($B_{\rm eq}, R_{\rm FAZ}, Z_{\rm axial}$)

Equating non-thermal electron energy density $U_e = K m_e c^2 Y(\gamma_{\min}, \gamma_{\max}, p)$ to $\xi_{\rm eq} B'^2 / (8\pi)$ and enforcing unit synchrotron self-absorption optical depth $\alpha'_{\nu'}(\nu'_b)(f_\ell R') = 1$ together with the thick–thin break flux $S'_{\nu',b} D^2 = f_A R'^2 (j'_{\nu'}/\alpha'_{\nu'}) f_\tau$ (Rybicki & Lightman 1979 isotropic pitch-angle averages; implemented in `astrolab.jet_synchrotron.equipartition_jet_base`) eliminates $B'$ to produce a scale $Z_{\rm axial} = \kappa_{\rm geom} \delta R' \nu'_b$ strictly independent of $\nu_b$ at fixed $\delta$:

$$
Z_{\rm axial} = \kappa_{\rm geom}\,C_1(p, \gamma_{\min}, \gamma_{\max}, \xi_{\rm eq})\,(S_{\nu,b} D^2)^{a_p}\,\delta^{1 - k a_p}, \qquad
a_p = \frac{p + 6}{2p + 13}, \qquad
B'_{\rm eq} \propto \nu'_{\rm b}\,(L'_{\nu,\rm b})^{-\frac{2}{2p + 13}},
$$

where $p = 1 - 2\alpha_{\rm thin}$, $\kappa_{\rm geom} = z_{\rm base}/R'$ maps the transverse emitting-zone radius $R'$ ($R_{\rm FAZ}$) to axial distance $z_{\rm base}$, and $k$ is the break-flux Doppler exponent ($k = 0$ static, $k = 2$ steady continuous jet, $k = 3$ isotropic discrete zone).

### Self-Absorbed Photosphere, Relativistic Lag & Exact Inversion (`astrolab.jet_synchrotron`)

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

For symmetric constant-speed approaching and receding jets with $q = 1$ in the comoving frame ($\nu' = \nu/\delta_{\rm app,rec}$, $z_{\rm app,rec} \propto \delta_{\rm app,rec}/\nu$), the Doppler factor $\delta_{\rm app,rec} = [\Gamma(1 \mp \beta\cos\theta)]^{-1}$ cancels the travel-time factor $1 \mp \beta\cos\theta$ identically ($\tau_{\rm app} = \tau_{\rm rec}$; Maccarone et al. 2022), while the steady continuous-jet flux ratio is $F_{\rm app}/F_{\rm rec} = [(1 + \beta\cos\theta)/(1 - \beta\cos\theta)]^{2 - \alpha}$.

### Alexander (2013) Uninterpolated ZDCF & Exact Eq. (13) Peak Likelihood (`astrolab.time_series_ccf`)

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

### Broadband Faraday Spectropolarimetry & Super-Gaussian QU Fitting (`astrolab.faraday_spectropolarimetry`)

In broadband radio polarimetry, standard RM synthesis (Brentjens & de Bruyn 2005) and RM-CLEAN (Heald et al. 2009) suffer a fundamental maximum recoverable Faraday scale $W_{\max} \approx \pi / \lambda_{\min}^2$ (`~24 rad m^-2` in MeerKAT L-band), causing Faraday-thick internal structures ($W_{99} \sim 47\text{–}88\,\mathrm{rad\,m^{-2}}$) to be resolved out by RM-CLEAN even at high signal-to-noise. Direct forward modeling of channelized fractional Stokes $(q(\lambda^2), u(\lambda^2))$ with super-Gaussian Faraday dispersion functions (Hughes et al. 2026) recovers both Faraday-thin ($S$) and Faraday-thick ($T$, $N \ge 2$) components:

$$
P(\lambda^2) = \sum_k p_{0,k}\, e^{2i(\chi_{0,k} + \phi_k \lambda^2)}\, F_{N_k}(2\sigma_{\phi,k}\lambda^2), \qquad
F_N(x) = \frac{1}{\Gamma(1 + 1/N)}\int_0^{\infty} \cos(x t)\, e^{-t^N}\, dt,
$$

which interpolates continuously between a Gaussian Faraday screen ($N = 2$: $F_2(x) = e^{-x^2/4}$) and a Burn uniform slab ($N \to \infty$: $F_\infty(x) = \operatorname{sinc}(x/\pi)$). The central 99% Faraday width is $W_{99}(\sigma_\phi, N) = 2\sigma_\phi \left[Q^{-1}(1/N,\; 0.01)\right]^{1/N}$ via the inverse regularized upper incomplete gamma function, and plotting or integrating narrow high-$N$ components on a discrete $\phi$ grid requires exact bin-averaged super-Gaussian CDFs to preserve total polarized flux.

### Internal Faraday Mass Loading, SSA Equipartition & Relativistic Rotativity (`astrolab.faraday_mass_loading`)

When internal Faraday dispersion $W_{99}$ arises across a magnetized synchrotron-emitting ejecta of line-of-sight thickness $l$ (diameter $2R$ or radius $R$) and parallel magnetic field $B_\parallel = B_\perp \sqrt{f_{\rm depol}} \cot\theta_B$, the cold rotating electron density and entrained baryonic mass (assuming $n_p = n_e$) are:

$$
n_{e,\rm rot} = \frac{W_{99}}{K_{\rm RM}\, B_\parallel\, l}, \qquad
K_{\rm RM} = \frac{e^3}{2\pi m_e^2 c^4}, \qquad
M_{\rm rot} = \mu_p m_p n_{e,\rm rot} V_{\rm geom}, \qquad
f_{\rm rot} = \frac{M_{\rm rot}}{M_{\rm acc}},
$$

with $V_{\rm cube} = l^3$ and $V_{\rm sphere} = \frac{\pi}{6} l^3$. Coupling $W_{99}$ to one-zone SSA equipartition $(B_\perp, R, n_{e,\rm rel})$—evaluated under both uniform-slab $\tau_{\rm peak}$ ($e^{\tau}-1 = \frac{p+4}{5}\tau$) and exact spherical radiative-transfer $\Phi(\tau)$ closure while conditioning Monte Carlo draws strictly on the asymptotic validity domain $\gamma_{\min} \le \gamma_{\rm char} \le \gamma_{\max}$—yields both the entrained mass fraction $f_{\rm rot}$ and the electron acceleration efficiency $\varepsilon_{\rm acc} = n_{e,\rm rel} / (n_{e,\rm rel} + n_{e,\rm rot} / \kappa_M)$. Comparing against the Jones & O'Dell (1977) relativistic Faraday rotativity ratio,

$$
\left(\frac{n_{e,\rm rel}}{n_{e,\rm cold}}\right)_{\rm JO77} = \frac{1 - \alpha_{\rm thin}}{-2\alpha_{\rm thin}(3/2 - \alpha_{\rm thin})}\,\frac{\gamma_{\min}^2}{\ln\gamma_{\min}},
$$

tests whether relativistic electrons alone can generate the observed Faraday dispersion without an additional cold/thermal baryonic plasma component.

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**: Steady conical self-absorbed jet with constant bulk speed $\beta$ between the X-ray/break anchor and the radio photospheres, power-law electron spectrum with break-radiating Lorentz factor $\gamma_{\rm char} = \sqrt{\nu'_b / (1.5\nu'_L)}$ strictly inside $[\gamma_{\min}, \gamma_{\max}]$, and optically thin/thick break near equipartition.
- **Asymptotic / analytic limits verified across unit tests and `verify.py`**:
  - Broken power-law intersection recovers exact $(\nu_{\rm b}, F_{\rm b})$ to $< 10^{-15}$, smooth-vs-sharp deviation at $\nu = \nu_{\rm b}$ matches $1 - 2^{-1/s}$ to $< 10^{-9}$, extreme smoothness ($s = 10^{308}$) and dynamic ranges remain overflow-free, and cooling-break inversion round-trips to $< 10^{-12}$ including exact boundary $\nu_{\rm cool} = \nu_{\rm b}$.
  - Scale-invariant HS03 exponents reproduce Falcke & Biermann (1995) canonical limits ($2/3$, $-1/3$, $17/12$, $8/17$, $-4/17$, $1/3$, $17/24$), exact arbitrary-$p$ vs. fixed-$p=2$ Eq. (7) envelopes, and reject parameter boxes crossing the luminosity-exponent pole ($\alpha_{\rm thick} = 17/8$ or $(2p+13)/(p+6)$).
  - Independent single-electron Bessel $K_{5/3}$ and Rybicki & Lightman numerical closure recover $\tau(\nu_b) = 1.00000000$ and break flux $S(\nu_b)$ to $< 2\times 10^{-14}$ across all 12 BHXB/NSXB detections, exact scaling exponents $B'_{\rm eq} \propto \nu_{\rm b} L_{\nu,\rm b}^{-2/(2p+13)}$ ($= \nu_{\rm b} L_{\nu,\rm b}^{-1/9}$ at $p = 2.5$), and strict $\nu_b$ invariance of $Z_{\rm axial}$.
  - Exact lag closure $\tau_{X,5.5} = \tau_{X,9} + \tau_{9,5.5}$, cancellation-free ultra-relativistic inversion up to $\beta = \mathrm{nextafter}(1, 0)$, Maccarone (2022) counter-jet cancellation ($6.5\times 10^{-16}$), and Alexander Eq. (13) heteroscedastic benchmark $r = (0.69, 0.70), n = (11, 100) \Rightarrow L = (0.4414, 0.5586)$.
  - Exact super-Gaussian Fourier limits ($N = 2$ Gaussian and $N \to \infty$ Burn sinc to `<3e-14`), exact CDF bin-averaging flux conservation (`0.0` error on sub-pixel narrow slabs), exact CGS Faraday constant $K_{\rm RM} = 811.901\,\mathrm{rad\,m^{-2}\,G^{-1}\,pc^{-1}}$ and $V_{\rm sphere}/V_{\rm cube} = \pi/6$ to `<1e-13`, and exact spherical SSA radiative-transfer flux/optical-depth closure to `<1e-15`.
- **Regimes where it breaks down or becomes biased**:
  - **RM-CLEAN scale filtering vs. QU model selection**: RM-CLEAN suppresses Faraday-thick structures wider than $W_{\max} \approx \pi / \lambda_{\min}^2$ down to $\lesssim 0.15\%$ polarized flux; conversely, QU fitting with local Laplace approximations can differ from full nested sampling on multimodal posteriors or epochs with poorly constrained $N > 20$ tails.
  - **Prose vs. configuration prior sensitivity in SSA mass loading**: Shifting the $\gamma_{\min}$ and $u_e/u_B$ prior ranges between published prose and code-config bounds alters inferred $\varepsilon_{\rm acc}$ and shifts the relativistic-only Faraday feasibility fraction (e.g., `15.7%` vs. `13.7%` on Swift J1727.8–1613), while unconditional MC draws that violate $\gamma_{\min} \le \gamma_{\rm char} \le \gamma_{\max}$ silently invalidate the power-law SSA inversion.
  - **Broken scale invariance across BHXB populations**: Across 12 BHXBs, $\nu_{\rm b}$ shows no global monotonic correlation with $L_{\nu,\rm jet}$ (OLS slope $0.055 \pm 0.114$, censored 15-epoch $\tau_K = +0.28, p = 0.161$), whereas individual sources can shift $\nu_{\rm b}$ by $\sim 1\,\mathrm{dex}$ at fixed $L_{\rm X}$ (e.g., XTE J1118+480 2000 vs. 2005), indicating that $B_{\rm FAZ}$ and $R_{\rm FAZ}$ evolve dynamically (e.g. with disc truncation or jet magnetization) beyond single-parameter $\dot m$ scaling.
  - **Radio-to-optical curvature without mid-IR coverage**: Extrapolating a single radio power law to optical bands when the optically thick spectrum curves (as in V404 Cyg: $\alpha_{\rm radio} = +0.39 \to \alpha_{\rm IR} = -0.04$) biases the inferred $\nu_{\rm b}$ downward by $\sim 0.6\,\mathrm{dex}$ ($4\times$).
  - **Calibration dominance ($C_1$, $\kappa_{\rm geom}$, $k$, $q$) & prior sensitivity**: Multi-band lags directly constrain only the slope $s \propto Z(1/\beta - \cos\theta)$; changing $\kappa_{\rm geom}$ from $1$ to $2$ shifts $\beta$ from $0.39$ to $0.62$, and a $\pm 5\%$ shift in $q \in [0.95, 1.05]$ shifts $\beta$ across $0.31\text{–}0.58$. Flat-in-$\Gamma$ priors induce $\pi(\beta) \propto \beta\Gamma^3$ and depend materially on $\Gamma_{\max}$.
  - **Model-dependent cooling-break ceilings**: Inverted $E_{\rm cool}$ bounds depend strongly on assumed $\alpha_{\rm thin}$ and $\Delta\alpha_{\rm cool}$; in quiescence (A0620–00), even placing $E_{\rm cool} = E_{\rm b}$ still overshoots $L_{\rm X}$ by $5.5\times$ under $\alpha_{\rm thin} = -0.8, \Delta\alpha = -0.5$, requiring a steeper electron spectrum or an exponential high-energy cutoff, while lower-limit $\nu_{\rm b}$ inputs (V4641 Sgr) can flip from unconstrained to finite if the true break lies slightly above the limit.

## 4. Implementation Pitfalls & Paper Omissions

- **Factor-of-two mass-exponent typo in Russell et al. (2013) Eq. (6)**: Printed Eq. (6) writes $\nu_{\rm b} \propto M_{\rm BH}^{-(p+2)/(p+4)}$, omitting the factor of `2` in the denominator of Heinz & Sunyaev (2003) Eq. (14) ($\nu_{\rm b} \propto M_{\rm BH}^{-(p+2)/[2(p+4)]}$). Russell et al. (2013) Eq. (9) and Eq. (11) (`-0.23 ± 0.02`) restore the exact factor, whereas §3.2.3 evaluates the printed typo to quote a $5.5\times$ ($0.7\,\mathrm{dex}$) scatter across $3\text{–}30\,M_\odot$ instead of the exact $2.15\text{–}2.28\times$ ($0.33\text{–}0.36\,\mathrm{dex}$). Separately, Eq. (7) fixes $p = 2$ in the monochromatic luminosity scaling; retaining general $p \in [2, 3]$ shifts Eq. (10) from $0.535 \pm 0.081$ to $0.546 \pm 0.075$.
- **Undisclosed Eddington and bolometric conventions**: In Russell et al. (2013), Fig. 4b uses $L_{\rm Edd} = 1.38\times 10^{38}(M_{\rm BH}/M_\odot)\,\mathrm{erg\,s^{-1}}$ ($+9.8\%$ above pure hydrogen $1.257\times 10^{38}$) and plots GRO J0422+32 at $1.68\times$ its §2.1 prose luminosity; Fig. 5 is consistent with a $5\times$ bolometric geometric-midpoint box $5 L_\nu(\sqrt{2\times 10}\,\mathrm{keV})\Delta\nu_{2\text{–}10}$, sitting $5.53\times$ above a direct $2\text{–}10\,\mathrm{keV}$ synchrotron integral. Always make $C_{\rm Edd}$, band-integration method, and bolometric factors explicit function parameters.
- **Shared-band covariance & unweighted 2-point traps**: When optically thick and thin branches share a pivot datum (e.g. V404 Cyg H band), independent-branch propagation overestimates $\sigma_{\log\nu_{\rm b}}$ ($0.028\,\mathrm{dex}$ vs. exact shared-observation covariance $0.016\,\mathrm{dex}$). Conversely, an unweighted 2-point fit has $\mathrm{dof} = 0$ and undefined uncertainty—never substitute `0.0` for `NaN` when computing intersection envelopes.
- **Fixed-moment bug & tie-block splitting in ZDCF**: Freezing $\bar z(r_i, n_i)$ and $s_z(r_i, n_i)$ outside the Alexander Eq. (13) integral can invert the maximum-likelihood lag bin under uneven $n_i$; starting outward-from-median binning at `mid = N // 2` splits $\tau = 0$ tie blocks on regular cadences; non-binary-exact constant arrays produce spurious $r = 1$ unless `np.ptp(y) <= 1e-13 * scale` is checked before mean subtraction.
- **Unpublished $C_1$ normalization in lag-speed inversions**: Multiplying separately quoted summary values ($z_{\rm base} = 1.3\times 10^8\,\mathrm{cm}, \nu_b = 6\times 10^{13}\,\mathrm{Hz}$) yields $\beta \approx 0.21\text{–}0.22$, whereas first-principles Rybicki & Lightman equipartition gives $Z = 1.893\times 10^{22}\,\mathrm{cm\,Hz}$ ($\beta = 0.429$ static; $0.391$ with $k = 3$ kinetic Doppler). Always report exact $C_1$, $\kappa_{\rm geom}$, energy convention, and Doppler exponent alongside any inferred jet speed.
- **High-$N$ super-Gaussian quadrature & sub-pixel FDF aliasing**: Standard adaptive quadrature on $\int_0^\infty \cos(xt) e^{-t^N}\,dt$ loses accuracy near the sharp shoulder $t \approx 1$ for $N \gtrsim 500$, and point-sampling $F(\phi)$ misses narrow Burn-like components whose width is narrower than $\Delta\phi$. Use dense shoulder knots (`1e-10..42`) for the Fourier transform and exact underflow-safe analytical CDF bin-averaging (`super_gaussian_bin_average`) for discrete Faraday spectra.
- **Optical-depth cancellation in spherical SSA radiative transfer**: Naive evaluation of $\Phi(\tau) = 1 - \frac{2}{\tau^2}[1 - (1+\tau)e^{-\tau}]$ suffers catastrophic cancellation for $\tau \lesssim 0.25$. Switch to a 14-term exact alternating Taylor expansion for $\tau < 0.25$ to maintain $< 3\times 10^{-15}$ scalar/vector agreement, and always condition SSA Monte Carlo draws explicitly on $\gamma_{\min} \le \gamma_{\rm char} \le \gamma_{\max}$.

## 5. Transferable Use Cases (Where Else This Applies)

- Multi-wavelength synchrotron spectral-break localization, soft-state disc subtraction, equipartition $(B_{\rm eq}, R_{\rm FAZ})$ inversion, and X-ray cooling-break bounding in hard-state and quiescent BHXBs, NSXBs, and low-luminosity AGN.
- Compact-jet bulk speed measurements in X-ray binaries (X-ray/O-IR/sub-mm/radio lags during hard-state flares or Type I bursts) and core-shift/flare lag inversions in blazars and tidal disruption events.
- Broadband radio spectropolarimetric QU fitting, internal Faraday depolarization recovery, and baryonic mass-loading / cold-electron fraction bounds in transient X-ray binary ejecta, AGN jets, and tidal disruption event outflows.
- Irregularly sampled multi-wavelength reverberation mapping (AGN broad-line region, X-ray/UV/optical disc lags) requiring uninterpolated ZDCF + exact Eq. (13) peak likelihood + white/red-noise null significance floors.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import broken_powerlaw_sed as bps
from astrolab import faraday_mass_loading as fml
from astrolab import faraday_spectropolarimetry as fsp
from astrolab import jet_synchrotron as js
from astrolab import scale_invariant_jet as sij
from astrolab import time_series_ccf as ccf

# 1. Broken power-law branch intersection & high-energy cooling-break inversion
nu_r = np.array([1.4e9, 4.9e9, 8.5e9, 15.0e9])
nu_ir = np.array([1.0e14, 1.8e14, 2.5e14, 5.0e14])
f_r = bps.fit_log_power_law(nu_r, 25.0 * (nu_r / 4.2e13) ** 0.28, log10_flux_err_dex=np.full(4, 0.03))
f_ir = bps.fit_log_power_law(nu_ir, 25.0 * (nu_ir / 4.2e13) ** (-0.82), log10_flux_err_dex=np.full(4, 0.04))
brk = bps.intersect_power_law_branches(f_r, f_ir)
nu_cool = bps.infer_cooling_break_frequency(brk.nu_break_hz, 1.0e21, 5.0e35, alpha_thin=-0.8)
print(f"log10(nu_b/Hz) = {brk.log10_nu_break_hz:.2f}, E_cool = {nu_cool / bps.KEV_TO_HZ:.2f} keV")

# 2. Exact Heinz & Sunyaev (2003) scaling exponents (arbitrary-p vs. Russell+2013 Eq. 7)
env = sij.hs03_exponent_envelope((2.0, 3.0), (0.0, 0.5), luminosity_formula="hs03_general")
print(f"HS03 general dln(nu_b)/dln(L_nu)|_M = {env['dln_nub_dln_lnu_const_m'].mid:.3f} +/- {env['dln_nub_dln_lnu_const_m'].half_width:.3f}")

# 3. First-principles one-zone equipartition (B_eq, R_FAZ, Z_axial) & lag speed inversion
base = js.equipartition_jet_base(
    flux_mjy=4.0, dist_kpc=5.2, p=2.6, nu_break_hz=6.0e13, check_asymptotic_domain=True
)
th = np.deg2rad(40.0)
tau_s = js.jet_frequency_lag(9.0e9, 5.5e9, float(base.z_norm_cm_hz), beta=0.38, inclination_rad=th)
dz_cm = js.photosphere_distance(5.5e9, float(base.z_norm_cm_hz)) - js.photosphere_distance(9.0e9, float(base.z_norm_cm_hz))
beta_rec, gamma_rec = js.invert_jet_speed_from_lag(dz_cm, tau_s, th)
print(f"B_eq = {float(base.b_eq_g):.1f} G, Z = {float(base.z_norm_cm_hz):.3e} cm Hz, beta = {beta_rec:.3f}")

# 4. Uninterpolated Alexander (2013) ZDCF & exact Eq. (13) peak likelihood
rng = np.random.default_rng(0)
t = np.sort(rng.uniform(0.0, 50.0, 80))
y1 = np.exp(-0.5 * ((t - 18.0) / 2.0) ** 2) + rng.normal(0.0, 0.05, len(t))
y2 = np.exp(-0.5 * ((t - 21.0) / 2.0) ** 2) + rng.normal(0.0, 0.05, len(t))
zres = ccf.zdcf(t, y1, t, y2, min_pairs=11, lag_range=(-10.0, 10.0))
peak = ccf.zdcf_peak_likelihood(zres, lag_window=(-8.0, 8.0))
print(f"Recovered lag: {peak.peak_lag:.2f} +{peak.err_plus:.2f}/-{peak.err_minus:.2f}")

# 5. Broadband super-Gaussian Faraday depolarization & SSA baryonic mass loading
w99 = float(fsp.super_gaussian_containment_width(sigma_phi_rad_m2=25.0, shape_n=4.0))
ssa = fml.ssa_sphere_equipartition(
    flux_mjy=115.0, nu_peak_hz=1.28e9, distance_kpc=5.5, p=2.4, gamma_min=10.0, gamma_max=1.0e4
)
_, b_par = fml.turbulent_depolarization_b_parallel(ssa.b_perp_g, depol_fraction=0.05, theta_b_rad=np.deg2rad(45.0))
rot = fml.faraday_rotating_density_and_mass(w99, b_par, ssa.diameter_cm, geometry="cube")
print(f"W99={w99:.1f} rad/m^2, B_perp={1e3*float(ssa.b_perp_g):.0f} mG, M_rot={float(rot.mass_g):.2e} g")
```
