# High-Energy Catalog Association & Censored Stats

- **Domain**: Statistical & Catalog Inference
- **Tags**: `statistical-inference`, `monte-carlo`, `multi-messenger`, `relativistic-jets`, `compact-objects`
- **Source Reproduction(s)**: `reproductions/2026_xrb_jets_extreme_acceleration/`, `reproductions/2020_blazar_neutrino_counterpart_association/`
- **Primary Reference(s)**: Olivera-Nieto et al. (2026), *A&A* (`arXiv:2607.06360`); Giommi et al. (2020), *MNRAS* 497, 865 (`arXiv:2001.09355`); Akritas & Siebert (1996), *MNRAS* 278, 919; Li & Ma (1983), *ApJ* 272, 317
- **Linked Toolkit Components**: `astrolab.censored_stats`, `astrolab.catalog_association`, `astrolab.error_region_association`, `astrolab.multiplicity_likelihood`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

Multi-messenger population studies—whether linking Galactic black-hole X-ray binaries (BHXRBs) to $>100\,\mathrm{TeV}$ $\gamma$-ray sources or matching extragalactic blazars to high-energy IceCube neutrino tracks—confront three recurring statistical challenges: (1) small-sample correlation testing ($N \sim 6\text{–}15$) dominated by asymmetric measurement errors and mixed upper/lower limits; (2) spatial cross-matching against crowded Galactic-plane or high-latitude survey catalogs where sky-density gradients, localization error ellipses, and multi-source clustering invalidate naive Poisson counts; and (3) look-elsewhere / trial-factor calibration when scanning nested error-region scales or overlapping catalog subsamples. This consolidated playbook pairs doubly-censored Kendall rank correlation, spherical on/off WStat and source-level empirical nulls, shifted error-ellipse Galactic-longitude scrambling, and exact Poisson-multinomial multiplicity profile likelihoods.

## 2. Mathematical & Physical Formulation

All statistical estimators are dimensionless; sky coordinates and angular uncertainties use degrees ($\mathrm{deg}$), converted internally to radians, as implemented across `astrolab.censored_stats`, `astrolab.catalog_association`, `astrolab.error_region_association`, and `astrolab.multiplicity_likelihood`.

### Doubly-Censored Kendall Rank Correlation

Given paired observations $(x_i, y_i)$ with censoring indicators $c_{x,i}, c_{y,i} \in \{-1, 0, +1\}$ representing upper limits ($-1$: true value $\le$ quoted), detections ($0$), and lower limits ($+1$: true value $\ge$ quoted), the pairwise ordering sign $s_{ij} \in \{-1, 0, +1\}$ for any variable $z$ is unambiguous only when the censoring constraints guarantee strict ordering:

$$
s_{ij}(z) = \begin{cases}
+1 & \text{if } z_i < z_j \text{ and } c_i \in \{-1, 0\},\; c_j \in \{0, +1\}, \\
-1 & \text{if } z_i > z_j \text{ and } c_i \in \{0, +1\},\; c_j \in \{-1, 0\}, \\
0 & \text{otherwise (uninformative or tied pair).}
\end{cases}
$$

A pair $(i, j)$ ($i < j$) is concordant if $s_{ij}(x) s_{ij}(y) = +1$ ($N_{\mathrm{conc}}$ pairs) and discordant if $s_{ij}(x) s_{ij}(y) = -1$ ($N_{\mathrm{disc}}$ pairs). Two normalizations must be kept distinct:

$$
\tau_K^{\mathrm{comp}} = \frac{N_{\mathrm{conc}} - N_{\mathrm{disc}}}{N_{\mathrm{conc}} + N_{\mathrm{disc}}}, \qquad
\tau_K^{\mathrm{all}} = \frac{N_{\mathrm{conc}} - N_{\mathrm{disc}}}{\binom{n}{2}}.
$$

Here $\tau_K^{\mathrm{comp}}$ (`normalization="comparable"`) divides only by informative pairs, whereas $\tau_K^{\mathrm{all}}$ (`normalization="all_pairs"`, Akritas & Siebert 1996 §2.2) divides by all $\binom{n}{2}$ pairs. Asymmetric uncertainties $(v, \sigma_-, \sigma_+)$ are propagated via split-normal draws, and two-sided permutation significance shuffles $(y_i, c_{y,i})$ jointly while conditioning only on valid draws with $N_{\mathrm{conc}} + N_{\mathrm{disc}} > 0$:

$$
p = \frac{\#\{|\tau_{\mathrm{perm}}| \ge |\bar{\tau}_K|\}}{N_{\mathrm{perm,valid}}}, \qquad
p_{+1} = \frac{1 + \#\{|\tau_{\mathrm{perm}}| \ge |\bar{\tau}_K|\}}{1 + N_{\mathrm{perm,valid}}}, \qquad
\sigma = \sqrt{2}\,\mathrm{erfc}^{-1}(p).
$$

### Spherical Geometry, Galactic-Plane KDE Null, WStat & Empirical Null

Great-circle separation $\theta$ (Vincenty formula) and East-of-North position angle $\mathrm{PA} \in [0^\circ, 360^\circ)$ provide exact spherical distances and jet-cone alignments. For Galactic-plane populations, observed coordinates $(l_k, b_k)$ wrapped to $l \in [-180^\circ, 180^\circ)$ are fitted with a 2D Gaussian KDE and rejection-sampled under survey cuts ($|b| < b_{\max}$, $r_{\mathrm{GC}} > r_{\mathrm{GC,min}}$). Comparing observed ON pair counts $n_{\mathrm{on}}$ against OFF-normalized synthetic background $\alpha n_{\mathrm{off}}$ ($\alpha = N_{\mathrm{obs,off}} / N_{\mathrm{sim,off}}$) gives the Poisson profile-likelihood WStat (Li & Ma 1983 Eq. 17):

$$
TS(n_{\mathrm{on}}, n_{\mathrm{off}}, \alpha) = 2\left[n_{\mathrm{on}}\ln\!\left(\frac{1+\alpha}{\alpha}\frac{n_{\mathrm{on}}}{n_{\mathrm{on}}+n_{\mathrm{off}}}\right) + n_{\mathrm{off}}\ln\!\left((1+\alpha)\frac{n_{\mathrm{off}}}{n_{\mathrm{on}}+n_{\mathrm{off}}}\right)\right].
$$

Because clustered reference catalogs create super-Poisson pair counts ($\mathrm{Var}(N_{\mathrm{on}})/\mathrm{E}[N_{\mathrm{on}}] > 1$), `source_level_empirical_null` resamples whole source catalogs of size $N_{\mathrm{obs}}$ against the fixed target catalog to obtain calibrated one-sided empirical probabilities $p_{\mathrm{emp}}$ and $\sigma_{\mathrm{emp}} = \Phi^{-1}(1 - p_{\mathrm{emp}})$.

### Shifted Error Ellipses & Synchronized Galactic-Longitude Scrambling

For localized high-energy events (such as IceCube muon tracks) with asymmetric 90% coordinate uncertainties $(\alpha^{+e_{\alpha+}}_{-e_{\alpha-}}, \delta^{+e_{\delta+}}_{-e_{\delta-}})$, the shifted ellipse center and semi-axes at linear scale $s > 0$ are:

$$
\alpha_c = \alpha + \frac{e_{\alpha+} - e_{\alpha-}}{2}, \quad
a = \frac{e_{\alpha+} + e_{\alpha-}}{2}, \qquad
\delta_c = \delta + \frac{e_{\delta+} - e_{\delta-}}{2}, \quad
b = \frac{e_{\delta+} + e_{\delta-}}{2}.
$$

Coordinate-plane area is $A_i^{\mathrm{coord}} = \pi (s a_i)(s b_i)$, whereas true spherical tangent-plane solid angle projects coordinate-degree $\Delta\alpha$ semi-axes by $\cos\delta_{c,i}$ ($A_i^{\mathrm{tang}} = \pi (s a_i \cos\delta_{c,i})(s b_i)$ for ellipses and $\pi (s r_i)^2$ for isotropic angular circles). To test extragalactic catalog coincidences while preserving Galactic-plane avoidance, `scramble_galactic_longitude` applies the exact orthogonal ICRS $\leftrightarrow$ Galactic rotation matrix, holds each source's latitude $b_j$ fixed, and draws $l'_j \sim U(0^\circ, 360^\circ)$. Evaluating overlapping catalog subsets (e.g., All / LSP / ISP+HSP) on the **same** scrambled parent sky yields the correlated empirical post-trial probability $p_{\mathrm{post}} = \Pr(\min_k p_k^{\mathrm{trial}} \le \min_k p_k^{\mathrm{obs}})$, benchmarked against deterministic constant-latitude geometric integration.

### Exact Poisson-Multinomial Multiplicity Likelihood & Nested-Scan Trials

Given $M$ sky regions with heterogeneous expected background counts $\mu_i = \rho s^2 A_i$ ($B_i \sim \mathrm{Poisson}(\mu_i)$) and $N$ signal counterparts injected uniquely without replacement ($K_i = B_i + S_i$, $S_i \in \{0, 1\}$, $\sum_i S_i = N$), the exact joint probability of the truncated multiplicity histogram $\boldsymbol{\theta} = (n_1, n_2, \dots, n_K)$ ($n_0 = M - \sum_{k=1}^K n_k$, $x_0 = 1$) is given by the constrained Poisson-multinomial generating function:

$$
P_N(\boldsymbol{\theta}) = \frac{[z^N \prod_{k=1}^K x_k^{n_k}]}{\binom{M}{N}} \prod_{i=1}^{M} \left[\sum_{k=0}^{K} \left(q_{ik}^{(0)} + z\,q_{ik}^{(1)}\right) x_k\right], \qquad
q_{ik}^{(h)} = \Pr[\min(B_i + h, K) = k].
$$

Vectorized active-prefix dynamic programming with per-step log-space rescaling (`fixed_signal_logpmf_grid`) evaluates exact $\ln P_N(\boldsymbol{\theta})$ across all $N \in \{0, \dots, N_{\max}\}$ in milliseconds without Monte Carlo tail noise. Discovery significance uses $TS = 2[\ln P_{\hat{N}}(\boldsymbol{\theta}) - \ln P_0(\boldsymbol{\theta})]$, while null-result upper limits at one-sided confidence levels 90%, 95%, and 99% cross $-2\Delta\ln\mathcal{L}(N) = z_{\mathrm{CL}}^2 \in \{1.6424, 2.7055, 5.4119\}$. Scanning nested concentric scales $s_1 < \dots < s_L$ is calibrated by drawing independent Poisson increments $\Delta B_i^{(m)} \sim \mathrm{Poisson}(\mu_{i,\mathrm{base}}(s_m^2 - s_{m-1}^2))$ on a shared background and evaluating the Clopper–Pearson binomial confidence interval of the empirical $\max_s TS$ exceedance rate.

## 3. Assumptions & Failure Boundaries

- **Exact benchmarks verified in `verify.py` and unit tests**:
  - Uncensored `akritas_siebert_tau` matches `scipy.stats.kendalltau` to $< 10^{-15}$; conditional permutation handling reproduces the exact $p = 1.0$ edge case when zero-informative-pair draws occur.
  - Pure-NumPy ICRS $\leftrightarrow$ Galactic rotation matches `astropy.coordinates.SkyCoord` to $1.4\times 10^{-13}\,\mathrm{deg}$ and preserves $b$ to $5.7\times 10^{-14}\,\mathrm{deg}$.
  - `wstat_profile_ts` matches Li & Ma (1983) Eq. 17 to machine precision across interior points and zero-count boundaries.
  - Exact DP `fixed_signal_logpmf` sums to $1.0$ over all possible multiplicity histograms on heterogeneous $M = 5$ tests to $4.4\times 10^{-16}$ and matches brute-force subset enumeration to $< 10^{-13}$.
  - Deterministic constant-latitude geometric integration agrees with $10^4$-trial Galactic-longitude scrambling to $0.4\,\mathrm{SE}$ (`17.32` vs. `17.33` for 3HSP).
- **Regimes where methods break down or become biased**:
  - **Multi-bin $\sum TS_i$ treated as 1-d.o.f. & super-Poisson clustering**: Summing fine-bin WStat inside $[0^\circ, 1^\circ)$ as 1 d.o.f. inflates significance by $1.5\text{–}2.5\sigma$; even pooled 1-d.o.f. WStat overstates significance under target clustering ($\mathrm{Var}/\mathrm{Mean} = 1.58\text{–}1.70$ in 1HGPS+1LHAASO BHXRB tests).
  - **Small-angle ellipse breakdown near celestial poles**: Coordinate-plane $\Delta\alpha$ ellipses deform severely at $|\delta| \gtrsim 85^\circ$ (e.g., `IceCube-140122A` at $\delta = -86.16^\circ$); spherical caps are required near poles.
  - **Finite-MC tail resolution**: Estimating post-trial $p \sim 5\times 10^{-4}$ from $10^4$ trials yields only $\sim 4\text{–}6$ exceedances (95% Clopper–Pearson interval spanning $\sim 0.5\sigma$); $<10\%$ tail precision requires $\gtrsim 2.5\times 10^5$ trials.
  - **Dense-catalog DP state space**: Exact DP scales with $\prod_{k=1}^K (n_k + 1)(N_{\max} + 1)$ and is designed for sparse multiplicity counts ($M \sim 10\text{–}200$, $K = 4$); dense histograms with large counts in every bin require Monte Carlo or Gaussian approximations.

## 4. Implementation Pitfalls & Paper Omissions

- **Comparable-pair vs. all-pair $\tau_K$ & undefined permutations**: Normalizing $\tau_K$ by comparable pairs vs. $\binom{n}{2}$ differs by $\sim 2\times$ under heavy censoring; zero-informative-pair permutations (`NaN`) must be excluded from `n_perm_valid`.
- **Coordinate-plane vs. tangent-plane ellipse areas**: Omitting $\cos\delta_c$ inflates solid angle by $+7.2\%$ across mid-latitude neutrino tracks (`297.52` vs. `277.64 deg^2`), making Giommi et al.'s Path B background slightly conservative ($TS = 12.87$ vs. $14.80$ under tangent-plane). Always keep `ra_is_arc` consistent between area and containment functions.
- **One-sided vs. two-sided profile upper limits**: Applying two-sided $\chi^2_1$ (`2.7055`) instead of one-sided half-$\chi^2_1$ (`1.6424`) shifts the 90% LBL upper limit from `3.40` to `4.62`. Similarly, distinguish physical feasibility limits ($N = M - n_0$) from artificial scan ceilings (`max_signal`).
- **Poisson upper-tail cancellation**: Computing $P(B \ge K) = 1 - \sum_{k=0}^{K-1} P(B = k)$ suffers catastrophic cancellation at tiny $\mu$ ($\mu = 10^{-4}, K = 4$ underflows to `0` instead of $4.17\times 10^{-18}$); always use `scipy.stats.poisson.sf(K - 1, mu)`.
- **Ordering prefix bias in exposure scaling**: Replicating a coordinate-sorted event table via `tile(mu)[:M_T]` biases fractional exposures whenever error areas vary across RA (`-3.5%` at $1.5\times$ on `sample.tex`); sample remainders uniformly without replacement.
- **Direct provenance & table-to-prose cross-checks**: Both source papers contained verifiable prose/table slips caught only by direct cross-check ($L_{\mathrm{rad}}$ denominator typo in Olivera-Nieto et al. Sec. 3; `IceCube-190819A` copied MJD/latitude, `27.4` vs. `24.98 deg^2/source`, and 2-source Table 5 vs. Table 6 ring shift in Giommi et al.).

## 5. Transferable Use Cases (Where Else This Applies)

- Testing multi-wavelength luminosity and jet-power correlations with upper/lower limits in microquasars, blazars, pulsar wind nebulae, and tidal disruption events.
- Quantifying spatial coincidence significance between high-energy neutrino alerts (IceCube, KM3NeT, Baikal-GVD, P-ONE) and multi-wavelength AGN/blazar/TDE catalogs via shifted error ellipses, synchronized Galactic-longitude scrambling, and exact multiplicity likelihoods.
- Cross-matching Galactic compact-object populations against VHE/UHE $\gamma$-ray surveys (H.E.S.S., HAWC, LHAASO, CTAO) while controlling for Galactic gradients, multi-component clustering, and directional jet-cone alignments.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import (
    catalog_association as ca,
    censored_stats as cs,
    error_region_association as era,
    multiplicity_likelihood as ml,
)

rng = np.random.default_rng(42)

# 1. Doubly-censored Kendall tau_K (comparable & all_pairs normalizations)
x = np.array([1.2, 2.5, 3.1, 4.8, 6.0, 7.5, 9.2])
y = np.array([33.1, 33.4, 33.8, 34.2, 34.9, 35.1, 35.6])
cens_y = np.array([-1, -1, 0, -1, 0, 0, 0])
res_tau = cs.censored_kendall_permutation(
    x, y, cens_y=cens_y, x_err_lo=0.1 * x, x_err_hi=0.1 * x, n_mc=200, n_perm=2000, rng=rng
)

# 2. Shifted asymmetric error ellipses & synchronized Galactic-longitude scrambling
regions = [
    era.ShiftedEllipse.from_asymmetric_bounds(77.43, 5.72, 0.95, 0.65, 0.50, 0.30),
    era.ShiftedEllipse.from_circle(187.90, 13.30, 1.30),
]
cat_ra = rng.uniform(0.0, 360.0, 400)
cat_dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 400)))
masks = {"all": np.ones(400, dtype=bool), "bright": np.arange(400) < 200}
sync = era.synchronized_galactic_longitude_scramble_test(
    cat_ra, cat_dec, masks, regions, n_trials=500, rng=rng
)

# 3. Exact DP Poisson-multinomial multiplicity profile likelihood
mu = np.full(70, 20.13 / 70.0)
prof = ml.profile_multiplicity_likelihood(np.array([43, 20, 6, 1, 0]), mu, max_signal=40)
```
