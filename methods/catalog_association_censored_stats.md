# High-Energy Catalog Association & Censored Stats

- **Domain**: Statistical & Catalog Inference
- **Tags**: `statistical-inference`, `monte-carlo`, `relativistic-jets`, `compact-objects`
- **Source Reproduction(s)**: `reproductions/2026_xrb_jets_extreme_acceleration/`
- **Primary Reference(s)**: Olivera-Nieto et al. (2026), *A&A* (`arXiv:2607.06360`); Akritas & Siebert (1996), *MNRAS* 278, 919; Li & Ma (1983), *ApJ* 272, 317
- **Linked Toolkit Components**: `astrolab.censored_stats`, `astrolab.catalog_association`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

Population studies of extreme high-energy astrophysical sources—such as black-hole X-ray binaries (BHXRBs) linked to $>100\,\mathrm{TeV}$ $\gamma$-ray emitters or blazars linked to high-energy neutrinos—face two coupled statistical obstacles: (1) small sample sizes ($N \sim 6\text{–}15$) dominated by asymmetric measurement errors and mixed left/right censoring (upper and lower limits), and (2) spatial cross-matching against crowded Galactic-plane or all-sky survey catalogs where background gradients and correlated multi-source pairing violate naive Poisson assumptions. This framework pairs doubly-censored Kendall rank correlation (with Monte Carlo error propagation and conditional permutation significance) with spherical on/off WStat and source-level empirical-null spatial association testing.

## 2. Mathematical & Physical Formulation

All statistical estimators are dimensionless; spherical sky coordinates and angular separations use degrees ($\mathrm{deg}$), converted internally to radians, as implemented in `astrolab.censored_stats` and `astrolab.catalog_association`.

### Doubly-Censored Kendall Rank Correlation

Given paired observations $(x_i, y_i)$ with censoring indicators $c_{x,i}, c_{y,i} \in \{-1, 0, +1\}$ representing upper limits ($-1$: true value $\le$ quoted), detections ($0$), and lower limits ($+1$: true value $\ge$ quoted), the pairwise ordering sign $s_{ij} \in \{-1, 0, +1\}$ for any variable $z$ is unambiguous only when the censoring constraints guarantee strict ordering:

$$
s_{ij}(z) = \begin{cases}
+1 & \text{if } z_i < z_j \text{ and } c_i \in \{-1, 0\},\; c_j \in \{0, +1\}, \\
-1 & \text{if } z_i > z_j \text{ and } c_i \in \{0, +1\},\; c_j \in \{-1, 0\}, \\
0 & \text{otherwise (uninformative or tied pair).}
\end{cases}
$$

A pair $(i, j)$ ($i < j$) is concordant if $s_{ij}(x) s_{ij}(y) = +1$ ($N_{\mathrm{conc}}$ pairs) and discordant if $s_{ij}(x) s_{ij}(y) = -1$ ($N_{\mathrm{disc}}$ pairs). Two normalizations exist in the literature and must be kept distinct:

$$
\tau_K^{\mathrm{comp}} = \frac{N_{\mathrm{conc}} - N_{\mathrm{disc}}}{N_{\mathrm{conc}} + N_{\mathrm{disc}}}, \qquad
\tau_K^{\mathrm{all}} = \frac{N_{\mathrm{conc}} - N_{\mathrm{disc}}}{\binom{n}{2}}.
$$

Here $\tau_K^{\mathrm{comp}}$ (`normalization="comparable"`) divides only by informative pairs and attains $\pm 1$ whenever all comparable pairs agree, whereas $\tau_K^{\mathrm{all}}$ (`normalization="all_pairs"`, Akritas & Siebert 1996 §2.2) divides by all $\binom{n}{2}$ pairs and shrinks smoothly toward zero as the censored fraction rises.

Asymmetric published uncertainties $(v, \sigma_-, \sigma_+)$ are propagated by split-normal draws: with probability $1/2$ draw $v - |Z|\sigma_-$ and with probability $1/2$ draw $v + |Z|\sigma_+$ ($Z \sim \mathcal{N}(0, 1)$), enforcing positivity where required. Averaging across $N_{\mathrm{MC}}$ realizations gives $\bar{\tau}_K$. Two-sided permutation significance shuffles $(y_i, c_{y,i})$ jointly across $N_{\mathrm{perm}}$ trials while conditioning only on valid permutations with $N_{\mathrm{conc}} + N_{\mathrm{disc}} > 0$:

$$
p = \frac{\#\{|\tau_{\mathrm{perm}}| \ge |\bar{\tau}_K|\}}{N_{\mathrm{perm,valid}}}, \qquad
p_{+1} = \frac{1 + \#\{|\tau_{\mathrm{perm}}| \ge |\bar{\tau}_K|\}}{1 + N_{\mathrm{perm,valid}}}, \qquad
\sigma = \sqrt{2}\,\mathrm{erfc}^{-1}(p).
$$

### Spherical Separation, Position Angle & Galactic-Plane KDE Null

For two sky coordinates $(\alpha_1, \delta_1)$ and $(\alpha_2, \delta_2)$ (or Galactic $(l, b)$), the exact Haversine angular separation $\theta$ and East-of-North position angle $\mathrm{PA} \in [0^\circ, 360^\circ)$ are:

$$
\theta = 2\arcsin\!\sqrt{\sin^2\!\frac{\Delta\delta}{2} + \cos\delta_1\cos\delta_2\sin^2\!\frac{\Delta\alpha}{2}}, \qquad
\mathrm{PA} = \mathrm{atan2}\!\left(\sin\Delta\alpha\cos\delta_2,\; \cos\delta_1\sin\delta_2 - \sin\delta_1\cos\delta_2\cos\Delta\alpha\right) \bmod 360^\circ.
$$

To model the large-scale Galactic-plane spatial distribution without neural-network variance, observed source coordinates $(l_k, b_k)$ wrapped to $l \in [-180^\circ, 180^\circ)$ are fitted with a 2D Gaussian kernel density estimate using Scott's covariance scaling $h \propto n^{-1/6}$ (rescalable by a bandwidth factor for sensitivity audits). Synthetic coordinates are rejection-sampled from this KDE subject to the exact survey boundary cuts ($|b| < b_{\max}$ and Galactic-Centre separation $r_{\mathrm{GC}} > r_{\mathrm{GC,min}}$).

### On/Off Poisson WStat & Source-Level Empirical Null

Counting observed and synthetic pairs across a reference catalog in an ON signal region ($\theta \in [0^\circ, \theta_{\mathrm{on}})$) and a background-dominated OFF annulus ($\theta \in [\theta_{\mathrm{off,lo}}, \theta_{\mathrm{off,hi}})$) yields the background normalization factor $\alpha = N_{\mathrm{obs,off}} / N_{\mathrm{sim,off}}$ and expected ON count $\mu_{\mathrm{on}} = \alpha N_{\mathrm{sim,on}}$. Under independent Poisson counts, the exact profile-likelihood ratio statistic (Li & Ma 1983 Eq. 17; WStat) is:

$$
TS(n_{\mathrm{on}}, n_{\mathrm{off}}, \alpha) = 2\left[n_{\mathrm{on}}\ln\!\left(\frac{1+\alpha}{\alpha}\frac{n_{\mathrm{on}}}{n_{\mathrm{on}}+n_{\mathrm{off}}}\right) + n_{\mathrm{off}}\ln\!\left((1+\alpha)\frac{n_{\mathrm{off}}}{n_{\mathrm{on}}+n_{\mathrm{off}}}\right)\right],
$$

with exact boundary limits $TS(0, n_{\mathrm{off}}, \alpha) = 2 n_{\mathrm{off}}\ln(1+\alpha)$ and $TS(n_{\mathrm{on}}, 0, \alpha) = 2 n_{\mathrm{on}}\ln((1+\alpha)/\alpha)$, and signed 1-d.o.f. significance $S = \mathrm{sgn}(n_{\mathrm{on}} - \alpha n_{\mathrm{off}})\sqrt{TS}$.

However, when the reference catalog is spatially clustered (as along the inner Galactic plane), a single random source can generate multiple ON pairs within $\theta_{\mathrm{on}}$, making total pair counts super-Poissonian ($\mathrm{Var}(N_{\mathrm{on}}) / \mathrm{E}[N_{\mathrm{on}}] > 1$). The exact frequentist calibration draws $N_{\mathrm{trials}}$ synthetic catalogs of size $N_{\mathrm{obs}}$ directly from the null distribution, counts $N_{\mathrm{on}}^{(t)}$ against the same fixed reference catalog, and computes the one-sided empirical tail probability:

$$
p_{\mathrm{emp}} = \frac{\#\{N_{\mathrm{on}}^{(t)} \ge N_{\mathrm{on,obs}}\}}{N_{\mathrm{trials}}}, \qquad
\sigma_{\mathrm{emp}} = \Phi^{-1}(1 - p_{\mathrm{emp}}).
$$

## 3. Assumptions & Failure Boundaries

- **Regimes where it holds**:
  - Doubly-censored $\tau_K$ is non-parametric and invariant to any strictly monotonic rescaling of $x$ or $y$ (e.g., $\log_{10} L$ vs. $L$), requiring only that censoring flags reflect valid inequality bounds and that $N_{\mathrm{perm}}$ resolves the target tail probability.
  - Pooled 1-d.o.f. WStat is asymptotically accurate when pair counts are independent Poisson events and background gradients across $[\theta_{\mathrm{on}}, \theta_{\mathrm{off,hi}}]$ are captured by the null catalog.
  - Source-level empirical null calibration (`source_level_empirical_null`) remains valid under arbitrary clustering of the fixed reference catalog, conditioned on the spatial null distribution of the tested source sample.
- **Exact benchmarks verified in `verify.py` and unit tests**:
  - Uncensored `akritas_siebert_tau` matches `scipy.stats.kendalltau` to $< 10^{-15}$ on random and tied samples and satisfies exact invariance under monotonic transforms.
  - Conditional permutation handling reproduces the exact $p = 1.0$ edge case when a subset of permutations has zero informative pairs (`n_perm_undefined` tracked explicitly).
  - Haversine separations and East-of-North position angles agree with analytical cardinal-direction and antipodal limits to $< 10^{-12}\,\mathrm{deg}$.
  - `wstat_profile_ts` matches Li & Ma (1983) Eq. 17 to machine precision across interior points and zero-count boundaries, and obeys $TS = 0$ at $n_{\mathrm{on}} = \alpha n_{\mathrm{off}}$.
  - Source-level empirical null variance matches theoretical Poisson variance ($\mathrm{Var}/\mathrm{Mean} \approx 1$) on sparse isotropic catalogs while quantitatively exposing super-Poisson overdispersion ($\mathrm{Var}/\mathrm{Mean} = 1.58\text{–}1.70$) on the crowded Galactic plane.
- **Regimes where it breaks down or becomes biased**:
  - **Multi-bin $\sum TS_i$ treated as 1-d.o.f.**: Summing $TS_i$ across $k$ fine angular bins inside $[0^\circ, \theta_{\mathrm{on}})$ (especially including negative-residual bins where $n_{\mathrm{on},i} < \alpha n_{\mathrm{off},i}$) and converting via $\sqrt{\sum TS_i}$ inflates nominal significance by $1.5\text{–}2.5\sigma$ relative to both $\chi^2_k$ and pooled 1-d.o.f. WStat.
  - **Uncalibrated Poisson WStat on clustered catalogs**: Even a properly pooled 1-d.o.f. WStat overstates significance whenever one test source can match multiple clustered reference components (in the 1HGPS + 1LHAASO BHXRB test, $\mathrm{Var}/\mathrm{Mean} = 1.64$ shifts Class A+B radio-detected significance from $+3.17\sigma$ pooled WStat down to $2.51\sigma$ empirical).
  - **Small-$N$ permutation resolution ceiling**: With $N_{\mathrm{perm}}$ finite trials, $+1$-smoothed significance saturates at $\sqrt{2}\,\mathrm{erfc}^{-1}(1/(N_{\mathrm{perm}}+1))$ (e.g., $3.66\sigma$ for $N_{\mathrm{perm}} = 4000$), while exact combinatorial permutations of $N$ uncensored points cannot exceed $p_{\min} = 2/N!$ ($N = 4 \implies 1.73\sigma$ ceiling).
  - **Unassociated catalog definition & KDE bandwidth**: Background expectations shift smoothly with KDE bandwidth ($\sim \pm 15\%$ across `0.7x–1.4x` Scott scaling) and sensitively with whether unassociated survey sources are filtered strictly by empty association name vs. broader non-$\gamma$-ray-counterpart exclusions.

## 4. Implementation Pitfalls & Paper Omissions

- **Comparable-pair vs. all-pair $\tau_K$ denominator**: Calling the comparable-pair estimator "Akritas & Siebert (1996)" without stating the denominator creates a factor of $\sim 2$ discrepancy when $> 50\%$ of sources are upper limits (e.g., $+0.803$ vs. $+0.428$ for $L_{\mathrm{peak,HCS}}$). Always expose and report both normalizations.
- **Zero-informative-pair permutations**: Under heavy censoring, random shuffles can occasionally produce $N_{\mathrm{conc}} + N_{\mathrm{disc}} = 0$ (`NaN` $\tau$). Counting `NaN` draws in the denominator artificially lowers $p$; always exclude undefined draws from `n_perm_valid` and record `n_perm_undefined`.
- **Monte Carlo overlap of nominal upper limits**: A high upper limit (such as Cyg X-3's bubble upper limit) is not strictly equivalent to excluding the source once asymmetric measurement uncertainties are resampled—V4641 Sgr exceeds the Cyg X-3 limit in $22.4\%$ of MC draws, producing informative pairs. Always audit exclusion, upper-limit, and lower-limit modes explicitly.
- **Permuting MC-averaged $\bar{\tau}_K$ vs. per-draw averaging**: Computing the permutation null against $\bar{\tau}_K$ yields slightly narrower null spread than averaging single-draw permutation distributions; state the exact ordering and verify that qualitative conclusions are unaffected.
- **Illustrative significance scaling vs. statistical power**: Evaluating the significance of a noiseless linear relation perturbed by measurement scatter as a function of $N$ illustrates the detectability floor, not true Monte Carlo power (detection fraction across noisy realizations with intrinsic scatter).
- **Direct unit cross-checks on published tables**: Always recompute derived catalog luminosities (e.g., $L_{\mathrm{rad}} = 4\pi D^2 \nu F_\nu$) from raw fluxes and distances before trusting printed prose formulas.

## 5. Transferable Use Cases (Where Else This Applies)

- Testing multi-wavelength luminosity and jet-power correlations with upper/lower limits in microquasars, blazars, pulsar wind nebulae, and tidal disruption events.
- Quantifying spatial coincidence significance between high-energy neutrino arrival directions (IceCube, KM3NeT) and blazar or Galactic-plane source catalogs with realistic source-level empirical nulls.
- Cross-matching radio/X-ray compact-object populations against VHE/UHE $\gamma$-ray surveys (H.E.S.S., HAWC, LHAASO, CTAO) while controlling for Galactic longitude/latitude gradients and multi-component clustering.
- Auditing whether directional jet position angles align preferentially with extended $\gamma$-ray lobes or halos via exact spherical bearing geometry.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import catalog_association as ca
from astrolab import censored_stats as cs

# 1. Doubly-censored Kendall tau_K (comparable & all_pairs) with asymmetric errors
rng = np.random.default_rng(42)
x = np.array([1.2, 2.5, 3.1, 4.8, 6.0, 7.5, 9.2])
y = np.array([33.1, 33.4, 33.8, 34.2, 34.9, 35.1, 35.6])
cens_y = np.array([-1, -1, 0, -1, 0, 0, 0])  # -1: upper limit, 0: detection
res = cs.censored_kendall_permutation(
    x, y, cens_y=cens_y, x_err_lo=0.1 * x, x_err_hi=0.1 * x,
    n_mc=200, n_perm=2000, normalization="comparable", rng=rng,
)
tau_all, _, _, _ = cs.akritas_siebert_tau(x, y, cens_y=cens_y, normalization="all_pairs")

# 2. Galactic-plane KDE null, WStat on/off test, and source-level empirical null
l_src = np.array([-45.0, -28.0, -14.0, 12.0, 26.0, 44.0, 58.0, 72.0])
b_src = np.array([-0.8, 0.4, -1.2, 0.6, -0.3, 1.1, -0.5, 0.9])
l_ref = np.array([-27.8, -13.7, 12.4, 26.3, 44.9, 60.2])
b_ref = np.array([0.3, -1.0, 0.5, -0.1, 0.8, -0.4])
l_sim, b_sim = ca.galactic_plane_kde_sample(l_src, b_src, n_samples=5000, rng=rng)
on_off = ca.on_off_separation_analysis(l_src, b_src, l_sim, b_sim, l_ref, b_ref)
emp = ca.source_level_empirical_null(
    on_off.n_obs_on, l_src.size, l_sim, b_sim, l_ref, b_ref, n_trials=1000, rng=rng,
)
```
