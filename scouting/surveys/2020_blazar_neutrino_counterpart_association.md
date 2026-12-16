# Stage 1 Survey: Giommi et al. (2020) — IceCube High-Energy Neutrinos & Blazar Counterparts

- **Slug**: `2020_blazar_neutrino_counterpart_association`
- **Paper**: Paolo Giommi, Theo Glauch, Paolo Padovani, Elisa Resconi, Andrea Turcati & Yu-Ling Chang (2020), *"Dissecting the regions around IceCube high-energy neutrinos: growing evidence for the blazar connection"*, *MNRAS* 497, 865 (`arXiv:2001.09355`)
- **Primary Source Cache**: `.cache/2001.09355/src/` (`IceCube_tracks_accepted.tex`, `sample.tex`, `gp_table.tex`, `table_Andrea.tex`, `corr_nogamma_table.tex`, `final_table.tex`, vector PDFs)
- **Recommendation**: **Accept — High Priority (Tiered Verification)**. Directly exercises AstroLab's first multi-paper component reuse (`astrolab.catalog_association`) and first multi-paper consolidated Method Playbook (`methods/catalog_association_censored_stats.md`), while distilling two new orthogonal reusable modules (`astrolab.error_region_association` and `astrolab.multiplicity_likelihood`).

## 1. Dual Analysis Paths & Exact Quantitative Inventory

### Path A — Catalog Cross-Matching with Galactic-Longitude Randomization (Sec. 3.1, Tables 3 & 4)
- **Track sample**: 94 public IceCube tracks (DIF, HES, AHES, EHE); cutting $|b| \le 10^\circ$, area $> \pi (3^\circ)^2$, or `bad angular resolution` leaves **70 high-latitude tracks** (`sample.tex`) and **24 excluded tracks** (`gp_table.tex`).
- **Shifted asymmetric error ellipses ($\Omega_{90}$)**: For quoted asymmetric 90% bounds $(\alpha^{+e_{\alpha+}}_{-e_{\alpha-}}, \delta^{+e_{\delta+}}_{-e_{\delta-}})$, center shifts to $\alpha_c = \alpha + (e_{\alpha+} - e_{\alpha-})/2$, $\delta_c = \delta + (e_{\delta+} - e_{\delta-})/2$ with semi-axes $a = (e_{\alpha+} + e_{\alpha-})/2$, $b = (e_{\delta+} + e_{\delta-})/2$. Five HES tracks without explicit 90% bounds use circular radius $1.3^\circ$.
- **Null randomization**: Keep all 70 ellipses fixed; preserve each catalog source's Galactic latitude $b_j$ while drawing uniform Galactic longitude $l'_j \sim U(0^\circ, 360^\circ)$ across $10^4$ trials.
- **Paper Table 3 benchmarks**:
  - **4LAC** (`2794` all / `1289` LSP / `843` ISP+HSP / `662` No SED): expected `21.6 / 9.9 / 6.8 / 5.0`, observed `26 / 10 / 8 / 8`, local $p = 0.20 / 0.53 / 0.37 / 0.13$, post-trial $p = 0.38$ ($0.30\sigma$).
  - **3FHL** (`1301` all / `400` LSP / `901` ISP+HSP): expected `9.3 / 3.1 / 6.3`, observed `14 / 5 / 9`, local $p = 0.09 / 0.19 / 0.18$, post-trial $p = 0.15$ ($1.02\sigma$).
  - **3HSP** (`2011` all / `1005` $\gamma$-detected): expected `15.8 / 7.7`, observed `29 / 12`, local $p = 10^{-3} / 0.09$, post-trial $p = 3 \times 10^{-3}$ ($2.79\sigma$).
  - **Closure check**: Table 4 lists `17` non-$\gamma$-ray 3HSP sources inside $\Omega_{90}$, and Table 5 lists `12` $\gamma$-ray 3HSP sources labeled `a` ($\Omega_{90}$), closing `17 + 12 = 29` exactly.

### Path B — VOU-Blazars Dissection & Multiplicity Profile Likelihood Ratio Test (Sec. 3.2–3.3, Tables 5 & 6, Figs. 3–6)
- **Exact area & control-region density resolution**:
  - Summing coordinate-plane ellipse areas $\sum_{i=1}^{70} \pi a_i b_i$ over `sample.tex` yields **$297.518328\,\mathrm{deg}^2$** (vs. true spherical tangent-plane area **$277.635683\,\mathrm{deg}^2$**, $-6.68\%$).
  - Using the control-region density $\rho = 103 / 2573 = 0.040031\,\mathrm{deg}^{-2}$ (`24.9806 deg²/source`, exposing the prose `27.4 deg²/source` discrepancy in Sec. 3.2.2), $\mu(s) = \frac{103}{2573} \times 297.518328 \times s^2$ gives **`11.910, 14.411, 20.128, 26.798`** at $s \in \{1.0, 1.1, 1.3, 1.5\}$ — matching Table 6's `11.9, 14.4, 20.1, 26.8` to every single printed digit!
- **Multiplicity likelihood ratio test (Eq. 1)**:
  - For each track $i \in \{1,\dots,70\}$, background counts follow $B_i \sim \mathrm{Poisson}(\mu_i)$ with $\mu_i = \rho s^2 \pi a_i b_i$. Under $H_1(N)$, $N$ tracks are selected uniformly without replacement to receive $+1$ signal source ($K_i = B_i + S_i$).
  - Observables are the truncated multiplicity histogram $\boldsymbol{\theta} = (n_1, n_2, n_3, n_{\ge 4})$ ($n_0 = 70 - \sum_{k=1}^4 n_k$). Its exact joint probability mass function is given by the constrained Poisson-multinomial generating function:
    $$P_N(\boldsymbol{\theta}) = \frac{[z^N \prod_{k=1}^4 x_k^{n_k}]}{\binom{70}{N}} \prod_{i=1}^{70} \left[\sum_{k=0}^4 \left(q_{ik}^{(0)} + z\,q_{ik}^{(1)}\right) x_k\right], \qquad q_{ik}^{(h)} = \Pr[\min(B_i + h, 4) = k].$$
  - Exact DP verification on Fig. 4 (`counts.pdf`) IBL/HBL vector `(43, 20, 6, 1, 0)` at $s = 1.3$: recovers $\hat{N} = 15$ (paper: `15 ± 3.6`), $TS = 12.8743$ (paper: `12.51`, residual `+0.364`), while Table 5's literal `a+b+c` vector `(45, 18, 6, 1, 0)` gives $\hat{N} = 13$, $TS = 9.1054$.
  - On LBL `(56, 11, 3, 0, 0)` at $s = 1.3$: $\hat{N} = 0$, $TS = 0$, and the **one-sided** 90% threshold $q_{90} = 1.28155^2 = 1.6424$ yields `90% UL = 3.40` (paper `3.48`; vs. `4.62` under two-sided `2.7055`).
  - **Trial factor & exposure scaling**: Paper reports nested-scale trial factor $f_{\rm eff} = 1.64$ across $\{1.0, 1.1, 1.3, 1.5\}$ and $2 \times 1.64 = 3.28$ across IBL/HBL + LBL (`local p = 1.9e-4 -> post-trial p = 6.2e-4 = 3.23σ`), plus $\Sigma \propto T^{0.55}$ (requiring $\sim 2.2\times$ exposure for $5\sigma$).

## 2. Public Data Strategy
1. **Staged paper tables** (parsed verbatim from `sample.tex`, `gp_table.tex`, `final_table.tex`, `corr_nogamma_table.tex` into clean CSVs in `reference/`).
2. **Version-locked public VizieR catalogs** (compact CSV/TSV subsets with exact provenance in `reference/`):
   - 3HSP (`J/A+A/632/A77/3hsp-v9`, Chang et al. 2019) for Path A + Fig. 6 redshift comparison.
   - 3FHL (`J/ApJS/232/18/3fhl`, Ajello et al. 2017) for Path A Table 3.
   - 4LAC (`J/ApJ/892/105/highlat`, Ajello et al. 2020) for Path A Table 3.

## 3. Orthogonal Toolkit Architecture
- **Reuse & cleanly extend `astrolab/catalog_association.py`**: add `scramble_galactic_longitude` (preserving exact Galactic latitude $b$) and `empirical_tail_probability` (DRY helper shared with `source_level_empirical_null`), keeping all existing signatures backwards-compatible.
- **New module `astrolab/error_region_association.py`**: `ShiftedEllipse` geometry (`coordinate_plane` and `tangent_plane` projections), RA wrap handling, area computation, point-in-ellipse containment, catalog cross-matching (both pair counts and unique-source counts), and first-containment scale finder.
- **New module `astrolab/multiplicity_likelihood.py`**: coordinate-free multiplicity-histogram exact Poisson-multinomial DP log-PMF, profile likelihood ratio + one-sided upper limits, correlated nested-annulus Monte Carlo trial-factor calibration, and exposure significance scaling.

## 4. Paper Discrepancies & Audit Watchlist
1. **`sample.tex` `IceCube-190819A` typo**: copied MJD (`56070.57`) and Galactic latitude (`70.51°`) from `IceCube-120523A` above it (true values: MJD `58714.73`, $b \approx 40.57^\circ$, also out of RA order).
2. **Sec. 3.2.2 `27.4` vs. `2573/103 = 24.98 deg²/source`** and **coordinate-plane $\pi a b$ vs. spherical $\pi a b \cos\delta_c$** area convention (`297.52` vs. `277.64 deg²`, $+7.16\%$).
3. **Table 5 vs. Table 6 / Fig. 4 IBL/HBL ring counts**: Table 5 `a/a+b/a+b+c/a+b+c+d` gives `19/23/33/47` vs. Table 6 `20/24/35/47` (must report both honestly without silently editing Table 5).
4. **Control-region count (`2573/(9\pi) \approx 91` circles vs. `132` circles from naive $\pm 6^\circ$ Dec shifts with $|b| > 10^\circ$)** — undisclosed overlap/exclusion rule.
5. **One-sided vs. two-sided $\chi^2_1$ upper limit** (`1.6424` vs. `2.7055`) on LBL profile likelihood; **exact Poisson tail** $P(X \ge 35 \mid 20.1) = 1.61 \times 10^{-3}$ vs. prose `1.5e-3`; **redshift range** `0.03–0.90` (excluding M87 at `0.0043`) vs. prose `0.0043–0.95`.
