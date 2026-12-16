# Reproduction Plan: Giommi et al. (2020) — IceCube High-Energy Neutrinos & Blazar Counterparts

- **Target Paper**: Paolo Giommi, Theo Glauch, Paolo Padovani, Elisa Resconi, Andrea Turcati & Yu-Ling Chang (2020), *"Dissecting the regions around IceCube high-energy neutrinos: growing evidence for the blazar connection"*, *MNRAS* 497, 865 (`arXiv:2001.09355`)
- **Slug**: `2020_blazar_neutrino_counterpart_association`
- **Planned Evidence Level**: `L4` (`status: partial`, transparent quantitative comparison preserving all discovered table/convention discrepancies without ad-hoc parameter tuning)

## 1. Scientific Scope & Reproduction Targets

We reproduce both complementary statistical paths in Giommi et al. (2020) plus independent sensitivity and audit checks:

1. **Path A — Catalog Cross-Matching with Galactic-Longitude Randomization (Sec. 3.1, Tables 3 & 4)**:
   - Cross-match all 70 high-latitude IceCube tracks (`reference/icecube_tracks_70.csv`, shifted asymmetric $\Omega_{90}$ error ellipses + 5 circular $1.3^\circ$ HES tracks) against three version-locked public VizieR catalogs staged in `reference/`:
     - `3hsp_catalog.csv` (`J/A+A/632/A77/3hsp-v9`, 2,013 sources): All & $\gamma$-ray-detected subsets (paper targets: `29` vs `15.8` exp, `p=1e-3`; `12` vs `7.7` exp, `p=0.09`), plus exact closure with Table 4's `17` non-$\gamma$-ray 3HSP matches (`17 + 12 = 29`).
     - `3fhl_catalog.csv` (`J/ApJS/232/18/3fhl`, 1,556 sources): Blazars (`bll/fsrq/bcu`), LSP, ISP+HSP (reporting exact catalog counts alongside paper's re-classified `1301 = 400 + 901`).
     - `4lac_highlat_catalog.csv` (`J/ApJ/892/105/4lac`, `Group == 'h'`, 2,863 sources): Blazars (`2799`), LSP, ISP+HSP, No-SED-class (paper targets: `26` vs `21.6` exp).
   - Null test: $N_{\mathrm{scr}} = 10^4$ Galactic-longitude randomizations preserving exact Galactic latitude $b_j$, reporting both per-subsample local $p$ and synchronized empirical min-$p$ post-trial significance (within each catalog and globally), plus `coordinate_plane` vs. `tangent_plane` ($\cos\delta_c$) projection sensitivity and `pairs` vs. `unique` source-counting sensitivity.
2. **Path B — VOU-Blazars Multiplicity Profile Likelihood Ratio Test & Trial Calibration (Sec. 3.2–3.3, Tables 5–6, Figs. 1, 3–6)**:
   - Recompute exact error-ellipse areas for all 70 tracks (`coordinate_plane` $297.518\,\mathrm{deg}^2$ vs. `tangent_plane` $277.636\,\mathrm{deg}^2$), verifying exact closure of Table 6 background expectations (`11.91, 14.41, 20.13, 26.80` at $s \in \{1.0, 1.1, 1.3, 1.5\}$ using $\rho = 103/2573\,\mathrm{deg}^{-2}$ vs. prose `27.4 deg²/source`).
   - Run exact dynamic-programming Poisson-multinomial generating function profile likelihood (`astrolab.multiplicity_likelihood`) across $s \in \{1.0, 1.1, 1.3, 1.5\}$ for:
     - **Fig. 4 / Table 6 observed vector** at $s = 1.3$: IBL/HBL `(43, 20, 6, 1, 0)` (35 sources; paper $\hat{N}=15 \pm 3.6$, $TS=12.51$) and LBL `(56, 11, 3, 0, 0)` (17 sources; paper 90% one-sided UL `3.48`).
     - **Literal Table 5 (`vou_counterparts_72.csv`) cumulative vectors** (`19/23/33/47` IBL/HBL and `9/15/17/24` LBL) evaluated honestly alongside Fig. 4, documenting the 2-source discrepancy without modifying the published table.
     - **Projection sensitivity**: repeat exact profile likelihood under `tangent_plane` ($\cos\delta_c$) background expectations (`18.78` instead of `20.13` at $s = 1.3$).
   - **Correlated Nested-Scan Trial-Factor Calibration**: generate $N_{\mathrm{trial\_mc}}$ shared-background realizations using independent Poisson annulus increments across $\{1.0, 1.1, 1.3, 1.5\}$, computing exact empirical single-scale $p_{\mathrm{local}}$, multi-scale $\max_s TS$ post-trial $p_{\mathrm{post}}$, and effective trial factor $f_{\mathrm{eff}}$ (comparing against paper's `1.64` and `2 * 1.64 = 3.28`).
   - **Redshift Distribution (Fig. 6)** & **Exposure Scaling (Sec. 5)**: compare the 47 Table 5 IBL/HBL redshifts (39 measured + 8 missing, median `0.32`) against 3HSP via two-sample KS test, and simulate $\Sigma(T) \propto T^\alpha$ exposure scaling up to $3\times$ exposure (comparing against paper's $\alpha = 0.55$ and $T_{5\sigma} \approx 2.2\times$).
   - **M87 chance probability** check (`297.5 / 23,600 = 0.0126` vs. paper `~0.012`) and `sample.tex` `IceCube-190819A` coordinate/MJD audit.
3. **Not Reproduced (Explicitly Scoped Out)**:
   - Live Virtual Observatory (VOU-Blazars / SSDC SED Builder) querying of ~70 web archives and manual per-source SED visual classification (Figs. 2, 7, 8 — individual case-study sky maps and SEDs of IC141209A, the 2016 neutrino triplet, and MG3 J225517+2409).

## 2. Reusable Toolkit Architecture (3 Modules: 1 Extended + 2 New)

1. **Reuse & extend `astrolab/catalog_association.py`** (increasing fan-in to 2 papers, zero breaking changes):
   - Add `empirical_tail_probability(observed, null_samples, *, tail="greater") -> dict[str, float]`.
   - Add `scramble_galactic_longitude(ra_deg, dec_deg, *, rng=None, n_trials=1) -> tuple[np.ndarray, np.ndarray]` using exact ICRS $\leftrightarrow$ Galactic orthogonal rotation matrix (verified against `astropy.coordinates.SkyCoord` to $< 10^{-11}\,\mathrm{deg}$).
2. **New module `astrolab/error_region_association.py`** + `tests/test_error_region_association.py`:
   - `ShiftedEllipse` (`from_asymmetric_bounds`, `from_circle`), `ellipse_area_deg2`, `points_in_ellipses`, `RegionMatchResult`, `match_catalog_to_regions`, `galactic_longitude_scramble_test`, `first_containment_scale`.
   - Explicit `projection: Literal["coordinate_plane", "tangent_plane"]` and `count_mode: Literal["pairs", "unique"]` controls.
3. **New module `astrolab/multiplicity_likelihood.py`** + `tests/test_multiplicity_likelihood.py`:
   - `multiplicity_histogram`, `fixed_signal_logpmf`, `ProfileLikelihoodResult`, `profile_multiplicity_likelihood`, `expected_multiplicity_moments`, `simulate_nested_scan_trial_factor`, `exposure_significance_scaling`.
   - Purely coordinate-free, taking only dimensionless `mu` background-expectation arrays; exact DP verified against direct MC and exact binomial/Poisson limits.

## 3. Figures & Verification Plan

### Figures (`figures.py` — 4 Publication-Quality Panels)
1. `fig1_sky_map_and_areas.png`: Equatorial Hammer-Aitoff sky map of the 70 included vs. 24 excluded IceCube tracks (separating low-$|b|$ vs. large-error exclusions!) + Galactic plane $|b|=10^\circ$ boundary + 47 IBL/HBL candidates, alongside panel (b) comparing `coordinate_plane` vs. `tangent_plane` error-ellipse areas and Table 6 expectations.
2. `fig2_profile_likelihoods.png`: Side-by-side profile likelihoods ($-2\Delta\ln\mathcal{L}$ vs. $N_{\mathrm{srcs}}$) for IBL/HBL (Fig. 4 vector + Table 5 literal vector + `tangent_plane` sensitivity, with $1\sigma/2\sigma/3\sigma$ lines and paper benchmark) and LBL (showing exact one-sided 90%/95%/99% thresholds vs. two-sided trap, reproducing `UL ≈ 3.40` vs. paper `3.48`).
3. `fig3_multiplicity_counts_and_redshift.png`: Reproduces Fig. 4 (IBL/HBL & LBL multiplicity histograms vs. $H_0$ and $H_1(\hat{N}=15)$ MC bands + Gaussian pull strip) and Fig. 6 (redshift distribution of 47 IBL/HBL candidates + `No z` bin vs. scaled 3HSP catalog + KS audit).
4. `fig4_catalog_crossmatch_and_trials.png`: Path A catalog cross-match audit (4LAC, 3FHL, 3HSP observed vs. $10^4$-trial Galactic-longitude scramble distributions & local/post-trial $\sigma$), nested-scale trial-factor null distribution ($f_{\mathrm{eff}}$ vs. paper `1.64`), and exposure scaling $\Sigma(T) \propto T^\alpha$ to $5\sigma$.

### Verification (`verify.py` — 10 Independent Quantitative Checks)
1. Track sample counts (`70` included, `24` excluded), `IceCube-190819A` typo check, and exact ellipse areas (`297.518 deg²` coord vs. `277.636 deg²` tangent) + Table 6 expectations (`11.91, 14.41, 20.13, 26.80`).
2. `scramble_galactic_longitude` exact Galactic-latitude preservation vs. Astropy (`< 1e-11 deg`) and RA-wrap containment invariants.
3. Exact DP `fixed_signal_logpmf` normalization ($\sum_{\boldsymbol{\theta}} P_N(\boldsymbol{\theta}) = 1$ on small $M=5$ brute-force enumeration to $< 10^{-14}$) and exact agreement with independent MC sampling.
4. Path A catalog cross-match closure: 3HSP All = `29` (`17` non-$\gamma$ + `12` $\gamma$-detected), 4LAC = `26`, 3FHL counts, and 3HSP local/post-trial significance ($> 2.5\sigma$).
5. Path B Table 5 (`19/23/33/47` IBL/HBL, `9/15/17/24` LBL, `1` M87) vs. Table 6 / Fig. 4 (`35` IBL/HBL) multiplicity audit.
6. Exact profile likelihood benchmarks: Fig. 4 IBL/HBL $\hat{N} = 15$, $TS \approx 12.87$ (vs. paper `12.51`), Table 5 literal $\hat{N} = 13$, $TS \approx 9.11$, and LBL $\hat{N} = 0$, one-sided 90% UL $\approx 3.40$ (vs. paper `3.48`).
7. Exact analytical vs. MC multiplicity moments ($E[n_1] \approx 11.90$ vs. paper `11.8`, pull verification).
8. Nested-scale correlated trial factor ($1.0 < f_{\mathrm{eff}} < 4.0$, finite $p_{\mathrm{post}}$) and post-trial significance check.
9. Redshift distribution (`39` measured, `8` missing, median `0.32`, KS vs. 3HSP) and exposure scaling ($\alpha \in [0.40, 0.70]$, $T_{5\sigma} > 1.8$).
10. Strict JSON (`allow_nan=False`), finite NPZ arrays, and file size bounds (`< 5 MiB`).

## 4. Scale Budgets
- `test` (`< 2 s` cold): `n_scr=500`, `n_trial_mc=500`, `n_mom_mc=2000`, `n_exp_mc=100`.
- `default` (`< 12 s` laptop CPU): `n_scr=10000` (exact paper scale for Path A!), `n_trial_mc=10000`, `n_mom_mc=20000`, `n_exp_mc=400`.
- `paper`: `n_scr=50000`, `n_trial_mc=50000`, `n_mom_mc=50000`, `n_exp_mc=1000` (MC convergence check).
