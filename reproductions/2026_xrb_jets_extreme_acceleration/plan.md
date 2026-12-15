# Reproduction Plan: The Link Between Extreme Particle Acceleration and X-Ray Binary Jets

- **Paper**: Laura Olivera-Nieto, Fraser J. Cowie, Sera Markoff, Rob Fender & Justine Crook-Mansour (2026), *Astronomy & Astrophysics* (`DOI: 10.1051/0004-6361/202661862`, `arXiv:2607.06360`)
- **Target Folder**: `reproductions/2026_xrb_jets_extreme_acceleration/`
- **Target Method Playbook**: `methods/catalog_association_censored_stats.md` (`# High-Energy Catalog Association & Censored Stats`)

## 1. Computational Unit Inventory

Checked existing `astrolab/` modules (14 public modules) and `methods/` (6 playbooks):
- No existing module implements doubly-censored non-parametric rank correlation (Akritas–Siebert $\tau_K$) or spherical sky-catalog on/off WStat spatial association.
- Both statistical engines are directly reusable across future high-energy catalog papers (including Giommi et al. 2020 neutrino–blazar associations and future XRB/SNR/AGN multi-wavelength correlation studies).

### New Orthogonal `astrolab/` Modules

1. **`astrolab/censored_stats.py`**
   - `akritas_siebert_tau(x, y, x_cens=None, y_cens=None) -> tuple[float, int, int, int]`: Exact vectorized Akritas–Siebert (1996) Kendall's $\tau_K$ with `0` (detection), `-1` (upper limit), `+1` (lower limit) on either axis; excludes tied and incomparable censored pairs.
   - `sample_asymmetric_errors(val, err_neg, err_pos, n_draws, rng, *, positive=False) -> np.ndarray`: Split-normal (two-piece Gaussian) MC sampler for asymmetric $1\sigma$ measurement uncertainties.
   - `normal_sigma_from_p(p, *, two_sided=True) -> float`: Exact Gaussian equivalent significance via `scipy.special.ndtri`.
   - `censored_kendall_permutation(...) -> CensoredKendallResult`: Combines point estimate, MC uncertainty-averaged $\bar{\tau}_K \pm \sigma_\tau$, permutation two-sided $p$-value, and normal significance $\sigma$.
   - `sample_size_significance_curve(...) -> dict`: Synthetic linearly correlated power curve ($N$ vs $\tau_K$, $p$, $\sigma$) for small-sample detectability diagnostics.

2. **`astrolab/catalog_association.py`**
   - `angular_separation_deg(lon1, lat1, lon2, lat2) -> np.ndarray`: Exact vectorized Vincenty spherical separation in degrees.
   - `position_angle_deg(lon1, lat1, lon2, lat2) -> np.ndarray`: Exact spherical bearing / position angle in $[0^\circ, 360^\circ)$ (East of North).
   - `galactic_plane_kde_sample(l_deg, b_deg, n_samples, *, max_abs_b=20.0, min_gc_sep_deg=4.0, bw_method="scott", seed=0) -> tuple[np.ndarray, np.ndarray]`: Deterministic 2D Gaussian KDE null Galactic-plane population generator with $|b|$ and Galactic-Center exclusion cuts.
   - `wstat_profile_ts(n_on, n_off, alpha) -> tuple[np.ndarray, np.ndarray]`: Exact analytical Poisson on/off profile-likelihood WStat $TS$ (matching `gammapy.stats.WStatCountsStatistic` to machine precision across all edge cases `n_on == 0`, `n_off == 0`) and signed significance $S = \mathrm{sign}(n_{\rm on} - \alpha n_{\rm off})\sqrt{TS}$.
   - `on_off_separation_analysis(obs_sep_deg, sim_sep_deg, bin_edges, *, on_range=(0.0, 1.0), off_range=(4.0, 20.0)) -> OnOffAssociationResult`: Computes OFF-normalized expected counts, per-bin WStat signed residuals, paper-convention per-bin summed $TS_{\rm sum}$ ($\sqrt{TS_{\rm sum}}$), statistically exact pooled 1-d.o.f. ON-window WStat ($TS_{\rm pooled}$, $\sigma_{\rm pooled}$), and multi-d.o.f. $\chi^2_k$ significance.
   - `jet_cone_coincidence_counts(src_ra_deg, src_dec_deg, jet_pa_deg, target_ra_deg, target_dec_deg, *, max_sep_deg=2.0, half_opening_deg=15.0) -> tuple[int, int]`: Counts pairs inside `max_sep_deg` and aligned within a two-sided cone of `half_opening_deg` around `jet_pa_deg`.

## 2. Reference Data Provenance (`cold_run_reference`)

All three reference files in `reference/` are compact ($\le 110\,\mathrm{KB}$ each), publicly released catalogs with explicit provenance in `meta.yaml`:
- `reference/BHXRB_candidate_table_OliveraNieto2026.ecsv` (109 KB, MIT License, `github.com/LauraOlivera/x-ray-binary-catalog`)
- `reference/hgps_catalog_v1.fits.gz` (48 KB, H.E.S.S. Collaboration 2018 public data release, *A&A* 612, A1)
- `reference/1LHAASO_catalog.fits` (39 KB, Cao et al. 2024, *ApJS* 271, 25 / `gammapy-data`)

## 3. Target Figures (With Explicit Paper Comparisons)

1. **`outputs/fig1_radio_luminosity.png`** — Reproduction of Fig. 1: 68 radio-detected BHXRBs ordered by peak $L_{\rm 5\,GHz}$, marker shape distinguishing LHAASO FoV (zenith $\le 50^\circ$, i.e. $-20.7^\circ \lesssim \delta \lesssim 79.3^\circ$ with V4641 Sgr marked outside nominal FoV), colorbar encoding $\log_{10} L_{>100\,\mathrm{TeV}}$ for detected systems.
2. **`outputs/fig2_3_correlations_100tev.png`** — Reproduction of Figs. 2 & 3 (3×3 grid covering all 9 variables vs. $L_{>100\,\mathrm{TeV}}$: $M_{\rm BH}$, $P_{\rm orb}$, $i$, Duty Cycle, $L\Delta t_{\rm mean}$, $L\Delta t_{\rm max}$, $L_{\rm peak,SDS}$, $L_{\rm peak,HCS}$, $L_{\rm 5\,GHz}$), overlaying detections, measured upper limits, KM2A sensitivity curves, Cyg X-3 (bubble UL & flare), and annotating BOTH `"This work"` $(\tau_K, \sigma)$ AND `"Paper"` $(\tau_K, \sigma)$ on every panel.
3. **`outputs/fig5_6_catalog_associations.png`** — Reproduction of Figs. 5 & 6 (2×2 panels with per-bin WStat signed significance residuals below each panel): 1HGPS, 1LHAASO, radio-detected (combined), radio-undetected (combined), explicitly contrasting `"This work"` per-bin $TS_{\rm sum}$ & pooled 1-d.o.f. WStat against the published paper `TS_excess` values (`13.61`, `3.3`, `15.46`, `0.26`).
4. **`outputs/fig_diagnostics_power_and_null.png`** — 4-panel statistical & audit diagnostic figure:
   - (a) Synthetic Galactic-plane $(l, b)$ KDE null vs. real BHXRB distribution (Fig. 4 benchmark) + mean/std comparison vs. paper CTGAN values;
   - (b) Summary bar chart comparing reproduced vs. published $\tau_K$ across all 9 variables (and Cyg X-3 flare LL sensitivity);
   - (c) Small-sample statistical power curve ($N = 4 \dots 18$, 10% uncertainty) reproducing Sec. 6 ($N=5 \to \sim 2\sigma$, $N\approx 9 \to 3\sigma$, $N\approx 15 \to 5\sigma$);
   - (d) WStat methodology audit: per-bin summed $\sqrt{TS_{\rm sum}}$ vs. pooled 1-d.o.f. $\sigma_{\rm pooled}$ vs. exact multi-d.o.f. $\chi^2_k$ significance + KDE bandwidth sensitivity (`0.7×`, `1.0×`, `1.4×` Scott).

## 4. Execution Scales (`SCALES` in `main.py`)

Identical code path across all scales (seeded RNG):
- `test`: `n_mc=60`, `n_perm=500`, `n_sim=10_000`, `n_power_mc=40`, `n_power_perm=500` (~3–6 s on CPU).
- `default`: `n_mc=500`, `n_perm=4000`, `n_sim=90_774` (matching paper's exact synthetic sample size!), `n_power_mc=200`, `n_power_perm=4000` (~15–30 s on CPU).
- `paper`: `n_mc=1000`, `n_perm=10_000`, `n_sim=200_000`, `n_power_mc=400`, `n_power_perm=10_000` (~60–90 s on CPU, convergence audit).

## 5. Independent Verification Checks (`verify.py`)

1. **Catalog integrity & counts**: 100 unique BHXRBs, 68 radio-detected / 32 radio-undetected, 70 non-detected Galactic-plane sources (`49` radio-detected, `21` radio-undetected), 60 unassociated 1HGPS components, 25 unassociated 1LHAASO sources, and exact $L_{\rm 5\,GHz} = 4\pi D^2 \nu F_\nu$ flux-to-luminosity check (confirming paper Sec. 3 footnote typo).
2. **Exact Akritas–Siebert $\tau_K$ analytic limits**: Uncensored arrays match `scipy.stats.kendalltau` to $< 10^{-14}$; monotone $\pm 1$ limits; identical-upper-limit exclusion; invariance under strictly increasing transforms (log vs linear).
3. **WStat exact analytical limits**: Zero-excess $n_{\rm on} = \alpha n_{\rm off} \implies TS = 0$; $n_{\rm on} = 0 \implies TS = 2 n_{\rm off}\ln(1+\alpha)$; $n_{\rm off} = 0 \implies TS = 2 n_{\rm on}\ln((1+\alpha)/\alpha)$; asymptotic agreement with Li & Ma (1983) Eq. (17) to $< 10^{-13}$!
4. **Spherical geometry cross-check**: `angular_separation_deg` and `position_angle_deg` match `astropy.coordinates.SkyCoord.separation` / `.position_angle` to $< 10^{-10}\,\mathrm{deg}$ across random pairs, poles, and $0^\circ/360^\circ$ wrap.
5. **Published $\tau_K$ benchmark reproduction**: All 9 variables' MC-averaged $\tau_K$ and $\sigma$ reproduce the paper's trends, signs, and key values ($L_{\rm peak,HCS}$ $\tau_K \approx 0.8$, $L_{\rm 5\,GHz}$ $\tau_K \approx 0.64$, $P_{\rm orb}$ $\tau_K \approx 0.65$ dropping to $\approx 0.49$ with Cyg X-3 flare LL; weak/null for $M_{\rm BH}$, $i$, Duty Cycle, $L\Delta t$, $L_{\rm peak,SDS}$).
6. **Named close-pair reproduction & exact Fig. 5–6 ON bin counts**: `MAXI J1631-479` ($0.12^\circ$), `4U 1630-472` ($0.21^\circ$), `GRO J1655-40` ($0.25^\circ$), `MAXI J1848-015` ($0.41^\circ$), `EXO 1846-031` ($1.15^\circ$), `4U 1957+115` ($0.22^\circ$); exact 13 1HGPS ON pairs (`[1,2,1,3,3,1,2]`) and 3 1LHAASO ON pairs.
7. **Spatial association WStat benchmark & statistical audit**: Reproduced 1HGPS, 1LHAASO, radio-detected, Class A+B radio-detected, and radio-undetected $TS$ reproduce the paper's strong excess in 1HGPS & radio-detected ($>3\sigma$) and null in radio-undetected ($<1\sigma$), with explicit pooled 1-d.o.f. and KDE-bandwidth convergence checks.
8. **Jet-cone alignment & Gaia dormant BH checks**: Verify `GRO J1655-40` and `EXO 1846-031` jet-cone coincidences and Gaia BH1/BH2/BH3 minimum separations ($>10^\circ$, $>3^\circ$, $\sim 4^\circ/2.7^\circ$).
9. **Small-sample power curve benchmark (Sec. 6)**: Confirm synthetic linear dataset with 10% error gives $\sim 2\sigma$ at $N=5$, crosses $3\sigma$ near $N=9$, and reaches $\sim 5\sigma$ near $N=15$.
10. **Scale & bandwidth stability**: Confirm `test` vs `default` stability and zero NaNs/infs in all outputs.
