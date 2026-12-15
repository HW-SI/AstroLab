# Survey: The link between extreme particle acceleration and X-ray binary jets

- **Authors**: Laura Olivera-Nieto, Fraser J. Cowie, Sera Markoff, Rob Fender, Justine Crook-Mansour
- **Journal / Year**: *Astronomy & Astrophysics* (2026), DOI `10.1051/0004-6361/202661862`, `arXiv:2607.06360`
- **Public Catalog Provenance**:
  - BHXRB multi-wavelength catalog: `LauraOlivera/x-ray-binary-catalog` (`BHXRB_candidate_table_OliveraNieto2026.ecsv`, **MIT License**, 100 unique BHXRB candidates, 121 columns).
  - 1HGPS catalog: H.E.S.S. Collaboration (2018), *A&A* 612, A1 (`hgps_catalog_v1.fits.gz`, 78 sources, 98 Gaussian components, 223 associations).
  - 1LHAASO catalog: Cao et al. (2024), *ApJS* 271, 25 (`1LHAASO_catalog.fits`, 90 sources).

## 1. Scientific Question & Core Findings

The paper combines WATCHDOG, BlackCAT, and XRBCat into a unified 100-source black-hole (candidate) X-ray binary (BHXRB) catalog (68 radio-detected, 32 radio-undetected), adds 5 GHz peak radio luminosities and $>100\,\mathrm{TeV}$ / $>1\,\mathrm{TeV}$ $\gamma$-ray fluxes/limits, and performs two complementary statistical tests:

1. **Censored Small-Sample Rank Correlation ($\tau_K$, Sec. 4)**:
   - Compares $L_{>100\,\mathrm{TeV}}$ (5 detections + 7 LHAASO upper limits + Cyg X-3 bubble UL or flare LL; sensitivity curves excluded from correlation) against 9 physical variables using Akritas & Siebert (1996) censored Kendall's $\tau_K$, 500 MC error-bar realizations, and 4,000 permutations for the two-sided $p$-value ($\sigma$ via normal quantile).
   - **Reported paper benchmarks**:
     - $M_{\rm BH}$: $\tau_K = 0.34$ ($0.3\sigma$)
     - $P_{\rm orb}$: $\tau_K = 0.65$ ($1.14\sigma$); with Cyg X-3 flare LL: $\tau_K = 0.49$ ($1.30\sigma$)
     - Inclination $i$: $\tau_K = 0.33$ ($1.09\sigma$)
     - Duty cycle: $\tau_K = 0.03$ ($0.05\sigma$), with a posteriori threshold $>20\%$ for all detected systems
     - $L\Delta t_{\rm mean}$ and $L\Delta t_{\rm max}$: $\tau_K = 0.05$ ($0.08\sigma$)
     - $L_{\rm peak,SDS}$ (soft state): $\tau_K = -0.10$ ($0.28\sigma$)
     - $L_{\rm peak,HCS}$ (hard state): $\tau_K = 0.81$ ($1.62\sigma$)
     - $L_{\rm 5\,GHz}$ (peak radio): $\tau_K = 0.64$ ($1.53\sigma$)
   - **Synthetic power benchmark (Sec. 6)**: Perfectly linearly correlated dataset with 10% uncertainties gives $\tau_K \sim 1$ and $\sim 2\sigma$ at $N=5$, reaching $3\sigma$ at $N \approx 9$ and $5\sigma$ at $N \approx 15$.

2. **Galactic-Plane Spatial Association with Unassociated Gamma-Ray Sources (Sec. 5)**:
   - Filter BHXRBs to $|b| < 20^\circ$ and $r_{\rm GC} > 4^\circ$, excluding the 6 Table 1 detected systems $\implies$ $N = 70$ real sources ($49$ radio-detected, $21$ radio-undetected; $N = 76$ before excluding detected systems; paper quotes 75 before exclusion).
   - 1HGPS unassociated components: `HGPS_GAUSS_COMPONENTS` whose parent `Source_Name` is empty or `Source_Class == "Unid"`, excluding 4 newly firm identifications (`HESS J1747-248`, `HESS J1646-458`, `HESS J1857+026`, `HESS J1713-381`) $\implies$ 60 components, reproducing all 5 named pairs to $\le 0.01^\circ$ (`MAXI J1631-479` $0.120^\circ$, `4U 1630-472` $0.212^\circ$, `GRO J1655-40` $0.250^\circ$, `MAXI J1848-015` $0.408^\circ$, `EXO 1846-031` $1.148^\circ$) and all 13 pairwise counts inside $[0^\circ, 1^\circ]$ (`1, 2, 1, 3, 3, 1, 2` per log bin in Fig. 5 left!).
   - 1LHAASO unassociated sources: 25 entries with empty `ASSO_Name` (nearest to `4U 1957+115` is `1LHAASO J1959+1129u` at $0.221^\circ$; 3 pairs $< 1^\circ$).
   - **Reported paper WStat $TS$ benchmarks** (ON $= [0^\circ, 1^\circ]$, OFF $= [4^\circ, 20^\circ]$):
     - 1HGPS: $TS = 13.61$ ($3.69\sigma$)
     - 1LHAASO: $TS = 3.3$ ($1.82\sigma$)
     - Radio-detected (both catalogs): $TS = 15.46$ ($3.93\sigma$); Class A+B only: $TS = 16.8$ ($\sim 4.1\sigma$)
     - Radio-undetected (both catalogs): $TS = 0.26$ ($0.51\sigma$); Class A+B only: 0 pairs $< 1^\circ$
   - **Jet-direction cone check (Sec. 5.3)**: 14 non-GC, non-detected sources with jet P.A.; $2$ coincidences inside $2^\circ$ and $15^\circ$ half-opening cone (`GRO J1655-40` at $0.25^\circ$, `EXO 1846-031` at $1.14^\circ$) vs $11$ isotropic within $2^\circ$ ($\sim 1.8$ expected).
   - **Gaia dormant BHs (Sec. 5.4)**: Gaia BH1 ($>10^\circ$ from 1LHAASO), BH2 ($>3^\circ$ from 1HGPS), BH3 ($4^\circ$ / $2.7^\circ$ from 1HGPS / 1LHAASO).

## 2. Caveats & Subtle Issues Uncovered During Survey

1. **Formula typo in Sec. 3 footnote (line 235)**: The manuscript writes $L_{\rm rad} = \nu F_\nu / (4\pi D^2)$ with $4\pi D^2$ in the denominator, whereas the catalog values (`L radio`) correctly use $L_{\rm rad} = 4\pi D^2 \nu F_\nu$.
2. **Multi-bin WStat summation vs. 1-d.o.f. $\sigma = \sqrt{TS}$ (Codex vector-PDF finding)**: Pooling $[0^\circ, 1^\circ]$ into a single ON bin does not yield $TS = 13.61$; instead, Fig. 5–6 sum per-bin `WStat` over non-empty fine log bins in $[0^\circ, 1^\circ]$ (including bins with negative residuals where $n_{\rm on} < \alpha n_{\rm off}$, since $\mathrm{WStat} \ge 0$) and convert directly via $\sigma = \sqrt{TS}$ as though $\mathrm{dof} = 1$. Our reproduction computes and displays **both** the paper's per-bin summed $TS$ AND the statistically exact pooled 1-d.o.f. WStat + multi-d.o.f. $\chi^2_k$ significance!
3. **CTGAN vs. 2D KDE synthetic Galactic-plane population**: Fig. 4 (`simulated_no_dist.pdf`) shows CTGAN slightly under-dispersed $l$ ($\mathrm{Std} = 41.8^\circ$ vs real $49.4^\circ$) and shifted $\langle b \rangle = -1.1^\circ$ vs real $-0.1^\circ$. A clean-room 2D Gaussian KDE on $(l, b)$ avoids neural-network dependence and mode collapse, runs deterministically in $<1\,$s, and lets us audit bandwidth sensitivity directly.
4. **Radio-undetected sample class composition**: 66% Class C vs 13% in radio-detected, plus incomplete radio reporting (only half of the 21 have documented non-detections).

## 3. Reusable `astrolab/` Decomposition

- `astrolab/censored_stats.py`: Akritas–Siebert (1996) doubly-censored Kendall's $\tau_K$, asymmetric split-normal MC error propagation, permutation $p$-value & Gaussian $\sigma$ conversion, and synthetic sample-size power curve.
- `astrolab/catalog_association.py`: Vectorized spherical angular separation & bearing/P.A., 2D Galactic-plane KDE null sampler with $|b|$ & GC-exclusion cuts, exact Poisson on/off WStat profile-likelihood $TS$ (single-bin pooled, per-bin summed, and $\chi^2_k$ significance), and two-sided jet-cone coincidence counter.
