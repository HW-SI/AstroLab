# Stage 1 Deep Survey — Seyfert Corona Reconnection Neutrinos

- **Paper** — Jose Maria Sanchez Zaballa, Despina Karavola, Alessandra Azzollini, Damiano F. G. Fiorillo, Maria Petropoulou, Georgios Vasilopoulos, Annette Bremer & Sara Buson (2026), *Neutrinos from magnetized Seyfert coronae: Probing magnetic reconnection with IceCube*
- **arXiv** — [2612.39446v1](https://arxiv.org/abs/2612.39446v1) (*A&A* submitted)
- **Slug** — `2026_seyfert_corona_reconnection_neutrinos`
- **Recommendation** — **`partial` (L4 target on verifiable physics & statistical pipeline), high priority**
- **Method Playbook** — `methods/agn_corona_multimessenger.md` (new living playbook, to be shared with `2026_agn_corona_eddington_neutrinos`, `arXiv:2612.49088`)
- **Evidence** — Read-only audit of `.cache/2612.39446/main.tex`, all three LaTeX tables (`sample_table_lambda_edd.tex`, `counting_table.tex`, `unblind_new.tex`), `figures/counting_20.pdf` vector streams, and Karavola et al. (2025, `arXiv:2410.12638`) analytical equations.

## 1. Core Value & Reproduction Boundary

The paper links relativistic magnetospheric reconnection proton acceleration, coronal photohadronic ($p\gamma$) neutrino emission with intermediate pion/muon synchrotron cooling, IceCube 10-year detector forward folding, and population-level counting/mixture statistical inference across 82 northern-sky X-ray-bright BASS DR2 Seyfert galaxies. Its central conclusion is that high proton magnetization ($\sigma_p \gtrsim 10^5$) cannot be universal across X-ray-bright Seyferts ($\lesssim 15\%$ at $2\sigma$), while the allowed low-magnetization regime ($10^3 \lesssim \sigma_p \lesssim 10^4$) can also reproduce NGC 1068 with a brighter X-ray corona or steeper proton spectrum ($s_p = 4.0$, $\eta_p = 0.3$).

| Pipeline Stage | Local Single-Core CPU Reproducibility |
|---|---|
| 82-source BASS DR2 catalog, $F_{\nu_\mu}^{\max}$ & calorimetry classification | Fully reproducible from `sample_table_lambda_edd.tex` (with 4 notable threshold discrepancies audited below) |
| Magnetospheric reconnection ($B, R, L_p$), $p\gamma$ loss rate & $\pi^\pm/\mu^\pm$ synchrotron-vs-decay cooling neutrino spectra | Fully reproducible self-consistent physical solver (Karavola+2025/2026 framework); exact numerical match to external ATHE$\nu$A templates is explicitly bounded as `partial` |
| Effective-area $A_{\mathrm{eff}}(E_\nu, \delta)$ & energy-dispersion forward folding | Fully reproducible deterministic integration & Poisson expectation $\mu_{i,\sigma}$ using realistic declination-dependent IceCube northern-sky track IRF parametrization |
| Binomial scan (Eq. 7), Beta finite-MC uncertainty (Eq. 8), unconditional correction (Eq. 9), Poisson–binomial CDF/CL$_s$, marginalized Bernoulli mixture likelihood (Eqs. 10–12) | 100% exact algorithmic reproduction & analytic/MC cross-validation; per-source `icecubepy` recovery counts $(k_{i,\sigma}, M_{i,\sigma})$ are not published, so population recovery probabilities are derived from our forward physical + detector model rather than reverse-engineered from Fig. 4 |
| TS-weighted boundary-reflected 2D KDE & HDR significance contours | 100% exact algorithmic reproduction on $[0,100]\times[1,4]$ compared directly against published NGC 1068 & NGC 4151 best-fit points and HDR contours |
| Full 1,134,450-event `PSTracks v3` $3^\circ\times 3^\circ$ TS-map unblinding & $2\times 10^4$ RA-scrambling trials | Out of cold-run local scope (`partial` boundary); published unblinded results from `unblind_new.tex` serve as observational anchors |

## 2. Governing Equations & Source-Code Audit

### 2.1 Reconnection Corona, Flux Scaling & Sample Audit

From `main.tex` Eqs. (1)–(3) and Karavola et al. (2025, `arXiv:2410.12638` Eqs. 2.2–3.7):

$$
B = \left(\frac{L_X}{\eta_X\, c\, \beta_{\mathrm{rec}}\, R^2}\right)^{1/2},
\qquad
L_p = \frac{\eta_p}{\eta_X}\, L_X,
\qquad
L_\nu^{\max} \simeq \frac{3}{8}\, L_p = \frac{3}{8}\,\frac{\eta_p}{\eta_X}\, L_X.
$$

- Characteristic reconnection scale $R = \tilde{R}\,r_g$ ($\tilde{R} = 3$ in Karavola+2025 Table 1, $R \lesssim 10\,r_g$), $\beta_{\mathrm{rec}} = 0.1$, $\eta_X = 0.5$, $\eta_p/\eta_X = 0.2$ (fiducial in Karavola+2026 & this paper), X-ray photon index $s_X = 2$ over $0.1\text{–}100\,\mathrm{keV}$.
- Broken power-law proton injection $dN_p/d\gamma_p \propto \gamma_p^{-1}$ for $1 \le \gamma_p \le \gamma_{p,\mathrm{br}}$ and $\gamma_p^{-s_p}$ for $\gamma_{p,\mathrm{br}} < \gamma_p \le \gamma_{p,\max}$, with $\gamma_{p,\mathrm{br}} \simeq \sigma_p$ and fiducial $s_p = 3$ (tested up to $s_p = 3.3, 4.0$ with $\eta_p = 0.3$ for NGC 1068).
- Broadband $0.1\text{–}100\,\mathrm{keV}$ to $2\text{–}10\,\mathrm{keV}$ conversion for $s_X = 2$:
  $$C_X = \frac{\ln(100/0.1)}{\ln(10/2)} = 4.29202967422018, \qquad \log_{10} C_X = 0.632662715928007.$$
- Muon-neutrino calorimetric upper-bound flux at Earth (assuming 1:1:1 flavor ratio at Earth, flat $\Lambda$CDM $H_0 = 69.32\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $\Omega_m = 0.29$):
  $$F_{\nu_\mu}^{\max} = \frac{1}{3}\,\frac{L_\nu^{\max}}{4\pi d_L^2} = \frac{0.025\, C_X\, L_{2-10}}{4\pi d_L^2}.$$
- **Catalog consistency check (`sample_table_lambda_edd.tex`)**: 84 rows total (NGC 1068 + 82 sample Seyferts + dual-AGN companion MCG+04-48-002). Every single source satisfies $\log_{10} L_{2-10} - \log_{10} M_{\mathrm{BH}} - \log_{10}\lambda_{\mathrm{Edd}}^{2-10} = 38.10$ ($L_{\mathrm{Edd}} = 1.26\times 10^{38}\,M_{\mathrm{BH}}/M_\odot\,\mathrm{erg\,s^{-1}}$), and all 7 entries overlapping `unblind_new.tex` match $\log_{10}\lambda_{X,\mathrm{Edd}} = \log_{10}\lambda_{\mathrm{Edd}}^{2-10} + 0.63$ to two decimals.
- **Discrepancy found in flux threshold**: All 82 sources satisfy $-5^\circ < \delta < 81^\circ$, but only 78/82 independently exceed $F_{\nu_\mu}^{\max} > 1.2\times 10^{-12}\,\mathrm{erg\,cm^{-2}\,s^{-1}}$ when computed from the printed table entries:
  - `SDSSJ103315.71+525217.8`: $0.426\times 10^{-12}$
  - `2MASXJ11140245+2023140`: $1.140\times 10^{-12}$
  - `Z121-75`: $1.173\times 10^{-12}$
  - `NGC6552`: $1.193\times 10^{-12}$ (within 2-decimal table rounding)
  - Our reproduction preserves the published 82-source sample as primary while transparently reporting the 4 sub-threshold entries.

### 2.2 Calorimetric Limit Audit (`main.tex` Sect. 4.4.1)

Using $\lambda_{\mathrm{Edd,crit}}(\sigma_p) = \max(2800/\sigma_p,\, 2.8\times 10^{-3})$ (which saturates at $\sigma_p = 10^6$ where $E_{p,\mathrm{br}} \approx E_{p,*} \simeq 930\,\mathrm{TeV}$):

| Check across 82-source sample | Independent Recomputation | Paper Value |
|---|---:|---:|
| Never calorimetric ($\lambda_{X,\mathrm{Edd}} < 2.8\times 10^{-3}$) | 9 | 9 |
| Calorimetric below $\sigma_p = 10^{4.5}$ | 11 | 11 |
| Median $\log_{10}\sigma_{p,\min}$ (73 above-floor sources) | 5.1845 | 5.2 |
| Calorimetric at $\sigma_p = 10^3$ | 0 | 0 |
| Calorimetric at $\sigma_p \le 10^{4.1}$ | 5 (6.10%) | 5 (~6%) |
| Calorimetric at $\sigma_p = 10^5$ | 29/82 (35.37%) | 35% |
| Calorimetric at $\sigma_p = 10^6$ | 73/82 (89.02%) | ~90% |

Minor boundary note: `Z164-19` gives $\log_{10}\sigma_{p,\min} = 3.5645$ (rounds to $3.6$, slightly below the strict inequality $< 3.6$ quoted in prose).

### 2.3 Statistical Pipeline & Source-File Errata

- **Equation numbering in `main.tex`**: Eqs. (1)–(3) reconnection/calorimetry; Eqs. (4)–(6) unbinned likelihood, TS, contour $\Delta\mathrm{TS}$; Eq. (7) binomial rank scan $p_{\mathrm{binom}}(k) = \mathrm{BinomSF}(k-1; 82, p_{(k)})$; Eq. (8) Jeffreys-prior Beta recovery rate $p_{i,\sigma} \sim \mathrm{Beta}(k_{i,\sigma}+\tfrac{1}{2}, M_{i,\sigma}-k_{i,\sigma}+\tfrac{1}{2})$; Eq. (9) unconditional zero-event correction $p_{i,\sigma}^{\mathrm{uncond}} = e^{-\mu_{i,\sigma}}p_{i,\mathrm{bkg}} + (1-e^{-\mu_{i,\sigma}})p_{i,\sigma}$; Eqs. (10)–(12) Bernoulli mixture likelihood and log-mean-exp marginalization over $N_{\mathrm{MC}} = 10^5$ draws.
- **Binomial test check**: At $k^\star = 1$ (NGC 4151, $p_{\mathrm{local}} = 7.22\times 10^{-5}$), exact $p_{\mathrm{binom}}(1) = 1 - (1 - 7.22\times 10^{-5})^{82} = 5.9031\times 10^{-3}$, matching the paper's $5.9\times 10^{-3}$.
- **Counting table & PDF vector audit (`counting_table.tex` + `counting_20.pdf`)**:
  - Decoded vector PMF peaks from `counting_20.pdf`: Background mode $n=5$ (peak PMF `0.181213`, CDF $P(N\le 5)=0.621464$); $\sigma_p = 10^3$ mode $7$ (peak `0.147509`, CDF `0.188351`); $\sigma_p = 10^4$ mode $9$ (peak `0.139963`); $\sigma_p = 10^5$ mode $21$ (peak `0.114963`); $\sigma_p = 10^6$ mode $37$ (peak `0.104199`).
  - Commented hidden high-precision entries in `counting_table.tex`: conditioned $P(N\le 5|\sigma_p)$ = `0.188`, `0.0840`, `8.71e-8`, `1.10e-23` ($\mathrm{CL_s}$ = `0.303`, `0.135`, `1.40e-7`, `1.78e-23`); unconditional $P(N\le 5|\sigma_p)$ = `0.587`, `0.279`, `4.96e-7`, `1.30e-22` ($\mathrm{CL_s}$ = `0.945`, `0.449`, `7.98e-7`, `2.10e-22`); background printed `0.621` (commented `0.622`).
  - **Table comment erratum**: Commented `\tablefoot` claims discovery-side $P(N\ge 6|\mathrm{bkg}) = 0.478$, inconsistent with $1 - P(N\le 5) = 1 - 0.621464 = 0.378536$ (likely $P(N\ge 5) = 0.3785 + 0.1812 = 0.5597$ or a typo for `0.378`).
- **Unblinding table footnote erratum (`unblind_new.tex`)**: The footnote labels Col. (11) as flux normalization and skips Col. (12), whereas the actual table columns are Col. (11) = $\hat{n}_s$, Col. (12) = $\phi_{\nu_\mu+\bar{\nu}_\mu}^{1\,\mathrm{TeV},\hat{\gamma}}$, Col. (13) = $p_{\mathrm{local}}$.

## 3. Target Figures & Benchmarks

1. **Fig. 1 (`fig1_sample_flux_calorimetry.png`)** — Reproduction of Fig. 1 (`max_nu_box.png`) + Fig. 7 (`calorimetry_sources.png`) side-by-side: northern-sky 82-source $F_{\nu_\mu}^{\max}(\delta)$ selection with NGC 1068 reference star and the 4 audited sub-threshold sources highlighted, paired with the $\lambda_{X,\mathrm{Edd}}$ vs. $\sigma_p$ calorimetric boundary $\lambda_{\mathrm{Edd,crit}}(\sigma_p)$ for all recovered sources and NGC 1068.
2. **Fig. 2 (`fig2_coronal_neutrino_spectra.png`)** — Self-consistent reconnection $p\gamma$ neutrino spectra ($\sigma_p = 10^3\text{–}10^6$) for NGC 1068 & NGC 4151 showing $\pi^\pm/\mu^\pm$ synchrotron cooling suppression, the $s_p=4.0, \eta_p=0.3$ and bright-corona ($L_{2-10}=10^{44}, 2\times 10^{44}\,\mathrm{erg\,s^{-1}}$) NGC 1068 variations, and direct comparison with the published 10-year `icecubepy` unblinded power-law butterflies (`unblind_new.tex`).
3. **Fig. 3 (`fig3_counting_mixture_constraints.png`)** — Reproduction of Fig. 4 (`counting_20.pdf`) & Table 2 (`counting_table.tex`) + mixture profile likelihood: our forward-folded Poisson–binomial detection-count distributions vs. digitized `counting_20.pdf` step PMFs (with $D=5$ vertical line), $\mathrm{CL_s}$ exclusion bars (conditioned & unconditional), and marginalized Bernoulli mixture profile likelihood upper limits on $(f_4, f_5, f_6)$ compared directly against published limits ($37\%/41\%$, $15\%/17\%$, $9\%/12\%$).
4. **Fig. 4 (`fig4_kde_hdr_and_binomial.png`)** — Reproduction of Fig. 3 (`binmial_wo_20.png`) & Fig. 5 (`ns_gamma.pdf`): binomial rank scan anchored on the 5 recovered sources ($k^\star = 1$, $p_{\mathrm{binom}}^{\min} = 5.90\times 10^{-3}$), paired with TS-weighted boundary-reflected 2D KDE 68% HDR contours on $[0,100]\times[1,4]$ for NGC 1068 and NGC 4151 compared directly against the unblinded best-fit points and published HDR significances.

## 4. Orthogonal `astrolab/` Toolkit Design (Shared with Paper #2 `2612.49088`)

| New Module | General-Purpose Responsibility | Shared with `2612.49088`? |
|---|---|---|
| `astrolab/coronal_reconnection.py` | Coronal magnetic field $B(L_X, R)$, gravitational radius $r_g$, photon compactness $\ell_X$, X-ray power-law/cutoff photon density $n_X(E)$, broken power-law reconnection proton injection, calorimetric boundary $\lambda_{\mathrm{Edd,crit}}(\sigma_p)$, and flat-$\Lambda$CDM luminosity distance & broadband X-ray conversion | Yes (core coronal geometry, compactness & X-ray field primitives) |
| `astrolab/photomeson.py` | Photomeson $p\gamma$ interaction & cooling rate $t_{p\gamma}^{-1}(E_p)$ on arbitrary target photon fields, Bethe–Heitler cooling rate estimate, $\pi^\pm/\mu^\pm$ synchrotron-vs-decay survival fractions $f_{\mathrm{cool},\pi/\mu}(E, B)$, and differential source-frame all-flavor & Earth-frame muon-neutrino spectra | Yes (directly reusable for coronal $p\gamma$ & meson-cooled neutrino spectra) |
| `astrolab/detector_response.py` | Declination- and energy-dependent neutrino effective area $A_{\mathrm{eff}}(E_\nu, \delta)$ forward folding, energy-dispersion smearing matrix application, expected track counts $\mu = T\int A_{\mathrm{eff}}\Phi\,dE_\nu$, and unbinned point-source likelihood / Poisson injection helpers | Reusable across all IceCube/KM3NeT/CTAO multi-messenger papers |
| `astrolab/recovery_statistics.py` | Ordered-rank binomial test, Jeffreys Beta finite-MC uncertainty propagation, exact Poisson–binomial PMF/CDF + $\mathrm{CL_s}$, unconditional zero-event correction, marginalized Bernoulli mixture log-likelihood & profile upper limits, and TS-weighted boundary-reflected 2D KDE + HDR contour levels | Reusable across all catalog/population upper-limit & simulation-recovery studies |
