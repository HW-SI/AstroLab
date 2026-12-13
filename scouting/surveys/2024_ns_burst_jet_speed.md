# Thermonuclear explosions on neutron stars reveal the speed of their jets

**Deep Survey · 2024_ns_burst_jet_speed · surveyed · 2026-12-14**

**Finding.** Russell et al. report simultaneous ATCA coverage of ten thermonuclear bursts in 4U 1728−34. In the published one-minute stack the radio maximum occurs first at $9\,\mathrm{GHz}$ and a minute later at $5.5\,\mathrm{GHz}$. The fitted compact-jet speed is $\beta_{\rm jet}=0.38^{+0.11}_{-0.08}$, with $\Gamma_{\rm jet}=1.08^{+0.06}_{-0.03}$. The timing measures one slope. Converting it to a bulk speed requires a length scale, inclination, negligible launch delay and a disturbance moving with the plasma.

**Recommendation.** Start with the radio stack, Extended Data (ED) Table 4 and ED Fig. 5a–b. The public fluxes recover both peak times and give a simple cross-correlation maximum at $+1\,\mathrm{min}$. Two problems precede a posterior replication. The burst labels disagree with the observing windows, and inserting the quoted representative base size and break frequency in Eq. 1 predicts substantially shorter lags than observed. Sections 3.2 and 7 give discriminating tests. 4U 1636−536 provides a stacked enhancement only.

## 1. Citation, evidence and reuse rights

Thomas D. Russell, Nathalie Degenaar, Jakob van den Eijnden, Thomas Maccarone, Alexandra J. Tetarenko, Celia Sánchez-Fernández, James C. A. Miller-Jones, Erik Kuulkers and Melania Del Santo. [Nature 627(8005), 763–766 (2024)](https://doi.org/10.1038/s41586-024-07133-5) · [publication record](https://wrap.warwick.ac.uk/id/eprint/184869/) · [arXiv:2403.18135v1, 26 March 2024](https://arxiv.org/abs/2403.18135v1) · [PDF](https://arxiv.org/pdf/2403.18135v1) · [source](https://arxiv.org/src/2403.18135v1) · [queue](../queue.yaml).

**Evidence key.** Line references are to `src/main.tex`, pages to the 27-page cached v1. Checked the PDF page sequence, both numbered equations, four ED tables, Supplementary Table 1 and all eight standalone vector PDFs. **Supplement** identifies physics or algorithms from other work. **Derived** identifies independent calculations. Numbers read from curves are approximate. **Proposed** labels future analysis choices. No author code, raw reduction, ZDCF fit or MCMC was run.

| Input under `.cache/papers/2403.18135/` | SHA-256 |
|---|---|
| `2403.18135.pdf` | `d0fb6ca1b24a55e875cbd57104db58e87b8894db9140a360a052d29f48edf49a` |
| `source.tar.gz` | `0952030073ecb1c1fc3c6e55a5aad7c2d05d2c6b03ed00e4bc6e35a647f9ec9d` |
| `src/main.tex` | `f7b241a182fd4950bf0e4e7d8f28c50067adda3d0f5062cf0543dede91da47ed` |

### 1.1 Rights and availability audit

| Material | Boundary for [Apache-2.0 AstroLab](../../LICENSE) |
|---|---|
| Manuscript and figures | The [arXiv record](https://arxiv.org/abs/2403.18135) links [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The spectroscopy summaries here adapt v1 numerical tables by Russell et al., with headings, units and notation reorganized. Credit authors, version, source, license and modifications for covered reuse, and check third-party exceptions. The [journal version](https://pubmed.ncbi.nlm.nih.gov/38538938/) has an exclusive Springer Nature license. Keep cached files separate. |
| TeX distribution | No simulation or inference code in the tarball. `jabbrv.sty` and the two `.ldf` files declare LPPL 1.3c or later. `wlscirep.cls` credits Overleaf (2016) without a license grant in its header. No build files are needed for the science. |
| Raw observations, L772, 781–787 | [INTEGRAL archive](https://www.isdc.unige.ch/integral/archive), [ESA data policy](https://integral.esac.esa.int/AO2/Policies.pdf) and [ATCA archive](https://atoa.atnf.csiro.au/) under C3433. Public archive access after embargo is distinct from redistribution permission. ATOA is migrating to CASDA. Check individual record terms, embargo, observation IDs, calibration rights and required ESA, ISDC, ATNF, CSIRO and site acknowledgements before use. No raw records or redistribution grant verified here. |
| [Released light curves](https://github.com/russell1/jet-burst-data/tree/02d8f64d4b14195bd8ecb713c5bdda546f87ffb0) | Public snapshot inspected in memory. Five files, no root license or README found. No separate grant established for repackaging data. Cite and pin each input, keep out of the tracked tree pending rights review. No 4U 1636 data, check-source series, per-burst one-minute series, chains or likelihood in this snapshot. |
| [Radio timing utilities](https://github.com/tetarenk/AstroCompute_Scripts/tree/2d2a0893ca8eec5e936b50b4cbe55593351ef374) | Generic CASA light-curve extraction. No root license found. [GitHub visibility alone grants no general software license](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository). L782 offers calibrated measurement sets and ED Figs. 3–5 lag scripts **on request**. No request sent. |
| Analysis software | [Alexander's ZDCF](https://webhome.weizmann.ac.il/home/tal/zdcf2.html) offers Fortran for download. No permissive grant established from that page. [pyZDCF](https://github.com/LSST-sersag/pyzdcf) advertises MIT and acknowledges the Fortran origin. Its use here is unconfirmed. Verify exact releases and inherited rights separately for any dependency, including OSA, XSPEC, CASA and sampler software. Implement independently from published equations. Do not copy, translate, vendor or link GPL or unlicensed code into this package. |

### 1.2 What can be checked today

Git blob identifiers below refer to the pinned light-curve repository above. The following are **derived** inventory and numerical checks on the released files, independent of the captions.

| File | Blob SHA-1 | Contents |
|---|---|---|
| `4U1728_10min.dat` | `9e3d87e13a9c410c937cd54b00057a09cc44b55c` | 178 radio midpoint MJDs in groups of 72, 73, 33. Both fluxes and $1\sigma$ errors in mJy. |
| `4U1728_singlebursts.dat` | `1ea45fad41fc156b9d6bf700a16ec4ce1b143d24` | 117 four-minute midpoints relative to onset, in minutes. First description line is unprefixed. For B1, 2, 3, 7, 8, 9, 10, 11, 13, 14 the counts are 12, 13, 5, 13, 13, 14, 13, 8, 13, 13. |
| `4U1728_stacked_1min.dat` | `ff433d8157d0f639bda77ef44dff88b8f549c171` | 41 bins centred from $-7.5$ through $32.5\,\mathrm{min}$ at unit spacing, separate bands and errors. |
| `INTEGRAL_4U1728_lc_1s.fits` | `9697c30848cedd05917b28f66034741cb63a8ba4` | 183121 rows, GX 354-0. 32370 negative rates. |
| `INTEGRAL_4U1728_lc_2s.fits` | `43ffcfc64f6fe6b9d81bf3c4ddbf88d4f3de9b70` | 91531 rows, 4U 1728-34. 8331 negative rates. |

Both released time series use JEM-X unit 1. The two light-curve extensions give $3.4$–$25.7\,\mathrm{keV}$, versus nominal $3$–$25\,\mathrm{keV}$ in the text. Rates are counts per $100\,\mathrm{cm^2}$ per second. All inspected rates are finite. Preserve negative background-subtracted rates, `ERROR`, `FRACEXP` and gaps. `TIME` is in days relative to MJD 51544 (TT, LOCAL, midpoint fraction $0.5$), and **every** `BARYTIME` is zero. Do not interpret it as corrected time. Work from spacecraft timing and verify the radio time standard, reference location, UTC conversion and light travel corrections before aligning to a fraction of a minute. TT minus UTC alone was $69.184\,\mathrm{s}$ in 2021. Check whether the published relative offsets already incorporate these steps.

## 2. Core methodological contribution

A thermonuclear flash timestamps a disturbance very close to the star. A partially opaque outflow becomes transparent farther downstream at lower frequency. The two radio bands thus probe the propagation delay on different length scales. The [existing methods](../../methods/INDEX.md) address particle transport, stellar pulse formation and scintillation among other problems. This experiment adds a moving disturbance, frequency-dependent opacity and observer arrival times. A spectral autocorrelation or a spatial cooling length cannot directly supply this lag.

**Physical alternatives, L115–141, 458–466.** A burst may cool and collapse a hot thick inner flow by inverse Compton scattering. Poynting–Robertson drag can remove disc angular momentum, accelerating inflow beyond the usual viscous response. An accretion increase up to a factor of about ten comes from prior work. The present burst fits freeze the persistent component. In disc-driven launching, rapid inward collapse of the field could weaken the poloidal component and suppress power. Retained field plus increased inflow can brighten the jet. A stellar magnetosphere can also power or take over the outflow. A single source cannot identify field anchoring. Spin and escape-speed trends across systems would test these hypotheses separately.

Reflection on binary scales should respond within seconds. The inferred area and energy requirements disfavor thermal reprocessing. The inverse-Compton brightness ceiling implies a region beyond the expected binary scale, requiring a wind at least about seven times faster than typical neutron-star winds. Delayed high-to-low frequency peaks, a stable check source, a high brightness temperature and lack of sustained spectral steepening together favor a compact jet. Expanding discrete ejecta can also shift their turnover downward, usually developing an optically thin spectrum. The frequency ordering alone cannot choose between these models.

## 3. Governing equations, measurements and conventions

### 3.1 Observing and reduction ledger

L101, 391–430, 443–461. Both atolls recur at about $0.3\,\mathrm{h^{-1}}$ and alternate states over weeks. MAXI at $2$–$20\,\mathrm{keV}$ and Swift/BAT at $15$–$50\,\mathrm{keV}$ triggered hard-state coverage. The paper describes about 30 hours of radio per target and one INTEGRAL revolution each.

| Quantity | 4U 1728−34 | 4U 1636−536 |
|---|---|---|
| INTEGRAL observation, revolution | 18700020001, 2350 | 18700050001, 2419 |
| Printed MJD range | $59307.6014$–$59309.9764$ | $59491.1736$–$59492.5035$ |
| Exposure and persistent subset | $186.6\,\mathrm{ks}$, $130.5\,\mathrm{ks}$ | $182.6\,\mathrm{ks}$, $126.9\,\mathrm{ks}$ |
| Science window, persistent exclusion around peak | $3393\,\mathrm{s}$, $[-20,200]\,\mathrm{s}$ | $3320\,\mathrm{s}$, $[-20,250]\,\mathrm{s}$ |
| Bursts total / simultaneous | 14 / 10 | 12 / 10 reported |
| ATCA configuration, phase calibrator | 6D, B1714−336 at $3^\circ$ | 6A, B1657−56 at $4.18^\circ$ |
| Epoch 1 MJD | $59307.5311$–$59308.0458$ | $59491.03714120$–$59491.56260417$ |
| Epoch 2 MJD | $59308.5539$–$59309.0448$ | $59491.93495370$–$59492.55347222$ |
| Epoch 3 MJD | $59309.5479$–$59309.7907$ | $59492.92591435$–$59493.25172454$ |

**X-rays.** OSA 11.2, hexagonal dither with central and six offset pointings separated by $2.17^\circ$, about two minutes lost per slew. Both JEM-X units operated ($3$–$35\,\mathrm{keV}$, $122\,\mu\mathrm{s}$ capability, $3'$ resolution), with IBIS/ISGRI ($15\,\mathrm{keV}$ to $1\,\mathrm{MeV}$, $12'$). Search one-second JEM-X bins per science window, recursively comparing rate to persistent mean and scatter. Candidate onset requires $R\gt\bar R+6s_R$. Confirm a fast rise, exponential decay and correct sky image. Iteration, masking and decay-fit acceptance details are missing. A useful decay model is $R(t)=R_0+A\exp[-(t-t_{\rm pk})/t_{\rm d}]$ after peak.

**Radio.** ATCA C3433, simultaneous $5.5$ and $9\,\mathrm{GHz}$, each nominally $2\,\mathrm{GHz}$ across 2048 channels of $1\,\mathrm{MHz}$. PKS 1934−638 for bandpass and flux. CASA 5.1.2, RFI and systematic flagging, calibration, CLEAN with Briggs robust 0. Remove baselines shorter than $10\,\mathrm{k}\lambda$. Subtract field sources in visibility space with `uvsub`, retaining target, check source and bright edge source to mitigate variable sidelobes. L456 gives check and bright positions respectively. For 4U 1728 they are $17^{\rm h}31^{\rm m}48.5^{\rm s},-33^\circ46'56.1''$ and $17^{\rm h}31^{\rm m}15.0^{\rm s},-33^\circ51'16.3''$. For 4U 1636 they are $16^{\rm h}41^{\rm m}12.9^{\rm s},-53^\circ46'00.7''$ and $16^{\rm h}40^{\rm m}38.5^{\rm s},-53^\circ45'35.05''$.

### 3.2 Event identity must be resolved before stacking

- **Dates.** L446 says June, but the MJDs, UT strings, figures and files place 4U 1728 on 3–5 April 2021. The October 4–5 interval at L399 for 4U 1636 spans only $31.92\,\mathrm h$, shorter than the quoted $50.72\,\mathrm h$ exposure. Supplementary B12 begins at MJD $59493.334872$, after both the stated X-ray end and the last radio window. Check actual good-time intervals.
- **Three label systems.** Fig. 2 and the released short series use B1–3, B7–11, B13–14. ED Fig. 1 visibly labels B1–3, B7–10 and B13–14. ED Table 3 start times intersect the printed radio windows at B1–3, B7–10 and B13–14, only **nine**. Table B11 starts at $59309.277905$, about $336\,\mathrm{min}$ after epoch 2 ends. Table B10 at $59309.029884$ is the late epoch-2 event. Do not simply shift the labels.
- **Derived FITS check.** Group rates above 150 in the released units within $0.002\,\mathrm d$ of the running peak and take each maximum. Both files yield 14 groups. One-second peak MJDs near the disputed region are $59308.732193$, $59308.887587$, $59309.029890$ and $59309.277934$. Within the broad interval $59308.755$–$59308.815$ around the apparent additional spike in ED Fig. 1b, the maxima are only $72.80$ and $50.17$ in the one- and two-second products. Check JEM-X unit 2 and the exact plotted reduction. The gap from Table B8 to B9 is $223.77\,\mathrm{min}$, so the stated need to truncate B8 at $60\,\mathrm{min}$ deserves investigation. This threshold is an inventory check only. Reapply the full detection and imaging criteria, including weaker candidates, before assigning identities.
- **Data quality.** In the public B9 radio file section the two flux columns agree exactly for 11 of 14 rows, including all nine from $+10$ through $+42\,\mathrm{min}$. Check the original band extraction. ED Table 3's caption excludes B9 but its first two bins have fits. Preserve all rows and explicitly track each mask. Use absolute times, event images and the original extraction ledger to resolve these issues.

### 3.3 Spectral models, flare diagnostics and energy budget

**X-ray, L408–430.** Reject the first six windows per revolution for activation and the intervals in Section 3.1 for persistent spectra. Joint XSPEC 12.11.0 fits use JEM-X at $5$–$20\,\mathrm{keV}$ and ISGRI at $40$–$100\,\mathrm{keV}$, cross-calibration constants, $2\%$ systematics and single-parameter $90\%$ uncertainties. With energy $E$ in keV, interstellar transmission from `tbabs` (Wilms abundances, Verner cross sections), and instrument constant $C_j$, the adopted photon spectrum takes the form

$$
N_j(E)=C_j e^{-N_{\rm H}\sigma(E)}
\left[K_{\rm cut}E^{-\Gamma_{\rm cut}}e^{-E/E_{\rm cut}}
+K_{\rm PL}E^{-\Gamma_{\rm PL}}+N_{\rm bb}(E,t)\right].
$$

Use $N_{\rm H}=2.6\times10^{22}$ and $4.4\times10^{21}\,\mathrm{cm^{-2}}$ respectively. Remove the tail for 4U 1636 and the blackbody outside bursts. Neither persistent spectrum requires an additional soft component. `nthcomp` replaces the cutoff continuum in the alternative fits. The 4U 1728 tail then has a poorly constrained normalization. In 4U 1636 adding a tail above $70\,\mathrm{keV}$ gives $\chi^2/{\rm dof}=12.2/9$ and was dropped.

ISGRI did not detect the short bins. Fit JEM-X with approximately equal counts per spectrum, fixed persistent parameters and absorbed `bbodyrad`. **Derived conventions** for apparent blackbody radius and bolometric fluence are

$$
N_{\rm bb}\propto K_{\rm bb}\frac{E^2}{\exp[E/(kT_{\rm bb})]-1},
\qquad K_{\rm bb}=\left(\frac{R_{\rm km}}{D_{10}}\right)^2,\qquad
\mathcal F_{\rm b}=\int F_{\rm bol,burst}(t)\,dt,\qquad E_{\rm iso}=4\pi D^2\mathcal F_{\rm b}.
$$

$D_{10}$ is distance in $10\,\mathrm{kpc}$. Fold photon flux through each response. Avoid treating count rate as energy flux, the fitted radius as a true stellar radius or exposure as elapsed bin width. The paper summarizes cooling from $2.5$–$3$ to $1$–$1.5\,\mathrm{keV}$, fluences around $(1\text{–}3)\times10^{-6}\,\mathrm{erg\,cm^{-2}}$ and energies of order $10^{39}\,\mathrm{erg}$. The $10\,\mathrm{s}$ bursts in 4U 1728 differ in peak by about a factor of two and suggest He ignition. The roughly minute-long events in 4U 1636 suggest H/He. Photospheric radius expansion remains unresolved.

**Radio spectrum.** Define $S_\nu\propto\nu^\alpha$. For $L=5.5$ and $H=9$ in GHz, with flux covariance $C_{HL}$, **derived** first-order propagation gives

$$
\alpha=\frac{\ln(S_H/S_L)}{\ln(\nu_H/\nu_L)},\qquad
\sigma_\alpha^2\simeq
\frac{(\sigma_H/S_H)^2+(\sigma_L/S_L)^2-2C_{HL}/(S_HS_L)}
{\ln^2(\nu_H/\nu_L)} .
$$

Use paired measurements and a flux likelihood at low signal-to-noise. Record nonpositive fluxes explicitly. The mean 4U 1728 fluxes are $788\pm6$ and $880\pm6\,\mu\mathrm{Jy}$, $\alpha=0.23\pm0.06$. L454 prints 5 GHz for the first, but the observing setup and derived $\alpha=0.224$ support 5.5 GHz. For 4U 1636 they are $45\pm4$ and $55\pm8\,\mu\mathrm{Jy}$, $\alpha=0.4\pm0.5$. The latter source is about 17 times fainter. Combining both bands gives $68\pm9\,\mu\mathrm{Jy}$ in the first 20 minutes versus $46\pm4\,\mu\mathrm{Jy}$ outside, brightening about $1.2$–$1.8$. Independent Gaussian errors would give a difference $22\pm9.85\,\mu\mathrm{Jy}$ and ratio $1.48\pm0.23$. The window is borrowed from 4U 1728.

**Meaning of 7.25 GHz.** The equal-band arithmetic centre is $(5.5+9)/2=7.25\,\mathrm{GHz}$. Neither v1 nor the five public files supply a third channel or a lag at this frequency. The combined 4U 1636 flux has unspecified weighting. A band average depends on response, flagging, spectral slope and time variability. Even for an equally weighted mean of the two ideal delays the inverse-frequency law gives an effective frequency $2/(1/5.5+1/9)=6.83\,\mathrm{GHz}$. A peak of a sum need not equal the mean peak time.

**Flare size and energetics, L115, 463–467.** For variable flux $\Delta S_\nu$, angular area $\Omega$ and a uniform disc, an illustrative unbeamed causality bound is

$$
T_{\rm b}=\frac{c^2\Delta S_\nu}{2k_{\rm B}\nu^2\Omega},\qquad
\Omega\lesssim\pi(c\Delta t/D)^2,\qquad
R_{\min}=D\sqrt{\frac{c^2\Delta S_\nu}{2\pi k_{\rm B}\nu^2T_{\rm IC}}}.
$$

The paper quotes $T_{\rm b}\gt4.5\times10^9\,\mathrm K$ at $5.2\pm0.5\,\mathrm{kpc}$. Compare $R_{\min}$ to orbital separation and $R_{\min}/\Delta t$ to wind speeds. The exact geometry, flux increment, rise-time selection and adopted ceiling $T_{\rm IC}$ are needed to duplicate those bounds.

**Supplement** from [Fender, Eqs. 9.2–9.4](https://arxiv.org/pdf/astro-ph/0303339#page=7). With $t$ in seconds, $f$ in GHz, $s$ in mJy, $d$ in kpc, $\eta=1+U_p/U_e$, $p=2$ and volume $4\pi(c\Delta t)^3/3$,

$$
\begin{aligned}
E_{\min}&\sim3\times10^{33}\eta^{4/7}t^{9/7}f^{2/7}s^{4/7}d^{8/7}\,\mathrm{erg},\\
P_{\min}&=E_{\min}/\Delta t,\\
B_{\rm eq}&\sim30\eta^{2/7}s^{2/7}d^{4/7}t^{-6/7}f^{1/7}\,\mathrm G .
\end{aligned}
$$

L466 assumes equipartition and one proton per electron, reporting $(2\text{–}3)\times10^{37}\,\mathrm{erg}$, about $10^{35}\,\mathrm{erg\,s^{-1}}$ and $1\,\mathrm G$. Particle number ratio alone does not fix $\eta$. The authors cite similar optically thick estimates from Fender & Bright (2019). The commented L467 values are excluded. This flare field is distinct from the base field in the lag prior.

### 3.4 Stacking, ZDCF and three different uncertainties

**Reported protocol, L115, 122, 474–480, 991–1037.** Align to X-ray onset, retain all ten events in the stack including truncated B3 and B11. For individual CCFs use B1, B2, B7, B8, B9, B10, B13 and B14 by analysis label. Begin just before onset and end at $+120\,\mathrm{min}$, except B8 at $+60\,\mathrm{min}$. L475 explicitly mentions the radio–radio stack. ED Fig. 3 and Table 4 show all three stacked pairs. Only these stacked lags enter the speed fit. The non-burst comparison comes from random sampling outside bursts. Exact selection, number of draws, time offsets, weights, alignment of X-ray bins, baseline treatment and exposure averaging are missing.

**Proposed stack.** For each band and relative bin $k$, align times $t_{bi}-t_{X,b}$. Average each burst within the bin using its valid exposure, then report contributor count, between-burst scatter and

$$
\bar S_k=\frac{\sum_b w_{bk}S_{bk}}{\sum_b w_{bk}},\qquad
{\rm Var}(\bar S_k)=\frac{\mathbf w_k^\mathsf{T}\mathbf C_k\mathbf w_k}
{(\sum_b w_{bk})^2}.
$$

Compare equal-event and inverse-variance weights. Keep gaps masked. Four-minute individual fluxes cannot uniquely reconstruct a one-minute stack. A filter centred on the bin midpoint is required when comparing a short pulse to a wide exposure.

**Supplement** from [Alexander 2013, Eqs. 5–8, Sections 2 and 4.2](https://arxiv.org/pdf/1302.1508). Define positive lag when the second band follows the first. Form all pairs $\tau_{ij}=t_{2j}-t_{1i}$ without interpolation. For cross-correlation sort by lag and bin outward from the median in both directions. Use approximately equal populations, discarding repeated indices **within** a bin. Record tie handling, rejected pairs, bin widths, mean lag and occupancy. The usual minimum is 11 independent pairs, subject to sampling constraints. For a retained set $P_k$ of size $n$ use local means and sample standard deviations.

$$
r_k=\frac{\sum_{(i,j)\in P_k}(a_i-\bar a_k)(b_j-\bar b_k)}
{(n-1)s_{a,k}s_{b,k}},\qquad z_k=\operatorname{atanh}r_k .
$$

For population correlation $\rho$, $m=n-1$, $\zeta=\operatorname{atanh}\rho$, the finite-sample expansions are

$$
\begin{aligned}
\bar z&\simeq\zeta+\frac{\rho}{2m}
\left[1+\frac{5+\rho^2}{4m}+\frac{11+2\rho^2+3\rho^4}{8m^2}\right],\\
s_z^2&\simeq\frac1m
\left[1+\frac{4-\rho^2}{2m}+\frac{22-6\rho^2-3\rho^4}{6m^2}\right],\\
\delta r_\pm&=\left\lvert\tanh[\bar z(r_k)\pm s_z(r_k)]-r_k\right\rvert .
\end{aligned}
$$

Substitute $\rho=r_k$ in the last line. These are **vertical correlation errors** for approximate bivariate normal sampling. Alexander also discusses perturbing each datum by its measurement error, recomputing the ZDCF and averaging in Fisher space. This adds noise to noisy measurements and can be conservative. Explicitly flag constant segments, perfect correlations, very small bins, ties and shared-point dependence across bins. With only about six ten-minute radio bins in B8 after onset, the default minimum cannot generally work there. Check actual pre-trigger coverage and settings.

**Peak-location uncertainty** is a separate calculation. One candidate is Alexander's peak likelihood (Eq. 13). Define $g_i(u)$ as the normal density of observed $z_i$ with mean $\bar z(\tanh u)$ and scatter $s_z(\tanh u)$. Neglecting bin dependence gives

$$
L_i\simeq\int_{-\infty}^{\infty}g_i(u)
\prod_{j\ne i}\left[\int_{-\infty}^{u}g_j(v)\,dv\right]du .
$$

Interpolate over lag, normalize and integrate approximately $0.3414$ on each side of the maximum, respecting bin width. This is a fiducial interval, bounded below in width by the peak bin. Its repeated-sample coverage needs testing. V1 does **not** specify PLIKE, centroid versus peak, search limits, bin parameters, flux randomization count or resampling. Do not attribute any one recipe to the authors. The main-text peak-time errors are half a one-minute bin. The asymmetric CCF errors are a different observable. **Speed posterior intervals** use yet another convention in Section 3.6.

**Proposed robustness test.** Resample whole bursts jointly across all bands, preserve time stamps, correlated calibration and partial coverage, and rerun all three CCFs per replicate. Compare with leave-one-burst-out, trigger shifts outside burst windows, a check-source null and simulated delayed, broadened flares injected into realistic noise and gaps. Check bias, false peaks and coverage across a predeclared lag window. Report edge or multimodal solutions and failed replicates.

### 3.5 From opacity to an arrival-time difference

**Supplement and derivation.** L139, 480–499 adopt [Blandford & Königl (1979)](https://doi.org/10.1086/157262) and [Tetarenko et al. (2019)](https://arxiv.org/abs/1901.03751). For a steady conical jet take radius $R\propto z$, field $B'\propto z^{-1}$, comoving electron density per Lorentz factor $dn'/d\gamma=K(z)\gamma^{-p}$ with $K\propto z^{-2}$ and path length $\ell'\propto z$. Primes denote the local plasma frame. For isotropic pitch angles and frequencies well inside the electron cutoffs, the power-law synchrotron coefficients scale as

$$
j'_{\nu'}\propto K B'^{(p+1)/2}\nu'^{-(p-1)/2},\qquad
\kappa'_{\nu'}\propto K B'^{(p+2)/2}\nu'^{-(p+4)/2},\qquad
\tau_{\nu'}=\kappa'_{\nu'}\ell'\propto(z\nu')^{-(p+4)/2}.
$$

At constant Doppler factor $\delta$, $\nu'=\nu/\delta$. The surface $\tau_{\nu'}\sim1$ therefore satisfies $z_{\rm phot}\propto\nu^{-1}$. At that surface $R^2 j'/\kappa'\propto z^{5/2}\nu'^{5/2}$ gives the ideal flat spectrum. A finite emission kernel broadens and shifts a CCF peak. For $B'\propto z^{-b}$, $K\propto z^{-a}$ the exponent generalizes to $z_{\rm phot}\propto\nu^{-q}$ with $q=(p+4)/[2a+b(p+2)-2]$ for a positive denominator. Only $q=1$ is fitted in v1.

**Eq. 1, L482–489, p. 12.** Work in the binary frame with true axial distance $z$, approaching axis inclined by $\theta$ from the line of sight, speed $v=\beta c$ and Galactic observer frequencies. Write $\xi_i=\nu_i^{-1}$, $Z=z_{\rm norm}$ and $\Delta z=Z(\xi_2-\xi_1)$. Travel time minus the photon path saving gives

$$
\tau_{12}=\frac{\Delta z}{\beta c}-\frac{\Delta z\cos\theta}{c}
=\frac{Z}{\beta c}(\xi_2-\xi_1)(1-\beta\cos\theta).
$$

$Z$ has units of length times frequency. Use Hz, cm and seconds internally. At X-ray onset use $z_X\simeq0$. The formal $1/\nu_X$ term is negligible and does not turn the thermonuclear burst into synchrotron emission. No sky-projection factor belongs in the axial formula.

**Derived inversion.** For positive separation and lag, with $\mu=\cos\theta$,

$$
\beta_{\rm jet}=\frac{1}{\mu+c\tau_{12}/\Delta z},\qquad
\Gamma_{\rm jet}=(1-\beta_{\rm jet}^2)^{-1/2},\qquad
\beta_{\rm jet}=\frac{\sqrt{(\Gamma_{\rm jet}-1)(\Gamma_{\rm jet}+1)}}{\Gamma_{\rm jet}} .
$$

Require $\mu+c\tau_{12}/\Delta z\gt1$. Negative noisy lag estimates remain valid measurements for a forward likelihood. Do not force them into an inverse solution. A launch offset adds to both X-ray–radio lags and cancels between radio bands. Acceleration replaces $\Delta z/(\beta c)$ by $\int dz/[\beta(z)c]$. Slippage between pattern and plasma changes the interpretation.

**Two sides, L499, 502.** For continuous emission and the positive-$\alpha$ inverted convention,

$$
\delta_{\rm app,rec}=[\Gamma(1\mp\beta\mu)]^{-1},\qquad
\frac{F_{\rm app}}{F_{\rm rec}}=
\left(\frac{1+\beta\mu}{1-\beta\mu}\right)^{2-\alpha}.
$$

At equal physical distance the receding travel factor is $1+\beta\mu$. At equal observed frequency symmetric jets with the same inverse comoving frequency law have $z_{\rm app,rec}\propto\delta_{\rm app,rec}/\nu$. Multiplication by the corresponding travel factor cancels the difference, as in [Maccarone et al. (2022)](https://arxiv.org/abs/2209.10397). This requires symmetry, constant velocity and the specified opacity law. Do not multiply an already observer-calibrated $Z$ by a second Doppler factor.

### 3.6 Scale calibration and posterior

**Eq. 2, L491–502, pp. 12–13.** The one-zone break supplies the prior on the scale. With $p=1-2\alpha_{\rm thin}$ and $a_p=(p+6)/(2p+13)$,

$$
Z=z_{\rm base}\nu_{\rm base}
=C_1 S_{\nu,b}^{a_p}\nu_b^{-1}D^{(2p+12)/(2p+13)}\nu_{\rm base}
=C_1(S_{\nu,b}D^2)^{a_p}\quad(\nu_{\rm base}=\nu_b).
$$

The explicit break frequency cancels sample by sample. The lag likelihood cannot directly measure $\nu_b$ with this assumption and independent inputs. At the central thin index $p=2.6$ the flux and distance powers are $0.47253$ and $0.94505$. Electron and magnetic energy densities are taken equal. $C_1$ is dimensional, depends on the electron distribution and unit convention, and is not numerically specified.

**Supplement** from [Russell et al. (2020), Appendix C, C1–C5](https://arxiv.org/pdf/2008.11216#page=17). That calculation uses a homogeneous cylinder with $H_F=hR_F$, $h=1$, isotropic pitch angles and $\gamma_{\max}\gg\gamma_{\min}=1$. Its $R_F$ is a transverse radius. Verify the mapping to an axial $z_{\rm base}$, geometry and beaming before importing a normalization. For fixed cutoffs and equipartition $K\propto B^2/Y$, where

$$
Y=\int_{\gamma_{\min}}^{\gamma_{\max}}\gamma^{1-p}d\gamma=
\begin{cases}
(\gamma_{\max}^{2-p}-\gamma_{\min}^{2-p})/(2-p),&p\ne2,\\
\ln(\gamma_{\max}/\gamma_{\min}),&p=2 .
\end{cases}
$$

At unit depth $R_F B^{(p+6)/2}\nu_b^{-(p+4)/2}$ is constant at fixed $p$ and fixed geometry. The flux gives $S_{\nu,b}D^2\propto R_F^2 B^{-1/2}\nu_b^{5/2}$. Eliminate $B$ to recover Eq. 2 and $B\propto\nu_b(S_{\nu,b}D^2)^{-2/(2p+13)}$. Use consistent SI constants for Appendix C or rederive in cgs. Keep finite cutoffs, especially for $p\le2$. The index prior implies $p=2.6\pm1.4$ before physical cuts and admits hard or unphysical tails. Report support, rejected mass and sensitivity. The paper compares $z_{\rm base}\sim1.3\times10^8\,\mathrm{cm}$ to $\sim6\times10^8\,\mathrm{cm}$ inferred by scaling a black-hole estimate from roughly $100\,\mathrm{ms}$ lags down by five. This is an order-of-magnitude comparison.

| Parameter | L502 sampling prescription | ED Fig. 5c marginal label |
|---|---|---|
| $\Gamma_{\rm jet}$ | Free, physical $\Gamma\ge1$. Density and upper bound unstated | $1.08^{+0.06}_{-0.03}$ |
| $\theta$ | Uniform in $\cos\theta$ between $\cos53^\circ$ and $\cos25^\circ$ | omitted |
| $\nu_b/(10^{13}\,\mathrm{Hz})$ | Gaussian $6\pm5$, positive | $6.38^{+4.91}_{-3.38}$ |
| $S_{\nu,b}$ in mJy | Gaussian $4\pm2$, positive | $4.68^{+2.12}_{-1.75}$ |
| $D$ in kpc | Gaussian $5.2\pm0.5$, physical positive support | $5.32^{+0.50}_{-0.50}$ |
| $\alpha_{\rm thin}$ | Gaussian $-0.8\pm0.7$ | omitted |

The priors refer to Wang et al., Díaz Trigo et al. and Galloway et al. (L610–617, 755–767). They are external constraints, with no joint covariance supplied. The MCMC cites Foreman-Mackey et al. and samples $\Gamma$ to avoid bounding $\beta$ at both ends. Marginals use the median and 15th/85th percentiles, roughly $1\sigma$. Transform individual draws. A flat prior in $\Gamma$ induces $\pi(\beta)\propto\beta\Gamma^3$ on its chosen range. An unbounded flat $\Gamma$ prior can be improper because the lag approaches a finite limit. No explicit likelihood, treatment of asymmetric errors, walker count, initialization, seed, chain length, burn-in, thinning, diagnostics or exact software version is given.

## 4. Figure and table targets

### 4.1 All eight vector originals

Ranges below describe visible axes and ticks. The captions generally give $1\sigma$ radio and timing errors. Page references use v1, whose ED numbering restarts after the main figures.

| Figure, page, file | Panel inventory and interpretation |
|---|---|
| Fig. 1, p. 2, `lc.pdf`, L104–110 | Columns 3, 4, 5 April 2021, minutes after 13:02, 13:08, 13:57 UTC respectively, about $0$–$710$, $0$–$710$, $0$–$320$. Panels a–c show black two-second X-ray rate, ticks $0$–$400$. Panels d–f show ten-minute $5.5\,\mathrm{GHz}$ red circles and $9\,\mathrm{GHz}$ blue squares, ticks $0.4$–$1.6\,\mathrm{mJy}$. Grey markers align sharp X-ray peaks with radio excursions. Late events suffer low elevation and truncation. |
| Fig. 2, p. 3, `4u1728_bursts_4min.pdf`, L117–124 | Time since onset, about $-7$ to $32\,\mathrm{min}$. Panel a at 5.5 GHz has ticks $0.5$–$1.5\,\mathrm{mJy}$, b at 9 GHz $0.5$–$2.0\,\mathrm{mJy}$. Ten event symbols, four-minute centres and width keys, grey one-minute stack, hatched random non-burst baseline. B10 at $+2\,\mathrm{min}$ reaches $1.637\pm0.054$ and $1.997\pm0.048\,\mathrm{mJy}$ respectively in the release. Individual profiles differ in amplitude and evolution. |
| ED Fig. 1, p. 21, `lc_4u1728.pdf`, L987–993 | Same columns and time origins as Fig. 1. Panels a–c show nominal one-second X-rays, ticks $0$–$300$. The caption's “s” denotes c. Panels d–f and g–i split the ten-minute radio bands in ascending frequency, ticks $0.5$–$1.5\,\mathrm{mJy}$. Grey check squares stay near $0.5$ and $0.3\,\mathrm{mJy}$. Black markers and purple CCF regions expose the selection. Panel b has an extra sharp spike inside the B8 shading. Resolve against absolute time before reuse. |
| ED Fig. 2, p. 22, `radio_stacked.pdf`, L995–1002 | Both panels cover roughly $-9$ to $34\,\mathrm{min}$ around the dotted trigger. Panel a shows one-minute blue 9 and red 5.5 GHz stacks, ticks $0.6$–$1.4\,\mathrm{mJy}$. Panel b shows black spectral indices, $-0.5$ to $+0.5$ with zero line. Initially inverted, later scattered around zero with some negative estimates. Check how the indices were averaged. |
| ED Fig. 3, p. 23, `zdcf_all.pdf`, L1007–1015 | Lag $-15$ to $+15\,\mathrm{min}$, correlation about $-0.8$ to $0.8$. Panels a, b, c are X to 9 (blue), X to 5.5 (red), 9 to 5.5 (green). Peak heights roughly $0.48,0.47,0.75$. Dotted lag and grey interval differ from each point's vertical error. Inspect exact zeros at large negative X-ray lags and the broad green negative wing before assuming a padding rule. |
| ED Fig. 4, p. 24, `lags.pdf`, L1018–1025 | Horizontal labels B1, 2, 7, 8, 9, 10, 13, 14. Panel a shows individual X-ray–radio lags $-5$ to $25\,\mathrm{min}$ at ten-minute radio cadence, blue 9 and red 5.5 GHz with stack bands. Panel b gives radio–radio lag $-20$ to $60\,\mathrm{min}$, grey stack, green ten-minute points and magenta **four-minute** legend. The caption says **two** minutes. |
| ED Fig. 5a–b, p. 25, `lag_fit.pdf`, L1031–1039 | Abscissa $\Delta\xi$ from $0$ to $0.20\,\mathrm{GHz^{-1}}$. Panel a spans $0$–$6\,\mathrm{min}$, three asymmetric measurements, orange line and predictions from the final walker positions. These do not define a calibrated credible band. Panel b shows $(\mathrm{data}-\mathrm{model})/\sigma$ with ticks $-3,0,3$, approximately $-0.25,+0.6,+0.3$ left to right. Use 5.5 GHz despite the stray 5 GHz in the caption. |
| ED Fig. 5c, p. 25, `corr.pdf`, L1035–1037 | Four histograms and all six lower pairs in the order $\Gamma,\nu_b,S_{\nu,b},D$. Labelled ticks roughly $1.2$–$1.8$, $6$–$24$ in $10^{13}\,\mathrm{Hz}$, $2$–$8\,\mathrm{mJy}$ and $4$–$7.2\,\mathrm{kpc}$. Orange centres and dashed limits transcribed in Section 3.6. Long high-$\Gamma$ tail. Neither contour masses nor two omitted marginals can be recovered from the labels. |

**Visual checks against the consistency claim.** ED Fig. 4a places the blue B1 point near $13.6\,\mathrm{min}$ with a lower end near $5.6$, and B9 near $-1.8$ with upper end near $+1$. Neither visibly overlaps the stacked 9 GHz interval. Panel b has ten-minute estimates near $+50$ (B2), $-10$ (B10) and $+40$ (B14), the last with lower end around $15\,\mathrm{min}$. Some markers overlap or are absent. Test the statement of universal agreement using unrounded individual estimates and their dependence on the stack. Treat the visual discrepancies as questions for the data audit.

### 4.2 Lag and flux benchmarks

**ED Table 4, p. 20, L963–979.** Use the following order throughout the numerical checks. The first two X-ray entries print $1.2\times10^{18}\,\mathrm{GHz}$ for $5\,\mathrm{keV}$. The physical conversion is $E/h=1.208994621\times10^{18}\,\mathrm{Hz}$, or $1.208994621\times10^9\,\mathrm{GHz}$. This factor of $10^9$ unit error is negligible for the inverse-frequency differences but consequential in general code.

| Pair | Printed $\Delta\xi$ | Derived $\Delta\xi$ in $\mathrm{GHz^{-1}}$ | Stacked ZDCF lag in min | Interval in s |
|---|---:|---:|---:|---:|
| X to 9 | $0.11$ | $0.11111111$ | $2.5^{+0.7}_{-1.1}$ | $84$–$192$ |
| X to 5.5 | $0.18$ | $0.18181818$ | $3.5^{+1.2}_{-0.7}$ | $168$–$282$ |
| 9 to 5.5 | $0.07$ | $0.07070707$ | $1.0^{+1.0}_{-0.9}$ | $6$–$120$ |

**Peak times, L115 and public stack.** The reported average brightening range $1.36$–$1.90$ reflects uncertainty in mean curves. It is not a distribution of ten peak ratios.

| Band | Peak after onset | Peak flux in released stack | Return to baseline |
|---|---|---|---|
| $9\,\mathrm{GHz}$ | $2.5\pm0.5\,\mathrm{min}$ | $1.331\pm0.075\,\mathrm{mJy}$ | $12\pm2\,\mathrm{min}$ |
| $5.5\,\mathrm{GHz}$ | $3.5\pm0.5\,\mathrm{min}$ | $1.157\pm0.070\,\mathrm{mJy}$ | $20$–$25\,\mathrm{min}$ |

**Derived consistency checks.** At $+2.5\,\mathrm{min}$ the low-band flux is $1.013\pm0.079\,\mathrm{mJy}$. Taking the ratio of the two stacked fluxes gives $\alpha=0.554\pm0.195$ ignoring covariance. ED Fig. 2b instead appears near $0.2$. At $+3.5\,\mathrm{min}$ the high band is $1.165\pm0.062\,\mathrm{mJy}$, giving $\alpha=0.014$. Test averaging per-event indices versus indexing averaged fluxes, band weights and frequency convention. Do not infer a correction from the plot alone.

**Independent radio timing control.** On the 41 published one-minute bins, pair the 9 GHz sequence at index $i$ with 5.5 GHz at $i+k$, recomputing both means on the overlap, without weights, padding, detrending or flux perturbations. For integer $k$ from $-15$ through $15$ the largest Pearson coefficient is $0.742490$ at $+1\,\mathrm{min}$ (40 pairs). At zero and $+2\,\mathrm{min}$ it is $0.690852$ and $0.686955$. The broad maximum matters. This confirms the sign and central bin without establishing ZDCF errors or independent detections in every event.

### 4.3 Persistent spectra and time-resolved tables

ED Tables 1 and 2, pp. 17–18, L803–854. Flux units are $10^{-9}\,\mathrm{erg\,cm^{-2}\,s^{-1}}$. The tables give $K$ in $\mathrm{photons\,keV^{-1}\,cm^{-2}\,s^{-1}}$ at $1\,\mathrm{keV}$. No component flux integration band is printed there. A dash denotes absent components.

| Model and parameter | 4U 1728−34 | 4U 1636−536 |
|---|---|---|
| Cutoff $\Gamma_{\rm X}$ | $1.8\pm0.1$ | $1.83\pm0.09$ |
| $E_{\rm cut}$ in keV | $11\pm1$ | $96^{+20}_{-14}$ |
| $K_{\rm cut}$ | $1.2\pm0.2$ | $0.30\pm0.01$ |
| $F_{\rm cut}$ | $3.89^{+0.03}_{-0.1}$ | $2.1\pm0.1$ |
| Tail $\Gamma_{\rm X},K_{\rm PL},F_{\rm PL}$ | $1.7\pm0.1$, $0.04_{0.01}^{0.02}$, $0.273^{+0.005}_{-0.006}$ | — |
| $\chi^2/{\rm dof}$ | $20.56/22$ | $12.86/11$ |
| Nthcomp $\Gamma_{\rm X}$ | $2.2^{+0.1}_{-0.2}$ | $1.90\pm0.06$ |
| $kT_e,kT_{\rm bb}$ in keV | $6^{+2}_{-1},0.1$ | $31^{+13}_{-6},0.1$ |
| $K_{\rm nthcomp}$ | $2.0\pm0.2$ | $0.31^{+0.04}_{-0.03}$ |
| $F_{\rm nthcomp}$ | $3.6\pm0.2$ | $2.0\pm0.1$ |
| Tail $\Gamma_{\rm X},K_{\rm PL},F_{\rm PL}$ | $2.2^{+0.3}_{-0.8}$, $0.2^{+0.5}_{-0.2}$, $0.5^{+0.2}_{-0.5}$ | — |
| $\chi^2/{\rm dof}$ | $22.34/22$ | $8.94/11$ |

L817 omits both error signs on the first tail normalization. L420's suggestion that the statistic might favor `nthcomp` for 4U 1728 conflicts with its larger $\chi^2$ at equal degrees of freedom. Preserve the recorded choice and both statistics.

**ED Table 3, p. 19, L862–955 and Supplementary Table 1, pp. 26–27, L1048–1164.** The numerical appendix retains all 42 and 71 intervals including upper limits and empty fits. 4U 1728 has three intervals per event. The 4U 1636 caption says five, but all except B5 have six. B5's first two intervals overlap by $0.9504\,\mathrm s$. L1089, 1095–1096 include unusually large or unsigned errors, L1131 a stray backtick. Do not silently repair, integrate twice, substitute zero or infer posterior samples from the summaries.

### 4.4 What the comparison sources actually measure

L139 summarizes published black-hole compact speeds as $\beta\gt0.63$ with the stronger constraints generally above $0.9$. There is no per-source speed table in v1. The following are **external literature benchmarks**. V404 Cyg and Cir X-1 are additional comparisons requested for this survey. A lower bound, an inferred fluid velocity, a radio knot and an energizing signal are different observables.

| Source | Measurement and scope |
|---|---|
| 4U 1728−34 | Bursting atoll, steady hard-state jet interpretation. $\beta=0.38^{+0.11}_{-0.08}$, $\Gamma=1.08^{+0.06}_{-0.03}$. The similarity to an escape speed is qualitative. No mass, launch radius or spin dependence was fitted. |
| [GX 339−4, Casella et al. 2010](https://arxiv.org/abs/1002.1233) | Black hole, infrared follows X-rays by roughly $0.1\,\mathrm{s}$. Conditional $\Gamma\gt2$, hence $\beta\gt0.866$ under the adopted jet scaling. |
| [Cyg X-1, Tetarenko et al. 2019](https://arxiv.org/abs/1901.03751) | Compact radio timing, $\beta=0.92^{+0.03}_{-0.06}$, $\Gamma=2.59^{+0.79}_{-0.61}$. Closest cited lag-model precedent. |
| [MAXI J1820+070, Tetarenko et al. 2021](https://arxiv.org/abs/2103.09318) | Multiwavelength timing, $\Gamma=6.81^{+1.06}_{-1.15}$, derived $\beta=0.9892^{+0.0027}_{-0.0049}$. [Zdziarski et al. 2022](https://arxiv.org/pdf/2108.10929) find a degeneracy with spectral and timing data alone. For their default example pair and power budgets yield roughly $2\lesssim\Gamma\lesssim3.3$. Keep assumptions separate. |
| [V404 Cyg, Tetarenko et al. 2017, Table 2](https://arxiv.org/pdf/1704.08726#page=10) | Eight discrete bipolar ejections in order have bulk $\beta$ of $0.290\pm0.006$, $0.115^{+0.005}_{-0.007}$, $0.574^{+0.011}_{-0.013}$, $0.392\pm0.006$, $0.861\pm0.003$, $0.606\pm0.010$, $0.186\pm0.005$, $0.085^{+0.002}_{-0.004}$. Event 5 has incomplete coverage. The expansion speeds are separate. These values cannot establish a steady compact speed. |
| [Sco X-1, Fomalont et al. 2001](https://arxiv.org/abs/astro-ph/0104372) | Z-source lobes average $\beta=0.45\pm0.03$ at $44^\circ\pm6^\circ$. [Core-to-lobe timing](https://arxiv.org/abs/astro-ph/0104325) instead implies an energy-transfer beam with $\beta\gt0.95$. |
| [Cyg X-2, Spencer et al. 2013](https://arxiv.org/abs/1306.0599) | Preliminary neutron-star ejection $\beta=0.33\pm0.12$. |
| [Cir X-1, Fender et al. 2004](https://arxiv.org/pdf/astro-ph/0401290#page=6) | At assumed $6.5\,\mathrm{kpc}$ the core-to-knot association gives apparent signal speed $\beta_{\rm app}\gt15$, hence $\Gamma_{\rm signal}\gt\sqrt{226}$ and $\beta_{\rm signal}\gt0.9977$ if interpreted as a moving pattern. Distinct [large-scale decelerating shocks](https://arxiv.org/abs/2601.15400) have apparent $\beta=0.14\pm0.03$ at $2\,\mathrm{pc}$. |

For the apparent bound use $\beta_{\rm app}=\beta\sin\theta/(1-\beta\cos\theta)$ and its maximum $\beta\Gamma$. Comparing unresolved hard-state transport with highly accreting Z sources, discrete knots or arcsecond-scale signals without this distinction could reverse a population conclusion.

## 5. Paper scale and local feasibility

The public light curves above fit comfortably in memory. Exact ZDCF bins and sampler budgets are unknown. **Derived upper estimates** for a two-hour post-trigger interval with one-second X-rays, no gaps or pre-trigger and both radio bands are $N_X=7200$ and $N_R=12,30,60,120$ for $10,4,2,1\,\mathrm{min}$ cadence. Forming all three pairs takes $2N_XN_R+N_R^2$ candidate pairs. At one minute this is 1742400 pairs, about $26.6\,\mathrm{MiB}$ for one double lag and two 32-bit indices per pair before sorting. For the one-minute radio stack alone there are $41^2=1681$ raw pairs. Never form products across separate epochs. Precompute accepted pair indices when only fluxes change.

**Proposed CPU scales**, using `float64`, `PCG64` seed 240318135 and separate child streams for timing, injections and priors. These are work estimates for a future cold synthetic benchmark, not reported paper settings.

| Scale | Synthetic events and one-second X-ray duration | Radio bin | Joint resamples | Prior or likelihood evaluations |
|---|---|---|---:|---:|
| `test` | 3 events, 30 min each | 1 min | 32 | 4096 |
| `default` | 10 events, up to 120 min | 1 min | 1000 | 131072 |
| `paper` comparison | Actual windows, masks and sampling once resolved | All verified cadences | 10000 for stability tests | Set from convergence |

For `test` the nominal pair count is $3(2\times1800\times30+30^2)=326700$. For ten full events at `default` it is at most $17.424$ million before adding any pre-trigger time. Sorting is roughly $O(N_{\rm pair}\log N_{\rm pair})$. Cache only in memory, stream events and resample aligned stacks. At an assumed $10^6$ candidate pairs per second, initial enumeration alone costs about $0.33$ and $17.4\,\mathrm{s}$. Full repeated sorting at every default resample could take hours. Benchmark pairing, exclusion, uncertainty draws and plotting separately. Aim for a cold test under a minute. No GPU is necessary for these checks. Raw visibility reduction has a separate unmeasured budget.

## 6. Candidate components for `astrolab/jet_timing.py`

Inspected [the package](../../astrolab/), [method index](../../methods/INDEX.md), [declared dependencies](../../pyproject.toml) and installed public symbols via `dir()` in `./.conda/bin/python` (Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Astropy 8.0.3). The leptonic synchrotron kernel does not supply self-absorption or a photosphere. The scintillation ACF and transport modules do not implement an irregular two-band ZDCF or relativistic lag inversion. No installed `emcee`, `pyzdcf` or `zdcf` module found. No dependency change.

| Proposed primitive | Physical contract | Independent tests |
|---|---|---|
| `photosphere_distance` | Observed frequency, positive reference frequency and true axial length, index $q$. Return $z_0(\nu/\nu_0)^{-q}$. Keep the X-ray anchor explicit | Reference identity, frequency ratio, Hz/GHz equivalence, unit-depth derivation |
| `propagation_lag` | Ordered axial positions in a common frame, $\beta,\theta$, approaching or receding branch. Return signed observer delay. Keep launch offset separate | Direct photon paths, transverse view, pair reversal, closure, symmetric Doppler-scaled jets |
| `speed_from_lag` | Positive separation, measured delay, inclination and side to $\beta,\Gamma$ or explicit infeasibility. Separate invalid inverse data from forward likelihood evaluation | Round-trip, causal boundary, small $\Gamma-1$, high inclination |
| `doppler_factor` | Physical bulk speed, radians, side to $\delta$. Supply a separate continuous-jet flux ratio only if needed | Side exchange, transverse equality, zero-speed limit |

Use `astropy.units.Quantity`, `spectral` equivalencies and `astropy.constants.c` at the boundary. Validate finite inputs, physical domains and frame labels. Convert once to cm, Hz, seconds and radians. Near alignment evaluate $1-\beta\cos\theta=(1-\beta)+2\beta\sin^2(\theta/2)$, with $1-\beta=\Gamma^{-2}/(1+\beta)$ when starting from $\Gamma$. Avoid hidden clipping.

**Timing and inference boundary.** NumPy `corrcoef` and SciPy `stats.pearsonr` supply local checks. `signal.correlate` and `correlation_lags` require care with order, overlap normalization and regular sampling. None performs the Alexander estimator. Implement the latter independently with pair provenance and explicit bin diagnostics, initially local or in a separate general timing component once tested under the [extraction rules](../../docs/architecture.md). Use `stats.truncnorm`, `numpy.percentile` and independent quadrature where possible. Keep event labels, file adapters, calibration, selections, $C_1$ assumptions, priors, figures and posterior diagnostics in the reproduction. A new package requires an ADR and project declaration.

## 7. Independent verification and reproduction route

### 7.1 Does the reported size reproduce the timing scale?

**Derived in memory** with the lab interpreter, $c=2.99792458\times10^{10}\,\mathrm{cm\,s^{-1}}$, the two exact radio centres and $1/\nu_X=0$ for the diagnostic. Let $x$ be numerical inverse-frequency differences in $\mathrm{GHz^{-1}}$ and $y$ the three lag values in minutes, in Table 4 order. Write $s$ for the slope in $\mathrm{min\,GHz}$. With $Z$ in $\mathrm{cm\,Hz}$,

$$
s=\frac{Z}{60\times10^9c}\left(\frac1\beta-\cos\theta\right),\qquad
\hat s_{\rm unweighted}=\frac{\mathbf x^\mathsf{T}\mathbf y}{\mathbf x^\mathsf{T}\mathbf x}.
$$

The three individual ratios are $22.50$, $19.25$ and $14.142857\,\mathrm{min\,GHz}$. The unweighted diagnostic gives $19.539474\,\mathrm{min\,GHz}$ and predicts $(2.171053,3.552632,1.381579)\,\mathrm{min}$. The plotted orange line is closer to $18\,\mathrm{min\,GHz}$. Do not use this regression as the published fit.

| Forward or inverse control | Result |
|---|---|
| $\beta=0.38$ | $\Gamma=1.081096875$. Transforming $\Gamma=(1.05,1.08,1.14)$ gives $\beta=(0.304911,0.377705,0.480138)$. Rounded marginal endpoints need not reproduce the quoted last digit. |
| Flat spectrum, $\beta=0.38$, $\theta=(25,40,53)^\circ$ | $F_{\rm app}/F_{\rm rec}=(4.2051,3.3170,2.5376)$, consistent with the quoted rough $2$–$4$. |
| $z_{\rm base}=1.3\times10^8\,\mathrm{cm}$, $\nu_b=6\times10^{13}\,\mathrm{Hz}$, $\beta=0.38$ | $Z=7.8\times10^{21}\,\mathrm{cm\,Hz}$. Across the inclination prior $s=7.4814$–$8.8017\,\mathrm{min\,GHz}$. At the illustrative $40^\circ$ the predicted lags are $(0.89884,1.47083,0.57199)\,\mathrm{min}$. |
| Same size, $\nu_b=6.38\times10^{13}\,\mathrm{Hz}$ | At $40^\circ$ the lags become $(0.95577,1.56399,0.60822)\,\mathrm{min}$. |
| Fix $\beta=0.38$, $\theta=40^\circ$, use $\hat s_{\rm unweighted}$ | Required $Z=1.8840\times10^{22}\,\mathrm{cm\,Hz}$, $z_9=2.0933\times10^{12}\,\mathrm{cm}$, $z_{5.5}=3.4255\times10^{12}\,\mathrm{cm}$. At $6\times10^{13}\,\mathrm{Hz}$ the corresponding axial base is $3.1400\times10^8\,\mathrm{cm}$. |
| Fix instead $Z=7.8\times10^{21}\,\mathrm{cm\,Hz}$ and the same diagnostic slope | The inverse gives $\beta=0.18476$–$0.19578$ across the inclination support. This is a conditional sensitivity calculation, **not a revised measurement**. |

**Decisive check.** The representative base-size product falls short by a factor of about 2.4 at the illustrative inclination. The paper does not specify that this size and break frequency belong to the same joint draw. Multiplying separately quoted summaries need not recover the median product. Obtain the actual $C_1$ implementation or its full specification, radius-to-height convention, electron limits, unit normalization and joint draws. At each draw compare Eq. 2 with the $Z$ implied by its own slope and geometry. For another diagnostic, truncating the input Gaussian for $\nu_b$ at zero alone predicts a median near $6.72\times10^{13}\,\mathrm{Hz}$. Compare the entire sampled distribution with the truncated prior, including Monte Carlo uncertainty. Verify that varying $\nu_b$ alone rescales $z_{\rm base}$ inversely while leaving the slope fixed. Do not tune a missing coefficient to the target speed.

### 7.2 Identifiability, tests and planning handoff

1. **Geometry and units.** Require exact lag closure $\tau_{X,5.5}=\tau_{X,9}+\tau_{9,5.5}$ for one shared disturbance, zero lag at equal positions, antisymmetry on swapping endpoints, and $\tau=\Delta z/(\beta c)$ at $90^\circ$. At $q=1$ and zero launch lag require $\tau_{X,5.5}/\tau_{X,9}=9/5.5$. Test input conversions and round trips to relative $10^{-10}$ away from singular limits. For equal-frequency pairs the inverse is undefined.
2. **Information content.** The three central values close exactly to their printed precision, but their ratios do not all equal one slope. With arrivals $t_X,t_9,t_{5.5}$ the three differences have rank at most two. Estimated pairwise CCF maxima need not close exactly. They share light curves. Estimating independent Gaussian errors for all three can overstate the information. Measure covariance from paired simulations. For an exactly singular covariance use two independent contrasts and the third as a predictive check.
3. **Likelihood and priors.** For a proposed covariance $\Sigma$ and identifiable lag vector, use $-2\ln\mathcal L=(\mathbf y-\mathbf m)^\mathsf{T}\Sigma^{-1}(\mathbf y-\mathbf m)+\ln\det\Sigma+\mathrm{const}$ as a Gaussian control. Compare to empirical joint errors and a documented asymmetric-error sensitivity analysis. Plot the slope likelihood before imposing a scale prior. Contrast finite proper priors in $\Gamma$ and $\beta$, hard electron cutoffs, geometry, launch offsets and broad response functions. Check independent runs, effective sample sizes, autocorrelation times, quantile stability and predictive coverage. No posterior claim follows from matching a median.
4. **Cold reproduction.** Start with deterministic synthetic triggers and analytical geometry, then delayed noisy irregular light curves and the independent stack benchmark. Double time resolution, vary bin occupancy, window edges and flare width and repeat with independent seeds. Report numerical drift, bias and coverage separately. Check the ED Fig. 4 cadence and sample identities before comparing individual events. Only then attempt the joint lag model. Reprocessing raw observations is a separate extension.
5. **Handoff to Antigravity.** Follow [the workflow](../../docs/workflow.md) and [reproduction contract](../../reproductions/README.md). Plan a conditional forward and timing reproduction first. Keep `main.py` independent of `outputs/` and `reference/`. For any real-data computation resolve rights and an admissible cold input mechanism first. Use sourced, permitted comparison material in `reference/` only from `verify.py` and `figures.py`. Keep tracked outputs under 2 MiB each. Seek original event mapping, time transformations, stack weights, lag settings, calibration and joint posterior information before claiming the paper inference. No code or method card is part of this survey.

## Appendix. Time-resolved spectral benchmarks

Adapted from [Russell et al., arXiv v1](https://arxiv.org/abs/2403.18135v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each row identifies burst and bin in source order. Times are MJD with the indicated integer offset removed. Exposure is live seconds. Temperature is $kT_{\rm bb}$ in keV, normalization is $K_{\rm bb}=R_{\rm km}^2/D_{10}^2$, and flux is in $10^{-8}\,\mathrm{erg\,cm^{-2}\,s^{-1}}$. Retain the table uncertainties as printed, including limits and the unsigned subscript in 4U 1636 B3. A dash means no value supplied. Spectral errors must not be used as lag errors.

### 4U 1728−34 · ED Table 3 · L900–954

| Bin | MJD minus 59307 | Exp. | $kT_{\rm bb}$ | $K_{\rm bb}$ | Flux | $\chi^2/{\rm dof}$ |
|---|---|---:|---:|---:|---:|---:|
| B1.1 | $0.719803$–$0.719837$ | $2.38$ | $2.3_{-0.7}^{+0.9}$ | $195_{-68}^{+68}$ | $6_{-2}^{+2}$ | $1.76/4$ |
| B1.2 | $0.719837$–$0.719895$ | $3.95$ | $1.5_{-0.5}^{+0.6}$ | $606_{-249}^{+249}$ | $4_{-2}^{+1}$ | $1.89/4$ |
| B1.3 | $0.719895$–$0.720011$ | $7.97$ | — | — | — | — |
| B2.1 | $0.899837$–$0.899872$ | $2.33$ | $2.7_{-0.6}^{+0.8}$ | $134_{-35}^{+35}$ | $8_{-2}^{+2}$ | $0.54/4$ |
| B2.2 | $0.899872$–$0.899930$ | $3.89$ | $2.4_{-0.6}^{+0.7}$ | $113_{-32}^{+32}$ | $4_{-1}^{+1}$ | $0.40/4$ |
| B2.3 | $0.899930$–$0.900046$ | $7.98$ | $1.5_{-0.6}^{+0.7}$ | $160_{-71}^{+71}$ | $0.9_{-0.4}^{+0.4}$ | $1.30/4$ |
| B3.1 | $1.035578$–$1.035613$ | $2.35$ | $2.2_{-0.6}^{+0.7}$ | $288_{-80}^{+80}$ | $8_{-2}^{+2}$ | $1.04/4$ |
| B3.2 | $1.035613$–$1.035671$ | $3.91$ | $2.5_{-0.7}^{+0.7}$ | $104_{-35}^{+35}$ | $4_{-1}^{+1}$ | $2.35/4$ |
| B3.3 | $1.035671$–$1.035787$ | $8.00$ | $\lt 2$ | $\lt 11$ | $0.4_{-1}^{+1}$ | $1.14/2$ |
| B4.1 | $1.163425$–$1.163460$ | $2.38$ | $2.6_{-0.7}^{+0.8}$ | $132_{-45}^{+45}$ | $7_{-2}^{+2}$ | $0.93/4$ |
| B4.2 | $1.163460$–$1.163518$ | $3.94$ | $2.4_{-0.8}^{+1.4}$ | $86_{-38}^{+38}$ | $3_{-1}^{+1}$ | $0.89/4$ |
| B4.3 | $1.163518$–$1.163634$ | $7.99$ | $\lt 4.2$ | $137_{-97}^{+97}$ | $0.7_{-0.5}^{+1}$ | $1.23/3$ |
| B5.1 | $1.281990$–$1.282025$ | $2.37$ | $2.6_{-0.9}^{+1.2}$ | $104_{-45}^{+45}$ | $5_{-2}^{+2}$ | $1.13/4$ |
| B5.2 | $1.282025$–$1.282083$ | $3.97$ | $2.7_{-1.0}^{+1.7}$ | $62_{-27}^{+27}$ | $4_{-2}^{+2}$ | $0.62/4$ |
| B5.3 | $1.282083$–$1.282199$ | $8.00$ | $\lt 3.3$ | — | — | — |
| B6.1 | $1.401388$–$1.401423$ | $2.38$ | $2.5_{-0.7}^{+1.1}$ | $93_{-35}^{+35}$ | $4_{-1}^{+1}$ | $0.27/4$ |
| B6.2 | $1.401423$–$1.401481$ | $3.93$ | $2.2_{-0.5}^{+0.7}$ | $152_{-44}^{+44}$ | $4_{-1}^{+1}$ | $0.09/4$ |
| B6.3 | $1.401481$–$1.401597$ | $7.98$ | $\lt 4.1$ | $100_{-75}^{+75}$ | $0.5_{-0.3}^{+1.0}$ | $0.85/3$ |
| B7.1 | $1.563761$–$1.563796$ | $2.37$ | $3.0_{-0.8}^{+1.4}$ | $75_{-26}^{+26}$ | $7_{-2}^{+3}$ | $1.27/4$ |
| B7.2 | $1.563796$–$1.563854$ | $3.97$ | $1.9_{-0.6}^{+0.9}$ | $246_{-94}^{+94}$ | $4_{-1}^{+1}$ | $2.35/4$ |
| B7.3 | $1.563854$–$1.563969$ | $7.95$ | — | — | — | — |
| B8.1 | $1.732175$–$1.732210$ | $2.35$ | $2.0_{-0.5}^{+0.5}$ | $368_{-100}^{+100}$ | $7_{-2}^{+2}$ | $1.25/4$ |
| B8.2 | $1.732210$–$1.732268$ | $3.94$ | $1.7_{-0.6}^{+0.6}$ | $450_{-127}^{+127}$ | $4_{-1}^{+1}$ | $2.94/4$ |
| B8.3 | $1.732268$–$1.732384$ | $7.96$ | $1.3_{-1.3}^{+1.5}$ | $207_{-135}^{+135}$ | $0.8_{-0.4}^{+1}$ | $0.54/3$ |
| B9.1 | $1.887569$–$1.887604$ | $2.37$ | $2.2_{-0.7}^{+0.9}$ | $224_{-82}^{+82}$ | $6_{-2}^{+2}$ | $0.40/4$ |
| B9.2 | $1.887604$–$1.887662$ | $3.95$ | $2.5_{-0.6}^{+0.8}$ | $112_{-34}^{+34}$ | $5_{-2}^{+2}$ | $0.79/4$ |
| B9.3 | $1.887662$–$1.887777$ | $7.95$ | — | — | — | — |
| B10.1 | $2.029884$–$2.029918$ | $2.36$ | $2.3_{-0.6}^{+0.8}$ | $209_{-60}^{+60}$ | $6_{-2}^{+2}$ | $1.40/4$ |
| B10.2 | $2.029918$–$2.029976$ | $3.96$ | $2.6_{-0.8}^{+1.1}$ | $49_{-21}^{+21}$ | $2_{-1}^{+1}$ | $0.56/4$ |
| B10.3 | $2.029976$–$2.030092$ | $7.97$ | $1.0_{-1.0}^{+0.8}$ | $844_{-512}^{+512}$ | $\lt 2$ | $0.45/3$ |
| B11.1 | $2.277905$–$2.277939$ | $2.38$ | $\lt 4.8$ | $91_{-47}^{+47}$ | $3_{-2}^{+3}$ | $2.04/4$ |
| B11.2 | $2.277939$–$2.277997$ | $3.97$ | $1.8_{-0.7}^{+0.8}$ | $172_{-80}^{+80}$ | $2_{-1}^{+1}$ | $1.14/4$ |
| B11.3 | $2.277997$–$2.278113$ | $7.98$ | $\lt 2.6$ | $\lt 299$ | $\lt 2$ | $0.62/3$ |
| B12.1 | $2.426932$–$2.426967$ | $2.33$ | $2.7_{-0.6}^{+0.8}$ | $134_{-35}^{+35}$ | $8_{-2}^{+2}$ | $0.54/4$ |
| B12.2 | $2.426967$–$2.427025$ | $3.93$ | $2.0_{-0.5}^{+0.6}$ | $228_{-71}^{+71}$ | $4_{-1}^{+1}$ | $1.07/4$ |
| B12.3 | $2.427025$–$2.427141$ | $7.92$ | $\lt 3.6$ | $45_{-27}^{+27}$ | $\lt 2$ | $2.39/3$ |
| B13.1 | $2.596493$–$2.596527$ | $2.37$ | $2.5_{-0.9}^{+1.4}$ | $89_{-38}^{+38}$ | $4_{-2}^{+2}$ | $0.90/4$ |
| B13.2 | $2.596527$–$2.596585$ | $3.93$ | $2.1_{-0.5}^{+0.6}$ | $287_{-78}^{+78}$ | $5_{-1}^{+2}$ | $1.85/4$ |
| B13.3 | $2.596585$–$2.596701$ | $7.95$ | $1.5_{-0.7}^{+1.0}$ | $211_{-108}^{+108}$ | $\lt 2$ | $0.22/3$ |
| B14.1 | $2.729525$–$2.729560$ | $2.38$ | $2.2_{-0.9}^{+1.1}$ | $183_{-74}^{+74}$ | $4_{-2}^{+2}$ | $0.85/4$ |
| B14.2 | $2.729560$–$2.729618$ | $3.98$ | $1.4_{-0.6}^{+0.9}$ | $495_{-218}^{+218}$ | $2_{-1}^{+2}$ | $1.51/4$ |
| B14.3 | $2.729618$–$2.729733$ | $7.98$ | — | — | — | — |

### 4U 1636−536 · Supplementary Table 1 · L1081–1162

| Bin | MJD minus 59491 | Exp. | $kT_{\rm bb}$ | $K_{\rm bb}$ | Flux | $\chi^2/{\rm dof}$ |
|---|---|---:|---:|---:|---:|---:|
| B1.1 | $0.256215$–$0.256261$ | $3.20$ | $1.9_{-0.6}^{+0.7}$ | $165_{-71}^{+71}$ | $2_{-1}^{+1}$ | $1.28/3$ |
| B1.2 | $0.256261$–$0.256307$ | $3.19$ | $1.9_{-0.8}^{+1.0}$ | $167_{-86}^{+86}$ | $2_{-2}^{+2}$ | $1.98/3$ |
| B1.3 | $0.256307$–$0.256400$ | $6.39$ | $1.8_{-0.7}^{+0.8}$ | $171_{-68}^{+68}$ | $1.7_{-0.7}^{+0.7}$ | $0.31/3$ |
| B1.4 | $0.256400$–$0.256585$ | $12.88$ | $1.9_{-1.0}^{+1.7}$ | $34_{-20}^{+20}$ | $0.5_{-0.2}^{+1.3}$ | $0.42/3$ |
| B1.5 | $0.256585$–$0.256956$ | $25.77$ | $1.8_{-0.8}^{+1.3}$ | $34_{-18}^{+18}$ | $0.3_{-0.2}^{+0.2}$ | $1.26/3$ |
| B1.6 | $0.256956$–$0.257696$ | $51.65$ | $\lt 2.4$ | — | — | — |
| B2.1 | $0.450034$–$0.450081$ | $3.19$ | $2.1_{-0.8}^{+1.3}$ | $116_{-50}^{+49}$ | $2_{-1}^{+1}$ | $0.85/3$ |
| B2.2 | $0.450081$–$0.450127$ | $3.19$ | $1.9_{-0.7}^{+1.0}$ | $130_{-68}^{+68}$ | $1.5_{-0.7}^{+8.9}$ | $2.12/3$ |
| B2.3 | $0.450127$–$0.450219$ | $6.40$ | $1.7_{-0.6}^{+0.8}$ | $140_{-62}^{+62}$ | $1.2_{-0.6}^{+0.6}$ | $0.56/3$ |
| B2.4 | $0.450219$–$0.450405$ | $12.83$ | $1.7_{-0.6}^{+0.7}$ | $119_{-46}^{+46}$ | $0.9_{-0.4}^{+0.3}$ | $0.10/3$ |
| B2.5 | $0.450405$–$0.450775$ | $25.73$ | $1.7_{-0.7}^{+1.1}$ | $35_{-21}^{+20}$ | $0.3_{-0.2}^{+0.2}$ | $1.03/3$ |
| B2.6 | $0.450775$–$0.451516$ | $51.55$ | $\lt 2.6$ | $\lt 81$ | $\lt 0.2$ | $1.02/3$ |
| B3.1 | $0.791631$–$0.791678$ | $3.19$ | $1.4_{-0.7}^{+1.1}$ | $433_{-208}^{+208}$ | $2_{-9}^{+1}$ | $0.69/3$ |
| B3.2 | $0.791678$–$0.791724$ | $3.19$ | $1.3_{-0.9}^{+1.3}$ | $851_{-399}^{+400}$ | $2.1_{0.9}^{+1.3}$ | $2.23/3$ |
| B3.3 | $0.791724$–$0.791817$ | $6.40$ | $1.6_{-0.5}^{+0.7}$ | $232_{-89}^{+88}$ | $1.7_{-0.7}^{+0.6}$ | $0.54/3$ |
| B3.4 | $0.791817$–$0.792002$ | $12.86$ | $1.7_{-0.6}^{+0.7}$ | $101_{-42}^{+42}$ | $0.9_{-0.4}^{+0.3}$ | $0.55/3$ |
| B3.5 | $0.792002$–$0.792372$ | $25.73$ | $1.6_{-0.7}^{+0.9}$ | $56_{-27}^{+26}$ | $0.4_{-0.2}^{+0.2}$ | $0.80/3$ |
| B3.6 | $0.792372$–$0.793113$ | $51.55$ | $\lt 6.4$ | $\lt 2$ | $\lt 0.2$ | $1.12/3$ |
| B4.1 | $1.095034$–$1.095081$ | $3.21$ | $\lt 3$ | $339_{-162}^{+162}$ | $2_{-1}^{+1}$ | $1.44/3$ |
| B4.2 | $1.095081$–$1.095127$ | $3.21$ | $2.8_{-1.2}^{+3.6}$ | $36_{-18}^{+18}$ | $2_{-1}^{+2}$ | $0.13/3$ |
| B4.3 | $1.095127$–$1.095219$ | $6.42$ | $2.1_{-0.9}^{+1.7}$ | $53_{-28}^{+28}$ | $1.2_{-0.7}^{+0.7}$ | $0.11/3$ |
| B4.4 | $1.095219$–$1.095405$ | $12.87$ | $1.6_{-0.7}^{+0.9}$ | $115_{-53}^{+53}$ | $0.7_{-0.3}^{+0.3}$ | $0.34/3$ |
| B4.5 | $1.095405$–$1.095775$ | $25.78$ | $1.8_{-0.9}^{+1.7}$ | $29_{-16}^{+15}$ | $0.3_{-0.2}^{+0.2}$ | $1.42/3$ |
| B4.6 | $1.095775$–$1.096516$ | $51.65$ | $\lt 4.1$ | $\lt 11$ | $\lt 0.2$ | $0.57/3$ |
| B5.1 | $1.246238$–$1.246284$ | $3.18$ | $1.9_{-0.5}^{+0.7}$ | $184_{-66}^{+65}$ | $3_{-1}^{+1}$ | $0.28/3$ |
| B5.2 | $1.246273$–$1.246319$ | $3.17$ | $2.2_{-0.7}^{+0.9}$ | $109_{-41}^{+40}$ | $5_{-1}^{+1}$ | $0.53/3$ |
| B5.3 | $1.246319$–$1.246412$ | $6.36$ | $1.8_{-0.5}^{+0.6}$ | $170_{-58}^{+58}$ | $1.7_{-0.5}^{+0.7}$ | $0.37/3$ |
| B5.4 | $1.246412$–$1.246597$ | $12.80$ | $1.9_{-0.9}^{+1.7}$ | $49_{-22}^{+22}$ | $0.8_{-0.3}^{+1.3}$ | $1.36/3$ |
| B5.5 | $1.246597$–$1.246967$ | $25.74$ | $1.5_{-0.7}^{+0.9}$ | $63_{-31}^{+30}$ | $0.3_{-0.1}^{+0.1}$ | $1.27/3$ |
| B6.1 | $1.399918$–$1.399965$ | $3.20$ | $2.3_{-0.8}^{+1.2}$ | $103_{-41}^{+41}$ | $3_{-1}^{+1}$ | $0.56/3$ |
| B6.2 | $1.399965$–$1.400011$ | $3.20$ | $1.2_{-0.6}^{+1.2}$ | $875_{-403}^{+404}$ | $2.9_{-0.9}^{+1.9}$ | $1.83/3$ |
| B6.3 | $1.400011$–$1.400104$ | $6.39$ | $2.3_{-0.9}^{+1.7}$ | $40_{-20}^{+20}$ | $1.2_{-0.6}^{+1.7}$ | $0.58/3$ |
| B6.4 | $1.400104$–$1.400289$ | $12.83$ | $1.6_{-0.9}^{+1.1}$ | $85_{-40}^{+40}$ | $0.6_{-0.3}^{+1.3}$ | $0.44/3$ |
| B6.5 | $1.400289$–$1.400659$ | $25.75$ | $1.6_{-0.7}^{+1.0}$ | $44_{-23}^{+23}$ | $0.3_{-0.2}^{+0.2}$ | $1.01/3$ |
| B6.6 | $1.400659$–$1.401400$ | $51.57$ | $\lt 3$ | $448_{-276}^{+277}$ | $0.2_{-0.1}^{+1.0}$ | $1.41/3$ |
| B7.1 | $1.550995$–$1.551041$ | $3.18$ | $2.9_{-1.0}^{+2.0}$ | $34_{-14}^{+14}$ | $3_{-1}^{+1}$ | $0.38/3$ |
| B7.2 | $1.551041$–$1.551087$ | $3.18$ | $2.0_{-0.7}^{+0.9}$ | $115_{-45}^{+45}$ | $2.1_{-0.9}^{+0.9}$ | $0.36/3$ |
| B7.3 | $1.551087$–$1.551180$ | $6.39$ | $1.9_{-0.7}^{+1.0}$ | $80_{-37}^{+37}$ | $1.0_{-0.5}^{+1.5}$ | $0.64/3$ |
| B7.4 | $1.551180$–$1.551365$ | $12.79$ | $1.7_{-0.6}^{+0.7}$ | $75_{-27}^{+27}$ | $0.8_{-0.3}^{+0.2}$ | $0.49/3$ |
| B7.5 | $1.551365$–$1.551736$ | $25.70$ | $1.3_{-0.9}^{+2.3}$ | $68_{-46}^{+45}$ | $0.2_{-0.1}^{+0.5}$ | $1.07/3$ |
| B7.6 | $1.551736$–$1.552476$ | $51.38$ | $\lt 0.8$ | — | — | — |
| B8.1 | $1.700995$–$1.701041$ | $3.19$ | $1.9_{-0.6}^{+0.9}$ | $131_{-56}^{+56}$ | $2_{-1}^{+8}$ | $2.49/3$ |
| B8.2 | $1.701041$–$1.701087$ | $3.19$ | $1.8_{-0.6}^{+0.7}$ | $196_{-80}^{+79}$ | $2.1_{-0.9}^{+1.0}$ | $0.96/3$ |
| B8.3 | $1.701087$–$1.701180$ | $6.39$ | $2.2_{-0.7}^{+1.0}$ | $70_{-23}^{+23}$ | $1.9_{-0.6}^{+1.7}$ | $0.43/3$ |
| B8.4 | $1.701180$–$1.701365$ | $12.83$ | $1.2_{-0.5}^{+0.6}$ | $420_{-171}^{+171}$ | $0.8_{-0.4}^{+0.5}$ | $1.38/3$ |
| B8.5 | $1.701365$–$1.701736$ | $25.70$ | $1.0_{-1.0}^{+1.0}$ | $292_{-146}^{+146}$ | $0.3_{-0.2}^{+0.8}$ | $2.33/3$ |
| B8.6 | $1.701736$–$1.702476$ | $51.50$ | $\lt 3.5$ | $40_{-28}^{+27}$ | $0.8_{-0.1}^{+0.1}$ | $0.98/3$ |
| B9.1 | $1.887604$–$1.887650$ | $3.18$ | $1.6_{-0.5}^{+0.6}$ | $330_{-117}^{+117}$ | $2_{-1}^{+7}$ | $0.66/3$ |
| B9.2 | $1.887650$–$1.887696$ | $3.17$ | $1.9_{-0.5}^{+0.6}$ | $207_{-61}^{+61}$ | $3.0_{-1}^{+0.9}$ | $0.51/3$ |
| B9.3 | $1.887696$–$1.887789$ | $6.35$ | $2.3_{-0.8}^{+1.2}$ | $52_{-18}^{+17}$ | $1.5_{-0.5}^{+1.7}$ | $1.15/3$ |
| B9.4 | $1.887789$–$1.887974$ | $12.80$ | $1.4_{-0.4}^{+0.7}$ | $182_{-62}^{+62}$ | $0.8_{-0.3}^{+0.2}$ | $2.02/3$ |
| B9.5 | $1.887974$–$1.888344$ | $25.69$ | $1.4_{-0.6}^{+0.8}$ | $108_{-44}^{+44}$ | $0.4_{-0.2}^{+0.2}$ | $0.42/3$ |
| B9.6 | $1.888344$–$1.889085$ | $51.42$ | $1.2_{-1.2}^{+1.1}$ | $58_{-36}^{+36}$ | $0.11_{-0.07}^{+0.11}$ | $0.08/3$ |
| B10.1 | $2.035509$–$2.035555$ | $3.18$ | $1.8_{-0.6}^{+0.8}$ | $241_{-89}^{+89}$ | $3_{-1}^{+1}$ | $0.51/3$ |
| B10.2 | $2.035555$–$2.035601$ | $3.17$ | $2.0_{-0.7}^{+1.3}$ | $133_{-53}^{+53}$ | $2.2_{-0.9}^{+0.9}$ | $2.72/3$ |
| B10.3 | $2.035601$–$2.035694$ | $6.38$ | $1.9_{-0.7}^{+0.8}$ | $96_{-38}^{+38}$ | $1.2_{-0.4}^{+0.5}$ | $1.19/3$ |
| B10.4 | $2.035694$–$2.035879$ | $12.84$ | $1.6_{-0.7}^{+0.9}$ | $59_{-31}^{+31}$ | $0.4_{-0.2}^{+0.2}$ | $1.44/3$ |
| B10.5 | $2.035879$–$2.036250$ | $25.72$ | $\lt 2.9$ | $66_{-32}^{+32}$ | $0.3_{-0.1}^{+0.1}$ | $1.81/3$ |
| B10.6 | $2.036250$–$2.036990$ | $51.46$ | $\lt 2$ | $145_{-87}^{+87}$ | $0.21_{-0.09}^{+0.21}$ | $0.69/3$ |
| B11.1 | $2.183449$–$2.183495$ | $3.21$ | $2.0_{-0.5}^{+0.7}$ | $164_{-64}^{+64}$ | $3_{-1}^{+1}$ | $1.61/3$ |
| B11.2 | $2.183495$–$2.183541$ | $3.18$ | $2.6_{-2.6}^{+3.7}$ | $34_{-20}^{+19}$ | $3_{-1}^{+1}$ | $1.76/3$ |
| B11.3 | $2.183541$–$2.183634$ | $6.38$ | $1.9_{-0.7}^{+1.0}$ | $77_{-37}^{+36}$ | $1.1_{-0.5}^{+1.5}$ | $0.43/3$ |
| B11.4 | $2.183634$–$2.183819$ | $12.83$ | $1.8_{-0.8}^{+1.3}$ | $62_{-27}^{+27}$ | $0.6_{-0.3}^{+0.3}$ | $0.77/3$ |
| B11.5 | $2.183819$–$2.184189$ | $25.71$ | $\lt 2.5$ | $98_{-48}^{+48}$ | $0.3_{-0.2}^{+0.2}$ | $0.62/3$ |
| B11.6 | $2.184189$–$2.184930$ | $51.51$ | $\lt 1.8$ | $1653_{-1306}^{+1311}$ | $0.22_{-0.10}^{+0.22}$ | $0.29/3$ |
| B12.1 | $2.334872$–$2.334918$ | $3.19$ | $2.8_{-2.8}^{+9.3}$ | $22_{-15}^{+13}$ | $10_{-9}^{+7}$ | $0.97/3$ |
| B12.2 | $2.334918$–$2.334965$ | $3.19$ | $2.0_{-0.9}^{+1.5}$ | $158_{-63}^{+62}$ | $4_{-2}^{+1}$ | $2.22/3$ |
| B12.3 | $2.334965$–$2.335057$ | $6.37$ | $1.8_{-0.6}^{+0.7}$ | $167_{-58}^{+58}$ | $2.0_{-0.6}^{+0.7}$ | $1.64/3$ |
| B12.4 | $2.335057$–$2.335243$ | $12.83$ | $1.7_{-0.7}^{+1.0}$ | $95_{-39}^{+39}$ | $0.7_{-0.3}^{+0.3}$ | $0.68/3$ |
| B12.5 | $2.335243$–$2.335613$ | $25.70$ | $1.9_{-0.9}^{+1.8}$ | $22_{-11}^{+11}$ | $0.3_{-0.2}^{+0.2}$ | $0.51/3$ |
| B12.6 | $2.335613$–$2.336354$ | $51.46$ | $\lt 3.9$ | $46_{-41}^{+41}$ | $0.10_{-0.09}^{+0.1}$ | $1.18/3$ |
