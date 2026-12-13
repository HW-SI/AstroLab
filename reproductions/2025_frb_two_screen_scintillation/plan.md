# Reproduction Plan: Nimmo, Pleunis et al. (2025) — Magnetospheric Origin of an FRB Constrained Using Two-Screen Scintillation

- **Target Paper**: Kenzie Nimmo, Ziggy Pleunis, Paz Beniamini, Pawan Kumar et al. (*Nature* 637, 48–51, 2025), `arXiv:2406.11053v1`, `DOI: 10.1038/s41586-024-08297-w`
- **Survey Reference**: `scouting/surveys/2025_frb_two_screen_scintillation.md`
- **Reproduction Folder**: `reproductions/2025_frb_two_screen_scintillation/`
- **Planned Method Card (post-review)**: `methods/two_screen_scintillation_lensing.md`

---

## 1. Scope & Scientific Decisions

This reproduction distills and independently verifies the two-screen scintillation lensing geometry, finite-source decoherence inversion, and masked spectral autocorrelation (ACF) estimation methodology of Nimmo, Pleunis et al. (2025) under AstroLab's Apache-2.0 license. No code from the author GitHub repository (`FRB20221022A_scintillation`, no explicit software license) or raw CHIME/FRB baseband HDF5 voltages (hosted externally on Zenodo) are imported or bundled.

Following Codex's deep survey and direct inspection of `main.tex` and all 8 figure PDFs, five modeling boundaries are specified transparently:

1. **Cached Preprint (`v1`) Primary Baseline + Journal Comparison**:
   - Local figures under `.cache/papers/2406.11053/src/figures/` correspond to `arXiv:2406.11053v1`: at $\nu_0 = 600\,\mathrm{MHz}$, narrow bandwidth $B_1 = 6 \pm 1\,\mathrm{kHz}$ ($\alpha_1 = 3.9 \pm 0.7$, $m_1 = 1.2 \pm 0.1$), broad bandwidth $B_2 = 124 \pm 8\,\mathrm{kHz}$ ($\alpha_2 = 3.1 \pm 0.2$, $m_2 = 0.78 \pm 0.07$), source distance $D = 65.189\,\mathrm{Mpc}$ ($z = 0.0149$), host optical diameter $h_{\max,\mathrm{disk}} = 11\,\mathrm{kpc}$, and NE2001 Galactic screen distance $g = 0.64\,\mathrm{kpc}$.
   - We compute the exact `v1` baseline ($P_{\rm v1} = 8.7825\,\mathrm{kpc^2}$, $h_{\max,\mathrm{coh}} = 13.723\,\mathrm{kpc}$, $R(11\,\mathrm{kpc}) = 29,960\,\mathrm{km}$) AND report the published *Nature* journal parameter set ($B_2 = 128 \pm 6\,\mathrm{kHz}$, $P_{\rm journal} = 9.0658\,\mathrm{kpc^2}$, $R(11\,\mathrm{kpc}) = 30,440\,\mathrm{km}$) alongside it transparently.

2. **Exact Finite-Distance Geometry vs. Endpoint Approximation**:
   - In `astrolab/scintillation.py`, we compute BOTH the exact Euclidean screen distances ($x_1 = g$, $y_1 = D - g$, $x_2 = D - h$, $y_2 = h$, $s = D - g - h$) with $L_{\rm eff}^2 = x_1 y_1 y_2 / x_2$ AND the near-endpoint reduction $g h \lesssim P = D^2 B_1 B_2 / (C_1 C_2 \nu^2)$ ($C_1 = C_2 = 1$ nominal, plus $C_i = 2$ sensitivity check).
   - For the host-screen distance bound in ED Fig. 4, we show both the unconstrained coherence curve $R(P/g)$ and the host-disk-capped physical envelope $R[\min(11\,\mathrm{kpc}, P/g)]$ with its exact break at $g_{\rm break} = P / 11\,\mathrm{kpc} = 0.7984\,\mathrm{kpc}$.

3. **Self-Consistent Forward Finite-Source & Two-Screen Statistical Modeling**:
   - To verify the paper's estimator and physical decoherence mechanism from first principles without raw telescope voltages, we implement a **seeded causal complex-Gaussian impulse-response simulator** (`scipy.fft`) that generates broadband scintillated spectra with exact exponential delay distributions ($p(t) = e^{-t/\tau}/\tau$, exact Lorentzian ACF with $\gamma = (2\pi\tau)^{-1}$, unit-mean exponential intensity statistics $m=1$).
   - We independently validate:
     1. Exact FFT masked spectral ACF (`masked_spectral_acf`) against brute-force pair enumeration on irregular masks,
     2. Multiplicative two-screen gain product ($A_{\rm tot} = A_1 + A_2 + A_1 A_2$), demonstrating why a narrow screen modulated by a broad screen ($m_2 = 0.78$) yields apparent $m_1 \simeq \sqrt{1 + m_2^2} = 1.268 > 1$ without ever clipping $m > 1$,
     3. Explicit incoherent multi-patch 2D/1D Gaussian source averaging reproducing $m = [1 + 4(R/\chi)^2]^{-d_\perp/4}$ directly from simulated spectra,
     4. Masked vs. unmasked multi-subband Lorentzian ACF fitting and power-law recovery ($\Delta\nu_{\rm dc} \propto \nu^\alpha$) across seeded Monte Carlo ensembles (mirroring the journal's ED Fig. 3 control).

4. **Honest Handling of Paper Caveats & Omissions**:
   - Explicitly document in `meta.yaml` `caveats:` and diagnostics: (i) v1 Eq. 2 prints $(\bar S - \bar S_{\rm noise}^2)^2$ instead of $(\bar S - \bar S_{\rm off})^2$; (ii) Eq. 12 prints $R_F = ch/\nu$ (missing square); (iii) L170 quotes $r_{\rm em} \lesssim 3\times 10^6\,\mathrm{km}$ ($4\times$ the direct $R^2/(2c\Delta t) = 7.51\times 10^5\,\mathrm{km}$ at $R=3\times 10^4\,\mathrm{km}, \Delta t = 2\,\mathrm{ms}$); (iv) both fitted $m(\nu)$ curves yield high reduced $\chi^2$ ($117$ vs $67$) on the actual data and the local slope $4 - p(1 - m^2)$ at $m = 0.78$ is $3.61$ (source) vs $2.83$ (two-screen); (v) unresolved Case (b)/(c) distances depend sensitively on the unstated $m_{\min}$ threshold ($0.996$ vs $0.999$).

5. **Honest Status & Evidence Level**:
   - Because raw CHIME/FRB baseband voltages and RFI masks are external (not bundled), this reproduction is labeled `status: "partial"` and targets **`evidence_level: "L4"`** (exact analytic limits, Fourier/Parseval identities, direct pair-enumeration ACF equivalence, finite-source quadrature & MC decoherence closure, vector-extracted Fig. 3 / ED Fig. 4 envelope comparison, and ensemble convergence).

---

## 2. Computational Unit Inventory

Inspected existing `astrolab/` (`cr_*`, `leptonic_radiation`, `transport_1d`, `_io`), `methods/INDEX.md`, and installed `scipy.fft`, `scipy.optimize.least_squares`, `scipy.integrate.quad`, `scipy.signal.correlate`, `astropy.constants`.

| Computational Unit | Class | Target Module / API | Cost at Paper Scale |
|---|---|---|---|
| FFT masked linear spectral autocovariance (`rfft`/`irfft` with `next_fast_len(2N-1)`) | **New component** | `astrolab/scintillation.py` | $O(N \log N)$, ~56 ms for $N=524{,}288$ |
| Ordered Lorentzian mixture evaluation & delay $\leftrightarrow$ bandwidth conversions ($\tau = C_1/(2\pi B)$) | **New component** | `astrolab/scintillation.py` | $O(N_{\rm lag})$, $< 1\,\mathrm{ms}$ |
| Two-screen Euclidean & endpoint geometry ($l_c, l_{\rm cone}, P, L_{\rm eff}$, Eq. 24 partial resolution, 1D sheet orientation) | **New component** | `astrolab/scintillation.py` | $O(N_{\rm grid})$, $< 1\,\mathrm{ms}$ |
| Thin-screen aperture & coherence scale ($L_2, \chi_2, \theta_{\rm lens}$), forward/inverse finite-source modulation ($d_\perp = 1, 2$), resolved bandwidth $\nu_{\rm scint}$ & top-hat channel attenuation | **New component** | `astrolab/scintillation.py` | $O(N_{\rm grid})$, $< 1\,\mathrm{ms}$ |
| Causal exponential-delay complex-Gaussian scintillated spectrum generator & incoherent multi-patch finite-source averager | **New component** | `astrolab/scintillation.py` | $O(N \log N)$ per trial (~15 ms at $N=65{,}536$) |
| Fast real FFTs, bounded nonlinear least squares, quadrature, SeedSequence/PCG64 | **Reuse (upstream)** | `scipy.fft`, `scipy.optimize`, `scipy.integrate`, `numpy.random` | Vectorized C/Fortran |
| CLI `--scale` / `--out` output protection | **Reuse (`astrolab`)** | `astrolab._io` | Negligible |
| FRB 20221022A v1 & journal parameter sets, shock-maser/pulsar guides, multi-subband Lorentzian fitting pipeline, synthetic two-screen + ripple ensemble, output serialization | **Paper-specific** | `reproductions/2025_frb_two_screen_scintillation/main.py` | ~8–15 s (`default`), < 3 s (`test`) |

---

## 3. Target New Component: `astrolab/scintillation.py`

All public functions use **strict SI units** (`Hz`, `m`, `s`, `rad`) with exported conversion constants (`C_SI`, `KM_TO_M`, `PC_TO_M`, `KPC_TO_M`, `MPC_TO_M`, `KHZ_TO_HZ`, `MHZ_TO_HZ`), validate physical boundaries explicitly, and contain zero FRB 20221022A-specific parameters:

- `delay_from_bandwidth(bandwidth_hz, c1=1.0)` & `bandwidth_from_delay(delay_s, c1=1.0)`
- `masked_spectral_acf(spectrum, df_hz, mask=None, off_mean=0.0, max_lag_bins=None, include_zero_lag=False)` -> dict `{lags_hz, acf, pair_counts, valid, signal_mean}`
- `lorentzian_mixture(lags_hz, hwhms_hz, modulations, offset=0.0)` -> $\sum_j m_j^2 / [1 + (u/\gamma_j)^2] + c_0$
- `two_screen_geometry(distance_m, d_earth_s1_m, d_s2_source_m, nu_hz, bw1_hz, bw2_hz, c1=1.0, c2=1.0)` -> dict with `tau1_s, tau2_s, l_c_m, l_cone_m, product_ceiling_m2, l_eff_sq_m2, resolution_ratio, two_screen_modulation`
- `screen_resolution_scale(d_s2_source_m, nu_hz, bw2_hz, c2=1.0)` -> dict with `aperture_m, coherence_scale_m, theta_lens_rad`
- `finite_source_modulation(source_size_m, coherence_scale_m, ndim=2)` -> $[1 + 4(R/\chi)^2]^{-d_\perp/4}$
- `invert_source_size_from_modulation(modulation, coherence_scale_m, ndim=2)` -> $\frac{\chi}{2}\sqrt{m^{-4/d_\perp} - 1}$ (rejects $m \le 0$ or $m > 1$)
- `resolved_scintillation_bandwidth(intrinsic_bw_hz, sigma_res)` -> $B_0 \sqrt{1 + 4\sigma_1^2}$ and `channel_averaging_attenuation(channel_width_hz, hwhm_hz)` -> $2\arctan(q)/q - \ln(1+q^2)/q^2$
- `simulate_scintillated_spectrum(n_channels, df_hz, hwhm_hz, rng, n_patches=1, patch_weights=None)` -> unit-mean synthetic scintillated intensity spectrum with exact Lorentzian ACF (`HWHM = hwhm_hz`) and optional incoherent multi-patch decoherence.

---

## 4. Scales & Target Outputs

`SCALES` in `reproductions/2025_frb_two_screen_scintillation/main.py` (identical code path across all scales):

| Scale | `n_grid` (geometry) | `n_chan_sub` (per subband, $\delta\nu = 762.94\,\mathrm{Hz}$) | `n_trials` (synthetic ensemble) | `n_mc_decoh` (2D/1D source decoherence draws) | Target Wall Time |
|---|---|---|---|---|---|
| `test` | `256` | `8192` ($6.25\,\mathrm{MHz}$/subband) | `4` | `400` | **< 4 s** cold CPU |
| `default` | `1024` | `16384` ($12.5\,\mathrm{MHz}$/subband) | `24` | `2000` | **< 15 s** CPU |
| `paper` | `4096` | `32768` ($25.0\,\mathrm{MHz}$/subband) | `80` | `5000` | **< 60 s** CPU |

Target outputs declared in `meta.yaml`:
1. **`outputs/fig3_emission_size.png`** — **Figure 3**: Lateral emission size $R_{\rm em}$ (km) vs. $h = d_{\rm host}$ (kpc) showing v1 central line + $1\sigma/3\sigma$ propagated envelopes, journal parameter check, $11\,\mathrm{kpc}$ host diameter & $13.7\,\mathrm{kpc}$ two-screen bound, hatched exclusion zone, Margalit et al. (2020) shock band, and pulsar guides (23.5s pulsar, Crab, Vela), compared against vector-extracted paper curve in `reference/`.
2. **`outputs/figED4_galactic_lens.png`** — **Extended Data Figure 4**: Lateral emission size $R_{\rm em}$ vs. Galactic screen distance $g = d_{\rm MW}$ (`0.01–5 kpc`), showing both unconstrained $R(P/g)$ and host-clipped $R[\min(11\,\mathrm{kpc}, P/g)]$ with exact break at $g = 0.7984\,\mathrm{kpc}$, NE2001 ($0.64\,\mathrm{kpc}$), hatched host-exceeding zone, and Margalit et al. (2020) shock band.
3. **`outputs/fig2_scintillation_acf_scaling.png`** — **Figures 1 & 2 Synthetic Estimator & Frequency-Scaling Reproduction**: (a) Full-band synthetic two-screen + ripple masked ACF with Triple-Lorentzian fit & residuals showing $m_1 > 1$ multiplicative cross-term; (b–c) 8-subband recovered $\Delta\nu_{s1}(\nu)$ & $\Delta\nu_{s2}(\nu)$ with $\nu^\alpha$ fits vs analytic partial-resolution slopes (`3.61` source vs `2.83` screen); (d) modulation index $m_2(\nu)$ comparing Eq. 22 (emission region resolving) vs Eq. 24 (two screens resolving) and synthetic recovery.
4. **`outputs/fig_diagnostics.png`** — **4-Panel Diagnostic Supplement**: (a) 2D vs 1D Gaussian finite-source Monte Carlo decoherence vs exact $[1 + 4(R/\chi)^2]^{-d_\perp/4}$; (b) Case (b)/(c) $m_{\min}$ threshold sensitivity & 1D anisotropic sheet orientation angle $\psi$ evasion bound; (c) finite-channel top-hat averaging attenuation $2\arctan(q)/q - \ln(1+q^2)/q^2$; (d) masked vs unmasked synthetic ensemble recovery histogram of $\Delta\nu_{\rm dc}(600\,\mathrm{MHz})$ and $\alpha$ (cf. Journal ED Fig. 3).
5. **`outputs/results.npz`**, **`outputs/summary.json`**, **`outputs/verification.json`**.

---

## 5. Independent Verification (`verify.py`)

`verify.py` accepts `--out DIR`, runs on CPU in $< 20\,\mathrm{s}$, writes `outputs/verification.json`, and asserts 9 independent checks:

1. **Exact masked ACF vs. brute-force pair enumeration**: Check hand-calculated irregular-mask test $S=(1,3,9,2), w=(1,1,0,1) \implies N_k=(3,1,1,1), A=(1/6,-1/4,0,0)$ to $< 10^{-12}$, additive background & multiplicative gain invariance, all-masked lag `NaN` handling, and non-periodic wrap absence.
2. **Fourier / Parseval & causal Lorentzian transform**: Verify discrete Parseval identity to $< 10^{-12}$, causal exponential delay $p(t) = e^{-t/\tau}/\tau$ Fourier transform matches $[1 + (2\pi\tau u)^2]^{-1}$ to $< 10^{-6}$ (half power at $u = (2\pi\tau)^{-1}$, $1/5$ at $2u$), and top-hat channel attenuation matches independent 2D numerical quadrature to $< 10^{-5}$.
3. **Strong point-source exponential statistics & multiplicative two-screen cross-term**: Verify single-screen synthetic draws match $\langle I\rangle = 1$, $\langle I^2\rangle = 2$, $\Pr(I>1) = e^{-1}$, $m = 1$ within $5\sigma$, $J$-patch equal average gives $m = J^{-1/2}$, and independent two-gain product satisfies $A_{\rm tot} = A_1 + A_2 + A_1 A_2$ and $m_{\rm narrow,app} = \sqrt{1 + m_2^2} = 1.2682$ at $m_2 = 0.78$.
4. **Finite-source Gaussian decoherence quadrature & MC closure**: Verify analytic $m = [1 + 4(R/\chi)^2]^{-d_\perp/4}$ against independent 2D/1D numerical quadrature of $\iint p(\mathbf{r})p(\mathbf{r}')e^{-|\mathbf{r}-\mathbf{r}'|^2/\chi^2}\,d\mathbf{r}\,d\mathbf{r}'$ to $< 10^{-5}$ for both $d_\perp = 2$ and $d_\perp = 1$, and against stored synthetic MC decoherence curves within statistical error.
5. **Two-screen geometric closure & exact finite-distance symmetry**: Verify $P_{\rm v1} = 8.782518\,\mathrm{kpc^2}$, $P_{\rm journal} = 9.065826\,\mathrm{kpc^2}$, exact identity $L_{\rm eff}(g,h) L_{\rm eff}(h,g) = g h$, exact $l_{\rm cone}^2/l_c^2 = L_{\rm eff}^2/P$ from independent SI/pc calculations, $4\times$ scaling for $C_i=2$, and 1D sheet $\psi=0, \pi/2$ limits.
6. **Frequency scaling & local logarithmic slopes**: Verify doubling $\nu$ scales $B_0$ by $16\times$, halves $R/\chi_2$, and divides $L_2/\chi_1$ by $8$; verify finite-difference local slopes of Eq. 25–27 match exact $4 - p(1-m^2)$ (`3.6084` source, `2.8252` screen at $m=0.78$) to $< 10^{-4}$ and recover asymptotes $4, 3, 1$.
7. **Emission-size, shock-crossing & vector PDF curve benchmarks**: Verify $R(11\,\mathrm{kpc}) = 29,960.45\,\mathrm{km}$ (v1), $30,439.85\,\mathrm{km}$ (journal), ED Fig. 4 break at $g = 0.79841\,\mathrm{kpc}$, $R=1000\,\mathrm{km} \Leftrightarrow h = 12.25\,\mathrm{pc}$, shock lower crossing $h = 148.28\,\mathrm{kpc}$ ($g \le 59.2\,\mathrm{pc}$), exact angle-delay $r_{\rm em}[1 - \cos(1/\Gamma)]/c \to R^2/(2c\Delta t)$, and agreement with vector-extracted `reference/fig3_paper_curves.csv` and `reference/figED4_paper_curves.csv`.
8. **Synthetic masked-ACF estimator recovery & bias audit**: Verify seeded masked multi-subband ensemble recovers input $\Delta\nu_{\rm dc}(600\,\mathrm{MHz}) = 124\,\mathrm{kHz}$ and input $\alpha = 4.0$ within expected finite-scintle precision without systematic bias, and verify fixed-period ripple does not drift with $\nu^4$.
9. **Scale convergence (`test` vs. stored `default`)**: Verify analytic envelopes agree to $< 10^{-12}$ and synthetic ensemble medians converge cleanly with zero NaN/negative violations.

---

## 6. Target Method Card (Post-Review)

After Codex's independent `read-only` review and resolution of all findings, create:
- **`methods/two_screen_scintillation_lensing.md`** — *Two-Screen Scintillation Lensing, Finite-Source Decoherence & Masked Spectral Autocorrelation* (indexed in `methods/INDEX.md`, linked to `astrolab.scintillation`).


## Post-Audit Implementation Sync (`job_4df5545fed`)

Following the independent `read-only` Codex audit (15 findings: 4 High, 7 Medium, 4 Low), all 15 items were resolved before publishing:

- **High #1–#2 (2-screen ACF & identifiability)**: Replaced the unidentifiable 3-Lorentzian 0.55 MHz fit with an identifiable 2-Lorentzian + baseline short-lag ensemble (`test`: 16, `default`: 64, `paper`: 128 trials at `24576 / 49152 / 65536` channels), achieving 0% bound hits and median recovery `3.19 / 59.8 kHz` vs. injected `3.18 / 60.3 kHz`.
- **High #3 (Mutation-proof verification)**: Rewrote `verify.py` so every stored array (`r_ed4_*`, `fb_fit`, `fb_gammas_khz`, `rec_bw_masked_khz`, `b_res_*`, `m2_*`) is independently checked; verified 7/7 Codex mutation-injected corruptions now fail.
- **High #4 (Blind fitters & NaN guards)**: Removed injected truth from initial guesses (`_data_driven_hwhm_guess` / blind fixed initial guess) and enforced strict minimum finite-lag counts raising `ValueError`.
- **Medium #5 & #11 (Component API)**: Enforced independent FFT padding + time-step resolution (`M >= max(pf * oversamp * N, ceil(20 T / tau))`) cutting endpoint aliasing to `3.1e-5`, and strictly rejected `NaN` / non-binary masks and `NaN` patch weights.
- **Medium #6–#10 & Low #12–#15**: Restored full 8-subband generation with 7-band power-law fitting (`paper` = 100 trials matching ED Fig. 3), extracted `reference/figED4_paper_curves.csv` (with explicit CC BY 4.0 attribution), added a Fig. 3 residual inset, separated host-depth vs. coherence shading and `h > D` extrapolation, and corrected `C_2` and reduced-$\chi^2$ attribution in `meta.yaml`.
