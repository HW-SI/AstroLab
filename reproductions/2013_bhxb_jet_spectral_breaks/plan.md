# Reproduction Plan — Russell et al. (2013)

- **Paper**: David M. Russell, S. Markoff, P. Casella, A. G. Cantrell, et al. (2013), *"Jet spectral breaks in black hole X-ray binaries"*, *MNRAS* **429**, 815 (`arXiv:1211.1655`, DOI: `10.1093/mnras/sts377`)
- **Slug**: `2013_bhxb_jet_spectral_breaks`
- **Target Status / Evidence Level**: `partial / L4`
- **Method Playbook Target**: Merge into living playbook `methods/self_absorbed_jet_lag_inversion.md` (`Relativistic Jets & Radiation`)

## 1. Scientific Scope & Goals

This reproduction independently implements and audits the complete multi-wavelength spectral-break and compact-jet scaling workflow of Russell et al. (2013):

1. **Multi-wavelength broken power-law SED analysis & disc subtraction (Figs. 1–2, §2)**:
   - Re-fit radio (optically thick) and IR/optical (optically thin) power-law branches from the vectorized radio-to-optical SEDs of the eight Fig. 1 BHXBs (`GRO J0422+32`, `A0620-00`, `XTE J1118+480`, `GS 1354-64`, `4U 1543-47`, `XTE J1550-564`, `V4641 Sgr`, `V404 Cyg`) using exact weighted/unweighted log–log regression, extreme-envelope & Gaussian break-intersection error propagation (including shared H-band joint covariance on V404 Cyg), GRO J0422+32 quiescence full-envelope bounds ($\alpha_{\rm thin} \in [-1.0, -0.4]$), radio–mid-IR single power-law fitting on A0620–00 quiescence (retaining the Table 2 / Maitra et al. 2011 break range), and direct broken power-law fitting on V404 Cyg MJD 47728–9.
   - Reproduce the 4U 1543–47 soft-state exponential disc decay subtraction on MJD 52490 (`B, V, I, J, K` bands, Fig. 2) to verify the fractional disc contribution across wavelengths.
2. **Scale-invariant compact-jet theory & Eq. (6) audit (Eqs. 1–12, §3.2)**:
   - Derive and verify all Heinz & Sunyaev (2003) / Falcke & Biermann (1995) scaling exponents across $p \in [2, 3]$ and $\alpha_{\rm thick} \in [0, 0.5]$ (`0.53 ± 0.08`, `-0.23 ± 0.02`, `0.64 ± 0.10`, `1.29 ± 0.19`, variable radiative efficiency $\eta \propto \dot{m}^\beta \implies \beta = 11.92$, truncated $R_{\rm FAZ} \propto L_{\rm X}^{-1/3}$).
   - Explicitly audit the factor-of-two typo in printed Eq. (6) ($\nu_{\rm b} \propto M_{\rm BH}^{-(p+2)/(p+4)}$ missing the denominator factor `2` relative to Heinz & Sunyaev 2003 Eq. 14 and Russell+2013 Eq. 9), which overstates the $3\text{–}30\,M_\odot$ BH-mass scatter as $5.18\times$ (quoted `5.5×`) rather than the exact $2.15\text{–}2.28\times$ (`0.33–0.36 dex`).
3. **Global population correlations & censored rank statistics (Figs. 3–4, Eq. 13, §3.2)**:
   - Replicate all three empirical log–log regressions from Table 2 (`Eq. 13`: $0.05 \pm 0.11$; `Fig. 4a`: $0.56 \pm 0.05$; `Fig. 4b`: $0.53 \pm 0.01$ on radio-bright BHXBs) with Monte Carlo uncertainty & bootstrap propagation.
   - Extend the uncensored OLS analysis with doubly-censored Kendall $\tau_K$ rank correlations (`astrolab.censored_stats`) across the 15 BHXB epochs with measured $L_{\nu,\rm jet}$ (11 detections + 4 $\nu_{\rm b}$ upper/lower limits; excluding `gx339_10c/d` which carry lower limits on $L_{\nu,\rm jet}$).
   - Invert first-principles one-zone equipartition magnetic fields $B_{\rm eq}$ and first-acceleration-zone radii $R_{\rm FAZ}$ across the full sample using `astrolab.jet_synchrotron.equipartition_jet_base` (exact $B' \propto \nu'_{\rm b} L_{\nu,\rm b}'^{-2/(2p+13)} = \nu_{\rm b} L_{\nu,\rm b}^{-1/9}$ at $p = 2.5$).
4. **X-ray jet extrapolation & high-energy cooling-break inversion (Fig. 5, §3.2.5)**:
   - Compare exact analytical $2\text{–}10\,\mathrm{keV}$ synchrotron band integrals against a $5\times$ bolometric-midpoint convention consistent with Fig. 5 (`~5.53×` higher across all sources) and against the undisclosed $L_{\rm Edd} = 1.38 \times 10^{38} (M_{\rm BH}/M_\odot)\,\mathrm{erg\,s^{-1}}$ convention in Fig. 4b.
   - Invert the model-dependent maximum allowed synchrotron cooling-break energy $E_{\rm cool}$ (assuming $\alpha_{\rm thin}=-0.8$, $\Delta\alpha = -0.5$ steepening above $\nu_{\rm cool}$) for every source where the unbroken extrapolation exceeds observed $L_{\rm X}$, distinguishing finite allowed upper bounds (GRO J0422, J1118, 4U 1543), no-solution cutoff regimes (A0620–00 quiescence), and unconstrained high-luminosity epochs.

Status is `partial` because 11 of the 19 Table 2 epochs (`ref_id=2..9`) originate from external literature SEDs whose raw multi-band photometry is not tabulated in Russell et al. (2013). Among the 8 newly analyzed Table 2 epochs (`ref_id=1`), five jet breaks/envelopes (`groj0422_q`, `xtej1118_00`, `4u1543_02`, `xtej1550_00`, `v404_89`) and two lower limits (`gs1354_97`, `v4641_03`) are reconstructed independently from Fig. 1 SEDs (plus Fig. 2 disc subtraction for `4U 1543-47`), while `xtej1118_05` (MJD 53386, combining radio with the variable NIR component of Hynes et al. 2006) and `a0620_q` have their radio/radio–mid-IR branches re-fitted with Table 2 break constraints adopted.

## 2. Reusable Toolkit Modules

- **Reused**:
  - `astrolab.jet_synchrotron`: one-zone Rybicki & Lightman (1979) equipartition jet-base inversion (`equipartition_jet_base`), verifying Chaty et al. (2011) $B_{\rm eq} \propto \nu_{\rm b} L_{\nu,\rm b}^{-2/(2p+13)}$ and $R_{\rm FAZ} \propto \nu_{\rm b}^{-1} L_{\nu,\rm b}^{(p+6)/(2p+13)}$.
  - `astrolab.censored_stats`: doubly-censored Kendall $\tau_K$ rank-correlation tests with conditional permutation $p$-values across detections + upper/lower limits.
- **New**:
  - `astrolab.broken_powerlaw_sed`: weighted/unweighted log–log power-law fitting, exact & extreme-envelope branch intersections, sharp & smoothly curved broken power-law evaluation/fitting, soft-state exponential-decay disc subtraction, exact vs. box X-ray band extrapolation, and monotonic cooling-break frequency inversion.
  - `astrolab.scale_invariant_jet`: exact Heinz & Sunyaev (2003) / Falcke & Biermann (1995) scale-invariant compact-jet scaling exponents (with explicit Eq. 6 audit toggle), generalized variable-$\eta$ / truncated-disc / efficient-flow exponents, BH-mass scatter factor, radiative-efficiency $\beta$ inversion, Eddington luminosity conventions, and log–log scaling regression with bootstrap/residual scatter.

## 3. Data Staging & Cold-Run Separation

- Observational inputs staged in `reference/`: `table1_sources.csv`, `table2_jet_breaks.csv`, `fig1_sed_points.csv`, `fig2_4u1543_lc.csv` (read by `main.py`; declared via `cold_run_reference`).
- External verification benchmark coordinates staged in `reference/fig3_to_5_vector_points.csv` (read strictly by `verify.py` and `figures.py`, **never** read by `main.py`).

## 4. Planned Figures (4 Publication Panels)

1. `fig1_individual_seds_and_disc_subtraction.png`: Six representative BHXB radio-to-optical SEDs with our independent power-law fits & error-envelope break ranges (V404 Cyg direct break, XTE J1118+480 2000 vs. 2005 shift, 4U 1543–47, XTE J1550–564, A0620–00 quiescence, V4641 Sgr lower limit) plus the 4U 1543–47 soft-state exponential disc decay subtraction (`B, V, I, J, K`).
2. `fig2_break_frequency_vs_luminosity.png`: Global $\nu_{\rm b}$ vs. $L_{\nu,\rm jet}$ and $L_{\rm X}/L_{\rm Edd}$ (Fig. 3), comparing OLS (`0.05 ± 0.11`), censored Kendall $\tau_K$, theoretical HS03 bands, and exact (`2.28×`) vs. printed Eq. (6) (`5.18×`) BH-mass scatter.
3. `fig3_luminosity_correlations_and_equipartition.png`: $L_{\nu,\rm jet}$ vs. $L_{\rm X}/L_{\rm Edd}$ (Fig. 4a, `0.56 ± 0.05`), $\nu_{\rm b} L_{\nu,\rm jet}$ vs. $L_{\rm X}$ (Fig. 4b, radio-bright `0.53 ± 0.01` vs. radio-faint track & NS 4U 0614+09), and inverted one-zone equipartition $(B_{\rm eq}, R_{\rm FAZ})$ across the sample.
4. `fig4_xray_prediction_cooling_break_and_audit.png`: Predicted jet X-ray luminosity vs. observed $L_{\rm X}/L_{\rm Edd}$ (Fig. 5, comparing direct $2\text{–}10\,\mathrm{keV}$ vs. $5\times$ bolometric-midpoint conventions), inverted maximum cooling-break energy $E_{\rm cool}$ vs. $L_{\rm X}/L_{\rm Edd}$, and quantitative discrepancy/verification audit summary.

## 5. Verification Plan (`verify.py`, 10 Independent Checks)

- **V01**: Exact Heinz & Sunyaev (2003) exponent algebra (Eqs. 5–12), Eq. (6) factor-of-2 discrepancy (`2.28×` vs. `5.18×`), and variable-$\eta$ inversion ($\beta = 11.92$, $L_\nu \propto L_{\rm X}^{6.67}$).
- **V02**: First-principles `equipartition_jet_base` scaling verification ($B' \propto \nu'_{\rm b} L_{\nu,\rm b}'^{-2/(2p+13)} = \nu_{\rm b} L_{\nu,\rm b}^{-1/9}$ at $p=2.5$) and physical $B_{\rm eq}, R_{\rm FAZ}$ bounds across the sample.
- **V03**: Analytical broken power-law intersection, smooth-vs-sharp break recovery, and exact error-envelope closure.
- **V04**: Independent multi-wavelength SED fits on Fig. 1 BHXBs vs. Table 2 published slopes and $\log\nu_{\rm b}$.
- **V05**: 4U 1543–47 soft-state exponential disc decay subtraction vs. §2.5 fractional disc contributions (`B, V, I, J, K`).
- **V06**: All three empirical log–log regressions (Eq. 13, Fig. 4a, Fig. 4b) independently recomputed from Table 2 vs. published slopes and uncertainties.
- **V07**: Doubly-censored Kendall $\tau_K$ rank correlations across all 15 epochs (11 distinct BHXBs) with measured $L_{\nu,\rm jet}$ (detections + limits), confirming no global $\nu_{\rm b}$ correlation and strong $L_{\nu,\rm jet}$–$L_{\rm X}$ correlation.
- **V08**: External vector benchmark audit of Fig. 4b Eddington constant ($1.38\times 10^{38}\,\mathrm{erg\,s^{-1}\,M_\odot^{-1}}$) and GRO J0422+32 prose-vs-table mismatch (`1.68×`).
- **V09**: Fig. 5 direct $2\text{–}10\,\mathrm{keV}$ vs. $5\times$ bolometric-midpoint audit (`~5.53×` ratio against `fig3_to_5_vector_points.csv`) and exact monotonic synchrotron cooling-break inversion (model-dependent allowed upper bounds from UV in quiescence to X-ray near $10^{-3}\,L_{\rm Edd}$).
- **V10**: Scale convergence (`test` vs. `default` Monte Carlo / bootstrap runs) and complete schema/summary ledger audit.
