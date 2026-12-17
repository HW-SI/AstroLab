# Stage 1 Survey — Russell et al. (2013)

- **Paper**: David M. Russell, S. Markoff, P. Casella, A. G. Cantrell, R. Chatterjee, R. P. Fender, E. Gallo, P. Gandhi, J. Homan, D. Maitra, J. C. A. Miller-Jones, K. O'Brien & T. Shahbaz (2013), *"Jet spectral breaks in black hole X-ray binaries"*, *MNRAS* **429**, 815 (`arXiv:1211.1655`, DOI: `10.1093/mnras/sts377`)
- **Slug**: `2013_bhxb_jet_spectral_breaks`
- **Source Material**: `arXiv:1211.1655` LaTeX source (`nov06.tex`, 732 lines, Tables 1–2, Eqs. 1–13) + 14 `gnuplot 4.2` vector PostScript figures (`8` multi-wavelength BHXB SEDs, `4u1543-lc.ps`, and Figs. 3–5 synthesis plots `turnover-peak-sed.ps`, `turnover-Lx-sed.ps`, `Lnu-Lx.ps`, `Ljet-Lx.ps`, `Lpredict-Lx.ps`).
- **Target Scope**: `partial / L4` — full independent reconstruction of: (i) multi-wavelength broken power-law SED fitting, error-envelope break intersection, and soft-state exponential disc subtraction for the 8 newly analyzed BHXBs (Figs. 1–2); (ii) the complete 19-epoch Table 1 & 2 catalog of 12 BHXBs + 1 NSXB (4U 0614+09), all three empirical power-law regressions (Eq. 13, Fig. 4a, Fig. 4b) plus doubly-censored Kendall $\tau_K$ rank tests across detections and limits; (iii) exact Heinz & Sunyaev (2003) / Falcke & Biermann (1995) scale-invariant compact-jet scaling laws (Eqs. 1–12), BH-mass scatter, radiative-efficiency inversion, and first-principles one-zone equipartition $B_F / R_F$ inversion; and (iv) synchrotron X-ray extrapolation and high-energy cooling-break ($\nu_{\rm cool}$) inversion (Fig. 5). Status is `partial` because 7 of the 19 Table 2 epochs originate from external literature SEDs whose raw band photometry is not tabulated in Russell et al. (2013), and because the paper contains quantifiable internal convention discrepancies documented below.

---

## 1. Observational Sample & Exact Vector Data Inventory

- **Table 1 (`nov06.tex` L70–184)**: 12 black hole X-ray binaries (GRO J0422+32, A0620–00, XTE J1118+480, GS 1354–64, 4U 1543–47, XTE J1550–564, GX 339–4, XTE J1752–223, V4641 Sgr, MAXI J1836–194, Cyg X–1, V404 Cyg) and 1 comparison neutron star XB (4U 0614+09), with interstellar extinction $A_V$, distance $D$ (kpc), and compact-object mass $M_{\rm BH}$ ($M_\odot$).
- **Table 2 (`nov06.tex` L324–370)**: 19 jet-break constraints across the 13 sources (18 BHXB rows + 1 NSXB row):
  - **11 secure/constrained BHXB detections** (GRO J0422+32 quiescence [interval], A0620–00 quiescence, XTE J1118+480 2000 & 2005, 4U 1543–47, XTE J1550–564 2000, GX 339–4 1997 & 2010 WISE epochs 12–13, Cyg X–1, V404 Cyg 1989) + **1 NSXB detection** (4U 0614+09).
  - **7 upper/lower limits** (GS 1354–64 $>14.13$, XTE J1550–564 2003 $<14.39$, GX 339–4 WISE epochs 4 & 8 $<13.13$ / $>13.95$, XTE J1752–223 $<14.26$, V4641 Sgr $>14.67$, MAXI J1836–194 $<13.40$ [distance unconstrained]).
- **14 pure-vector `gnuplot 4.2` `.ps` files**:
  - **Fig. 1** (8 BHXB SEDs: `groj0422.ps`, `a0620.ps`, `xtej1118.ps`, `gs1354.ps`, `4u1543.ps`, `xtej1550.ps`, `v4641.ps`, `v404.ps`): exact deduplicated $(\log_{10}\nu, \log_{10} F_\nu)$ coordinates and vertical error bars at `< 0.001 dex` vector precision, plus author legend fit slopes.
  - **Fig. 2** (`4u1543-lc.ps`): soft-state exponential decay light curves of 4U 1543–47 used to compute fractional disc contributions (`76%, 72%, 58%, 35%, 17%` in $B, V, I, J, K$) on MJD 52490.
  - **Figs. 3–5** (`turnover-peak-sed.ps`, `turnover-Lx-sed.ps`, `Lnu-Lx.ps`, `Ljet-Lx.ps`, `Lpredict-Lx.ps`): exact plotted data coordinates, upper/lower limit arrows, and fitted/theoretical lines.

---

## 2. Independent Physics & Formula Audit (Discrepancies Surfaced)

### 2.1 Factor-of-Two Typo in Published Eq. (6) vs. Heinz & Sunyaev (2003) & Eq. (9)
From first-principles self-absorbed conical jet theory (Heinz & Sunyaev 2003, Eq. 14) with dimensionless accretion rate $\dot{m} = \dot{M}/\dot{M}_{\rm Edd}$, $B \propto M_{\rm BH}^{-1/2}\dot{m}^{1/2}$, $n_e \propto B^2 \propto M_{\rm BH}^{-1}\dot{m}$, and $R \propto M_{\rm BH}$:

$$\tau_\nu \propto \alpha_\nu R \propto n_e B^{(p+2)/2} \nu^{-(p+4)/2} R \propto M_{\rm BH}^{-(p+2)/4}\,\dot{m}^{(p+6)/4}\,\nu^{-(p+4)/2} = 1$$

$$\implies \nu_{\rm b} \propto M_{\rm BH}^{-\frac{p+2}{2(p+4)}}\;\dot{m}^{\frac{p+6}{2(p+4)}}.$$

- **Eq. (5)** ($\dot{m}$ exponent $+\frac{p+6}{2(p+4)}$): **exact**.
- **Eq. (6)** (printed as $\nu_{\rm b} \propto M_{\rm BH}^{-\frac{p+2}{p+4}}$): **missing a factor of 2 in the denominator!**
- **Eq. (7)** ($L_{\nu,\rm jet} \propto \dot{m}^{17/12 - 2\alpha_{\rm thick}/3} M_{\rm BH}^{17/12 + \alpha_{\rm thick}/3}$): **exact** HS03 Eq. (13) in $F_\nu \propto \nu^{+\alpha}$ convention.
- **Eq. (9) & Eq. (11)** ($\nu_{\rm b} \propto L_{\nu,\rm jet}^{\frac{-6}{17 + 4\alpha_{\rm thick}}\frac{p+2}{p+4}} \implies -0.23 \pm 0.02$): **exact for true HS03** (dividing $-\frac{p+2}{2(p+4)}$ by $\frac{17 + 4\alpha_{\rm thick}}{12}$ gives `-6` in the numerator!), whereas substituting printed Eq. (6) literally into Eq. (7) would give `-12` (`-0.46 ± 0.04`, $2\times$ steeper!).
- **Impact on §3.2.3 BH-mass scatter**: Evaluating the $3\text{–}30\,M_\odot$ ($10\times$) mass spread with printed Eq. (6) gives $10^{(p+2)/(p+4)} \in [4.64, 5.18]$ (paper quotes `5.5×` / `0.7 dex`), whereas the exact HS03 exponent gives **$10^{(p+2)/[2(p+4)]} \in [2.15, 2.28]$ (`0.33–0.36 dex`)**—strengthening the paper's conclusion that BH mass differences cannot account for the $>2\,\mathrm{dex}$ scatter.

### 2.2 Empirical Regressions (All Three Replicated to 0.01)
Using Table 2 verbatim (OLS on $\log_{10}$ values):
- **Eq. (13)** ($\nu_{\rm b}$ vs. $L_{\nu,\rm jet}$, 11 detected BHXBs): **`0.0549 ± 0.1137`** (paper: **`0.05 ± 0.11`**).
- **Fig. 4a** ($L_{\nu,\rm jet}$ vs. $L_{\rm X}/L_{\rm Edd}$, 15 BHXBs with $L_{\nu,\rm jet}$): **`0.5572 ± 0.0535`** (paper: **`0.56 ± 0.05`**).
- **Fig. 4b** ($\nu_{\rm b} L_{\nu,\rm jet}$ vs. $L_{\rm X}$, 6 radio-bright BHXBs): **`0.5320 ± 0.0067`** (paper: **`0.53 ± 0.01`**).

### 2.3 Undisclosed Normalization & Band-Integration Conventions in Figs. 4b & 5
1. **Eddington luminosity convention (`Ljet-Lx.ps`)**: Across all 11 plotted sources, $L_{\rm X} / [(L_{\rm X}/L_{\rm Edd}) M_{\rm BH}] = 1.380 \times 10^{38}\,\mathrm{erg\,s^{-1}\,M_\odot^{-1}}$ ($+9.8\%$ above pure-hydrogen $1.257\times 10^{38}$).
2. **GRO J0422+32 prose-vs-table mismatch**: §2.1 quotes $L_{\rm X,bol} = 2.3\times 10^{31}\,\mathrm{erg\,s^{-1}}$ for $M_{\rm BH} = 3.97\,M_\odot$ (which yields $4.20\times 10^{-8} L_{\rm Edd}$ at $1.38\times 10^{38}$), whereas Table 2 and Fig. 4b use $(7.06 \pm 2.67)\times 10^{-8} L_{\rm Edd} \leftrightarrow 3.86\times 10^{31}\,\mathrm{erg\,s^{-1}}$ ($1.68\times$ higher).
3. **Fig. 5 (`Lpredict-Lx.ps`) `5.53×` factor above direct 2–10 keV integration**: Direct integration $\int_{2}^{10\,\mathrm{keV}} L_\nu\,d\nu / L_{\rm Edd}$ for $F_\nu \propto \nu^{-0.8}$ sits a uniform **`5.53×`** (`0.743 dex`) below the plotted points in `Lpredict-Lx.ps`. Multiplying by the paper's $5\times$ bolometric conversion ($L_{\rm bol} \approx 5 L_{2\text{–}10\,\mathrm{keV}}$, §2) accounts for $5.00\times$, and using the geometric-midpoint box approximation $L_\nu(\sqrt{2\times 10}\,\mathrm{keV})\cdot\Delta\nu_{2\text{–}10}$ accounts for the remaining $1.106\times$ (`5.531×` total, matching all 11 plotted detections to `< 0.01 dex`!). Fig. 5 also plots two lower-limit sources (GS 1354–64 and V4641 Sgr).
4. **Eq. (12) indirect vs. direct HS03 RIAF slope**: Combining Eq. (4) ($p=2$) with Eq. (10) ($p\in[2,3]$) yields $0.64 \pm 0.10$, whereas substituting $L_{\rm X} \propto \dot{m}^2$ directly into HS03 Eq. (7) gives $\frac{17}{24} - \frac{\alpha_{\rm thick}}{3} \in [0.542, 0.708]$, strictly independent of $p$.

### 2.4 First-Principles Equipartition Link to `astrolab.jet_synchrotron`
`astrolab.jet_synchrotron.equipartition_jet_base` analytically yields:

$$B' \propto \nu'_{\rm b}\,(L'_{\nu,\rm b})^{-2/(2p+13)}, \qquad R' \propto (\nu'_{\rm b})^{-1}\,(L'_{\nu,\rm b})^{(p+6)/(2p+13)}.$$

At $p = 2.5$ ($\alpha_{\rm thin} = -0.75$), $-2/(2p+13) = -1/9$, reproducing Chaty et al. (2011) Eq. (1) ($B \propto \nu_{\rm b} L_{\nu,\rm jet}^{-1/9}$, cited in §3.2.3) identically from first principles.

---

## 3. Reusable Toolkit & Validation Design

- **Reused existing modules**: `astrolab.jet_synchrotron` (one-zone equipartition $B_F, R_F$ inversion across the full BHXB sample), `astrolab.censored_stats` (doubly-censored Kendall $\tau_K$ across detections + limits).
- **Two new general-purpose modules**:
  1. `astrolab/broken_powerlaw_sed.py`: weighted/unweighted log–log power-law fitting, exact + extreme-envelope break intersection, sharp & smooth broken power-law evaluation/fitting, soft-state exponential-decay disc subtraction, exact/box X-ray synchrotron extrapolation, and monotonic high-energy cooling-break ($\nu_{\rm cool}$) inversion.
  2. `astrolab/scale_invariant_jet.py`: exact Heinz & Sunyaev (2003) break-frequency and monochromatic-luminosity scaling exponents (with explicit audit toggle for Eq. 6), generalized variable-$\eta$/truncated-$R_{\rm FAZ}$/efficient-flow exponents, BH-mass scatter factor, radiative-efficiency $\beta$ inversion, Eddington luminosity conventions, and log–log scaling regression with bootstrap/residual scatter.
- **Planned 4 publication figures** (`figures.py`):
  - **Fig. 1**: Multi-wavelength radio-to-optical SEDs & broken power-law fits for representative BHXBs (V404 Cyg direct break, XTE J1118+480 2000 vs. 2005 break shift, 4U 1543–47 disc-subtracted break, XTE J1550–564, A0620–00 quiescence, V4641 Sgr lower limit) + 4U 1543–47 soft-state exponential disc subtraction panel.
  - **Fig. 2**: Global $\nu_{\rm b}$ vs. $L_{\nu,\rm jet}$ and $L_{\rm X}/L_{\rm Edd}$ (Russell+2013 Fig. 3 reproduction), comparing OLS (`0.05 ± 0.11`), censored Kendall $\tau_K$, theoretical HS03 bands, and exact (`2.28×`) vs. Eq. (6)-typo (`5.18×`) BH-mass scatter bars.
  - **Fig. 3**: Jet-break luminosity correlations $L_{\nu,\rm jet}$ vs. $L_{\rm X}/L_{\rm Edd}$ and $\nu_{\rm b} L_{\nu,\rm jet}$ vs. $L_{\rm X}$ (Fig. 4a/b), radio-bright vs. radio-faint tracks, and first-principles one-zone equipartition $(B_{\rm eq}, R_{\rm FAZ})$ across the sample.
  - **Fig. 4**: Predicted jet X-ray luminosity vs. observed $L_{\rm X}/L_{\rm Edd}$ (Fig. 5, explicitly comparing direct 2–10 keV vs. $5\times$ bolometric-midpoint conventions), inferred upper limits on synchrotron cooling break $E_{\rm cool}$ shifting from UV in quiescence to X-rays at $\sim 10^{-3}\,L_{\rm Edd}$, and verification/discrepancy summary audit.
- **Planned 10 independent verification checks (`V01–V10`)**: covering exact HS03 exponent algebra & Eq. 6 factor-of-2 audit (`V01`), first-principles $B_{\rm eq} \propto \nu_{\rm b} L_\nu^{-2/(2p+13)}$ & $R_{\rm FAZ}$ equipartition verification (`V02`), broken power-law intersection & error-envelope closure (`V03`), individual BHXB SED fits vs. Table 2 (`V04`), 4U 1543–47 exponential disc subtraction (`V05`), all 3 empirical regressions Eq. 13 / Fig. 4a / Fig. 4b (`V06`), doubly-censored Kendall $\tau_K$ rank correlation stability (`V07`), Fig. 4b Eddington normalization & GRO J0422 discrepancy audit (`V08`), Fig. 5 direct-vs-bolometric X-ray extrapolation & cooling-break $\nu_{\rm cool}$ inversion (`V09`), and bootstrap/Monte Carlo uncertainty convergence across `test` vs. `default` scales (`V10`).
