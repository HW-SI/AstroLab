# Scouting Survey — Romani & Sanchez (2016) + Roberts et al. (2014)

- **Primary Paper**: R. W. Romani & N. Sanchez (2016), *"Intra-Binary Shock Heating of Black Widow Companions"*, *ApJ* **828**, 7 (`arXiv:1606.03518`, DOI: `10.3847/0004-637X/828/1/7`)
- **Companion Framework**: M. S. E. Roberts, M. A. McLaughlin, P. A. Gentile, et al. (2014), *"Intrabinary Shock Emission from Black Widows and Redbacks"*, *AN* **335**, 313 (`arXiv:1402.5507`)
- **Slug**: `2016_spider_pulsar_intrabinary_shock`
- **Method Playbook Target**: New playbook `methods/intrabinary_shock_emission.md` (`Compact Objects & Timing`)

## 1. Core Physics & Equations Verified from Primary LaTeX Sources

1. **Thin-Shell Momentum-Balance IBS Geometry (Cantó, Raga & Wilkin 1996; Romani & Sanchez 2016 §2)**:
   - Wind momentum flux ratio $\beta = \dot M_W v_W c / \dot E$ and relative wind speed $v_{\rm Rel} = v_W / v_{\rm orb}$, with companion wind center shifted inward by $\lambda r_C(0)$ toward $L_1$ so $d = a - \lambda r_C(0)$.
   - Exact implicit momentum-balance curve $\theta_1 \cot\theta_1 = 1 + \beta(\theta \cot\theta - 1)$ with $r(\theta) = d \sin\theta_1 / \sin(\theta + \theta_1)$, alongside Romani & Sanchez's closed-form CRW96 Eq. (28) approximation $\theta_1 = [\frac{15}{2}(\sqrt{1 + \frac{4}{5}\beta(1 - \theta\cot\theta)} - 1)]^{1/2}$.
   - Orbital Coriolis sweep-back (Parkin & Pittard 2008): Archimedean spiral lag $\delta\phi_B(r) \approx r / (2\pi d v_{\rm Rel})$.
2. **Relativistic Oblique MHD Shock Jump & Synchrotron Beaming (§2–3)**:
   - Equatorial pulsar wind $f_P(r, \theta) \propto \sin^n\theta / (4\pi r^2 c)$ ($n = 0, 2, 4$; note L155 writes prefactor `3` instead of the exact unit-sphere normalization `3/2` for $\sin^2\theta$).
   - Komissarov & Lyutikov (2011) oblique transverse-field jump: $\chi(\sigma) = [1 + 2\sigma + \sqrt{16\sigma^2 + 16\sigma + 1}] / (6 + 6\sigma)$, $\tan\delta_2 = \chi(\sigma)\tan\delta_1$ (note L209 prints small-angle $\delta_2 = \tan^{-1}(\chi\delta_1)$), and $\Gamma_2 = (1 - \chi^2)^{-1/2} / \sin\delta_1$.
   - Post-shock field $B_{\rm IBS} \approx 4 B_P (2\pi / (c P))^2 R_{\rm NS}^3 / a \approx 19.5\,\mathrm{G}$ ($B_8 = 1, P_3 = 1, a_{11} = 1$), X-ray electron Lorentz factor $\gamma \approx 5\times 10^4 (E_{\rm keV}/B_{\rm IBS})^{1/2}$, cooling time $\tau \approx 30 E_{\rm keV}^{-1/2} B_{\rm IBS}^{-3/2}\,\mathrm{s}$.
   - Slow-cooling tangential acceleration (Bogovalov et al. 2012): $\Gamma_\parallel \approx 1.2 (1 + dr/r_0)$, producing double-peaked X-ray light curves centered around $\phi_B = 0$ for $\beta < 1$ (e.g., BW PSR J1959+2048) and around $\phi_B = 0.5$ for $\beta > 1$ (e.g., RB PSR J2129–0429), collapsing into an asymmetric single peak for small $v_{\rm Rel}$ (e.g., RB PSR J2215+5135 at $\phi_B \approx 0.32$).
3. **Roche-Lobe Companion Heating, Optical Asymmetry & Evaporation Budget (§4–5)**:
   - Exact 3D Roche equipotential surface with filling factor $f_1$, mass ratio $q = M_P / M_C$, mass function $f(M_P, q, i) = 4\pi^2 x^3 / (G P_B^2)$, and direct vs. prompt-IBS-mediated companion irradiation (including the $\cos\chi$ surface-normal obliquity and linear limb darkening).
   - **Verified Algebraic Audit (`ms_v1.tex` L589–594)**: Using PSR J2215+5135's $v_W = 115\,\mathrm{km\,s^{-1}}$ ($v_{\rm orb} = (1+q) v_1 \approx 411\,\mathrm{km\,s^{-1}}$) gives $\dot M = \beta \dot E / (c v_W) = 1.70\times 10^{-9}\,I_{45}\,M_\odot\,\mathrm{yr}^{-1}$ and $\tau_{\rm evap} = M_C / \dot M \approx 135\text{–}150\,\mathrm{Myr}$, whereas the printed symbolic rewrite $(\beta \dot E P_B \sin i)/(2\pi c^2 x v_{\rm Rel})$ omits $(1+q)$ in the denominator (giving $1.18\times 10^{-8}\,M_\odot\,\mathrm{yr}^{-1}$).
   - Companion magnetospheric channeling threshold: $[B_C (r_0 / r_C)^3]^2 / (8\pi) > \dot E / (4\pi a^2 c) \implies B_C > \sqrt{2 \dot E / (c a^2)} (r_0 / r_C)^3$.

## 2. Staged Observational Data (Extracted Directly from Primary EPS Vector Sources)

- `j2215_chandra_xray.csv`: 17-bin Chandra ACIS orbital X-ray light curve of PSR J2215+5135 (Gentile et al. 2014 / Romani & Sanchez 2016 Fig. 6).
- `j2215_paper_ibs_xray_model.csv`: 100-point Romani & Sanchez (2016) Fig. 6 predicted IBS tangential synchrotron curve (peak `1.000` at $\phi_B = 0.323$).
- `j1959_xmm_xray.csv`: 15-bin XMM-Newton X-ray light curve of BW PSR J1959+2048 ($\beta < 1$, Fig. 3a).
- `j2129_xmm_xray.csv`: 79-bin XMM-Newton X-ray light curve of RB PSR J2129–0429 ($\beta > 1$, Fig. 3b).
