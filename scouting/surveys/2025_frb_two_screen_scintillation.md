# Magnetospheric origin of a fast radio burst constrained using scintillation

**Deep Survey · 2025_frb_two_screen_scintillation · surveyed · 2026-12-13**

**Finding.** In the cached preprint, the two bandwidths at $600\,\mathrm{MHz}$ constrain a product of screen distances to about $8.8\,\mathrm{kpc^2}$. The broad component's modulation fixes a projected size relative to the host screen's resolution. Combining these measurements with a host-disk depth of at most $11\,\mathrm{kpc}$ gives a lateral scale of at most about $3\times10^4\,\mathrm{km}$ at the central parameters. The depth assumption matters. Both fitted modulation trends describe the data poorly. A near-unity modulation by itself gives neither a physical radius nor a unique screen location.

**Recommendation.** Start with Fig. 3 and Extended Data (ED) Fig. 4 as an analytic pair. Use Fig. 2 as the measurement target, with Fig. 1 as a calibration check. Keep the preprint and journal parameter sets separate. A synthetic spectrum can test the estimator even without the voltages. It cannot establish recovery of this burst's measured spectrum.

## 1. Citation & access

Kenzie Nimmo, Ziggy Pleunis, Paz Beniamini, Pawan Kumar, Adam E. Lanman, D. Z. Li, Robert Main, Mawson W. Sammons, Shion Andrew, Mohit Bhardwaj, Shami Chatterjee, Alice P. Curtin, Emmanuel Fonseca, B. M. Gaensler, Ronniy C. Joseph, Zarif Kader, Victoria M. Kaspi, Mattias Lazda, Calvin Leung, Kiyoshi W. Masui, Ryan Mckinven, Daniele Michilli, Ayush Pandhi, Aaron B. Pearlman, Masoud Rafiei-Ravandi, Ketan R. Sand, Kaitlyn Shin, Kendrick Smith and Ingrid H. Stairs, “Magnetospheric origin of a fast radio burst constrained using scintillation,” *Nature* **637**(8044), 48–51 (2025). [DOI 10.1038/s41586-024-08297-w](https://doi.org/10.1038/s41586-024-08297-w) · [Journal record](https://www.nature.com/articles/s41586-024-08297-w) · [Published PDF via UvA](https://pure.uva.nl/ws/files/313171709/Magnetospheric_origin_of_a_fast_radio_burst_constrained_using_scintillation.pdf) · [arXiv:2406.11053v1](https://arxiv.org/abs/2406.11053v1) (16 June 2024) · [PDF](https://arxiv.org/pdf/2406.11053v1) · [Source](https://arxiv.org/src/2406.11053v1).

**Evidence key.** L numbers, equation numbers and figure names below refer to v1, including L33, 68, 75–94 for the event, title and authors. The local PDF title page confirms v1. I inspected all eight individual figure PDFs. “Journal” denotes the published article, “companion” denotes repository evidence, “derived” denotes independent calculations or explicit reconstructions, and “proposed” denotes future work. No author code was executed and no burst data were fitted.

| Local evidence under `.cache/papers/2406.11053/` | SHA-256 |
|---|---|
| `src/main.tex` | `16924905f2357b3a2fd99e3aed2d13211d609451306541e56eb2946902f9a5df` |
| `2406.11053.pdf`, 55 pages | `d10ab5e0288a81db3ec1547c01afd83a79894e1adae609e0b4bb1ad3626ceb32` |

| Resource | Access and reproducibility boundary |
|---|---|
| [Preprint license](https://creativecommons.org/licenses/by/4.0/) | arXiv links CC BY 4.0. Keep attribution and identify adaptations. The journal version has separate publication terms. L804–806 are commented placeholders for data and code availability. |
| [K. Nimmo, Zenodo dataset, DOI 10.5281/zenodo.13954067](https://doi.org/10.5281/zenodo.13954067) | The journal's Data availability statement and ref. 75 identify beamformed CHIME/FRB baseband data here and EVN project RN002 at the JIVE archive. The Zenodo record and API were inaccessible during this check. File list, byte counts, checksums, mask membership, data license and EVN reuse terms remain unverified. No HDF5 data are present in the supplied paper directory. |
| [Author repository](https://github.com/KenzieNimmo/FRB20221022A_scintillation) | Journal Code availability points here. The inspected root lists only a title-only README, Python functions and a notebook. No explicit software license was evident. Treat it as evidence, with no assumed right to copy code into Apache-2.0 AstroLab. The preprint license cannot establish the code or dataset license. |
| [Functions](https://github.com/KenzieNimmo/FRB20221022A_scintillation/blob/HEAD/scint_funcs.py) and [reproduction notebook](https://github.com/KenzieNimmo/FRB20221022A_scintillation/blob/HEAD/FRB20221022A_scintillation_reproduce.ipynb) | Inspected default-branch Git blobs `f254e4df06dbf0643392d961b39cb76e26bd4037` and `a9652b082f6418a71cf5532acb6402caa693d670`, respectively. Below, F denotes Python lines and N denotes zero-based notebook cells, counting Markdown. Saved outputs are comparison evidence only. N3 expects `FRB20221022A_data.h5` with `onburst_data`, `offburst_data`, `freq_MHz` and `freq_channel`. N54 also reads `frb20221022a_spec_mask.npy`, absent from the GitHub root. |

**Version control for scientific inputs.** The [published article](https://pure.uva.nl/ws/files/313171709/Magnetospheric_origin_of_a_fast_radio_burst_constrained_using_scintillation.pdf) changes the analysis. Its main figures retain their sequence, but a new simulation becomes ED3 and shifts the last three ED figures by one. Use the following as two independent configurations. The first is the target for the local figure files.

| Observable | Cached v1 | Journal, Figs. 1–3 and Methods |
|---|---|---|
| Full-band narrow and broad HWHM | $3.18\pm0.04,\ 60.3\pm0.7\,\mathrm{kHz}$ (L182, 232) | Same |
| At $600\,\mathrm{MHz}$ | $6\pm1,\ 124\pm8\,\mathrm{kHz}$ (L191, 234). L150 gives $\pm7$ for the latter. | $6\pm1,\ 128\pm6\,\mathrm{kHz}$ |
| Bandwidth exponents | $3.9\pm0.7,\ 3.1\pm0.2$ (L150, 234) | $3.7,\ 3.2\pm0.3$. Narrow error is $0.7$ in Fig. 2 and $0.6$ in Methods. N43 gives $0.6963$. |
| Narrow and broad modulation | $1.2\pm0.1,\ 0.78\pm0.07$ (L152) | $1.2\pm0.1,\ 0.78\pm0.08$ |
| Reduced $\chi^2$ for screen resolution, source resolution | About $117,\ 67$ (L387) | About $139,\ 97$ |
| Product ceiling and host separation at $0.64\,\mathrm{kpc}$ | $8.8\,\mathrm{kpc^2},\ 14\,\mathrm{kpc}$ (L281–286) | $9.1\,\mathrm{kpc^2},\ 14.1\,\mathrm{kpc}$ quoted |
| Distant shock radii and required host-screen separation | $10^7$–$10^8\,\mathrm{km}$, beyond about $148\,\mathrm{kpc}$ (L170, 410) | $10^7$–$10^{11}\,\mathrm{km}$, beyond about $144\,\mathrm{kpc}$ |

## 2. Core methodological contribution

A turbulent plasma supplies an effective interferometer. Delayed paths interfere, creating spectral structure finer than the intrinsic burst envelope. A larger scattering delay gives a narrower frequency correlation. Independent emitting patches separated by more than the projected coherence scale produce different intensity patterns. Adding their intensities reduces the variance relative to the squared mean. The modulation index therefore probes angular extent even when a telescope cannot image the source (L139–144, 154–161, 347–380).

1. Resolve two **frequency** scales in the same burst. Their drift across the band helps distinguish propagation from a fixed instrumental period. The narrow component's nearly full contrast suggests the Galactic screen still receives a spatially coherent wave across its effective aperture. This bounds the apparent size of the more distant scattering image (L150–158, 239–264).
2. The broad component retains substantial contrast but has $m=0.78$. The preferred explanation assigns it to a host or local screen partially resolving the emitter. Another possibility is that one screen resolves the other. Compare both the bandwidth and modulation trends, allowing for calibration losses. Neither screen assignment follows uniquely from NE2001 (L154–155, 347, 387, 405, 409).
3. An upper bound on host depth turns the projected size into a transverse length. A relativistic shell whose visible patch covers the beaming cone needs a much larger projected area at standard distant shock radii. Magnetospheric or just-outside-light-cylinder emission fits more naturally. The independent S-shaped polarization swing supports a rotating beam. Scintillation alone identifies neither a specific coherent radiation mechanism nor a unique engine (L165–174, 410–414).

**Complement to the [method index](../../methods/INDEX.md).** Thin-disk nuclear transport and finite-age leptonic jet transport predict particle or photon distributions. Here a second moment of wave intensity constrains source structure through propagation. Useful transfers include pulsar emission sizes, compact-source scattering, masked spectral covariance and inference with an uncertain geometric scale.

## 3. Governing equations, exact parameters and evidence gaps

### 3.1 Event, frame and spectral reduction

| v1 lines | Quantity and convention |
|---|---|
| L147, 150, 266 | FRB 20221022A, discovery S/N $64.9$, J2000 $\mathrm{RA}=03^{\rm h}14^{\rm m}31^{\rm s}(22)$, $\mathrm{Dec}=+86^\circ52'19''(14)$ as printed, Galactic latitude about $24.6^\circ$. Host association probability $\gtrsim99\%$, $z=0.0149(3)$. |
| L279–281, 320 | Adopt $D=d_{\oplus\star}=65.189\,\mathrm{Mpc}$ and the paper's small-redshift geometry. It omits the usual redshift factor. [Mckinven et al., Table 1 and footnote h](https://arxiv.org/pdf/2402.09304#page=12) give $D_{\rm L}=65.2\pm1.3\,\mathrm{Mpc}$ for MCG+14-02-011, with $H_0=69.32\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$. **Derived** by distance duality, $D_{\rm A}=D_{\rm L}/(1+z)^2=63.289\,\mathrm{Mpc}$ using $65.189$. No separate $D_{\rm A}$ appears in v1. A cosmological variant needs consistent screen distances, frequencies and time dilation. |
| L147–150, 218, 838 | Observer band $400$–$800\,\mathrm{MHz}$, complex X and Y voltages, $1024$ coarse channels at $0.390625\,\mathrm{MHz}$, sample spacing $2.56\,\mu\mathrm{s}$. Coherent and incoherent dedispersion at structure-maximizing `DM_phase` value $116.8371\,\mathrm{pc\,cm^{-3}}$. Verify input dedispersion state before applying any further delay. |
| L150, 218–220 | Each hand and coarse channel gets a $512$-sample FFT. **Derived** $\delta t=1.31072\,\mathrm{ms}$, $\delta\nu=762.939453125\,\mathrm{Hz}$, $\delta t\,\delta\nu=1$. L150 describes integration over about $2\,\mathrm{ms}$, L220 selects the maximum-S/N fine time bin. These gates differ. Prefer the latter for spectral analysis. |
| L150, 220, 227, 844 | Fold the off spectrum at the coarse channel period and divide out its mean scallop. Reject off-burst RFI above S/N $3$ in both spectra. CHIME mesh–focal-line reflections over $5\,\mathrm m$ also produce a broad ripple near $30\,\mathrm{MHz}$. This is a distinct effect from FFT scalloping. |

**Derived reduction.** For coarse channel $j$, hand $p$, block $b$ and fine bin $k$, use a rectangular window unless the data require a documented alternative. Map the shifted FFT back through channel IDs and check the band direction. For total power use

$$
V_{pjbk}=\sum_{n=0}^{511}v_{pj,512b+n}\exp(-2\pi i kn/512),\qquad
I_{jbk}=\sum_{p=X,Y}\lvert V_{pjbk}\rvert^2 .
$$

The power normalization cancels only with consistent calibration. Keep gaps on the frequency grid. L220–236 specify mean subtraction, scallop division and an instrumental ACF term. No polynomial order, smoothing bandwidth or division by an independently known intrinsic broadband spectrum is specified. The journal explicitly uses the local subband mean. Test any smoother by injecting known structure across its passband, and report its effect on both fitted peaks.

### 3.2 Masked ACF and measurement model

**Eq. 2, L221–225.** Let $w_i$ be one for a valid channel and zero elsewhere, $\bar S$ the valid-channel mean over the fitted band, $x_i=w_i(S_i-\bar S)$ and $N_k=\sum_i w_iw_{i+k}$. At lag $u=k\delta\nu$, v1 prints

$$
A_{\rm print}(u)=\frac{\sum_i x_i x_{i+k}}{N_k(\bar S-\bar S_{\rm noise}^{\,2})^2}.
$$

**Companion and journal Eq. 1.** F199–237 and the journal use the dimensionally consistent signal-mean normalization

$$
A(u)=\frac{\sum_i x_i x_{i+k}}{N_k(\bar S-\bar S_{\rm off})^2},\qquad
m=\frac{\sigma_I}{\langle I\rangle}.
$$

F216–219 use just $\bar S^2$ without an off mean. Treat a zero signal mean or empty overlap as undefined and report it. Use a separately normalized off covariance for diagnostics. Receiver noise adds a zero-lag spike. Infer each component's $m$ from the square root of its extrapolated peak after separating other components. The overall rms, the raw zero lag and the peak of one fitted component differ.

**Eq. 3, L150, 182, 227–234.** Fit by least squares with positive HWHM $\gamma_j=\Delta\nu_{{\rm dc},j}$ and nonnegative peak power. Label components by increasing width.

$$
A_{\rm fit}(u)=\sum_{j=1}^{3}\frac{m_j^2}{1+(u/\gamma_j)^2},\qquad
\Delta\nu_{{\rm dc},j}(\nu)=B_j\left(\frac{\nu}{600\,\mathrm{MHz}}\right)^{\alpha_j}.
$$

- Full band, excluding zero lag, uses three Lorentzians. The $27.3\pm0.1\,\mathrm{MHz}$ term approximates a ripple near the origin. The other two give $m\simeq1.3,0.89$. The stronger low-frequency signal weights the full-band widths downward. L182 distinguishes fits over $\pm20$ and $\pm0.5\,\mathrm{MHz}$, L232 describes the wide fit and evaluates reduced $\chi^2=0.95$ only inside $\pm0.25\,\mathrm{MHz}$. L333's double Lorentzian describes the two scintillation components.
- Eight approximately equal-S/N subbands each use two Lorentzians. Fit $A\nu^\alpha$ to the HWHMs. The highest point overlaps the $390\,\mathrm{kHz}$ artefact and is excluded from all trends in L191, 234. The narrow $m$ slope in the v1 Fig. 2 legend is $(7.2\pm3.3)\times10^{-4}\,\mathrm{MHz^{-1}}$. Fit uncertainties and finite-scintle errors add in quadrature. The quoted $600\,\mathrm{MHz}$ bandwidth errors use residual scatter. L232 cites correlated ACF errors and `scintools`, without a full covariance matrix.
- L236, 838 give an independent time diagnostic. Use $163.84\,\mu\mathrm{s}$ bins with S/N above $8$, about $24\,\mathrm{kHz}$ channels to suppress the narrow component, subtract a constant ripple contribution and take the square root of fitted peak power. Mean $\bar m=0.76\pm0.06$. L838's shorthand “height” differs from L225, 236. L347's statement about a decreasing tail uses the same event macro despite the surrounding discussion of no clear evolution. The measured time series is the relevant evidence.

### 3.3 Delay, mutual coherence and screen placement

**L144, 218, 259, 425.** Use observer frequencies in Hz, delays in seconds and vacuum wavelength $\lambda=c/\nu$. Write $B_i$ for the bandwidth at the frequency of interest in the remaining equations. The order-unity conversion often called $C_1$ is written $C_{{\rm s}_i}$ per screen here. It depends on the scattering model and width convention.

$$
\tau_i=\frac{C_{{\rm s}_i}}{2\pi B_i},\qquad
\tau_i\propto\nu^{-\alpha_i},\qquad B_i\propto\nu^{\alpha_i},\qquad
C_{{\rm s}_i}\sim1\text{–}2 .
$$

The Gaussian benchmark is $\alpha=4$. For $C_{{\rm s}_i}=1$ the v1 $600\,\mathrm{MHz}$ values imply $26.526$ and $1.28351\,\mu\mathrm{s}$, inferred delays rather than measured pulse tails. Extrapolating the fitted slopes gives $43.99$ and $604.16\,\mathrm{kHz}$ at $1\,\mathrm{GHz}$ versus the NE2001 estimate of about $400\,\mathrm{kHz}$ (L234). L150 scales that estimate to $52\,\mathrm{kHz}$ at $600\,\mathrm{MHz}$. L218 instead starts at $0.46\,\mu\mathrm{s}$ at $1\,\mathrm{GHz}$, giving about $44.8\,\mathrm{kHz}$ at $600\,\mathrm{MHz}$ under fourth-power scaling. Both estimates are approximate. At $400\,\mathrm{MHz}$ the rounded v1 narrow fit gives $128.95\,\mu\mathrm{s}$, compared with $112\,\mu\mathrm{s}$ quoted in L425. Both satisfy the observational limit $550\,\mu\mathrm{s}$.

**Geometry, L239–254, 849–851.** Number screens from Earth. Let $x_i=d_{\oplus{\rm s}_i}$, $y_i=d_{{\rm s}_i\star}$, $g=x_1=d_{\rm MW}$, $h=y_2=d_{\rm host}$ and $s=d_{{\rm s}_1{\rm s}_2}$. In the Euclidean approximation $0\lt x_1\lt x_2\lt D$, $y_i=D-x_i$ and $s=D-g-h$. The labels MW and host apply to the preferred configuration. Keep angles in radians.

**Eqs. 4–6, L240–253.** For apparent angular broadening seen from Earth, the coherence length at the near screen and its illuminated cone radius are

$$
\tau_2=\frac{\theta_{2,\oplus}^2}{c}\frac{D x_2}{y_2},\qquad
l_c\simeq\frac{\lambda}{2\pi\theta_{2,\oplus}}
=\frac{\lambda}{2\pi}\sqrt{\frac{D x_2}{\tau_2 c y_2}},\qquad
l_{\rm cone}\simeq x_1\theta_{1,\oplus}
\simeq\sqrt{\frac{\tau_1 c y_1 x_1}{D}} .
$$

**Eqs. 7–8, L254–264.** Requiring $l_c\gtrsim l_{\rm cone}$ gives

$$
\tau_1\tau_2\lesssim\frac{D^2x_2}{(2\pi\nu)^2 y_1y_2x_1},\qquad
B_1 B_2\gtrsim C_{{\rm s}_1}C_{{\rm s}_2}\nu^2\frac{y_1y_2x_1}{D^2x_2}.
$$

**Eqs. 9–11, L270–286, 158–162.** With $D\simeq x_2\simeq y_1$,

$$
gh\lesssim P=\frac{D^2B_1B_2}{C_{{\rm s}_1}C_{{\rm s}_2}\nu^2},\qquad
P_{\rm v1}=8.78251849\,\mathrm{kpc^2},\qquad P_{\rm journal}=9.06582554\,\mathrm{kpc^2}.
$$

These are derived from the rounded bandwidths, setting both constants to one for the largest allowed product. Taking both to two divides the ceiling by four. NE2001's peak in $C_n^2$ suggests $g\simeq0.64\,\mathrm{kpc}$, giving $h\lesssim13.723\,\mathrm{kpc}$ in v1. At $g=0.1\,\mathrm{kpc}$ it becomes $87.83\,\mathrm{kpc}$. L162 estimates $n_e$ of order $10^3\,\mathrm{cm^{-3}}$ for that distant halo interpretation using external equations, without enough turbulence inputs here to verify it. The adopted $11\,\mathrm{kpc}$ optical diameter is a host-disk plausibility bound based on inclination and low host DM. Ionized gas can extend beyond it. Two coincident foreground stars near $0.5$ and $0.8\,\mathrm{kpc}$ are wind-screen candidates only (L411).

**Derived symmetry and limits.** Define an effective length for this inequality, keeping it distinct from an individual screen's Fresnel lever arm $x_i y_i/D$,

$$
L_{\rm eff}^2=\frac{x_1 y_1 y_2}{x_2}
=gh\,\frac{D-g}{D-h},\qquad
\frac{l_{\rm cone}^2}{l_c^2}=\frac{L_{\rm eff}^2}{P}.
$$

The endpoint approximation $L_{\rm eff}\simeq\sqrt{gh}$ is symmetric in $g,h$, and $P$ is symmetric under exchange of the bandwidth–constant pairs. The exact **printed** geometric expression is directional. Swapping $g,h$ in it changes the correction factor to its reciprocal. Do not impose exact endpoint symmetry on this finite-distance approximation or on the emission-size inversion. For example, the normalized Fresnel distance $x(D-x)/D$ is separately mirror symmetric.

**Two Galactic screens and sheets, Eq. 16–17, L319–343.** With $y_1\simeq y_2\simeq D$,

$$
\frac{x_1}{x_2}\lesssim\frac{P}{D^2}=2.06667\times10^{-9},\qquad
l_c\gtrsim l_{\rm cone}\lvert\cos\psi\rvert,\qquad
\frac{x_1}{x_2}\cos^2\psi\lesssim\frac{P}{D^2}.
$$

The first form assumes two isotropic 2D screens. Even $x_2=27\,\mathrm{kpc}$ gives $x_1\lesssim5.58\times10^{-5}\,\mathrm{pc}$, with the sightline about $64^\circ$ off the ecliptic. L331 invokes the mirror argument for two host screens, about $10^{-4}\,\mathrm{pc}$ for a $50\,\mathrm{kpc}$ example. Treat this as a reciprocal heuristic. For two projected 1D sheets the relative orientation $\psi$ matters. A distance ratio $0.1$ needs alignment within about $0.0082^\circ$ of perpendicular. The geometry can evade the isotropic bound. A good ACF fit alone does not establish isotropy. L343 also warns of contrast loss if the finer scale is spectrally unresolved. Test this at the low band edge.

### 3.4 An auxiliary host DM argument

**Eqs. 12–15, L288–304.** In the paper's Kolmogorov model $l_{\rm diff}$ corresponds to a one-radian phase difference, $L$ is the layer thickness and $l_{\max}$ its outer eddy scale. Define $\nu_{\rm GHz}=\nu/(1\,\mathrm{GHz})$ and $U_{\rm DM}=1\,\mathrm{pc\,cm^{-3}}$.

$$
B_2\sim\pi\nu\left(\frac{l_{\rm diff}}{R_F}\right)^2,\qquad
l_{\rm diff}\sim\phi^{-6/5}l_{\max}\left(\frac{L}{l_{\max}}\right)^{3/5},\qquad
\phi=\frac{2.6\times10^7}{\nu_{\rm GHz}}\frac{\mathrm{DM}_2}{U_{\rm DM}} .
$$

L293 prints $R_F=ch/\nu$, which has dimensions of area. **Reconstruction** $R_F^2=ch/\nu$ preserves the stated scaling. A Fresnel definition with $2\pi$ in the denominator also changes the coefficient. Record the convention. L303 leaves the bandwidth unit and the last distance $d$ implicit. Using Hz and $d=h$ gives the stated normalization,

$$
\frac{\mathrm{DM}_2}{U_{\rm DM}}\sim3\times10^4
\left(\frac{B_2}{1\,\mathrm{Hz}}\right)^{-5/12}
\nu_{\rm GHz}^{11/6}
\left(\frac{h}{1\,\mathrm{pc}}\right)^{5/12}
\left(\frac{l_{\max}}{L}\right)^{1/3}
\left(\frac{L}{h}\right)^{5/6}.
$$

**L305–318.** At $124\,\mathrm{kHz}$, $0.6\,\mathrm{GHz}$ and $l_{\max}/L\simeq10^{-4}$ the prefactor becomes $4.119$, rounded to $4$. The host allowance is $\mathrm{DM}_{\rm host}\lesssim14^{+23}_{-14}\,U_{\rm DM}$. Assigning its full upper end to this screen gives

$$
4\left(\frac{h}{1\,\mathrm{pc}}\right)^{5/12}
\left(\frac{L}{h}\right)^{5/6}\lesssim37,\qquad
h\lesssim210\,\mathrm{pc}\left(\frac{L}{h}\right)^{-2}.
$$

L315 puts pc on the right of a dimensionless ratio. The expression above restores dimensions. The $210\,\mathrm{pc}$ bound assumes $L/h\simeq1$. Thin layers can weaken it substantially. Keep it separate from the distance-product test.

### 3.5 Lens resolution, modulation and bandwidth evolution

**Eqs. 18–21, L349–369.** Here $\theta_{{\rm s}_2}$ switches to the source's view of the scattering image. Use a separate symbol $\theta_{2,\star}$. The source-side angle has a factor of two in the delay relation absent in Eq. 4. Keep both printed conventions until the angular width definitions are fixed.

$$
L_2=h\theta_{2,\star},\qquad
\theta_{2,\star}=\sqrt{\frac{2c\tau_2}{h}}
=\sqrt{\frac{c}{\pi B_2h}},\qquad
L_2=\sqrt{\frac{ch}{\pi B_2}} .
$$

$$
\chi_2=\frac{\lambda h}{\sqrt{2}\pi L_2}
=\frac{1}{\nu}\sqrt{\frac{chB_2}{2\pi}},\qquad
\theta_{\rm lens}\equiv\frac{\chi_2}{h}.
$$

Here $L_2$ is an effective transverse scattering aperture, distinct from thickness $L$. The resolution prefactor is model dependent. The angular resolution $\theta_{\rm lens}$ is **defined here** as seen across the source-screen separation. Apparent sky size uses $R/D_{\rm A}$. For $h=1\,\mathrm{kpc}$ in v1, $L_2=1.5410\times10^{11}\,\mathrm m$, $\chi_2=22519.32\,\mathrm{km}$ and $\theta_{\rm lens}=7.2980\times10^{-13}\,\mathrm{rad}$. These equations use $C_{{\rm s}_2}=1$. Holding the first angle relation and prefactor fixed while varying that constant gives $\chi_2\propto C_{{\rm s}_2}^{-1/2}$.

**Eqs. 22–23, L371–380.** Use $R=R_{\star\mathrm{obs}}$ for the apparent transverse emitting scale. The aliases $R_{\rm em}$ or $L_e$ here denote that same scale without an additional diameter conversion. The source brightness profile and width convention are needed for any conversion to a hard outer radius.

$$
m_2=\left[1+4(R/\chi_2)^2\right]^{-1/2},\qquad
R=\frac{\chi_2}{2}\sqrt{m_2^{-2}-1}
=\sqrt{\frac{ch B_2(\nu)}{8\pi\nu^2}(m_2^{-2}-1)} .
$$

At $m_2=0.78$, $R/\chi_2=0.40114$ and **derived** $R=9033.42\,\mathrm{km}\sqrt{h/(1\,\mathrm{kpc})}$. At $11\,\mathrm{kpc}$ this is $29960.45\,\mathrm{km}$, versus $33463.52\,\mathrm{km}$ from the two-screen constraint alone at the assumed $g$. The journal inputs give $30439.85\,\mathrm{km}$ at $11\,\mathrm{kpc}$. The nominal limit is conditional on central values, without a specified confidence level. L161's qualitative size comparison should not be read as $R\gt\chi_2$.

**Derived uncertainty.** At fixed $\nu$, independent small errors give

$$
\left(\frac{\sigma_R}{R}\right)^2\simeq
\frac14\left[\left(\frac{\sigma_h}{h}\right)^2+
\left(\frac{\sigma_B}{B_2}\right)^2\right]+
\frac{\sigma_m^2}{m_2^2(1-m_2^2)^2}.
$$

For fixed $h$ this gives $0.2314$ in v1. N62's saved plotting formula uses twice the differential error for the journal inputs, omitting the square-root factor. This does not establish the construction of v1's dashed boundaries. HWHM and amplitude are correlated. Near unity use a forward likelihood in $R$ with measurement error and nuisance terms. A lower allowed modulation $m_{\min}$ gives an upper $R$ through Eq. 23. Exactly unity maps to zero in this ideal model. Never clip $1.2$ to one to infer a size.

**Eq. 24, L381–387.** Partial mutual resolution gives a different prediction,

$$
m_2=\left[1+\left(\frac{\nu}{s}\right)^2
\frac{8hg}{B_1(\nu)B_2(\nu)}\right]^{-1/2}.
$$

Only $R^2/h$ in the source model or $gh/s^2$ in the screen model is identified by these curves with fixed bandwidth laws. Fit one amplitude per model. N40–41 fit two parameters each to seven points. The saved source-size/distance correlation is $+1.0000$. A smaller reduced $\chi^2$ in Section 1 is a relative preference. It gives no acceptable absolute fit. Morphology, preprocessing or additional effects could alter the inference. L347 quotes $m_{\rm weak}\sim0.1$–$0.3$ for weak scintillation.

**Eqs. 25–27, L389–405.** For intrinsic $\tau_{\rm scatt}\propto\nu^{-4}$,

$$
\nu_{\rm scint}=\frac{\sqrt{1+4\sigma_1^2}}{2\pi\tau_{\rm scatt}},\qquad
\begin{aligned}
\sigma_1=R/\chi_2&\propto\nu^{-1}
&\Longrightarrow\quad \nu_{\rm scint}&\propto\sqrt{A\nu^8+B\nu^6},\\
\sigma_1=L_2/\chi_1&\propto\nu^{-3}
&\Longrightarrow\quad \nu_{\rm scint}&\propto\sqrt{C\nu^8+D'\nu^2}.
\end{aligned}
$$

The coefficients absorb normalizations. The second case uses $L_2\propto\nu^{-2}$ and $\chi_1\propto\nu$. Both recover slope four when unresolved. The limiting slopes three and one require dominance of the second terms. **Derived test of the interpretation.** For $\sigma_1\propto\nu^{-p}$, the local slope is $4-p(1-m^2)$ under this same model. At $m=0.78$ it is $3.6084$ for source resolution and $2.8252$ for screen resolution. A band-fit slope of $3.1$ alone cannot select the asymptotic regime. L405's rejection of slope four uses v1 errors. Distinguish intrinsic $B_0=(2\pi\tau_{\rm scatt})^{-1}$ from the broadened $\nu_{\rm scint}=B_0/m$. Reproduce Eq. 23 with the measured width as printed, then test a self-consistent intrinsic-width model separately. Do not apply the broadening twice.

### 3.6 Physical interpretation and independent observables

**Eq. 1, L165–170.** The cached manuscript gives the last equality below. The [journal article, p. 50](https://pure.uva.nl/ws/files/313171709/Magnetospheric_origin_of_a_fast_radio_burst_constrained_using_scintillation.pdf#page=5) explicitly includes the Lorentz factor. For an ultrarelativistic shell, angular arrival-time spread across the visible cone gives the **reconstruction**

$$
R\simeq\frac{r_{\rm em}}{\Gamma},\qquad
\Delta t\simeq\frac{r_{\rm em}}{2c\Gamma^2},\qquad
r_{\rm em}\equiv d\simeq\Gamma R\simeq\frac{R^2}{2c\Delta t}.
$$

At $\Delta t=2\,\mathrm{ms}$, $R=30000\,\mathrm{km}$ gives $\Gamma\simeq25.0$ and $r_{\rm em}\simeq7.51\times10^5\,\mathrm{km}$. L170 states a looser $3\times10^6\,\mathrm{km}$ bound, four times the direct substitution. A doubled transverse size would produce that factor, but L168 specifies no such conversion. Preserve this numerical difference. If using a source-frame duration, divide the observed time by $1+z$ first. Engine-controlled duration or a small bright patch within the cone changes the argument.

**Cases in L409–414 and Figs. 3, ED4–5.**

- **(a)** Host $124\,\mathrm{kHz}$, $m_2=0.78$. The v1 shock interval maps to $R\simeq1.095\times10^5$–$3.463\times10^5\,\mathrm{km}$. For the rounded lower guide $1.1\times10^5\,\mathrm{km}$ the curve requires $h=148.28\,\mathrm{kpc}$ and $g\lesssim59.2\,\mathrm{pc}$. Conversely, $100$–$1000\,\mathrm{km}$ implies $h=0.123$–$12.25\,\mathrm{pc}$, consistent with a nearby nebula but also other plasma such as an H II region (L172). These are conditional inversions.
- **(b)** Host $124\,\mathrm{kHz}$ and **(c)** host $6\,\mathrm{kHz}$, both unresolved. L412 reports required distances above $12$ and $250\,\mathrm{Mpc}$ respectively, without specifying how close $m$ must be to unity. The latter exceeds $D$ and the former requires $g\lesssim1\,\mathrm{pc}$ under the approximate product bound. These are extrapolations outside the controlled near-host regime. **Sensitivity check** using the same $1.1\times10^5\,\mathrm{km}$ threshold gives $m_{\min}\simeq0.996$ for the printed distances. N65 instead uses $0.999$ and journal widths. The formal distances then become $46.16$ and $984.74\,\mathrm{Mpc}$. The second exceeds even the notebook grid maximum $910\,\mathrm{Mpc}$. Flag out-of-grid values rather than accepting nearest endpoints.
- L162's pulsar comparison scale of order $10^4\,\mathrm{km}$ is an emission-size guide. For spin period $P_{\rm spin}=23.5\,\mathrm s$, the light-cylinder radius itself is $cP_{\rm spin}/(2\pi)=1.12\times10^6\,\mathrm{km}$. N62 shades up to $2400\,\mathrm{km}\sqrt{P_{\rm spin}/(1\,\mathrm{s})}$. Keep these quantities distinct.

| Ancillary evidence | Measurement and limit |
|---|---|
| L172, 417–420, 814 | EVN RN002, 9–10 April 2024, about $4\,\mathrm h$ on target at $1.6\,\mathrm{GHz}$ over $128\,\mathrm{MHz}$, $2\,\mathrm{s}$ and $0.5\,\mathrm{MHz}$ averaging. Natural and uniform beams $3.6\times6.9$ and $2.2\times4.6\,\mathrm{mas}$ with rms $42$ and $63\,\mu\mathrm{Jy\,beam^{-1}}$. Shortest baseline about $452\,\mathrm{km}$, structure above about $82\,\mathrm{mas}$ filtered out. Smearing losses up to $10\%$ across the galaxy and about $30\%$ at the localization edge. L419 describes both $\pm102''$ and a $102''\times102''$ search with about $2''$ tiles. |
| L172, 420 | No associated compact persistent source above the quoted $7\sigma$ limit $L_{1.6}\lt2\times10^{27}\,\mathrm{erg\,s^{-1}\,Hz^{-1}}$. A $6.6\sigma$ candidate lies near the $3\sigma$ localization boundary. The comparison persistent sources have $L_{1.7}=2.1\times10^{29}$ and $L_3=3.8\times10^{29}$ in the same units at frequencies in GHz. $\mathrm{RM}=-40\,\mathrm{rad\,m^{-2}}$. **Derived audit** $4\pi D_{\rm L}^2(7\times42\,\mu\mathrm{Jy})\simeq1.5\times10^{27}\,\mathrm{erg\,s^{-1}\,Hz^{-1}}$ before smearing or spectral corrections. |
| L422 | Effelsberg $1.5$–$1.75\,\mathrm{GHz}$, $49.2\,\mu\mathrm{s}$, $0.12\,\mathrm{MHz}$. Heimdall threshold $7$, FETCH A/H threshold $0.5$, visual review including DM $115$–$118\,\mathrm{pc\,cm^{-3}}$. No promising repeat. **Derived** radiometer fluence threshold $\mathcal F_{\min}\simeq7(T_{\rm sys}/G)\sqrt{W/(n_{\rm pol}B_{\rm use})}$ gives $0.129\,\mathrm{Jy\,ms}$ at $20\,\mathrm K$, $1.54\,\mathrm{K\,Jy^{-1}}$, $1\,\mathrm{ms}$ with two summed hands and $250\,\mathrm{MHz}$ assumed usable. L422 quotes $0.1\,\mathrm{Jy\,ms}$, a fluence unit. |
| L425, 428, 838 | `fitburst` gives three peaks. Integrate $90\%$ of the leading half of component one and trailing half of component three outward from their peaks. Rise $553\pm55\,\mu\mathrm{s}$, decay $492\pm49\,\mu\mathrm{s}$, ratio about $1.1$. This test alone does not distinguish emission models. |

### 3.7 Companion audit for a future measurement

The following are saved implementation choices. A match to the notebook does not prove that a v1 result used the same settings.

1. **Channelization and calibration** (F35–106, N21–26, 29). The companion uses shifted FFTs, `complex64` storage, descending channel IDs mapped onto an inclusive $800.1953125$ to $400.1953125\,\mathrm{MHz}$ grid, and sums polarization power. N23 selects zero-based block $41$. The separate off data set the folded template after two-sided $3\sigma$ flagging. N25 also subtracts the first 30 blocks' per-channel mean and divides by their standard deviation. N26 uses the first five blocks for an off control and further two-sided thresholding. N29 masks windows extending $4096$ fine bins on each side of $501.76,504.88,492.38,643.75,602.35\,\mathrm{MHz}$. Record every mask source and count. Preserve valid zeros and reject unexplained nonfinite inputs explicitly.
2. **Lag support** (F120–156, 187–237, N31, 33). The nonzero-lag path computes only $i\gt1$, stores at $i-1$, discards the first array element and mirrors the result. The first returned lag is two bins, and the last entry is initialized but uncomputed. Compare explicitly against a one-bin start without that endpoint. N33 uses $0.39101/512\,\mathrm{MHz}$ to size slices, slightly different from L218. Check the actual frequencies and partial channels.
3. **Two fits in Fig. 1** (N33, saved results). The $\pm19.95\,\mathrm{MHz}$ fit gives $(3.03107,53.61600)\,\mathrm{kHz}$ and $27.27396\,\mathrm{MHz}$ with $m=(1.28191,0.88495,0.57914)$. The $\pm0.5\,\mathrm{MHz}$ fit gives $(3.18430,60.26020)\,\mathrm{kHz}$ with $m=(1.28311,0.88142)$. The last width is then near its $100\,\mathrm{MHz}$ bound with enormous uncertainty. The wide fit constrains the ripple. The zoom constrains the two reported fine scales.
4. **Weighting** (F252–280, N33, 36–37, 43). For $M$ positive lags the notebook forms $v_k=[1+2\sum_{j\lt k}A_j^2]/M$ and passes the square root of an already square-rooted variance into the residual denominator, effectively $v_k^{1/4}$. Its separate central statistic uses the positive $0.4$–$0.5\,\mathrm{MHz}$ residual variance after ripple removal, with mirrored sample count minus four degrees of freedom, giving $0.950992$. Mirrored lags are exactly dependent. Compare this convention with a one-sided block covariance or simulations. Do not interpret that statistic as a calibrated likelihood.
5. **Subbands** (F314–375, N35–37, 43). Cumulative unmasked spectrum values approximate equal signal. The saved descending-order slice boundaries are $0,181995,297685,363285,417014,445766,471781,495622,524207$. The threshold channel is accumulated before an exclusive slice end. Audit coverage including the remaining $81$ nominal bins. N35 requests $4\,\mathrm{MHz}$ maximum lag. Its preliminary single-component fit warnings are distinct from later successful two-component fits. N43 uses two Lorentzians plus a free constant over half-windows $(0.3,0.5,0.5,0.6,0.6,0.7,0.7,3)\,\mathrm{MHz}$ in ascending frequency. Sort by HWHM with paired amplitudes and errors.
6. **Finite sampling** (N37–43). For valid bandwidth $W$, the extra width error is $\gamma/[2\sqrt{1+0.2W/\gamma}]$. Its numerical value in MHz also enters some modulation-error quadratures, which mix units. Test invariance under a change of frequency unit. For dimensionless modulation estimate the uncertainty from independent spectra or a documented dimensionless expression. N43 omits both endpoints for the narrow width and only the highest for the broad width. Preserve this distinction from v1 L191.

**Saved journal-era diagnostic values** from N43, rounded here. Rows are ordered by frequency and paired with the v1 plot labels for orientation. These are not a v1 data table or fit inputs.

| Approximate centre (MHz) | Narrow HWHM (kHz) | Broad HWHM (kHz) | Narrow $m$ | Broad $m$ |
|---|---:|---:|---:|---:|
| $411.2$ | $0.202\pm0.876$ | $33.362$ | $7.004\pm30.055$ | $0.813$ |
| $431.2$ | $2.564$ | $49.226$ | $0.987$ | $0.686$ |
| $450.2$ | $1.832$ | $55.724$ | $1.419$ | $0.753$ |
| $471.1$ | $2.943$ | $62.625$ | $1.176$ | $0.815$ |
| $502.5$ | $4.005$ | $71.915$ | $1.212$ | $0.688$ |
| $548.1$ | $4.053$ | $103.641$ | $1.246$ | $0.908$ |
| $617.2$ | $8.233$ | $130.182$ | $1.250$ | $0.789$ |
| $730.8$ | $19.715$ | $387.816$ | $1.291$ | $0.760$ |

The first narrow component lies below a channel and has unconstrained amplitude. The last broad component lies near the scallop period. N43's saved slopes are $3.7225\pm0.6963$ and $3.2250\pm0.2836$. Track selection before estimating slope uncertainties.

## 4. Target figures and panel-by-panel inventory

All eight PDFs in `src/figures/` appear once in active inclusions. There are no active parameter tables. Ranges below refer to visible ticks or approximate spans in the individual files. Positions describe v1 panels, which lack letter labels.

| Figure, file and lines | Axes, traces and purpose |
|---|---|
| 1 · `entire_band_ACF_FRB20221022A.pdf` · L180–183 | **Top** dimensionless ACF power about $0$–$2.5$ versus lag $-15$ to $15\,\mathrm{MHz}$, orange data, black total fit, blue zoom window, broad ripple. **Middle** about $\pm0.5\,\mathrm{MHz}$, same vertical scale, purple narrow and turquoise broad terms separate the two scintillation peaks. **Bottom** signed residuals, ticks $-0.2,0,0.2$, same central lag range. Green boundaries indicate the quoted $\pm0.25\,\mathrm{MHz}$ statistic. |
| 2 · `ACF_per_freq_FRB20221022A.pdf` · L189–192 | **Top** eight horizontally offset ACFs and black fits, vertical lag $-2$ to $2\,\mathrm{MHz}$, centres listed in Section 3.7. **Rows 2–6** share $400$–$800\,\mathrm{MHz}$. **2** narrow HWHM, roughly $0$–$30\,\mathrm{kHz}$, green resolution guide. **3** broad HWHM, ticks $0,200,400\,\mathrm{kHz}$, gold scallop guide. Both have red power laws and $600\,\mathrm{MHz}$ guides. **4** narrow $m$ from $0.8$ to $1.6$ with linear trend. **5** broad $m$ ticks $0.4$–$1.0$, pink screen and pale green emitter fits. Red strip marks the high-frequency exclusion. **6** fraction $0$–$0.5$, turquoise masked fraction and purple S/N share near $1/8$. L191 calls the first a count, the axis shows fractions. |
| 3 · `emission_size_of_FRB.pdf` · L199–201 | Single log–log panel, $h$ about $5\times10^{-6}$–$500\,\mathrm{kpc}$ versus $R$ about $10^2$–$5\times10^5\,\mathrm{km}$. Green case (a) and dashed nominal $3\sigma$ bounds. Teal $11$ and pink $14\,\mathrm{kpc}$ lines, grey hatching at large $h$, orange shock band, purple $23.5\,\mathrm s$ pulsar guide, dashed Crab and Vela levels near $2\times10^3\,\mathrm{km}$. The slope fixes a size–distance combination. |
| ED1 · `PA_swing_burst_ds.pdf` · L837–838 | **Top** modulation versus time, ticks $0.5,1$, red mean. **Middle** intensity S/N about $0$–$50$, red rise and decay windows. **Lower left** intensity image at $40.96\,\mu\mathrm{s}$ and $6.2\,\mathrm{MHz}$ over roughly $0$–$6\,\mathrm{ms}$ and $400$–$800\,\mathrm{MHz}$, gaps in white. **Lower right** on/off intensity about $0$–$1$ against the same frequency axis. Tests temporal stability. No position-angle panel despite the filename. |
| ED2 · `spectrum_pa_swing.pdf` · L843–844 | **Left column** $400$–$800\,\mathrm{MHz}$ with yellow zoom marker, **right** $472$–$477\,\mathrm{MHz}$. All compare black on and green off. **Top pair** coarse intensity S/N ticks $0$–$3$. **Middle pair** uncorrected fine power in arbitrary units, ticks $0$–$1$ and $0$–$0.06$, purple folded model on right. **Bottom pair** corrected and masked fine S/N, ticks through $75$ and $5$. Isolates periodic instrumental structure. |
| ED3 · `scintillation_setup.pdf` · L849–851 | Single diagram without numerical axes. From left, Earth, near and far screens, source. Width labels $L_1,L_2$, angles $\theta_{{\rm s}_1},\theta_{{\rm s}_2}$, baselines $x_1,x_2,y_1,y_2,D$. Read distances along the line of sight and distinguish transverse apertures from thickness. |
| ED4 · `dependence_on_gal_lens.pdf` · L856–858 | Log–log $g$ about $0.01$–$5\,\mathrm{kpc}$ against $R=10^2$–$10^6\,\mathrm{km}$. Green below the coherence envelope, orange shocks, black $0.64\,\mathrm{kpc}$ line, grey hatch to about $0.8\,\mathrm{kpc}$. The hatch indicates where saturation would exceed the host diameter. Smaller $h$ can remain feasible there. |
| ED5 · `other_cases_emission_size_of_FRB.pdf` · L863–865 | **Left** $h$ as in Fig. 3, **right** $g$ about $10^{-5}$–$5\,\mathrm{kpc}$, shared $R=10^2$–$10^6\,\mathrm{km}$. Green case (b), blue case (c), orange shocks. Left repeats host and coherence cuts, pulsar band and Crab/Vela. Right repeats NE2001. Filled areas emphasize unresolved upper envelopes and the cost of reversing the assignment. |

**Three CPU targets in order**

1. **Fig. 3.** Compare the central line, host and coherence intercepts, and shock crossing. Derive shock and pulsar guides independently where specified. Keep the uncertainty reconstruction explicitly labelled.
2. **ED4.** Plot $R(P/g)$ and show separately the physically clipped envelope $R[\min(11\,\mathrm{kpc},P/g)]$. The break occurs at $g=0.79841\,\mathrm{kpc}$ for v1. Compare both sides of the break and the original hatching. Use ED5 only for threshold sensitivity.
3. **Fig. 2.** Target the two width and two modulation trends, then the eight ACFs and mask panel if the raw inputs are verified. Check the full-band fits in Fig. 1 first. With only the local files, show analytic trends and synthetic estimator recovery explicitly as such. Reconstructing measured points, residuals and covariance requires the actual reduction.

**Journal-only control.** [Published ED3 and Methods](https://pure.uva.nl/ws/files/313171709/Magnetospheric_origin_of_a_fast_radio_burst_constrained_using_scintillation.pdf#page=16) compare histograms of recovered bandwidth and exponent over $100$ trials with an unmasked measurement ($104\,\mathrm{kHz}$, $3.95$). N45, 48, 54 generate a single stochastic component with input $124\,\mathrm{kHz}$ and fourth-power scaling in $64$ pieces of $8192$ bins. N54 uses eight equal-length subbands, unlike the stated reuse of observed boundaries. Compare both prescriptions. A two-screen dynamic simulation would be a new validation experiment.

## 5. Paper scale and local CPU feasibility

**Data volume, L218–220 and F35–81.** The nominal full band has $N=1024\times512=524288$ fine bins before flags. One dual-polarization block entails $2048$ length-$512$ complex FFTs, or $4718592$ radix-two complex butterflies. Input or output alone occupies $8\,\mathrm{MiB}$ at `complex64`, twice that at `complex128`. A single `float64` intensity spectrum costs $4\,\mathrm{MiB}$. For $T$ blocks scale these counts by $T$, with separate on and off streams. The saved peak index implies at least $42$ on blocks, hence at least $336\,\mathrm{MiB}$ for a nominal full-grid complex64 upchannelized on cube. Actual observation length and HDF5 storage remain unverified. Stream the calibration pass and retain only necessary blocks and running moments.

**Correlation budget.** For positive lags through $20\,\mathrm{MHz}$ the nominal grid gives $K=26214$ and $\sum_{k=1}^{K}(N-k)=13400085627$ candidate pairs before masking. Through $0.5$ and $0.25\,\mathrm{MHz}$ there are $655$ and $327$ positive lags. For a linear ACF zero-pad to $M\ge2N-1$. Compute two real forward and two inverse transforms for the signal numerator and mask counts. At $M=1048576$ the work proxy $4M\log_2M$ is $83886080$ transform-point stages, not a FLOP count. A single padded real buffer is $8\,\mathrm{MiB}$ and a half-spectrum in `complex128` is $8\,\mathrm{MiB}$ plus $16$ bytes. A dense $26214$-lag float64 covariance alone would cost about $5.12\,\mathrm{GiB}$. Use structured weighting or independent trial dispersion.

**Measured local kernel only.** In `./.conda/bin/python -B`, with SciPy `fft.rfft` and `fft.irfft`, one worker, padding to $2N$, `float64` Gaussian input from `default_rng` seed $240611053$ and every seventh sample masked starting at zero, the median of eight warm repetitions after one discarded call was $3.15$, $25.30$ and $56.35\,\mathrm{ms}$ respectively for the three lengths below. Each repetition transformed the masked vector and the mask, squared the Fourier magnitudes and inverted. This excludes normalization, fits, Python startup, I/O and plots. It benchmarks compute cost only.

**Proposed common numerical path.** Use eight analysis bands, each with $N/8$ channels for a controlled synthetic experiment. Keep $\delta\nu$ fixed and centre short windows at the eight frequencies in Section 3.7. At full scale use contiguous bands for the journal mask control. Never concatenate disjoint windows for the full-band ACF. If a full-band diagnostic is desired at each scale, generate a separate contiguous spectrum of the stated length. For each trial and band fit both widths and amplitudes plus baseline once, then fit two slopes and two modulation laws. A separate single-component control tests journal ED3. Draw independent screens via child `SeedSequence` streams with recorded parent seed, generator, versions and trial IDs.

| Proposed scale | $N$, trials, geometry nodes per curve | Exact total intensity samples per component, band fits, trend fits | One real vector, estimated peak working arrays | Estimated single-worker wall time |
|---|---|---|---|---|
| `test` | $65536,\ 2,\ 256$ | $131072,\ 16,\ 8$ | $0.5\,\mathrm{MiB}$, $16$–$48\,\mathrm{MiB}$ | $1$–$10\,\mathrm s$ |
| `default` | $262144,\ 16,\ 2048$ | $4194304,\ 128,\ 64$ | $2\,\mathrm{MiB}$, $48$–$128\,\mathrm{MiB}$ | $5$–$60\,\mathrm s$ |
| `paper` | $524288,\ 100,\ 10000$ | $52428800,\ 800,\ 400$ | $4\,\mathrm{MiB}$, $96$–$256\,\mathrm{MiB}$ | $0.5$–$5\,\mathrm{min}$ |

These are planning estimates for streamed trials and bounded least squares, excluding optional diagnostics, resident interpreter, raw data and plotting. Each trial uses $32$ real transforms for eight masked ACFs before any reuse of mask transforms. The journal control alone needs $6400$ complex length-$8192$ transforms, $800$ single-component fits and $100$ slope fits for the masked ensemble. N61's geometric grid has $10000$ logarithmic nodes from $10^{-5}$ to $10^8\,\mathrm{kpc}$ in $g$. Evaluate the corresponding $h=P/g$ directly and flag nonphysical distances. The grid extends far beyond the range of validity. A $1024^2$ complex128 phase-screen array alone costs $16\,\mathrm{MiB}$ per plane. Broadband 2D propagation needs its own sampling and memory study. No GPU is required for the selected targets.

## 6. Reusable primitives candidate list

Inspected all seven Python files under `astrolab/` and both entries in `methods/INDEX.md`. Checked public symbols with `dir()` under Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Astropy 8.0.3. The environment exposes `h5py` but it is absent from the declared project dependencies. `scintools`, `baseband`, `baseband_analysis` and `lmfit` were not found. No install is needed for the analytic and synthetic core.

| Existing resource | Appropriate use and boundary |
|---|---|
| `astrolab.__init__`, `astrolab._io` | Package version and internal `add_output_argument`, `output_directory` for scale-specific output. |
| `astrolab.cr_kinematics`, `astrolab.cr_composition`, `astrolab.cr_transport` | Nuclear conversions and spectral moments, positive log interpolation, thin-disk Green functions and Bessel transforms. None implements masked signed spectral covariance or screen diffraction. |
| `astrolab.leptonic_radiation`, `astrolab.transport_1d` | Photon kernels, cooling, conservative transport, Gaussian PSF bins and profile moments. A Gaussian bin integrator can check a projected brightness distribution. Particle diffusion and the angular coherence kernel solve different problems. |
| NumPy and SciPy | `numpy.correlate` and `scipy.signal.correlate` for small independent checks, `scipy.fft` real and complex transforms, `fft2`, `ifft2`, `fftfreq` and `next_fast_len` for production, `numpy.random.SeedSequence` and `PCG64` for trials. `scipy.optimize.least_squares` supports bounds and weighted residuals, `scipy.integrate.quad` and `scipy.stats.expon` supply controls. |
| Astropy | `constants.c` and `units.Quantity` for boundaries, `modeling.models.Lorentz1D` with FWHM $2\gamma$ and peak $m^2$, `Gaussian1D` for test profiles. Use distance duality with the stated host distance. Switching to `cosmology.Planck18` would change the cosmological input. |

**Extraction priority under [architecture](../../docs/architecture.md).** Each first-use candidate must stand alone with a concept-level interface and an independent test. These are proposals only.

1. **Masked spectral autocovariance.** Accept uniformly spaced intensity, frequency step, validity mask, normalization mean and lag limit. Return physical lags, counts, covariance and explicit validity. Keep zero-lag exclusion and noise treatment configurable. A small general estimator has applications beyond scintillation.
2. **Thin-screen geometry in `astrolab/scintillation.py`.** Convert delay and bandwidth with explicit $C_{{\rm s}_i}$, compute coherence and cone lengths, geometry bound and projected resolution. Validate ordered distances, positive finite widths, lengths and observer-frame frequency. Separate Euclidean and near-endpoint reductions. Provide both the forward finite-source contrast and a physically restricted inversion with a stated profile convention.
3. **Local first.** Fit ordered Lorentzian mixtures with optional offset, instrument term, selection and error model in the reproduction. Extract only after testing recovery with overlapping and unresolved widths. Keep CHIME folding, RFI windows, burst gates, NE2001 choices, host limits, shock guides and all plot annotations local.
4. **Simulation candidates.** A complex Gaussian impulse response with exponential mean power and a Fourier transform is sufficient for a one-screen statistical control. A product of independent gains tests the two-scale estimator. It has no geometrical loss of mutual coherence. For actual 1D sheet or 2D isotropic screens, propagate fields through successive phase planes, combine incoherent source elements in intensity and reuse the same plasma realization across frequencies. Specify phase structure function, inner and outer scales, orientation, transverse sampling, Fresnel normalization, finite aperture and velocity before interpreting dynamics. None of these simulation inputs is fixed by v1. Keep this extension local until independently verified.

## 7. Independent verification hooks

The following are proposed checks for `verify.py`. Use analytic predictions or an algorithm independent of the forward implementation. Keep the short checks deterministic and reserve larger ensemble diagnostics for saved summary statistics. Numerical tolerances below are provisional.

1. **Mask and baseline.** Directly enumerate valid ordered channel pairs on small irregular masks. For $S=(1,3,9,2)$, $w=(1,1,0,1)$, $\bar S_{\rm off}=0$, the mean is $2$, counts for lags zero through three are $(3,1,1,1)$ and the normalized ACF is $(1/6,-1/4,0,0)$. Compare with the FFT to $10^{-12}$ absolute error. Test an all-masked lag, invalid channels, common additive background to on and off, and common multiplicative gain. A nonperiodic end impulse exposes circular wrap.
2. **Fourier normalization.** For a length-$M$ unnormalized forward DFT require $\sum_n\lvert x_n\rvert^2=M^{-1}\sum_j\lvert X_j\rvert^2$ to relative $10^{-12}$. Double only paired positive frequencies for a real transform. The inverse power spectrum at zero must recover the numerator before masking that lag. A pure complex tone fixes bin order and sign. A lossless discrete phase multiplication and unitary Fresnel step must conserve total field power on a complete periodic grid.
3. **Delay-to-width transform.** Independently integrate the causal delay density $p(t)=e^{-t/\tau}/\tau$ for $t\ge0$. For a circular complex Gaussian field the normalized intensity covariance is the squared modulus of the field coherence,

$$
\left\lvert\int_0^\infty p(t)e^{-2\pi i u t}\,dt\right\rvert^2
=\frac{1}{1+(2\pi\tau u)^2}.
$$

Check half power at $u=(2\pi\tau)^{-1}$ and $1/5$ at twice this lag. This distinguishes a field amplitude from an intensity covariance and HWHM from FWHM. For a channel top hat of width $a$, numerical double averaging of this Lorentzian should give the zero-lag attenuation $2\arctan q/q-\ln(1+q^2)/q^2$ with $q=a/\gamma$, tending to $1-q^2/6$ at high resolution.

4. **Strong point-source statistics.** With independent real and imaginary Gaussian parts of variance $1/2$, normalized intensity has density $e^{-I}$ on $I\ge0$. Check $\langle I\rangle=1$, $\langle I^2\rangle=2$, $\Pr(I\gt1)=e^{-1}$ and $m=1$. For $n$ independent draws use five standard errors, for example $5/\sqrt n$ on the mean and $5\sqrt{20/n}$ on the second moment. Averaging $J$ equal independent gains gives $m=J^{-1/2}$. Correlated spectral channels are not independent draws.
5. **Finite-source averaging.** For an independent analytic realization of Eq. 22, assume normalized Gaussian brightness with per-axis standard deviation $R$ and point-pattern intensity covariance $\exp[-\lvert\mathbf r-\mathbf r'\rvert^2/\chi^2]$. The coordinate differences have variance $2R^2$. Direct integration over two independently drawn source points in $d_\perp$ active dimensions gives

$$
m^2=\iint p(\mathbf r)p(\mathbf r')
e^{-\lvert\mathbf r-\mathbf r'\rvert^2/\chi^2}\,d\mathbf r\,d\mathbf r'
=\left(1+4R^2/\chi^2\right)^{-d_\perp/2}.
$$

For $d_\perp=2$ this yields Eq. 22 exactly for these profiles. At $R=\chi/2$ require $m=1/\sqrt2$, at large $R$ require $m\sim\chi/(2R)$. A 1D sheet gives exponent $-1/4$ for $m$. Compare independent quadrature to $10^{-5}$ at several radii. This is a model-specific control, not a universal law for all brightness profiles.

6. **Two random gains.** For independent unit-mean gains with normalized covariances $A_1,A_2$, the product has $A_{\rm tot}=A_1+A_2+A_1A_2$. Two unsmoothed exponential gains give $m_{\rm tot}=\sqrt3$. If the broad gain varies slowly across the narrow peak, the apparent narrow amplitude for unit narrow contrast is $m_{\rm narrow}\simeq\sqrt{1+m_{\rm broad}^2}=1.268$ at $0.78$. This offers a statistical check for fitted $m\gt1$ without forcing Eq. 23 outside its domain. Test the cross term with independent simulations. It does not establish which screen lies in the Galaxy.
7. **Geometric closure.** Recover the endpoint product from the independent delay angles and $l_c/l_{\rm cone}$, with all distances first in SI and then in pc. Check equality at the exact boundary, linear scaling of $P$ with each bandwidth, and the factor of four for doubled constants. Test $L_{\rm eff}$ under endpoint exchange in the stated limit. At finite separation require $L_{\rm eff}(g,h)L_{\rm eff}(h,g)=gh$. Verify that the sheet bound reduces to isotropy at $\psi=0$ and loses that projected constraint at $\pi/2$.
8. **Frequency and propagation limits.** For a fixed source and intrinsic fourth-power law, doubling frequency multiplies $B_0$ by $16$, halves the resolution ratio $R/\chi_2$ and divides $L_2/\chi_1$ by eight. Test local logarithmic slopes by finite differences against Section 3.5 across the transition, then check asymptotes $4,3,1$. Inject a fixed-period ripple and a known mask separately. Neither should track a moving fourth-power scale.
9. **Size and radius controls.** At fixed contrast verify $R\propto h^{1/2}$, the coherence-only envelope $R_{\max}\propto g^{-1/2}$ and a plateau under the disk cap. Test $R=1000\,\mathrm{km}$ against the inverse distance $12.25\,\mathrm{pc}$ and the shock crossing against the independent light-travel relation. In a numerical angle-delay test use $r_{\rm em}[1-\cos(1/\Gamma)]/c$ and recover the small-angle approximation at large $\Gamma$.
10. **Convergence and falsification.** Compare direct and padded correlations at two padding lengths. Refine time-delay support and frequency spacing separately at fixed physical bandwidth, then double independent trials. For a well-resolved single component target changes below $2\%$ in recovered median width and $0.02$ in modulation, with Monte Carlo error small enough to test those thresholds. Report bias, spread, failed fits and boundary hits. Repeat with the first lag restored, both endpoint selections, observed versus equal-width subbands, and masked versus unmasked spectra. If a trend moves by more than its quoted uncertainty, carry that systematic into the interpretation. For a propagated screen independently double aperture and halve pixel spacing. Stable total power alone cannot validate $m$.

**Planning handoff for Antigravity.** Prioritize the analytic envelopes and independent checks, then the masked estimator. Use `main.py` for cold calculations from declared physical parameters and seeded synthetic inputs. Keep published and digitized comparisons in sourced `reference/` files for `figures.py` and `verify.py` only. Use compact summaries below the repository's $2\,\mathrm{MiB}$ per-file limit. Before claiming an observational replication, verify the dataset license, hashes, frequency map, masks, gate, version-specific fit windows and errors, and design a permitted raw-input path. Until then, distinguish conditional curve agreement, synthetic recovery and actual measurement. None supplies a posterior for the emission mechanism.
