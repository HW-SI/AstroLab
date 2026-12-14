# Method: Two-Screen Scintillation Lensing & Finite-Source Decoherence Inversion

- **Tags**: `compact-objects`, `plasma-physics`, `statistical-inference`
- **Source Reproduction(s)**: `reproductions/2025_frb_two_screen_scintillation/`
- **Primary Reference(s)**: Nimmo, Pleunis, Beniamini, Kumar et al. (2025), *Nature* 637, 48 (`arXiv:2406.11053`)
- **Linked Toolkit Components**: `astrolab.scintillation`, `astrolab.spectral_acf`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

When a compact radio transient (such as a fast radio burst or pulsar) traverses both an extragalactic host plasma screen and a Milky Way interstellar screen, each turbulent screen acts as a natural interferometric lens whose effective baseline is its scattering disc $L$. Measuring two distinct decorrelation bandwidths $(B_1, B_2)$ and the broad-component modulation index $m_2 < 1$ turns the host screen into a sub-microarcsecond telescope: the requirement that the Galactic screen does not resolve the host screen bounds the screen-distance product $g h$, while the measured finite-source decoherence $m_2 < 1$ directly inverts to the transverse emission-region size $R_{\mathrm{em}}$.

## 2. Mathematical & Physical Formulation

All formulas follow strict SI units ($\mathrm{m}$, $\mathrm{s}$, $\mathrm{Hz}$, $\mathrm{rad}$) as implemented in `astrolab.scintillation` (lensing geometry & finite-source decoherence) and `astrolab.spectral_acf` (RFI-masked linear FFT ACF & blind Lorentzian fitting).

### Scattering Delay & Masked Spectral Autocorrelation

For a thin-screen exponential pulse-broadening kernel $p(t) \propto \exp(-t/\tau)\Theta(t)$, the intensity spectral autocorrelation function (ACF) at frequency lag $u$ is a Lorentzian with half-width at half-maximum (HWHM) $B = C_1 / (2\pi\tau)$ (convention $C_1 = 1$ for a uniform exponential screen):

$$
A(u) = \sum_j \frac{m_j^2}{1 + (u / \gamma_j)^2} + c_0, \qquad \tau_i = \frac{C_i}{2\pi B_i}.
$$

Given a masked spectrum $S_i$ with validity mask $w_i \in \{0, 1\}$, valid-channel mean $\bar{S}$, and off-burst mean $\bar{S}_{\mathrm{off}}$, the exact zero-padded linear FFT autocovariance at lag $k$ ($u = k\,\delta\nu$) avoids circular wrap-around and divides each lag by its exact valid pair count $N_k = \sum_i w_i w_{i+k}$:

$$
A(k) = \frac{\sum_i w_i (S_i - \bar{S})\, w_{i+k} (S_{i+k} - \bar{S})}{N_k\,(\bar{S} - \bar{S}_{\mathrm{off}})^2}, \qquad N_k > 0.
$$

### Two-Screen Mutual Coherence Bound

Let screen 1 lie at distance $g = d_{\oplus s_1}$ from Earth ($y_1 = D - g$) and screen 2 at distance $h = d_{s_2\mathrm{src}}$ from the source ($x_2 = D - h$), with total source distance $D$ ($0 < g + h < D$). Comparing the illuminated cone radius $l_{\mathrm{cone}}$ at screen 1 against the mutual coherence scale $l_c$ set by screen 2's angular broadening yields the exact finite-distance condition:

$$
\left(\frac{l_{\mathrm{cone}}}{l_c}\right)^2 = \frac{L_{\mathrm{eff}}^2}{P} \lesssim 1, \qquad L_{\mathrm{eff}}^2 = g h \frac{1 - g/D}{1 - h/D}, \qquad P = \frac{D^2 B_1 B_2}{C_1 C_2 \nu^2}.
$$

Near the endpoints ($g, h \ll D$), $L_{\mathrm{eff}}^2 \to g h \lesssim P$. When the two screens partially resolve each other, the broad-screen modulation index drops according to:

$$
m_2^{\mathrm{screen}}(\nu) = \left[1 + \left(\frac{\nu}{D - g - h}\right)^2 \frac{8 C_1 C_2 g h}{B_1(\nu) B_2(\nu)}\right]^{-1/2}.
$$

### Thin-Screen Resolution & Finite-Source Decoherence Inversion

A host screen at distance $h$ with bandwidth $B_2(\nu)$ has effective scattering aperture $L_2$ and projected coherence scale $\chi_2$ at the source plane:

$$
L_2 = \sqrt{\frac{c h C_2}{\pi B_2}}, \qquad \chi_2 = \frac{1}{\nu}\sqrt{\frac{c h B_2}{2\pi C_2}}, \qquad \theta_{\mathrm{lens}} = \frac{\chi_2}{h}.
$$

Averaging an incoherent Gaussian source brightness profile of lateral width $R$ over the screen's Gaussian spatial covariance gives modulation index $m_2$ and its exact inverse for an isotropic 2D screen ($d = 2$) or 1D anisotropic plasma sheet ($d = 1$):

$$
m_2 = \left[1 + 4\left(\frac{R}{\chi_2}\right)^2\right]^{-d/4}, \qquad R = \frac{\chi_2}{2}\sqrt{m_2^{-4/d} - 1}.
$$

For $d = 2$, this simplifies explicitly to:

$$
R = \sqrt{\frac{c h B_2(\nu)}{8\pi C_2 \nu^2}\left(m_2^{-2} - 1\right)}.
$$

Partial resolution also broadens the apparent scintillation bandwidth relative to the unresolved intrinsic bandwidth $B_0 \propto \nu^4$:

$$
B_{\mathrm{obs}}(\nu) = B_0(\nu)\sqrt{1 + 4\sigma_1^2(\nu)}, \qquad \alpha_{\mathrm{local}} \equiv \frac{d\ln B_{\mathrm{obs}}}{d\ln\nu} = 4 - p\,(1 - m^2),
$$

with $p = 1$ for a constant-size emission region ($\sigma_1 \propto \nu^{-1}$) and $p = 3$ for two mutually resolving screens ($\sigma_1 \propto \nu^{-3}$).

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**: Strong diffractive scintillation ($m \to 1$ for a point source), thin phase screens with $g, h \ll D$ for the endpoint simplification (or $0 < g + h < D$ for the exact finite-distance expression), Gaussian source brightness and mutual coherence profiles, and statistically independent narrow/broad scattering transfer functions.
- **Asymptotic / analytic limits verified in `verify.py`**:
  - Linear FFT masked ACF agrees with direct $O(N^2)$ pair enumeration to $< 10^{-15}$ and is strictly invariant to additive offsets and multiplicative gains.
  - Exact 2D and 1D finite-source modulation matches direct Gaussian-pair quadrature to $< 10^{-13}$ and direct Monte Carlo pair averaging to $< 2\%$.
  - Local partial-resolution slope $\alpha_{\mathrm{local}} = 4 - p(1 - m^2)$ at $m = 0.78$ gives $3.6084$ (source) and $2.8252$ (two-screen), with exact low-frequency asymptotes $3$ and $1$ and high-frequency asymptote $4$.
  - Top-hat finite-channel averaging attenuation $m_{\mathrm{ch}}^2(q) = 2\arctan(q)/q - \ln(1+q^2)/q^2$ matches direct 2D double quadrature to machine precision.
- **Regimes where it breaks down or becomes biased**:
  - **Anisotropic 1D plasma sheets**: If both screens are nearly orthogonal 1D filaments ($|\pi/2 - \psi| \ll 1$), the two-screen bound weakens by $\cos^{-2}\psi$, and a 1D host sheet only bounds the source size projected along the sheet axis.
  - **Unresolved threshold extrapolation**: Inverting a lower bound $m \ge m_{\min}$ near unity ($m_{\min} = 0.996$ vs. $0.999$) scales as $(m_{\min}^{-2} - 1)^{-1}$ and quickly drives formal host distances past $h > D$, outside the thin-screen near-host regime.
  - **Uncorrelated vs. joint parameter error bars**: Evaluating $R(B_2 \mp 3\sigma_B, m_2 \pm 3\sigma_m)$ puts independent parameters at $\sqrt{3^2 + 3^2} = 4.24\sigma$ and neglects $(B_2, m_2)$ fit covariance.
  - **Non-stationary / finite-channel regimes**: When channel width $\delta\nu \gtrsim B$, top-hat channel smearing suppresses $m$ and inflates apparent HWHM; non-stationary instrumental bandpass ripples over short lag windows cannot be separated from a constant baseline.

## 4. Implementation Pitfalls & Paper Omissions

- **Finite-band sample-mean subtraction bias**: Subtracting the empirical subband mean $\bar{S}$ over a finite bandwidth $B_{\mathrm{sub}}$ shifts the empirical ACF downward by $-\mathrm{Var}(\bar{S})/\bar{S}^2 \sim -(\pi B / B_{\mathrm{sub}}) m^2$. Forcing zero baseline offset over wide lag windows systematically underestimates high-frequency bandwidths and flattens the recovered $\nu^\alpha$ exponent; always include a small baseline offset parameter in finite-band Lorentzian fits.
- **Multiplicative two-screen cross-term ($m_1 > 1$)**: For two independent multiplicative gains $I = g_1 g_2$, the combined ACF is $A_{\mathrm{tot}} = A_1 + A_2 + A_1 A_2$, so the narrow component's apparent zero-lag amplitude is $m_{1,\mathrm{app}} = \sqrt{1 + m_2^2} > 1$ (e.g., $1.268$ for $m_2 = 0.78$). Rejecting $m_1 > 1$ or clipping it in an ACF fitter breaks two-screen recovery.
- **Discrete FFT aliasing in synthetic spectrum generation**: When simulating a causal exponential impulse response $h(t) \sim \mathcal{CN}(0, e^{-t/\tau})$ on an FFT grid of length $M$ with oversampling $O = \lceil 12\tau\,\delta\nu\rceil$, setting $M = \max(pN, ON)$ wraps the spectrum endpoints whenever $O \ge p$. Both padding ($M \ge p O N$) and time-step resolution ($M \ge \lceil 20 T / \tau\rceil$) must be enforced independently.
- **Blind initialization & identifiability**: Never seed ACF least-squares fits with true injected values (which masks silent failure on NaN-gapped data) and never include a broadband third Lorentzian whose scale ($\sim 27\,\mathrm{MHz}$) vastly exceeds the fitted lag window ($\sim 0.55\,\mathrm{MHz}$), as its width hits bounds on $> 85\%$ of trials.
- **Finite-scintle realization scatter**: Even on a $50\,\mathrm{MHz}$ band with a $60\,\mathrm{kHz}$ broad component, individual realizations exhibit $\sim 20\text{–}30\%$ scatter in recovered $\gamma_2$; ensemble recovery and quantile reporting are essential for unbiased estimator validation.

## 5. Transferable Use Cases (Where Else This Applies)

- Constraining transverse emission sizes and plasma-lens distances in repeating and non-repeating FRBs, magnetars, and giant-pulse pulsars.
- Analyzing RFI-gapped radio/X-ray/optical power spectra or dynamic spectra where exact zero-padded masked autocovariances are required.
- Testing multi-scale spectral estimators and instrumental-scallop systematics (e.g., CHIME, MeerKAT, FAST, ASKAP) via causal synthetic scintillation ensembles before applying them to real observations.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import scintillation as sc
from astrolab import spectral_acf as sacf

# 1. Two-screen coherence ceiling & lateral emission size at h = 11 kpc
geom = sc.two_screen_geometry(
    distance_m=65.189 * sc.MPC_TO_M,
    d_earth_s1_m=0.64 * sc.KPC_TO_M,
    d_s2_source_m=11.0 * sc.KPC_TO_M,
    nu_hz=600.0 * sc.MHZ_TO_HZ,
    bw1_hz=6.0 * sc.KHZ_TO_HZ,
    bw2_hz=124.0 * sc.KHZ_TO_HZ,
)
lens = sc.screen_resolution_scale(11.0 * sc.KPC_TO_M, 600.0 * sc.MHZ_TO_HZ, 124.0 * sc.KHZ_TO_HZ)
r_em_km = float(sc.invert_source_size_from_modulation(0.78, lens["coherence_scale_m"])) / sc.KM_TO_M

# 2. Synthesize a masked scintillated spectrum and compute its exact linear FFT ACF
rng = np.random.default_rng(42)
spec = sc.simulate_scintillated_spectrum(16384, 762.94, 60.3e3, rng, n_patches=1)
mask = np.ones(spec.size, dtype=bool)
mask[4000:5200] = False
acf_out = sacf.masked_spectral_acf(spec, df_hz=762.94, mask=mask, max_lag_bins=600)
```
