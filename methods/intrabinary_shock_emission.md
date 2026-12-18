# Intrabinary Shock Emission & Companion Irradiation

- **Domain**: Compact Objects & Timing
- **Tags**: `compact-objects`, `radiative-processes`, `particle-acceleration`, `numerical-methods`
- **Source Reproduction(s)**: `reproductions/2016_spider_pulsar_intrabinary_shock/`
- **Primary Reference(s)**: Romani & Sanchez (2016), *ApJ* 828, 7 (`arXiv:1606.03518`); Roberts et al. (2014), *AN* 335, 313 (`arXiv:1402.5507`); Cantó, Raga & Wilkin (1996), *ApJ* 469, 729; Komissarov & Lyutikov (2011), *MNRAS* 414, 2017; Bogovalov et al. (2012), *MNRAS* 419, 3426; Eggleton (1983), *ApJ* 268, 368; Cardelli, Clayton & Mathis (1989), *ApJ* 345, 245
- **Linked Toolkit Components**: `astrolab.intrabinary_shock`, `astrolab.irradiated_companion`
- **Verification Level**: `L4`

## 1. Core Idea (What Problem It Solves)

In "spider" millisecond pulsar binaries—black widows (BWs, $M_C \lesssim 0.05\,M_\odot$) and redbacks (RBs, $M_C \sim 0.1\text{–}0.4\,M_\odot$)—the relativistic pulsar wind collides with the companion star's wind or magnetosphere to form a thin, relativistic **intrabinary shock (IBS)**. Modeling both the beamed synchrotron X-ray emission from the swept-back shock and the reprocessed optical heating of the tidally distorted companion resolves two coupled observational diagnostics:

1. **3D Coriolis-swept IBS synchrotron X-ray morphology (`astrolab.intrabinary_shock`)**: Solves the exact Cantó, Raga & Wilkin (1996) momentum-balance contact surface for arbitrary wind momentum-flux ratio $\beta = \dot{M}_W v_W c / \dot{E}$, applies orbital Coriolis sweep-back parameterized by $v_{\rm Rel} = v_W / v_{\rm orb}$, evaluates oblique relativistic MHD shock jumps (Komissarov & Lyutikov 2011) and tangential bulk re-acceleration (Bogovalov et al. 2012), and synthesizes 2D phase–inclination $(\phi_B, i)$ X-ray skymaps and orbital light curves. The transition from $\beta < 1$ (shock wrapping the companion) to $\beta > 1$ (shock wrapping the pulsar) flips the double-peaked X-ray maximum by half an orbit ($\phi_B \approx 0 \to \phi_B \approx 0.5$), while finite $v_{\rm Rel}$ breaks the peak-height symmetry.
2. **3D Roche-lobe companion irradiation, optical phase shifts & evaporation budgets (`astrolab.irradiated_companion`)**: Builds an exact 3D Roche equipotential mesh with gravity darkening, computes direct pulsar irradiation versus swept-back IBS reprocessing across the companion day side, synthesizes limb-darkened multi-band optical light curves to measure trailing-hemisphere phase shifts $\Delta\phi < 0$ and heating power penalties $L_H / L_{\rm direct}$, and pairs timing mass-function closure with companion evaporation timescales $\tau_{\rm evap}$, dipole channeling thresholds $B_C$, and the Roberts et al. (2014) shock-flux interception scaling $(\dot{E}/d^2)(R_L/2a)^2$.

## 2. Mathematical & Physical Formulation

All dimensional calculations use CGS units (`cm`, `s`, `g`, `G`, `erg`, `K`), with binary geometry in units of orbital separation $a$ (or shifted wind separation $d$) in a right-handed counter-clockwise orbital frame ($\vec{\Omega} = +\hat{z}$, pulsar at $(0, 0, 0)$, companion at $(+1, 0, 0)$ moving toward $+\hat{y}$, observer direction $\hat{k}(\phi_B, i) = (\sin i \cos 2\pi\phi_B,\; -\sin i \sin 2\pi\phi_B,\; \cos i)$ so $\phi_B = 0$ is pulsar inferior conjunction and $\phi_B = 0.25$ views the trailing $-y$ face).

### Exact Cantó–Raga–Wilkin (1996) Thin-Shell Surface & Coriolis Sweep (`astrolab.intrabinary_shock`)

For two isotropic winds with momentum-flux ratio $\beta = \dot{M}_W v_W c / \dot{E}$, the axisymmetric momentum-balance contact discontinuity satisfies the exact implicit relation between polar angles $\theta$ (measured from the companion–pulsar axis at the companion) and $\theta_1$ (measured at the pulsar):

$$
\theta \cot\theta = 1 + \beta\left(\theta_1 \cot\theta_1 - 1\right), \qquad
\frac{r(\theta)}{d} = \frac{\sin\theta_1}{\sin(\theta + \theta_1)}, \qquad
\frac{r_0}{d} = \frac{1}{1 + \sqrt{\beta}}.
$$

The asymptotic opening angle $\theta_\infty(\beta)$ satisfies $\theta_\infty - \tan\theta_\infty = \pi / (1 - \beta)$ (with $\theta_\infty(1) = \pi/2$ and exact duality $\theta_\infty(\beta) + \theta_\infty(1/\beta) = \pi$). Shifting the effective companion wind origin toward $L_1$ by $\lambda r_{\rm nose}$ (kept distinct from the companion occultation sphere $r_{\rm equiv}$) accounts for finite companion radius, while orbital motion sweeps the shock clockwise (opposite to orbital rotation) in the orbital plane as a function of $v_{\rm Rel} = v_W / v_{\rm orb}$:

$$
\delta\phi_{\rm printed}(r_c) = \frac{r_c}{2\pi d\, v_{\rm Rel}}, \qquad
\delta\phi_{\rm kinematic}(r_c) = \frac{r_c - r_{c,\rm nose}}{d\, v_{\rm Rel}}.
$$

When sweep-back winds the trailing wing strongly, downstream shock segments can cross $\sin\delta_1 = \hat{r}_p \cdot \hat{n} \le 0$ and become shadowed by the inner shock; enforcing monotonic first-tangent truncation along each azimuth prevents unphysical downstream re-illumination.

### Oblique Relativistic MHD Jump, Equatorial Wind & Exact CGS Synchrotron Cooling

For a cold magnetized pulsar wind with upstream magnetization $\sigma$ striking the shock at obliquity angle $\delta_1$ (angle between upstream ray and shock tangent), the Komissarov & Lyutikov (2011) jump conditions give the compression ratio $\chi(\sigma)$, downstream deflection angle $\delta_2$, and bulk Lorentz factor $\Gamma_2$:

$$
\chi(\sigma) = \frac{1 + 2\sigma + \sqrt{16\sigma^2 + 16\sigma + 1}}{6(1 + \sigma)}, \qquad
\tan\delta_2 = \chi \tan\delta_1, \qquad
\Gamma_2 = \frac{1}{\sqrt{1 - \chi^2}\,\sin\delta_1}.
$$

Tangential bulk acceleration along the swept shock follows $\Gamma_\parallel(r) = \Gamma_{\parallel,0}(1 + \Delta r / r_0)$ anchored at the swept apex (Bogovalov et al. 2012), and an anisotropic equatorial pulsar wind $W(\theta_p) = C_n \sin^n\theta_p$ carries exact unit-sphere normalizations $C_0 = 1$, $C_2 = 3/2$, and $C_4 = 15/8$.

With post-shock magnetic field $B_{\rm IBS} \approx 3 B_{\rm LC}(r_{\rm LC}/r_s) \propto B_s P^{-2} r_s^{-1}$ (yielding $B_{\rm IBS} = 19.5\,\mathrm{G}$ for fiducial $B_s = 10^8\,\mathrm{G}, P = 3\,\mathrm{ms}, r_s = 10^{11}\,\mathrm{cm}$), first-principles CGS synchrotron radiation at photon energy $E = h\nu_c$ ($\nu_c = \frac{3}{4\pi}\gamma^2 \frac{e B}{m_e c}\sin\alpha$) gives the electron Lorentz factor and cooling time:

$$
\gamma(E, B) = \sqrt{\frac{4\pi m_e c\, E}{3 h e B \sin\alpha}}, \qquad
t_{\rm syn}(E, B) = \frac{\gamma m_e c^2}{P_{\rm syn}} = \frac{6\pi m_e c}{\sigma_T B^2 \gamma\, \langle\sin^2\alpha\rangle},
$$

where $\langle\sin^2\alpha\rangle = 2/3$ for pitch-angle-averaged losses ($t_{\rm syn,iso} = 37.4\,\mathrm{s}$ at $1\,\mathrm{keV}, 19.5\,\mathrm{G}$) and $\sin^2\alpha = 1$ for perpendicular pitch angle ($t_{\rm syn,\perp} = 24.9\,\mathrm{s}$). Both exceed the orbital light-crossing time $a/c = 3.34\,\mathrm{s}$ and relativistic sound-crossing time $a/(c/3) = 10.0\,\mathrm{s}$, placing $1\,\mathrm{keV}$ X-ray electrons firmly in the **slow-cooling** regime.

### 3D Roche-Lobe Companion Irradiation, Optical Synthesis & Evaporation (`astrolab.irradiated_companion`)

On the synchronous Roche equipotential surface with mass ratio $q = M_P / M_C$ and fill factor $f_1 = r_{\rm nose} / r_{L_1}$, local gravity darkening scales $T_{\rm base} = T_{\rm pole} (g / g_{\rm pole})^{\beta_g}$, and the effective temperature under incident flux $F_{\rm inc}$ obeys exact $T^4$ linearity:

$$
T_{\rm eff}^4 = T_{\rm base}^4 + \frac{F_{\rm inc}}{\sigma_{\rm SB}} = T_{\rm base}^4 + L_H\, f_{\rm unit}(\vec{x}),
$$

allowing closed-form inversion of the heating luminosity $L_H$ required to match any target flux-weighted day-side temperature $T_D$ without root-finding drift. Reprocessed IBS heating distributes shocked pulsar-wind power from each visible shock facet onto companion facets with solid-angle obliquity $\cos\chi_{\rm comp} > 0$, contrasting power-conserving prompt beaming ($f_{\rm beam} \propto \exp[-\Delta\psi^2 / (2\sigma_r^2)]$ normalized per facet) against the Romani & Sanchez $1/\Gamma_2$-weighted prescription and isotropic shock emission.

Companion mass-loss and timing mass-function closure follow directly from orbital observables ($P_b, x = a_1\sin i / c, i, \dot{E}, \beta, v_{\rm Rel}$):

$$
f_M = \frac{4\pi^2 (c x)^3}{G P_b^2} = \frac{M_C \sin^3 i}{(1 + q)^2}, \qquad
v_{\rm orb} = (1 + q)\frac{2\pi c x}{P_b \sin i}, \qquad
\dot{M}_W = \frac{\beta \dot{E}}{c v_W} = \frac{\beta \dot{E}}{c\, v_{\rm Rel} v_{\rm orb}}, \qquad
\tau_{\rm evap} = \frac{M_C}{\dot{M}_W}.
$$

Across spider populations, the geometric fraction of pulsar spin-down power intercepted by a companion-sized shock scales with the Eggleton (1983) Roche-lobe radius $R_L(1/q)/a$ as $f_\Omega = (R_L / 2a)^2$ (Roberts et al. 2014), giving a $\gtrsim 4\times$ geometric boost for redbacks ($f_\Omega \approx 1.3\text{–}1.8\%$) over black widows ($f_\Omega \approx 0.29\text{–}0.30\%$).

## 3. Assumptions & Failure Boundaries

- **Physical regime where it holds**: Thin-shell ballistic/momentum-balance IBS with negligible radiative collapse, slow-cooling synchrotron X-ray emission in the $0.3\text{–}10\,\mathrm{keV}$ band, synchronous circular Roche-lobe companion, and locally thermalized companion day-side reprocessing without horizontal atmospheric circulation.
- **Asymptotic / analytic limits verified across unit tests and `verify.py`**:
  - Exact CRW96 implicit residual $< 1.2\times 10^{-13}$, stagnation radius $r_0/d = 1/(1+\sqrt{\beta})$ to $1.8\times 10^{-8}$, exact duality $\theta_\infty(\beta)+\theta_\infty(1/\beta)=\pi$ to $4.4\times 10^{-16}$, and inner ($r/d \le 2$) Eq. (28) approximation error $< 1\%$.
  - Exact Komissarov & Lyutikov (2011) limits $\chi(0)=1/3$, $\chi(\sigma\to\infty)\to 1$, $\chi(\sigma=1)=0.7277$, exact wind normalizations ($1, 3/2, 15/8$), and exact $T_D = 9000.0\,\mathrm{K}$ flux-weighted closure across all heating branches.
  - Smooth monotonic $\beta < 1 \to \beta > 1$ X-ray peak flip (`0.156 -> 0.381` at $v_{\rm Rel} = 3$), true same-phase eclipse depth increasing from `27.5%` ($\beta = 0.1$) to `89.2%` ($\beta = 10$), and positive trailing-minus-leading heating asymmetry ($+178.9\,\mathrm{K}$ area-weighted on PSR J2215+5135) producing strictly negative optical phase shifts ($\Delta\phi_V < 0$) that vanish monotonically as $v_{\rm Rel} \to \infty$.
- **Regimes where it breaks down or becomes biased**:
  - **Model-atmosphere vs. blackbody optical calibration**: Monochromatic Planckian BVR passbands underestimate absolute heating luminosities relative to full PHOENIX/ICARUS atmosphere grids (`1.44x–2.27x` lower $L_H$ on PSR J2215+5135, with a `1.12 mag` distance-modulus offset) and slightly compress V-band amplitudes (`1.20 mag` vs. `~1.5 mag`).
  - **$\eta > 1$ power crisis vs. optical phase-shift tension**: On PSR J2215+5135, power-conserving prompt IBS yields $\eta = L_H/\dot{E} = 0.68$ and $\Delta\phi_V = -0.0182$, whereas $1/\Gamma_2$-weighted prompt IBS reproduces $\eta = 1.07 > 1$ at the cost of overshooting the observed optical shift ($\Delta\phi_V = -0.0262$ vs. $-0.0089\text{ to }-0.0140$). Conversely, kinematic-radians sweep matches the optical shift ($\Delta\phi_V = -0.0091$) at $v_{\rm Rel} = 0.283$ but over-winds the X-ray shock so the nominal $v_{\rm Rel}=0.28$ X-ray fit collapses to flat ($c_1=0$), needing $v_{\rm Rel} \approx 1.5$ ($\chi^2 = 19.8$) to recover the Chandra peak.
  - **Residual X-ray mismatch & magnetospheric ducting**: Even where the IBS template improves heavily over a flat rate (PSR J2129–0429, $\Delta\chi^2 = +1049$), remaining structure around the inter-peak bridge ($\chi_{\rm red}^2 = 8.0$) signals unmodeled emission, orbit-to-orbit variability, or magnetic ducting onto companion poles ($B_C > 22.6\,\mathrm{G}$ on J2215+5135).

## 4. Implementation Pitfalls & Paper Omissions

- **107× synchrotron cooling-time discrepancy in Romani & Sanchez (2016) §2**: The printed paper writes $\gamma = 5\times 10^4 (E/B)^{1/2}$ and $\tau_{\rm cool} = 30\,E^{-1/2} B^{-3/2}\,\mathrm{s}$ (`0.35 s` at $1\,\mathrm{keV}, 19.5\,\mathrm{G}$), concluding that X-ray electrons are fast-cooling. First-principles CGS synchrotron physics yields $\gamma = 5.43\times 10^4$ and $t_{\rm syn} = 37.4\,\mathrm{s}$ (isotropic pitch-angle losses) or $24.9\,\mathrm{s}$ ($\sin\alpha = 1$)—longer than both $a/c = 3.34\,\mathrm{s}$ and $a/(c/3) = 10.0\,\mathrm{s}$, placing $1\,\mathrm{keV}$ emission in the **slow-cooling** regime. Keep exact CGS cooling as the default and expose the printed formula only as an explicit comparison mode.
- **Missing $(1+q)$ factor & mass-function reconciliation in §5**: The printed evaporation equation (`ms_v1.tex` L592) omits $(1+q)$ in the denominator of $\dot{M}_W$, inflating $\dot{M}$ by $6.94\times$ if coded verbatim. Simultaneously, the paper's quoted $v_W = 115\,\mathrm{km\,s^{-1}}$ matches $q = 5.94$, which via the timing mass function implies $M_C = 0.178\,M_\odot$ and $\tau_{\rm closed} = 104.7\,\mathrm{Myr}$, whereas enforcing $M_C = 0.23\,M_\odot$ closes at $q = 6.88, M_P = 1.58\,M_\odot, v_W = 130.6\,\mathrm{km\,s^{-1}}, \tau_{\rm evap} = 153.3\,\mathrm{Myr}$. Always check orbital mass-function closure explicitly and guard against unphysical superluminal velocities ($v_1, v_{\rm orb}, v_W < c$).
- **Equatorial wind normalization & small-angle MHD deflection**: Romani & Sanchez §2 prints prefactor `3` instead of the exact unit-sphere normalization `3/2` for a $\sin^2\theta_p$ pulsar wind (doubling total spin-down power if integrated directly), and prints the small-angle approximation $\delta_2 = \arctan(\chi\delta_1)$ instead of Komissarov & Lyutikov's exact $\tan\delta_2 = \chi\tan\delta_1$ ($14.3^\circ$ error at $\delta_1 = 60^\circ, \sigma = 1$).
- **Downstream tail re-illumination under strong sweep-back**: Testing only local $\sin\delta_1 > 0$ allows strongly wound tails (`kinematic_radians` at low $v_{\rm Rel}$) to curve back past $2\pi$ and re-illuminate unphysically. Enforcing monotonic first-tangent masking along each azimuth (`np.logical_or.accumulate(raw_sin_d1 <= 0.0, axis=0)`) eliminates spurious downstream emission.
- **Separating true eclipse depth from beaming deficit**: Comparing $F(\phi_B = 0)$ against the orbital peak mixes geometric companion occultation with relativistic beaming away from the observer. Always evaluate both eclipsed and uneclipsed light curves at $\phi_B = 0$ to measure the true geometric eclipse fraction $1 - F_{\rm ecl}(0) / F_{\rm no\text{-}ecl}(0)$.

## 5. Transferable Use Cases (Where Else This Applies)

- Orbital X-ray light-curve modeling, $\beta$ inversion (companion-wrapped vs. pulsar-wrapped shock topology), and Coriolis sweep-back diagnostics for black widow, redback, and transitional millisecond pulsars.
- Asymmetric optical heating, trailing-hemisphere phase shifts, and companion mass-loss budgets in irradiated spider binaries and compact gamma-ray binaries.
- Colliding-wind binary (WR+O / $\gamma$-ray binary) thin-shell shock surfaces with orbital aberration, oblique relativistic MHD jump conditions, and geometric occultation.

## 6. Minimal Usage Example

```python
import numpy as np
from astrolab import intrabinary_shock as ibs
from astrolab import irradiated_companion as ic

# 1. Exact CGS cooling vs. CRW96 swept-back 3D IBS mesh & X-ray orbital light curve
b_ibs = float(ibs.post_shock_magnetic_field_g(b_surface_g=1.0e8, spin_period_s=3.0e-3, shock_radius_cm=1.0e11))
gamma_e, t_syn_s = ibs.synchrotron_cooling_exact_cgs(1.0, b_ibs, pitch_angle_mode="isotropic")
mesh = ibs.ibs_surface_mesh(
    beta=0.5, v_rel=0.28, n_theta=36, n_phi=48, sigma=1.0, wind_power=2, r_companion_over_a=0.22
)
phases = np.linspace(0.0, 1.0, 120, endpoint=False)
lc_ecl = ibs.ibs_xray_light_curve(mesh, phases, inclination_rad=np.deg2rad(89.0), include_eclipse=True)
lc_no = ibs.ibs_xray_light_curve(mesh, phases, inclination_rad=np.deg2rad(89.0), include_eclipse=False)
print(f"B_IBS={b_ibs:.1f} G, t_syn={float(t_syn_s):.1f} s, peak_phase={phases[np.argmax(lc_ecl)]:.3f}")

# 2. 3D Roche-lobe companion mesh, swept IBS heating & BVR optical phase shift
comp = ic.roche_lobe_surface_mesh(q_mass_ratio=5.94, filling_factor=0.905, n_theta=24, n_phi=36)
a_cm = 1.06e11
heat = ic.ibs_heating_temperature_map(comp, mesh, t_night_k=6416.0, l_heat_erg_s=5.0e34, a_cm=a_cm)
lc_bvr = ic.synthesize_companion_light_curves(
    comp, heat.t_eff_k, phases, np.deg2rad(83.0), a_cm, distance_kpc=3.0, a_v_mag=0.79
)
dphi_v = ic.measure_optical_max_phase_shift(phases, lc_bvr["V"])
print(f"V-band optical max phase shift dphi_V = {dphi_v:+.4f}")
```
