# Galactic Multi-Messenger Population Synthesis & Survey Selection

- **Domain**: Population Inference & Survey Selection
- **Tags**: `galactic-astrophysics`, `multi-messenger`, `relativistic-jets`, `compact-objects`, `cosmic-rays`, `monte-carlo`
- **Source Reproduction(s)**: `reproductions/2024_quiescent_bhxb_multimessenger/`
- **Primary Reference(s)**: Kantzas & Calore (2024), *A&A* 690, A87 (`DOI: 10.1051/0004-6361/202450122`, `arXiv:2406.11981`)
- **Linked Toolkit Components**: `astrolab.galactic_population`, `astrolab.relativistic_spectra`, `astrolab.survey_selection`, `astrolab.jet_thermodynamics`, `astrolab.jet_synchrotron`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`, `astrolab.cr_transport`
- **Verification Level**: `L4`
- **Related Playbooks**: [Relativistic Jet Mass-Loading & Enthalpy](relativistic_jet_mass_loading.md), [Galactic CR Transport](thin_disk_cr_transport.md), [Hadronic Gamma-Ray Emission](hadronic_pp_gamma_emission.md)

---

## 1. Problem & Physical Setting

Estimating the cumulative Galactic diffuse emission and individual point-source detectability of a faint, relativistic source class (such as quiescent black hole X-ray binaries, microquasars, or jetted compact binaries) requires coupling four distinct layers into a single, dimensionally consistent Monte Carlo pipeline:

1. **Normalized 3D Galactic spatial distributions**: Translating target source counts $(N_{\mathrm{disc}}, N_{\mathrm{bulge}}, N_{\mathrm{GC}})$ into exact 3D number densities $n(\mathbf{x})$ across exponential/Lorimer discs, Galactic Centre cores, and triaxial boxy bulges, then sampling positions without rejection-bottleneck bias and projecting them to heliocentric Galactic coordinates $(l, b, d)$.
2. **Two-sided relativistic spectral transformations**: Rescaling a reference broadband spectral energy distribution $S_{\mathrm{ref}}(\nu)$ across distance $d$, intrinsic mass/luminosity scaling, and viewing angle $\theta$ while properly separating the approaching and receding relativistic jet components ($\delta_+^k$ vs. $\delta_-^k$) and avoiding unphysical orientation-prior biases.
3. **Multi-instrument sky-region selection and detectability**: Accumulating chunked population spectra over wrapped Galactic longitude/latitude survey masks, converting cleanly between sky-integrated flux ($\mathrm{erg\,s^{-1}\,cm^{-2}}$) and solid-angle intensity ($\mathrm{erg\,s^{-1}\,cm^{-2}\,sr^{-1}}$), and testing individual sources against piecewise energy-dependent instrument sensitivities without missing interior crossings.
4. **Independent multi-messenger consistency checks**: Cross-checking population photon and neutrino envelopes against all-flavour neutrino templates (respecting per-flavour vs. all-flavour conventions) and auditing whether the same population's escaping cosmic-ray protons are consistent with steady-state Galactic thin-disc transport.

This playbook distills the reusable mathematical framework, exact volume identities, beaming recursion operators, survey selection algorithms, and failure boundaries validated at L4.

---

## 2. Governing Equations & Unit Conventions

Spatial coordinates use kiloparsecs (`kpc`) in a right-handed Galactocentric Cartesian frame with the Sun at $(-R_\odot, 0, 0)$ (default $R_\odot = 8.3\,\mathrm{kpc}$), Galactic longitude $l$ increasing toward $+y$ ($l = 0^\circ$ toward the Galactic Centre), and latitude $b \in [-90^\circ, 90^\circ]$. Spectral energy distributions use Gaussian CGS energy fluxes $\nu F_\nu$ (`erg s^-1 cm^-2`) vs. frequency $\nu$ (`Hz`) or energy $E$ (`GeV`/`TeV`).

### 2.1 Exact 3D Galactic Spatial Normalizations & Separable Sampling

Given a non-negative dimensionless spatial profile $f(\mathbf{x})$ and target source count $N$, the physical number density is $n(\mathbf{x}) = N_0 f(\mathbf{x})$ with $N_0 = N / V$, where $V = \iiint_\Omega f(\mathbf{x})\,d^3x$. Four standard Galactic components admit exact or high-precision quadrature volumes (`astrolab.galactic_population`):

**1. Lorimer cylindrical disc** ($B > -2$, $C > 0$, $h > 0$, scale radius $R_0$):

$$
f_{\mathrm{disc}}(R, z) = \left(\frac{R}{R_0}\right)^B \exp\!\left[-C\frac{R - R_0}{R_0}\right] \exp\!\left(-\frac{\lvert z\rvert}{h}\right),
$$

whose infinite-domain 3D volume is exact in closed form:

$$
V_{\mathrm{disc}} = 2\pi \cdot 2h \int_0^\infty R\,f_{\mathrm{disc}}(R, 0)\,dR = 4\pi h R_0^2 e^C C^{-(B+2)} \Gamma(B + 2).
$$

Finite cylindrical cuts ($R \le R_{\max}$, $\lvert z\rvert \le z_{\max}$) replace $\Gamma(B+2)$ by the lower incomplete gamma function $\gamma(B+2, C R_{\max}/R_0)$ and $2h$ by $2h(1 - e^{-z_{\max}/h})$. Exact rejection-free sampling draws $u = C R/R_0$ from a truncated $\mathrm{Gamma}(B+2, 1)$ distribution, $\lvert z\rvert$ from a truncated exponential with scale $h$, random sign $\pm 1$, and $\phi \sim U(0, 2\pi)$.

**2. Galactic Centre cylindrical Gaussian** ($\mu_c \ge 0$, $\sigma_c > 0$, height $h_c > 0$):

$$
f_{\mathrm{GC}}(R, z) = \exp\!\left[-\frac{(R - \mu_c)^2}{2\sigma_c^2}\right] \exp\!\left(-\frac{\lvert z\rvert}{h_c}\right),
$$

with exact two-sided 3D volume

$$
V_{\mathrm{GC}} = 4\pi h_c \left[\sigma_c^2 e^{-\mu_c^2/(2\sigma_c^2)} + \sqrt{\frac{\pi}{2}}\,\mu_c \sigma_c\,\mathrm{erfc}\!\left(-\frac{\mu_c}{\sqrt{2}\sigma_c}\right)\right].
$$

Radial sampling uses bracketed Newton–bisection CDF inversion on the exact cumulative distribution (remaining stable even for extreme narrow rings $\mu_c / \sigma_c \sim 10^4$).

**3. Spherical Gaussian bulge** ($r_b > 0$):

$$
f_{\mathrm{sph}}(r) = \exp\!\left(-\frac{r^2}{2 r_b^2}\right),
\qquad
V_{\mathrm{sph}} = 4\pi \int_0^\infty r^2 e^{-r^2/(2r_b^2)}\,dr = (2\pi)^{3/2} r_b^3.
$$

**4. Cao-style triaxial boxy bulge** ($x_0, y_0, z_0 > 0$, optional bar rotation angle $\alpha_{\mathrm{bar}}$ around $z$):

$$
r_s(x, y, z) = \left\{\left[\left(\frac{x}{x_0}\right)^2 + \left(\frac{y}{y_0}\right)^2\right]^2 + \left(\frac{z}{z_0}\right)^4\right\}^{1/4},
\qquad
f_{\mathrm{BB}}(x, y, z) = K_0(r_s),
$$

where $K_0$ is the modified Bessel function of the second kind. Changing to separable coordinates $(x/x_0, y/y_0, z/z_0) = (s\sqrt{1 - \zeta^4}\cos\phi, s\sqrt{1 - \zeta^4}\sin\phi, s\zeta)$ with $s \ge 0$, $\zeta \in [-1, 1]$, $\phi \in [0, 2\pi)$ gives Jacobian $\lvert J\rvert = x_0 y_0 z_0 s^2$ and an **exact closed-form infinite-domain volume**:

$$
V_{\mathrm{BB}} = 4\pi x_0 y_0 z_0 \left(\int_0^\infty s^2 K_0(s)\,ds\right) \left(\int_0^1 \sqrt{1 - \zeta^4}\,d\zeta\right)
= \frac{3\pi^2}{4}\,\mathrm{B}\!\left(\frac{1}{4}, \frac{3}{2}\right) x_0 y_0 z_0.
$$

Because $(s, \zeta, \phi)$ factorizes cleanly, $s$ is sampled via a high-resolution monotone quadrature CDF table for $s^2 K_0(s)$ ($s \in [0, 40]$), $\zeta^4$ is drawn analytically from $\mathrm{Beta}(\tfrac{1}{4}, \tfrac{1}{2})$ with random sign, and $\phi \sim U(0, 2\pi)$, with exact rejection when optional cylindrical cuts $(R_{\max}, z_{\max})$ are imposed.

### 2.2 Two-Sided Relativistic Beaming & Orientation Priors

For a symmetric twin jet with bulk Lorentz factor $\Gamma$ ($\beta = \sqrt{1 - \Gamma^{-2}}$) viewed at angle $\theta \in [0, \pi/2]$ to the line of sight, the approaching ($+$) and receding ($-$) Doppler factors are

$$
\delta_\pm(\theta) = \frac{1}{\Gamma(1 \mp \beta\cos\theta)}.
$$

In log-log spectral space, shifting a positive single-jet template $A(\nu)$ across distance, intrinsic luminosity scale $L_{\mathrm{scale}}$, intrinsic frequency scale $f_{\mathrm{scale}}$, and Doppler boost gives

$$
S_{\mathrm{obs}}(\nu) = \left(\frac{d_{\mathrm{ref}}}{d}\right)^2 L_{\mathrm{scale}}
\left[
\left(\frac{\delta_+}{\delta_{+,\mathrm{ref}}}\right)^k A\!\left(\frac{\nu}{f_{\mathrm{scale}}\,\delta_+ / \delta_{+,\mathrm{ref}}}\right)
+
\left(\frac{\delta_-}{\delta_{+,\mathrm{ref}}}\right)^k A\!\left(\frac{\nu}{f_{\mathrm{scale}}\,\delta_- / \delta_{+,\mathrm{ref}}}\right)
\right],
$$

with $k = 3$ for a stationary continuous jet (`geometry="continuous"`) and $k = 4$ for a single discrete moving plasmoid (`geometry="moving_blob"`).

When only a **two-sided** reference template $S_{\mathrm{ref}}(\nu) = A(\nu) + q^k A(\nu / q)$ ($q = \delta_{-,\mathrm{ref}}/\delta_{+,\mathrm{ref}} < 1$) is available, the single-jet template $A(\nu)$ satisfies the exact functional equation

$$
A(\nu) = S_{\mathrm{ref}}(\nu) - q^k A(\nu / q).
$$

Because $q < 1$ implies $\nu / q > \nu$, `astrolab.relativistic_spectra.boost_two_sided_jet_sed` solves this recursion **downward from high to low frequency** on a subdivision grid aligned with the input nodes (`n_fine = subdiv * (N - 1) + 1`), recovering the two-sided identity to machine precision (`~1e-14`) on realistic 240-node broadband SEDs. Near $\theta_{\mathrm{ref}} \to 90^\circ$ ($q \to 1$, sub-grid shift $s = -\log_{10}(q)/\Delta\log_{10}\nu < 1$), solving $S_i = A_i + q^k[(1 - s)A_i + s A_{i+1}]$ implicitly yields

$$
A_i = \frac{S_i - q^k s\,A_{i+1}}{1 + q^k(1 - s)},
$$

whose denominator is strictly $\ge 1$ and smoothly converges to $S/2$ as $q \to 1$.

**Orientation-prior bias**: Randomly oriented 3D jet axes follow an **isotropic** prior $p(\theta) = \sin\theta$ ($\cos\theta \sim U(0, 1)$), NOT uniform $\theta \sim U(\theta_{\min}, \pi/2)$. Sampling uniform $\theta \in [1^\circ, 90^\circ]$ over-weights aligned jets within $\theta < 17^\circ$ by

$$
\frac{P_{\mathrm{uni}}(\theta < 17^\circ)}{P_{\mathrm{iso}}(\theta < 17^\circ)}
= \frac{16^\circ / 89^\circ}{1 - \cos 17^\circ} = 4.1143,
$$

and inflates approaching-jet Doppler moments $\langle \delta^3 \rangle$ by $4.020\times$ and $\langle \delta^4 \rangle$ by $4.907\times$ at $\Gamma = 3.0$.

### 2.3 Sky Masks, Solid Angles & Exact Sensitivity Crossing

A rectangular Galactic survey window $l \in [l_1, l_2]$ (supporting wrapped intervals such as $[350^\circ, 10^\circ]$ and symmetric $\lvert l\rvert$ or $\lvert b\rvert$ windows) and $b \in [b_1, b_2]$ subtends exact solid angle

$$
\Delta\Omega = \Delta l_{\mathrm{rad}}\,(\sin b_{\max} - \sin b_{\min}),
$$

connecting sky-integrated flux $F = I\,\Delta\Omega$ and average surface intensity $I = F / \Delta\Omega$ (`astrolab.survey_selection`).

To test whether a source with SED $S(\nu)$ is individually detectable against a piecewise log-log sensitivity curve $S_{\mathrm{sens}}(\nu)$ on their overlap band, `sensitivity_crossing_ratio` evaluates $\mathcal{D} = \max_\nu [S(\nu) / S_{\mathrm{sens}}(\nu)]$ on the **union** of both frequency grids (so sensitivity minima between SED nodes are never missed). On boundary intervals where $S$ rises linearly from zero ($S(u) = a + b u$) while $S_{\mathrm{sens}}(u) = S_0 e^{m u}$ varies exponentially in $u = \log_{10}\nu$, the exact interior stationary point

$$
u_* = \frac{1}{m} - \frac{a}{b}
$$

is evaluated analytically alongside segment endpoints.

### 2.4 Galactic Cosmic-Ray Power Closure Cross-Check

When a jet population injects non-thermal protons with kinetic-energy spectrum $dN/dT \propto E_{\mathrm{tot}}^{-p}\exp(-T/E_{\max})$ for $T \ge T_{\min}$ ($T = \sqrt{p^2 c^2 + m_p^2 c^4} - m_p c^2$), the momentum-space injection spectrum must include the Jacobian $dT/dp = \beta$ and be normalized to **kinetic energy power** (not particle number):

$$
q(p) = \beta\,\frac{dN}{dT},
\qquad
\int_{p(T_{\min})}^{\infty} T(p)\,q(p)\,dp = f_{\mathrm{esc}}\,P_p.
$$

Feeding the Lorimer surface density $\Sigma(R) = N_{0,d}\int_{-\infty}^{\infty} f_{\mathrm{disc}}(R, z)\,dz$ and $q(p)$ into `astrolab.cr_transport.solve_thin_disk_density` yields an independent axisymmetric thin-disc proton flux $J_p(R_\odot, T)$ that can be audited directly against the exact local 1D slab limit $J_{\mathrm{slab}} = (c/4\pi)\,\Sigma(R_\odot)\,q(p)\,H/(2D)$ and observed Galactic CR proton spectra.

---

## 3. Workflow & API Recipe

```python
import math
import numpy as np
from astrolab import galactic_population as gp
from astrolab import relativistic_spectra as rs
from astrolab import survey_selection as ss

rng = np.random.default_rng(42)

# 1. Exact 3D volumes & separable population sampling (disc + triaxial boxy bulge)
v_disc = gp.lorimer_disk_volume(r_scale_kpc=8.3, height_kpc=0.18, radial_index=1.9, radial_decay=5.0)
v_bb = gp.boxy_k0_volume_exact(x0_kpc=0.69, y0_kpc=0.29, z0_kpc=0.27)
xyz_disc = gp.sample_lorimer_disk(120_000, r_scale_kpc=8.3, height_kpc=0.18, rng=rng)
xyz_bulge = gp.sample_boxy_k0(10_000, x0_kpc=0.69, y0_kpc=0.29, z0_kpc=0.27, rng=rng)

xyz = np.vstack([xyz_disc, xyz_bulge])
lon, lat, dist_kpc = gp.galactocentric_to_galactic(xyz, r_sun_kpc=8.3, lon_wrap="signed")

# 2. Paired isotropic vs. uniform orientation priors
theta_iso = rs.sample_inclination_angle(len(dist_kpc), distribution="isotropic", rng=rng)
theta_uni = rs.sample_inclination_angle(
    len(dist_kpc), distribution="uniform", min_angle_rad=math.radians(1.0), rng=rng
)

# 3. Chunked two-sided relativistic boosting across multiple Galactic ROI masks
masks = {
    "integral": ss.rectangular_sky_mask(lon, lat, (0.0, 47.5), (0.0, 47.5), abs_lon=True, abs_lat=True),
    "hawc_in": ss.rectangular_sky_mask(lon, lat, (43.0, 73.0), (0.0, 2.0), abs_lat=True),
}

def eval_batch(idx: np.ndarray) -> np.ndarray:
    return rs.boost_two_sided_jet_sed(
        nu_hz, template_sed, nu_hz,
        gamma_bulk=1.8,
        viewing_angle_rad=theta_iso[idx],
        ref_viewing_angle_rad=math.radians(51.0),
        distance_kpc=dist_kpc[idx],
        ref_distance_kpc=1.06,
        geometry="continuous",
        include_counterjet=True,
        template_frame="two_sided",
        bounds="zero",
    )

roi_spectra = ss.accumulate_region_spectra(len(dist_kpc), nu_hz.size, masks, eval_batch, chunk_size=2048)

# 4. Exact union-grid point-source sensitivity crossing ratio
det_ratio = ss.sensitivity_crossing_ratio(nu_hz, source_sed, nu_sens, sens_flux)
```

---

## 4. Failure Boundaries & Numerical Pitfalls

| Pitfall / Boundary | Quantitative Impact | Required Safeguard |
|---|---|---|
| **One-sided vs. two-sided vertical disc integral** | Omitting $\int_{-\infty}^\infty e^{-\lvert z\rvert/h}\,dz = 2h$ doubles the disc density $N_{0,d}$ (`1041.99` vs. exact `520.99 kpc^-3`) | Always verify 3D normalization against independent numerical quadrature (`lorimer_disk_volume`) |
| **Dimensional inconsistency in Gaussian core normalization** | Integrating a 1D unit-normalized Gaussian $\mathcal{N}(\mu,\sigma)$ over one-sided $z \ge 0$ gives units $\mathrm{kpc}^{-2}$ (`98040`) vs. dimensionless shape integration (`50781.4 kpc^-3`) | Keep dimensionless shape functions $f(\mathbf{x})$ separate from dimensional $N_0 = N/V$ with explicit $\mathrm{kpc}^{-3}$ units |
| **Spherical Gaussian substitution error** | Substituting $u = r^2/(2r_b^2)$ incorrectly as $\int x^2 e^{-x}\,dx = 2$ instead of $\int x^2 e^{-x^2}\,dx = \sqrt{\pi}/4$ under-normalizes $N_{0,\mathrm{sph}}$ by `4.5135x` | Use exact $V_{\mathrm{sph}} = (2\pi)^{3/2} r_b^3$ (`spherical_gaussian_volume`) and cross-check via 1D quadrature |
| **Triaxial boxy-bulge quadrature truncation** | Approximate numerical integration can drift by `3.4%–3.7%` (`7420` vs. exact `7152.32 kpc^-3` infinite / `7173.89` cylindrical cut) | Use the closed-form $V_{\mathrm{BB}} = \frac{3\pi^2}{4}\mathrm{B}(\tfrac{1}{4},\tfrac{3}{2}) x_0 y_0 z_0$ (`boxy_k0_volume_exact`) and separable $(s,\zeta,\phi)$ sampling |
| **Uniform $\theta$ vs. isotropic $\cos\theta$ viewing-angle prior** | Uniform $\theta \in [1^\circ, 90^\circ]$ inflates $P(\theta < 17^\circ)$ by `4.1143x`, $\langle\delta^3\rangle_{\Gamma=3}$ by `4.020x`, SPI detections by `2.9x`, and CTAO ($\Gamma=3$) detections by `6.1x` | Default to `distribution="isotropic"` ($\cos\theta \sim U(0,1)$); run paired uniform-vs-isotropic trials whenever comparing with legacy pipelines |
| **Fixed-frequency counter-jet division on curved SEDs** | Dividing $S_{\mathrm{ref}}(\nu)$ by $1 + q^k$ ignores the $\nu/q$ shift and introduces `>12%` error near spectral breaks; naive explicit recursion clips near $\theta_{\mathrm{ref}} \to 90^\circ$ | Use aligned downward recursion with sub-grid implicit closure (`boost_two_sided_jet_sed`, `< 1e-13` on aligned 240-node grids; note finite-support boundary effect at $\nu_{\max}$ if $S(\nu_{\max}) > 0$) |
| **IceCube per-flavour vs. all-flavour neutrino convention** | IceCube (2023, Table 1) quotes sky-integrated **per-flavour** ($\nu_\mu + \bar{\nu}_\mu$) flux (`21.8e-12 TeV cm^-2 s^-1` at 100 TeV); omitting the `3x` factor overstates all-flavour source fractions by `3x` | Explicitly multiply per-flavour templates by `3` (`1.048e-10 erg s^-1 cm^-2` at 100 TeV for $\pi^0$) before comparing against all-flavour model predictions |
| **Sensitivity crossing evaluated only on coarse SED nodes** | Evaluating $S(\nu)/S_{\mathrm{sens}}(\nu)$ only on SED grid points or omitting interior stationary points on zero-flux edges misses narrow sensitivity troughs by `>10x` | Always evaluate on the union frequency grid and solve the exact interior stationary point $u_* = 1/m - a/b$ (`sensitivity_crossing_ratio`) |
| **Unweighted number vs. energy CR injection normalization** | Dropping the energy factor $E$ in $\int E\,Q(E)\,dE = P_p$ shifts an $E^{-2}$ spectrum on $[1\,\mathrm{GeV}, 36\,\mathrm{TeV}]$ by `10.49 GeV` and breaks dimensional closure | Normalize directly in kinetic energy $\int T\,q(p)\,dp = f_{\mathrm{esc}} P_p$ with Jacobian $q(p) = \beta\,dN/dT$ and verify $\int T q\,dp$ independently |
| **Proprietary single-source SED vs. semi-analytic surrogate** | When the original multi-zone radiative transfer code is unpublished, a semi-analytic jet template can match X-ray/10 GeV benchmarks within `~15%` while differing by `5–9x` in GeV–TeV population totals or radio $\log N$–$\log S$ | Label population SEDs explicitly as semi-analytic surrogates, benchmark against lossless vector-extracted curves across every band, and separate exact L4 geometry/beaming/CR audits from partial surrogate fluxes |
