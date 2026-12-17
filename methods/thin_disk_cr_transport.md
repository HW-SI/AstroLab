# Galactic CR Transport

- **Domain**: Particle Transport & Escape
- **Tags**: `cosmic-rays`, `supernova-remnants`, `particle-acceleration`, `particle-transport`, `radiative-processes`, `galactic-astrophysics`, `differential-equations`, `compact-objects`
- **Source Reproduction(s)**: `reproductions/2024_star_clusters_knee_ankle/`, `reproductions/2025_microquasar_cr_diffusion_halo/`, `reproductions/2021_snr_cr_proton_electron_escape/`
- **Primary Reference(s)**: Cristofari, Blasi & Caprioli (2021), *A&A* 650, A62 (`arXiv:2103.02375`); Bhadra, Thoudam, Nath & Sharma (2024), *ApJ* 961(2), 215 (`arXiv:2312.06992`); Thoudam & Hörandel (2014), *A&A* 567, A33; Ohira (2025), *MNRAS* 541(3), 2434 (`arXiv:2410.22976`); Ohira, Murase & Yamazaki (2011), *MNRAS* 410, 1577
- **Linked Toolkit Components**: `astrolab.spherical_blast_wave`, `astrolab.diffusive_shock_acceleration`, `astrolab.momentum_characteristics`, `astrolab.cr_kinematics`, `astrolab.cr_transport`, `astrolab.cr_composition`, `astrolab.cr_diffusion_3d`, `astrolab.spherical_projection`
- **Verification Level**: `L4` (analytic shock/DSA limits, DOP853 variational ODE characteristic agreement to `< 1e-9`, probe & production particle-number conservation, exact escape & global second-moment identities, three-way quadrature/closed-form equivalence, 2D-to-3D projection closure, resolution convergence)

## 1. Core Idea (What Problem It Solves)

Unifies the three complementary semi-analytic stages of the Galactic cosmic-ray (CR) lifecycle—from time-dependent shock acceleration and cumulative source release, through finite-age local 3D halo diffusion, to steady Galactic thin-disk transport:

$$\text{Observed CR / }\gamma\text{-ray spectrum} = \text{Time-Dependent Source Release} \otimes \text{Local / Galactic Diffusive Transport} \otimes \text{Spatial Selection}.$$

1. **Time-Dependent SNR Acceleration, Cooling & Cumulative Escape** (`astrolab.spherical_blast_wave`, `astrolab.diffusive_shock_acceleration`, `astrolab.momentum_characteristics`): Evolves spherical supernova remnant (SNR) shocks through uniform ISM (corrected Truelove–McKee) or piecewise circumstellar media (thin-shell wind $\to$ bubble $\to$ ISM), computes CR-driven magnetic field amplification (Bell non-resonant, resonant, modified resonant, hybrid PIC) and time-dependent maximum proton/electron momenta, integrates downstream adiabatic + synchrotron/IC cooling exactly along Lagrangian characteristics in $O(N_t)$, and sums downstream release $N_{\rm loss}(p)$ with upstream Caprioli et al. (2009) free-escape flux $N_{\rm esc}(p)$ to predict the cumulative source-integrated proton and electron injection spectra $N_{\rm tot}(p)$ and slope difference $\Delta q(p) = q_e - q_p$.
2. **Local Finite-Age 3D Source-Escape Diffusion & Halo Projection** (`astrolab.cr_diffusion_3d`, `astrolab.spherical_projection`): Computes the time-dependent 3D spatial distribution $f(t, r, p)$, volume-integrated regional spectrum $F(t, p) = Q_{\rm esc}(p)\,t\,M(t, p)$ inside a finite emission shell $R_1 \le r \le R_2$, and optically thin 2D line-of-sight surface brightness $I_\gamma(E_\gamma, b)$ around individual Galactic accelerators (microquasars, SNRs, wind bubbles) injecting particles instantaneously or continuously from a finite bubble radius $R_1$.
3. **Global Steady Galactic Thin-Disk Transport** (`astrolab.cr_transport`, `astrolab.cr_composition`, `astrolab.cr_kinematics`): Computes the steady-state Galactic CR spectrum and elemental mass composition $\langle \ln A \rangle(E)$ at an arbitrary off-axis Galactic radius $r_{\rm obs}$ from an axisymmetric disk population of sources (SNRs, massive star clusters, pulsar wind nebulae), including cylindrical halo diffusion bounded at $z = \pm H$, catastrophic nuclear destruction in the thin gas disk ($z = 0$), and distributed weak-shock re-acceleration via a 2D Hankel transform with $O(N_r N_k + N_s N_k N_p)$ complexity.

| Regime Property | SNR Shock Release (Cristofari et al. 2021) | Finite-Age 3D Escape Halo (Ohira 2025) | Galactic Thin-Disk Transport (Bhadra et al. 2024) |
|---|---|---|---|
| Spatial scale & geometry | Expanding spherical shock $R_{\rm sh}(t)$ in ISM or 3-zone CSM | Local spherical 3D source + shell $R_1 \le r \le R_2$ | Galactic axisymmetric disk + cylindrical halo $\lvert z \rvert \le H$ |
| Time dependence | Full remnant history $t \in [t_0, T_{\rm SN}]$ | Finite injection age $t$ (instantaneous or continuous) | Steady state |
| Injection & boundary | Instantaneous DSA $f(p, t)$ + upstream free escape & downstream trapping | Point, thin shell $\delta(r - R_1)/(4\pi r^2)$, or solid ball in infinite space | Distributed disk $\nu(r) Q(p) \delta(z)$; escape at $z = \pm H$ |
| Mathematical kernel | Exact Lagrangian map $p = \mathcal{L}p'/(1 + J p')$ + separable suffix $J$ | 3D Gaussian Green kernel + exact closed-form $\mathcal{H}(x)$ / $\mathcal{J}_{0,1}(x)$ | 2D Hankel transform $J_0(k r_{\rm obs}) J_0(k r')$ + causal recurrence |
| Primary observables | Cumulative $p^4 N_{p,e}(p)$, local slopes $q(p)$, $\Delta q = q_e - q_p$ | Regional CR breaks $M(t, p)$, hadronic $\gamma$-ray SEDs, halo $I_\gamma(E_\gamma, b)$ | Local CR all-particle flux $I_{\rm all}(E)$ and $\langle \ln A \rangle(E)$ |
| Spectral modification | Adiabatic expansion + late-time $B_2(t)$ synchrotron cooling & escape cutoff | Geometry + finite age ($\Delta s = 0, \delta/2, \delta$ cont.; $3\delta/2$ imp.) | Halo escape ($\Delta s = \delta$) + weak-shock re-acceleration |

## 2. Mathematical & Physical Formulation

### 2.1 Time-Dependent SNR Shock Dynamics, DSA & Exact Cooling Characteristics

**Spherical Blast-Wave Kinematics (`astrolab.spherical_blast_wave`)**: For uniform-ISM Type Ia remnants ($E_{\rm SN}, M_{\rm ej}, \rho_0 = m n_0$), the corrected Truelove–McKee smooth transition between ejecta-dominated ($\lambda_{\rm FE} = 4/7$) and Sedov–Taylor ($\lambda_{\rm ST} = 2/5$) expansion with $R_0 = (3 M_{\rm ej} / 4\pi \rho_0)^{1/3}$, $t_c = R_0 (E_{\rm SN}/M_{\rm ej})^{-1/2}$, and $a = -5$ satisfies:

$$R_{\rm sh}(t) = R_0 \left[\left(\frac{t}{t_c}\right)^{a \lambda_{\rm FE}} + \left(\frac{t}{t_c}\right)^{a \lambda_{\rm ST}}\right]^{1/a}, \qquad v_{\rm sh}(t) = \frac{dR_{\rm sh}}{dt} = \frac{R_{\rm sh}(t)}{t}\,\frac{\lambda_{\rm FE} (t/t_c)^{a\lambda_{\rm FE}} + \lambda_{\rm ST} (t/t_c)^{a\lambda_{\rm ST}}}{(t/t_c)^{a\lambda_{\rm FE}} + (t/t_c)^{a\lambda_{\rm ST}}}.$$

For core-collapse remnants expanding across piecewise circumstellar media (RSG wind $\rho \propto r^{-2} \to$ hot wind-blown bubble $\to$ uniform ISM), the Ostriker–McKee / Ptuskin–Zirakashvili thin-shell approximation yields exact swept mass $M(R) = M_{\rm ej} + \int_0^R 4\pi r^2 \rho(r)\,dr$, shock velocity, and age:

$$v_{\rm sh}(R) = \frac{\gamma_{\rm ad} + 1}{2}\sqrt{\frac{12(\gamma_{\rm ad}-1) E_{\rm SN}}{(\gamma_{\rm ad}+1) M^2(R) R^{6(\gamma_{\rm ad}-1)/(\gamma_{\rm ad}+1)}} \int_0^R M(r)\,r^{6(\gamma_{\rm ad}-1)/(\gamma_{\rm ad}+1)-1}\,dr}, \qquad t(R) = \int_0^R \frac{dr}{v_{\rm sh}(r)}.$$

**CR Pressure Normalization, Magnetic Amplification & Maximum Momenta (`astrolab.diffusive_shock_acceleration`)**: Instantaneous power-law DSA spectra $f(p, t) = A(t)(p / m_p c)^{-\alpha}$ normalized to CR pressure fraction $\xi_{\rm CR} \rho v_{\rm sh}^2$ fix $A(t)$ via the dimensionless integral $I(\alpha, x_{\min}, x_{\max}) = \int_{x_{\min}}^{x_{\max}} x^{4-\alpha}(1 + x^2)^{-1/2}\,dx$ (with exact $I(4) = \operatorname{asinh} x_{\max} - \operatorname{asinh} x_{\min}$ and finite asymptotic ceiling $I_{\max}(4.3) = \frac{1}{2}\mathrm{B}(0.35, 0.15) = 4.46774$). Bell non-resonant amplification saturates at $B_1^2 / (8\pi \rho) = \frac{1}{2}\chi^{4-\alpha}(v_{\rm sh}/c)^{5-\alpha}\xi_{\rm CR} v_{\rm sh}^2 / [(\alpha - 3) I(\alpha)]$ (compressed downstream by $r_B = \sqrt{(1 + 2 r^2)/3} = \sqrt{11}$ for $r = 4$), giving an implicit equation in $\ln(p_{\max,p}/m_p c)$ for Bell proton confinement (Eq. 12 of Cristofari et al. 2021). Electrons suffer residence-time-weighted synchrotron + CMB inverse-Compton cooling across upstream ($t_1 \propto 1/B_1$) and downstream ($t_2 \propto r/B_2$), yielding closed-form radiative/age maximum momentum $p_{\max,e}(t) = \min(p_{\rm rad}, p_{\rm age}, p_{\max,p})$.

**Exact Lagrangian Cooling Characteristics & Two-Channel Release (`astrolab.momentum_characteristics`)**: Trapped downstream particles injected at time $t$ evolve to release time $T$ under adiabatic decompression ($\mathcal{L}(s, t) = [\rho_{\rm down}(s)/\rho_{\rm down}(t)]^{1/3}$) and quadratic radiative cooling $\dot{p} = p\,\dot{\mathcal{L}}/\mathcal{L} - b(s, t) p^2$. Changing variables to $u = \mathcal{L}/p$ linearizes the Riccati ODE exactly, giving closed-form forward map, inverse map, and phase-space Jacobian:

$$p(T) = \frac{\mathcal{L}(T, t)\,p'}{1 + J(t \to T)\,p'}, \qquad p' = \frac{p}{\mathcal{L}(T, t) - J(t \to T)\,p}, \qquad \frac{\partial p'}{\partial p} = \frac{\mathcal{L}(T, t)}{[\mathcal{L}(T, t) - J(t \to T)\,p]^2},$$

with cumulative cooling integral $J(t \to T) = \int_t^T b(s, t)\,\mathcal{L}(s, t)\,ds$ and hard cooling horizon $p_{\rm cut}(t) = \mathcal{L}(T, t)/J(t \to T)$. Crucially, for all three physical downstream magnetic-field histories—current shock field $B_2(s)$, adiabatic flux freezing $B_2(t)\mathcal{L}(s,t)^2$, and frozen injection field $B_2(t)$—$J(t \to T)$ factorizes into exact $O(N_t)$ suffix integrals of $\mathcal{L}_{\rm ref}(s)$ alone. Accumulating downstream cooled shells via Liouville conservation and adding upstream Caprioli et al. (2009) free escape yields:

$$N_{\rm loss}(p) = \int_{t_0}^{T} \frac{4\pi R_{\rm sh}^2 v_{\rm sh}}{r}\,f(p', t)\left(\frac{p'}{p}\right)^2 \frac{\partial p'}{\partial p}\,dt, \qquad N_{\rm esc}(p) = \int_{t_0}^{T} \frac{4\pi R_{\rm sh}^2 v_{\rm sh}}{r}\,f(p, t)\,G(p, p_{\max})\,dt, \qquad N_{\rm tot} = N_{\rm loss} + N_{\rm esc},$$

with electron upstream escape suppressed during cooling-limited epochs ($p_{\max,e} < p_{\max,p}$).

### 2.2 Steady Galactic Thin-Disk Transport

In cylindrical coordinates $(r, z)$ with sources, gas column density $n$ ($\text{cm}^{-2}$), and weak shocks confined to $z = 0$:

$$\nabla \cdot (D \nabla N) - [n v \sigma(p) + \zeta]\,\delta(z)\,N + \left[\zeta s\, p^{-s} \int_{p_0}^{p} N(u)\,u^{s-1}\,du\right]\delta(z) = -\nu(r) Q(p)\,\delta(z)$$

where $p$ is momentum **per nucleon** ($\text{GeV}/c$), $N(r, z, p)$ is differential number density ($\text{cm}^{-3}\,(\text{GeV}/c)^{-1}$), $\nu(r)$ is source surface density ($\text{kpc}^{-2}$), $D(\rho) = D_0 \beta (\rho / \rho_0)^\delta$ ($\text{cm}^2\,\text{s}^{-1}$) with rigidity $\rho = A p c / (Z e)$, and $\zeta = \eta V \nu_{\rm SN}$ ($\text{cm s}^{-1}$).

Applying the exact axisymmetric 2D Hankel transform at $z = 0$ yields:

$$N(r_{\rm obs}, p) = \frac{1}{\text{kpc}^2} \int_0^\infty k\,dk\, \frac{S(k)}{L_k(p)}\,\mathcal{B}_k(p), \qquad S(k) = \int_0^R r'\,\nu(r')\,J_0(k r_{\rm obs})\,J_0(k r')\,dr'$$

with disk response rate $L_k(p) = 2 D(\rho)\,k\coth(k H) + n v \sigma(p) + \zeta$ ($\text{cm s}^{-1}$) and causal re-acceleration source:

$$\mathcal{B}_k(p) = Q(p) + \zeta s\, p^{-s} \int_{p_0}^{p} p'^s Q(p') A_k(p') \exp\!\left(\zeta s \int_{p'}^{p} A_k(u)\,du\right) dp', \qquad A_k(p) = \frac{1}{p\,L_k(p)}.$$

Converting to differential intensity per **kinetic energy per nucleus** $E = A T_n(p)$ (`astrolab.cr_kinematics`):

$$\frac{dE}{dp} = A\beta, \qquad N_E = \frac{N_p}{A\beta}, \qquad I(E) = \frac{v}{4\pi} N_E = \frac{c}{4\pi A} N_p, \qquad I_{\rm all}(E) = \sum_i I_i(E), \qquad \langle \ln A \rangle(E) = \frac{\sum_i I_i(E)\,\ln A_i}{\sum_i I_i(E)}.$$

### 2.3 Finite-Age 3D Diffusion from Point, Shell, and Volume Sources

For lossless isotropic 3D diffusion $\partial_t f = D_{xx}(p)\nabla^2 f + q_s(t, r, p)$ in an infinite homogeneous medium with diffusion length $R_d(\tau, p) = \sqrt{4 D_{xx}(p)\tau}$, the unit-normalized point-source Green function is:

$$G(\tau, \lvert \mathbf{r} - \mathbf{r}' \rvert, p) = \frac{\exp\!\left(-\lvert \mathbf{r} - \mathbf{r}' \rvert^2 / R_d^2\right)}{\pi^{3/2} R_d^3}, \qquad \int_0^\infty 4\pi r^2 G\,dr = 1, \qquad \langle r^2 \rangle_{\rm pt} = \frac{3}{2} R_d^2 = 6 D_{xx}\tau.$$

Angle-averaging over an impulsive thin spherical shell $q_s(r) = \delta(r - R_1)/(4\pi r^2)$ gives the overflow- and cancellation-free shell Green kernel ($\langle r^2 \rangle_{\rm sh} = R_1^2 + 6 D_{xx}\tau$):

$$K_{\rm sh}(r, R_1; R_d) = \frac{e^{-((r - R_1)/R_d)^2} - e^{-((r + R_1)/R_d)^2}}{4\pi^{3/2} R_1 r R_d} = \frac{e^{-((r - R_1)/R_d)^2}}{\pi^{3/2} R_d^3}\,\frac{-\mathrm{expm1}(-4 r R_1 / R_d^2)}{4 r R_1 / R_d^2}.$$

Integrating continuously over $t' \in [0, t]$ with constant rate $Q_{\rm esc}(p)$ removes the integrable $t' \to t$ singularity analytically via $\mathcal{H}(x) = e^{-x^2}/\sqrt{\pi} - x\,\mathrm{erfc}(x)$:

$$f(t, r, p) = \frac{Q_{\rm esc}(p)\,t}{2\pi R_1 r R_d(t, p)}\left[\mathcal{H}\!\left(\frac{\lvert r - R_1 \rvert}{R_d(t, p)}\right) - \mathcal{H}\!\left(\frac{r + R_1}{R_d(t, p)}\right)\right], \qquad f(t, 0, p) = \frac{Q_{\rm esc}(p)}{4\pi D_{xx} R_1}\mathrm{erfc}\!\left(\frac{R_1}{R_d}\right).$$

For a uniform solid ball $q_{\rm ball}(r') = 3 Q_{\rm esc}/(4\pi R_1^3)\,\Theta(R_1 - r')$, the solution integrates concentric thin shells over $r' \in [0, R_1]$.

### 2.4 Regional Spectra, Diffusion Breaks, and Hadronic Radiation Interface

Integrating $f(t, r, p)$ over a spherical emission shell $R_1 \le r \le R_2$ gives $F(t, p) = \int_{R_1}^{R_2} 4\pi r^2 f\,dr = Q_{\rm esc}(p)\,t\,M(t, p)$, where the dimensionless modification factor $M(t, p)$ depends only on $R_1 / R_d(t, p)$ and $R_2 / R_1$:

- **Confined regime** ($R_d \ll R_2 - R_1 \lesssim R_1$): $M(t, p) = \tfrac{1}{2} + \frac{R_d}{3\sqrt{\pi} R_1} + \cdots$ for a thin escape shell ($\Delta s = 0$), contrasting sharply with a uniform solid ball where $M_{\rm ball} \sim R_d/(\sqrt{\pi} R_1) \to 0$.
- **Intermediate 1D shell regime** ($R_2 - R_1 \ll R_d \ll R_1$, requiring $R_2 / R_1 \sim 1$): $M(t, p) \approx \frac{R_2^2 - R_1^2}{2 R_1 \sqrt{\pi D_{xx} t}} \propto D_{xx}^{-1/2} \implies \Delta s = \delta / 2$.
- **Steady 3D regime** ($R_d \gg R_2$): $f \to Q_{\rm esc}/(4\pi D_{xx} \max(r, R_1))$ and $M(t, p) \approx \frac{R_2^2 - R_1^2}{2 D_{xx} t} \propto D_{xx}^{-1} \implies \Delta s = \delta$ (whereas impulsive injection steepens by $\Delta s = 3\delta/2$).

For Bohm diffusion $D_B(p) = \beta c r_g / 3 = \beta c (p c)/(3 Z e B)$ ($\delta = 1$), the break condition $R_d(t, p_b) = R$ defines $c p_b \approx 0.2037\,\mathrm{PeV}\,(B/10\,\mu\mathrm{G})(R/30\,\mathrm{pc})^2(t/10^5\,\mathrm{yr})^{-1}$. Linking to hadronic $\gamma$-ray emission (detailed in [Hadronic Gamma-Ray Emission](hadronic_pp_gamma_emission.md)): converting $F_p(p) = dN/dp$ via $F_T(T_p) = F_p(p(T_p))/\beta_p$ gives $v_p F_T(T_p) = c F_p(p(T_p))$ (exact $\beta_p$ cancellation) for convolution with `astrolab.hadronic_radiation`. Optically thin line-of-sight projection onto impact parameter $b$ (`astrolab.spherical_projection`) evaluates

$$I_\gamma(E_\gamma, b) = \frac{1}{2\pi}\int_{z_{\min}(b)}^{z_{\max}(b)} q_\gamma\!\left(E_\gamma, \sqrt{b^2 + z^2}\right) dz, \qquad 8\pi^2 \int_0^{R_2} I_\gamma(E_\gamma, b)\,b\,db = 4\pi \int_{R_1}^{R_2} r^2 q_\gamma(E_\gamma, r)\,dr,$$

eliminating the Abel $1/\sqrt{r^2 - b^2}$ singularity directly in the path coordinate $z$.

## 3. Assumptions & Failure Boundaries

- **Physical regimes where these models hold**:
  - **SNR source release**: Test-particle / fixed-compression ($r = 4$) spherical shocks in uniform ISM or piecewise CSM up to radiative onset $t_{\rm rad}$, with Thomson-regime synchrotron + CMB IC cooling ($p \lesssim 10^5 m_p c$ for CMB seeds).
  - **Local 3D & global disk transport**: Hadronic nuclei above $\sim 1\,\text{GeV/n}$ where continuous radiative losses are negligible compared to diffusive escape; steady axisymmetric halo diffusion ($h_{\rm disk} \ll H$) for the disk model, and homogeneous isotropic $D_{xx}(p)$ around fixed $R_1$ for the 3D halo model.
- **Analytic limits verified (`verify.py` + `tests/`)**:
  - SNR source model: Truelove–McKee $dR/dt = v_{\rm sh}$ to $2.7\times 10^{-7}$ and early/late slopes $4/7, 2/5$; thin-shell uniform ($2/5$) and wind ($2/3$) self-similar exponents to $< 3\times 10^{-3}$; Eq. (1) pressure normalization to $1.7\times 10^{-16}$; Eq. (12) Bell root to $2.5\times 10^{-13}$ and electron radiative balance to $9.6\times 10^{-16}$; exact characteristic map & Jacobian vs. independent DOP853 variational ODEs to $3.2\times 10^{-10}$ ($p$) / $6.5\times 10^{-10}$ (Jacobian) across all three $B_d$ histories; downstream number conservation to $1.2\times 10^{-14}$ (probe) and $6.9\times 10^{-5}$ (real Type Ia proton spectrum with $45.3\%$ adiabatic outflow); Caprioli+2009 upstream escape identity to $5.8\times 10^{-5}$.
  - Disk model: $k H \to 0$ leaky-box limit $2 D/H$; infinite uniform sheet $N(0) = Q_{\rm area} H / (2 D)$ to $1.1\times 10^{-6}$; discrete Fourier–Bessel wall vs. unbounded radial halo agrees to $0.07\%$ at $r_{\rm obs} = 8.5\,\text{kpc}$.
  - 3D halo model: unit normalization and exact $\langle r^2 \rangle$ to $< 10^{-15}$; three-way equivalence (`time_u` / `radial` / `analytic`) to $1.84\times 10^{-15}$; exact uniform-shell ($\sqrt{3}$) and steady-$1/r$ ($\mathrm{arcosh}(2)/\ln 2$) limb brightening to $< 5\times 10^{-15}$; full-$pp$ 2D-to-3D ($4.3\times 10^{-13}$) and 3D-to-SED ($3.7\times 10^{-15}$) luminosity closure.
- **Failure boundaries (when these methods break)**:
  - **SNR late-time closure sensitivity**: Electron high-energy cutoff shapes and $\Delta q(p)$ amplitudes under strong late-time magnetic fields depend sharply on under-constrained downstream parcel field histories ($B_2(s)$ vs. flux freezing vs. frozen injection), CSM bubble/wind-budget bounds, and whether $p_{\max,e} \le p_{\max,p}$ is imposed; non-linear CR shock modification, ion-neutral damping, and Klein–Nishina cooling on optical/IR fields are omitted.
  - **Leptons in Galactic propagation**: Radiative synchrotron and inverse-Compton cooling ($b(E) \propto E^2$) invalidate lossless thin-disk and 3D diffusion; see [Leptonic Transport & Dynamical-Radiative Bubbles](leptonic_1d_jet_transport.md).
  - **Secondary species (B, Be, Li, $\bar{p}$)**: Thin-disk formulation omits coupled parent-to-daughter fragmentation networks.
  - **Trans-ballistic / free-streaming transition**: Isotropic diffusion breaks down once $r_g(E/Z)$ approaches the turbulence coherence length or source distance ($c t \lesssim 3 D / c$).
  - **Age–diffusion–radius degeneracy & inhomogeneous gas**: $M(t, p)$ depends only on $R_1/R_d$ and $R_2/R_1$, making $(t, D_{xx}, R_1)$ degenerate in spectral shape alone; uniform-shell gas ($[30, 60]\,\text{pc}$) produces strongly limb-brightened halos ($R_{39} \approx 33.4\,\text{pc}$) that exceed compact LHAASO angular bounds unless emission radii are smaller or target gas is localized.
  - **PeV $pp$ cross-section extrapolation**: Gamma-rays at $100\,\text{TeV}$–$1\,\text{PeV}$ draw $44\%$–$100\%$ of their flux from $T_p > 1\,\text{PeV}$, beyond the primary calibration ceiling of Kafexhiu et al. (2014).

## 4. Implementation Pitfalls & Paper Omissions Uncovered

1. **Printed Equation Typos in SNR Shock & Cooling Papers (Cristofari et al. 2021 Eqs. 13, 19, 23)**:
   - Eq. (13) prints `4/10` instead of `1/10` (an exact $4\times$ discrepancy relative to Eq. 12).
   - Eq. (19) flips the adiabatic cooling sign relative to Eq. (20) ($\mathcal{L}$ decreases as the remnant expands, so $\dot{p} = +p\dot{\mathcal{L}}/\mathcal{L} - b p^2$), prints `+` on synchrotron losses, and carries an extra factor of $c$ (energy-loss rather than momentum-loss dimensions).
   - Eq. (23) places mean particle mass $m$ in the numerator of $R_0$, prints $-1/a$ on $R_{\rm sh}$ (causing contraction for $a = -5$), and prints a non-derivative expression for $v_{\rm sh}$; always differentiate $R_{\rm sh}(t)$ analytically and verify $\partial_{\ln t}\ln R \cdot (R/t) = v_{\rm sh}$.
2. **CSM Bubble-Wall Boundary-Layer Clustering & Unphysical Wind Mass**: When a core-collapse shock slams into a $100\times$ bubble-wall density jump at $r_b$, $v_{\rm sh}$ drops steeply over $\sim 150\,\mathrm{yr}$ and the electron cooling horizon $p_{\rm cut} = \mathcal{L}/J$ forms a sharp cliff; uniform log-time grids incur $> 30\%$ electron cutoff error unless points are clustered immediately past $t(r_b)$. In addition, unguarded pressure balance for dense RSG winds ($\dot{M} = 10^{-4}\,M_\odot\,\mathrm{yr}^{-1}$) gives $r_1 = 6.18\,\mathrm{pc}$ and an unphysical $60.4\,M_\odot$ wind shell unless capped by a stellar wind-mass budget.
3. **CR Pressure Integral Bound & Eq. (1) vs. Eq. (14) Normalization**: For $\alpha = 4.3$, the exact relativistic pressure integral is strictly bounded above by $I_{\max}(4.3) = \frac{1}{2}\mathrm{B}(0.35, 0.15) = 4.46774$, so fixed-$I$ approximations such as $I = 20/3$ violate Eq. (1). Normalizing $A(t)$ via Eq. (1) without the $\exp(-p/p_{\max})$ factor inside Eq. (14) lowers actual free-escape CR pressure to $96.0\%\text{–}97.8\%$ ($\alpha = 4.0$) and $98.6\%\text{–}99.8\%$ ($\alpha = 4.3$).
4. **Off-Axis Bessel Kernel UV Divergence (Disk Model)**: Carrying over the on-axis expression $J_0[k(r_{\rm obs} - r')]$ to off-axis observers ($r_{\rm obs} > 0$) violates Graf's addition theorem ($J_0(k r_{\rm obs}) J_0(k r')$), yielding $k S(k) \to 2 r_{\rm obs} \nu(r_{\rm obs}) \neq 0$ and a logarithmic UV divergence $\int dk/k$ that inflates flux by $14\text{–}20\times$.
5. **Low-$k$ Quadrature Clustering & Overflow-Free Re-Acceleration (Disk Model)**: Quadratic clustering `k = k_max * linspace(0, 1, n_k + 1)**2` cuts trapezoid errors by $>10^4\times$ to $\sim 10^{-6}$, while locally rescaled recurrence in $x = \ln p$ keeps all exponentials in $(0, 1]$ with $O(N_k N_p)$ cost.
6. **Printed Green Function Exponent Typo (Ohira 2025 Eq. 2)**: Eq. (2) prints $\exp(-(\lvert\mathbf{r}-\mathbf{r}'\rvert^2 / R_d)^2)$ with an extra square in the numerator (dimensionally inconsistent); the corrected Gaussian $\exp(-\lvert\mathbf{r}-\mathbf{r}'\rvert^2 / R_d^2)/(\pi^{3/2} R_d^3)$ is required to derive Eqs. (5) and (9) and preserve particle conservation.
7. **Cancellation in Large-$R_d$, Thin-Shell, and Near-Origin Diffusion Integrals**: Direct evaluation of `erf`/`erfc` differences loses all precision when $R_d \gg R_1$ or $\Delta R \ll R_d$, and direct `erfc(x)` underflows prematurely into zero above $x \approx 26.5$. Evaluating $\mathcal{H}, \mathcal{J}_0, \mathcal{J}_1$ via `erfcx` + 12-term asymptotic expansions (preserving subnormals via `exp(-x^2) * erfcx(x)`), switching to positive-integrand radial Gauss–Legendre quadrature when $\Delta R < 0.25 R_d$ or $R_d > 2 \max(r_{\max}, R_1)$, and anchoring boundary-layer splits to both $r_{\min}$ and $r_{\max}$ yields $< 10^{-12}$ relative accuracy even at $R_d/R_1 = 10^{\pm 4}$ and $\Delta R/R_1 = 10^{-4}$.
8. **Bohm Gyroradius Rounding & High-Energy $T_{p,\max}$ Truncation**: Rounding $r_g(1\,\text{PeV}, 10\,\mu\text{G})$ from exact $0.1081\,\text{pc}$ to $0.1\,\text{pc}$ shifts $D_B$ by $-7.5\%$ (`0.0268 dex` -> `0.0045 dex` on Ohira Fig. 1). For $1\,\text{PeV}$ gamma-rays, truncating proton integration at $T_{p,\max} = 10^8\,\text{GeV}$ still misses `1.57%` of the tail ($10^7\,\text{GeV}$ misses `34.1%`); converging cutoff-free PeV SEDs requires $T_{p,\max} \ge 10^9\,\text{GeV}$.
9. **Piecewise-Cubic Inversion for 2D Containment Radii**: Linearly interpolating cumulative enclosed flux against $b$ incurs up to $50\%$ radius error on coarse grids (even for constant brightness $I(b)=1$); solving the exact cell cubic $b_i I_i x + \tfrac{1}{2}(I_i + b_i k) x^2 + \tfrac{k}{3} x^3 = \Delta F/(2\pi)$ via Brent root-finding recovers $R_f = \sqrt{b_0^2 + f(b_{\max}^2 - b_0^2)}$ to machine precision.
10. **Species Injection Weighting & He Cross-Section (Disk Model)**: Weighting injected particle numbers vs. mass-to-number $f_i/A_i$ vs. kinetic energy changes heavy-nucleus amplitudes by $15\text{–}45\times$, and Letaw (1983) cross-sections require the `0.8` Helium factor (Thoudam & Hörandel 2013).

## 5. Transferable Use Cases

- Computing time-integrated proton and synchrotron-cooled electron source spectra from evolving Type Ia or core-collapse SNRs as physically grounded injection inputs $Q(p)$ for local halo or Galactic propagation models.
- Testing axisymmetric Galactic CR source populations (SNRs, star clusters, superbubbles, PWNe, microquasars) against all-particle spectra and $\langle \ln A \rangle(E)$.
- Modeling energy-dependent spectral breaks and hadronic gamma-ray halos around individual Galactic PeVatron candidates (microquasars, SNRs, stellar wind bubbles, molecular clouds illuminated by escaping CRs).
- Fast semi-analytic benchmarks verifying 3D finite-difference/Monte Carlo CR propagation codes, Lagrangian cooling-characteristic integrators, and optically thin spherical Abel projection pipelines.

## 6. Minimal Usage Examples

### Time-Dependent SNR Shock Evolution & Exact Cooling Characteristics

```python
import numpy as np
from astrolab import diffusive_shock_acceleration as dsa
from astrolab import momentum_characteristics as mc
from astrolab import spherical_blast_wave as sbw

# Type Ia shock evolution over 20 kyr in n_0 = 1 cm^-3 ISM
r0, tc = sbw.truelove_mckee_scales(1.0e51, 1.9884e33, 1.27 * dsa.M_P_G)
t_s = np.geomspace(10.0, 2.0e4, 400) * 365.25 * 86400.0
r_cm, v_cm_s = sbw.truelove_mckee_transition(t_s, r_char_cm=r0, t_char_s=tc)
rho = np.full_like(t_s, 1.27 * dsa.M_P_G)

# Implicit Bell proton maximum momentum and downstream B_2(t)
p_max_p = np.array(
    [dsa.bell_max_momentum(float(r), float(v), float(rh), xi_cr=0.1, alpha=4.0)
     for r, v, rh in zip(r_cm, v_cm_s, rho)]
)
b1, b2 = dsa.bell_amplified_field(rho, v_cm_s, xi_cr=0.1, alpha=4.0, i_alpha=14.0)

# Exact O(N_t) Lagrangian adiabatic + synchrotron/CMB-IC cooling integral
l_ref = np.power(rho * v_cm_s**2, 1.0 / 5.0)
b_syn = mc.synchrotron_ic_loss_coeff(b2, u_ph_erg_cm3=0.0)
b_ic = float(mc.synchrotron_ic_loss_coeff(0.0, u_ph_erg_cm3=4.17e-13))
j_cool = mc.separable_cooling_integral(
    t_s, l_ref, b_syn, b_ic_time=b_ic, field_history="current"
)
```

### Steady Galactic Thin-Disk Spectrum

```python
import numpy as np
from astrolab import cr_kinematics as ck
from astrolab import cr_transport as ct

r = np.linspace(0.0, 20.0, 1024)
nu = 14.0 * np.exp(-((r - 4.675) / 3.0) ** 2)        # kpc^-2
k = 48.0 * np.linspace(0.0, 1.0, 513) ** 2           # kpc^-1 (low-k clustered)
p = np.geomspace(0.44458, 1.0e10, 512)               # GeV/c per nucleon
q_p = ck.rigidity_cutoff_power_law(p, 1.0, 1.0, 2.25, 5.0e7)
diff = 9.0e28 * ck.beta_from_momentum(p) * (p / 3.0) ** 0.33

n_p = ct.solve_thin_disk_density(
    r, nu, k, r_obs_kpc=8.5, p_grid_gev_c=p, q_p=q_p,
    diffusion_cgs=diff, halo_height_kpc=5.0,
    disk_loss_rate_cgs=0.0, zeta_cgs=1.0444e7, reaccel_index=4.5,
)
n_e = ck.convert_density_dp_to_de(n_p, p, mass_number=1.0)
```

### Finite-Age 3D Shell Escape & Spherical Halo Projection

```python
import numpy as np
from astrolab import cr_diffusion_3d as cd3
from astrolab import spherical_projection as sp

r1 = 30.0 * cd3.PC_TO_CM
r2 = 60.0 * cd3.PC_TO_CM
t_s = 1.0e5 * cd3.YEAR_TO_S
p_gev = np.geomspace(1.0e3, 1.0e7, 100)              # 1 TeV - 10 PeV
d_bohm = cd3.bohm_diffusion_coefficient(p_gev, b_gauss=10.0e-6)

# Regional modification factor M(t, p) in [R1, R2]
m_factor = cd3.continuous_shell_region_fraction(r1, r2, r1, d_bohm, t_s, method="analytic")

# Optically thin 2D surface brightness and 39% containment radius at 1 PeV
b_pc = np.linspace(0.0, 60.0, 241)
d_1pev = float(cd3.bohm_diffusion_coefficient(1.0e6, b_gauss=10.0e-6))
sb = sp.project_spherical_emissivity(
    b_pc * cd3.PC_TO_CM,
    lambda r_cm: cd3.continuous_shell_density(r_cm, r1, d_1pev, t_s),
    r_max_cm=r2,
    r_min_cm=r1,
)
r39_pc = sp.projected_containment_radius(b_pc, sb, fraction=0.39)
```
