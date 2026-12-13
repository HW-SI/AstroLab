# Acceleration and transport of relativistic electrons in the jets of the microquasar SS 433

**Deep Survey · 2024_ss433_jet_electron_transport · surveyed · 2026-12-13**

**Finding.** The western fitted centroid moves inward by $17.931\,\mathrm{pc}$ from the lowest to the highest band. The eastern sequence is non-monotonic. Both jets point to acceleration at the reappearance of the outer X-ray jets. The profile fit requires advection within the tested family and constrains a shared downstream speed conditional on the cooling model and the assumed velocity shape. The three bands alone cannot uniquely recover the velocity function, magnetic field, diffusion law and injection location simultaneously.

**Recommendation.** Prioritize Fig. 4 and Figs. S10 and S13. Compare a conservative finite-age solution with the published Monte Carlo curves at fixed inputs. Distinguish forward agreement, parameter recovery and reproduction of uncertainty bands.

## 1. Citation & access

H.E.S.S. Collaboration (F. Aharonian et al.), “Acceleration and transport of relativistic electrons in the jets of the microquasar SS 433,” *Science* **383**(6681), 402–406 (26 January 2024). [DOI 10.1126/science.adi2048](https://doi.org/10.1126/science.adi2048) · [Bibliographic record](https://pubmed.ncbi.nlm.nih.gov/38271522/) · [arXiv:2401.16019v1](https://arxiv.org/abs/2401.16019v1) (29 January 2024) · [PDF](https://arxiv.org/pdf/2401.16019) · [Source](https://arxiv.org/src/2401.16019). The TeX title adds “parsec-scale” (L48). Laura Olivera-Nieto led the H.E.S.S. analysis and worked with B. Reville and J. Hinton on modelling. M. Tsirou performed the cross-check and N. Tsuji the X-ray analysis (L645, 674, 700–907).

**Evidence.** Lines refer to `.cache/papers/2401.16019/src/final_combined.tex`, SHA-256 `9dab5f923b975ace4812fb61be55dc5dbb1dd3307865e5282f79664e5a6e2b5f`. The two numbered supplementary equations are S1 and S2. “Derived” marks mathematical reconstructions and diagnostics. “Companion” marks public implementation choices. “Proposed” marks future numerical work. No simulation or fit was run for this survey.

| Resource | Contents and limits |
|---|---|
| [H.E.S.S. auxiliary release](https://www.mpi-hd.mpg.de/HESS/pages/publications/auxiliary/2023_SS433/index.html) and [collaboration page](https://hess-experiment.eu/publications/acceleration-and-transport-of-relativistic-electrons-in-the-jets-of-the-microquasar-ss-433/) | Counts, backgrounds, significance and flux maps, spectral points and spectral response products, profile data and axis, model curves and bands, plotting scripts, S9 photon **number densities in cgs** at three sites and S14 velocity profiles for both jets. L649 calls the profiles Fig. 3. The active caption and release identify Fig. 4. No general redistribution license identified on the auxiliary page. |
| [Author repository](https://github.com/LauraOlivera/particle-transport-1D) and [Zenodo software DOI 10.5281/zenodo.10229720](https://doi.org/10.5281/zenodo.10229720) | L464–465 and 649 cite the software archive. GitHub identifies GPL-3.0. The Zenodo record's separate license and exact tag were not independently verified. The paper directs observational data to H.E.S.S. and specifies no distinct Zenodo observational dataset. |
| [GAMERA](https://libgamera.github.io/) and [Gammapy 0.19](https://doi.org/10.5281/zenodo.5721467) | GAMERA computes evolution and radiation. Gammapy 0.19 is the paper's reduction version. The companion README describes Gammapy 1.0.1 for model examples and GAMERA via GAPPA. The exact GAMERA build is unspecified. |

Use the public implementation as evidence only. Keep an independent implementation under AstroLab's license. Do not import companion code, deserialize supplied pickles or feed model outputs into computation. Distinguish physical input tables with verified provenance and permitted use from comparison data reserved for `figures.py` and `verify.py`. Record versions, units and hashes before numerical work.

## 2. Core methodological contribution

The binary launches precessing jets at $u_1\simeq0.26c$ with half-angle $20^\circ$ and period about $162\,\mathrm{d}$. X-rays reappear about $25\,\mathrm{pc}$ away, well inside the roughly $100\,\mathrm{pc}$ termination distance (L136–157). A bright synchrotron knot can reflect amplified $B$ even at fixed electron density. Inverse-Compton (IC) emission samples those electrons against a much smoother target field. The absence of strong emission above $10\,\mathrm{TeV}$ at e2 and w2 shifts the inferred accelerator to the outer bases, roughly $25$–$30\,\mathrm{pc}$ from the binary (L182–212, 267–285). A standing shock from self-collimation is the authors' interpretation. The mechanism selecting that radius remains open.

**Inference sequence** (L229–254, 1263–1331, 1404–1507).

1. Choose low, middle and high bands $0.8$–$2.5$, $2.5$–$10$ and $E_\gamma>10\,\mathrm{TeV}$ for comparable excess counts. Fit sky positions separately. Use the X-ray bases as injection sites. A high-energy centroid can be displaced by finite transport, resolution and the estimator.
2. Fit two integrated one-zone spectra. X-rays constrain synchrotron power and the fresh slope. TeV IC emission constrains the electron population. GeV and radio limits restrict accumulated low-energy electrons. The jets share injection parameters and have separate mean fields.
3. Fix the spectral inputs, adopt side-specific velocity shapes from X-ray widths, then fit common $v_0$ and $D_{100}$ to the three **flux profiles**. A separate fit frees $v_0,B,\alpha$ to test the field without X-ray flux constraints. The decelerating shape still uses X-ray geometry.
4. Compare constant-flow alternatives. All tested cases with $v_0=0$ are disfavoured by more than $5\sigma$. The data cannot distinguish gradual downstream deceleration from constant downstream flow. The inferred jump from the launch speed is a separate result.

**Derived sensitivity.** With synchrotron-dominated cooling, $t_{\rm cool}\propto B^{-2}E^{-1}$. A packet travels about $vt_{\rm cool}$ and spreads by about $\sqrt{2Dt_{\rm cool}}$. For $D\propto E^\delta$ these scales vary as $vB^{-2}E^{-1}$ and $D_{100}^{1/2}B^{-1}E^{(\delta-1)/2}$ at fixed reference energy. In the Thomson limit for narrow seeds, $E_\gamma\propto E^2$, giving slopes $-1/2$ and $(\delta-1)/4$ in photon energy. Broad seeds, Klein–Nishina (KN) suppression, a changing speed and the PSF break this simple translation. Diffusion alone in a homogeneous unbounded medium broadens a packet symmetrically. Advection moves its mean. A continuous population mixes ages, so its mode, centroid, width and downstream decay length are distinct observables. No three-band exponential scale-length table is reported.

**Complement to Paper 1.** [Bhadra et al.](../../methods/thin_disk_cr_transport.md) solve steady axisymmetric nuclear transport with thin-disk destruction, halo escape and weak-shock re-acceleration. Here a localized source evolves for finite time along one axis with continuous energy losses. The observable is a photon profile integrated over electrons and instrument response. The earlier steady nuclear Green function has no corresponding loss characteristic or photon kernel.

## 3. Governing equations, exact parameters and evidence gaps

### 3.1 Geometry, injection and power

Use $z$ for outward distance along either jet from its own injection base (L1410). Use $s$ for projected distance from the binary, positive east and negative west. S14 calls the binary-centred distance $z$ too. For inclination $i$ to the line of sight and projected base offset $s_b>0$, the **derived** small-angle map is

$$
s=\pm(s_b+z\sin i),\qquad \theta_{\rm sky}\simeq s/d,\qquad
d=5.5\,\mathrm{kpc},\qquad 1^\circ\simeq95.99\,\mathrm{pc}.
$$

The measured $i\simeq80^\circ$ is approximated by $90^\circ$ (L1447). The $-19^\circ$ sky position angle is different. No bulk Doppler or light-travel correction is prescribed. Use ultrarelativistic total electron energy in the kernels below. The kinetic versus total convention near threshold is unspecified.

The shape at L240 and L1268–1273 implies this **derived rate normalization** for continuous point injection,

$$
Q(E,z,t)=q(E)\delta_{\rm D}(z)\mathbf{1}_{(0,T)}(t),\quad
q(E)=K E^{-\Gamma_e}\exp(-E/E_{\rm cut}),\quad
K=\frac{\alpha L_{\rm jet}}{\int_{E_{\min}}^\infty E^{1-\Gamma_e}\exp(-E/E_{\rm cut})\,dE}.
$$

Here $q=d\dot N/dE$, $E_{\min}=10\,\mathrm{MeV}$ is the power threshold, $L_{\rm jet}=10^{39}\,\mathrm{erg\,s^{-1}}$ and $T=10^4\,\mathrm{yr}$. For $\Gamma_e=2$ the denominator is the exponential integral $E_1(E_{\min}/E_{\rm cut})$. The spectrum below threshold is unspecified.

**Table S5** (L1292–1317, statistical errors). The fresh X-ray photon index $\Gamma_X\simeq1.5=(\Gamma_e+1)/2$ motivates the fixed slope.

| Quantity | East | West | Constraint |
|---|---|---|---|
| $\Gamma_e$ | $2$ | $2$ | Shared, fixed |
| $E_{\rm cut}$ | $>200\,\mathrm{TeV}$ | $>200\,\mathrm{TeV}$ | Shared, fitted, $68\%$ lower limit |
| $\alpha$ | $(1.287\pm0.029)\times10^{-3}$ | Same | Shared, fitted |
| $B$ | $19.5\pm2.7\,\mu\mathrm{G}$ | $21.1\pm1.8\,\mu\mathrm{G}$ | Independent, fitted |

The cutoff is an exponential scale, with no measured hard $E_{\max}$. L1297 is commented out. **Derived per adopted power normalization**, $L_e=(1.287\pm0.029)\times10^{36}\,\mathrm{erg\,s^{-1}}$ and $W_{\rm inj}\simeq4.06\times10^{47}\,\mathrm{erg}$ over $10^4\,\mathrm{yr}$. Stored energy depends on cooling and escape. The companion assigns this luminosity convention to each jet. State the convention before summing jets. The estimated Poynting flux is of order $10^{37}\,\mathrm{erg\,s^{-1}}$ at about $0.1c$.

- Effelsberg $11\,\mathrm{cm}$ upper limits are $7.084\times10^{-14}$ east and $1.367\times10^{-13}$ west in $\mathrm{TeV\,cm^{-2}\,s^{-1}}$. Use XMM-Newton east and Chandra west above $2\,\mathrm{keV}$, subtract e2 and correct the western field of view by order $10\%$. Use Fang et al. GeV $95\%$ limits (L1223–1257).
- Retaining e2 gives $(10^3\alpha,B/\mu\mathrm{G})=(1.597\pm0.027,20.0\pm2.6)$ east and $(1.184\pm0.073,20.8\pm1.8)$ west. Acceptable continuous durations satisfy $10^3<T/\mathrm{yr}<3\times10^4$, with $3$–$10\,\mathrm{kyr}$ preferred. The complex's age estimates span $10$–$100\,\mathrm{kyr}$ (L1326–1331).

### 3.2 Transport and velocity

**Paper algorithm** (L239–247, 1404–1426). Inject at each step, advect at the local speed, apply a two-sided Gaussian displacement of standard deviation $\sqrt{2D\Delta t}$ and cool radiatively. No transverse diffusion. At $T$, histogram number versus energy and position, then evaluate emission with GAMERA. With $W(z)$ the X-ray width and $A(z)\propto W^2(z)$, incompressibility gives

$$
v_{\rm jet}(z)=v_0\Lambda(z),\quad
\Lambda(z)=\left[\frac{W(0)}{W(z)}\right]^2,\quad
\Lambda(0)=1,\quad
D(E)=D_{100}\left(\frac{E}{100\,\mathrm{TeV}}\right)^{1/3}.
$$

S14 displays Gaussian smoothing of width $0.07^\circ$ (L1440–1452). Check the state of the released input before smoothing. Only Kolmogorov scaling is used in the profile fit. Kraichnan $\delta=1/2$ is a proposed alternative only. Bohm $\delta=1$ at fixed $B$ occurs in the shock argument, with separate normalization.

**Derived continuum limit.** Let $N=d^2N_e/(dz\,dE)$ be line density in $\mathrm{cm^{-1}\,erg^{-1}}$, integrated over the cross-section, and $b=-\dot E>0$. For spatially uniform $D(E)$ the reconstructed particle increments and conservation equation are

$$
dz=v(z)\,dt+\sqrt{2D(E)}\,dW_t,\qquad dE=-b(E,z)\,dt,
$$

$$
\partial_tN+\partial_zJ_z+\partial_EJ_E=Q,\qquad J_z=vN-D\partial_zN,\qquad J_E=-bN .
$$

The paper prints no PDE. Divergence form preserves particles when $v$ varies. A volumetric tube model diffusing $N/A$ would instead give $-AD\partial_z(N/A)$ and needs separate justification. For a steady thin tube $\nabla\cdot\mathbf v=A^{-1}d(Av)/dz$. The expanding constant-speed alternative adds $\dot E_{\rm ad}=-(E/3)\nabla\cdot\mathbf v$. Both incompressible deceleration and constant speed at fixed area give zero adiabatic loss. Using $dv/dz$ alone would spuriously heat the decelerating case.

| Dynamical fit (L251–254, 1480–1507) | $v_0/c$ | $D_{100}$ in $\mathrm{cm^2\,s^{-1}}$ |
|---|---|---|
| Decelerating, fixed SED | $0.083\pm0.026_{\rm stat}\pm0.010_{\rm syst}$ | $(2.3\pm1.4)\times10^{28}$ |
| Constant speed, expanding, adiabatic | $0.045\pm0.014_{\rm stat}$ | Unreported |
| Constant speed, constant area | $0.061\pm0.013_{\rm stat}$ | $(4.7\pm4.1)\times10^{27}$ |

The separate morphology fit gives $B=21.0\pm1.7\,\mu\mathrm{G}$ for constant flow and $20.5\pm2.5\,\mu\mathrm{G}$ for deceleration. The speed errors grow. S5 contains no diffusion parameter, so L1503 alone does not establish the fixed diffusion value. The radio-filament limit near termination is $0.023c$, subject to whether filaments trace the flow.

**Systematics** (L1457–1474). Step $\Gamma_e$ from $1.6$ to $2.4$ and $\log_{10}(E_{\rm cut}/\mathrm{TeV})$ from $1.8$ to $4$ by $0.05$ each, assuming TeV for the unspecified logarithmic unit. Refit $B$ and normalization. Select the interior of the $2\sigma$ likelihood surface, fix diffusion because some fits were unstable, then profile $v_0$ on TeV data. The Gaussian spread gives $0.010c$. This is a selected model ensemble without posterior weights.

### 3.3 Radiation and continuous cooling

L1284–1288 and L1412–1425 specify isotropic uniform fields per jet, synchrotron and KN-corrected IC in GAMERA. The diffuse FIR dominates TeV scattering in the authors' interpretation. Synchrotron dominates high-energy cooling. Binary UV is KN suppressed and synchrotron self-Compton negligible. S9 compares the positions with differences described as below $10\%$.

| Seed | Temperature and energy density in the paper | Reproduction input |
|---|---|---|
| CMB | Neither number specified | If represented separately, a conventional **external approximation** is $T=2.725\,\mathrm K$, $U=a_{\rm R}T^4\simeq0.260\,\mathrm{eV\,cm^{-3}}$. Check for inclusion first. |
| FIR | No separate $T$ or $U$ | Diffuse Galactic spectrum from Popescu et al. (2017), L381–382 |
| NIR | No separate parameters | Use the tabulated spectrum where covered |
| Optical | No separate parameters | Same, without an added stellar blackbody |

For differential photon density $n(\epsilon)$ per $\mathrm{cm^3}$ per erg, $U=\int\epsilon n(\epsilon)d\epsilon$ and $dU/d\ln\epsilon=\epsilon^2n(\epsilon)$. Verify the file convention, range and CMB bump against S9. The companion passes one table per jet to both GAMERA objects. Four fitted thermal components cannot be inferred from this description.

**Derived physical kernels** for independent evaluation following the isotropic ultrarelativistic convention of [Blumenthal & Gould (1970)](https://doi.org/10.1103/RevModPhys.42.237) cited at L412–414. These equations are not tabulated GAMERA settings. In Gaussian cgs let $\gamma=E/(m_ec^2)$, $\beta^2=1-\gamma^{-2}$ and $U_B=B^2/(8\pi)$. For isotropic pitch angles,

$$
b_{\rm syn}=\frac43\sigma_T c U_B\gamma^2\beta^2,\qquad
P_\nu(\psi)=\frac{\sqrt3 e^3 B\sin\psi}{m_ec^2}F(\nu/\nu_c),\qquad
\nu_c=\frac{3eB\sin\psi}{4\pi m_ec}\gamma^2,\qquad
F(x)=x\int_x^\infty K_{5/3}(y)\,dy .
$$

Average with $\sin\psi\,d\psi/2$ on $[0,\pi]$. The photon number kernel is $R_{\rm syn}(k,E)=\langle P_{k/h}\rangle/(hk)$ for photon energy $k$. Define $\xi=4\gamma\epsilon/(m_ec^2)$ and $q=k/[\xi(E-k)]$ locally. For $0<k<E$ and $1/(4\gamma^2)\le q\le1$,

$$
G(q,\xi)=2q\ln q+(1+2q)(1-q)+
\frac{(\xi q)^2(1-q)}{2(1+\xi q)},\qquad
H(k,\epsilon,E)=\frac{3\sigma_T c}{4\gamma^2}\frac{n(\epsilon)}{\epsilon}G(q,\xi).
$$

$$
R_{\rm IC}(k,E)=\int H\,d\epsilon,\qquad
b_{\rm IC}=\iint(k-\epsilon)H\,dk\,d\epsilon,\qquad
\dot E=-b_{\rm syn}-b_{\rm IC}+\dot E_{\rm ad},\qquad
t_{\rm cool}=\frac{E}{b_{\rm syn}+b_{\rm IC}} .
$$

Set the kernel to zero outside support. The emitted photon carries $k$ while the electron loses $k-\epsilon$. The Thomson approximation $b_{\rm IC}\simeq(4/3)\sigma_T cU_{\rm ph}\gamma^2\beta^2$ requires $\xi\ll1$.

**Derived forward map.** For either kernel $R_j$ in photons per second per photon energy per electron,

$$
f_j(k,z)=\frac{1}{4\pi d^2}\int N(E,z,T)R_j(k,E)\,dE,\qquad
{\rm SED}(k)=k^2\int [f_{\rm syn}(k,z)+f_{\rm IC}(k,z)]\,dz .
$$

For band $a$, form angular flux density on each side $p_a(\theta)=\lvert dz/d\theta\rvert\int_{k_{a,1}}^{k_{a,2}} f_{\rm IC}(k,z(\theta))\,dk$. A flux-conserving bin prediction is

$$
F_{ia}=\sum_{\rm sides}\int_{\theta_i^-}^{\theta_i^+}
(G_{\sigma_a}*p_a)(\theta)\,d\theta,\qquad
G_\sigma(x)=\frac{\exp[-x^2/(2\sigma^2)]}{\sqrt{2\pi}\sigma}.
$$

This integrates photon number in $\mathrm{cm^{-2}\,s^{-1}}$. X-ray energy flux weights $f_{\rm syn}$ by $k$. A line profile assumes full transverse containment. L1343–1362 associate XMM $2$–$7\,\mathrm{keV}$ with $E_\gamma>10\,\mathrm{TeV}$ and ROSAT $0.5$–$2\,\mathrm{keV}$ with lower energies. The matched eastern templates leave no residual above $5\sigma$, with about $4\sigma$ near e1 at low energy. Using ROSAT for all energies leaves a significant e1 excess.

### 3.4 Observational constraints and all remaining parameter tables

**Table S1** (L919–949). Exposure is maximum stacked livetime in the field. HESS-I used $71.1\,\mathrm h$ at mean zenith $38.8^\circ$ from 2005-06-03 to 2013-08-20. HESS-IU used $33.5\,\mathrm h$ at $44.2^\circ$ from 2018-08-29 to 2021-11-03. HESS-IU-CT5 used $111.1\,\mathrm h$ at $48.9^\circ$ from 2020-06-19 to 2021-11-05. Only the last includes CT5 for extra background rejection.

L951–1018 specify CT1–4 reconstruction, a $6^\circ$ field with $0.01^\circ$ pixels and $22$ log bins from $0.63$ to $100\,\mathrm{TeV}$. Requiring bias below $10\%$ removes the first bin. Fit run backgrounds outside the Galactic strip $\lvert b\rvert\le1^\circ$, a $1.33^\circ$ contaminant circle and two $0.57^\circ$ jet circles. Stack exposure-weighted responses. Smooth counts and background with a $0.1^\circ$ radius top hat for significance maps. HESS J1908+063 uses a Gaussian and log-parabola, curvature preferred at $6.4\sigma$. Its contribution reaches about $40\%$ near the western tip at $0.5^\circ$.

**Table S2** (L1056–1081). Independent elliptical apertures, maximum likelihood, $d\Phi/dE_\gamma=\phi_0(E_\gamma/E_0)^{-\Gamma}$, $E_0=1\,\mathrm{TeV}$. Errors are statistical then systematic. For one additional parameter the paper uses $\sqrt{\Delta{\rm TS}}$.

| Side | $\phi_0$ in $10^{-13}\,\mathrm{TeV^{-1}\,cm^{-2}\,s^{-1}}$ | $\Gamma$ | Curvature, cutoff improvements |
|---|---|---|---|
| East | $2.30\pm0.58\pm0.32$ | $2.19\pm0.12\pm0.12$ | $1.5\sigma,\ 1.3\sigma$ |
| West | $2.83\pm0.70\pm0.39$ | $2.40\pm0.15\pm0.13$ | $0.7\sigma,\ 0.15\sigma$ |

**Table S3** (L1083–1110). Full-band elliptical Gaussian standard deviations, position angle fixed to $-19^\circ$ east from north. Coordinates and angular sizes in degrees. S3 and S4 include statistical and systematic uncertainties.

| Side | $l$ | $b$ | $r_{\rm maj}$ | $r_{\rm min}$ | Major and minor in pc as printed |
|---|---|---|---|---|---|
| East | $39.875\pm0.018$ | $-2.687\pm0.027$ | $0.205\pm0.035$ | $0.044\pm0.014$ | $19.68\pm3.36,\ 4.22\pm1.35$ |
| West | $39.564\pm0.013$ | $-1.853\pm0.027$ | $0.134\pm0.036$ | $0.046\pm0.015$ | $12.86\pm3.46,\ 5.37\pm1.44$ |

**Discrepancy.** The western minor angle converts to $4.42\,\mathrm{pc}$ at the adopted distance, inconsistent with the printed $5.37\,\mathrm{pc}$. Preserve both in any audit.

**Table S4** (L1114–1151). Band fits fix S2 spectra and use circular Gaussians except the unresolved western high band. Distance is from the fitted sky centre to $(l,b)=(39.694^\circ,-2.245^\circ)$. The table reports a small eastern high-band radius consistent with zero. Retain it despite the general extension statement in L1118.

| Side and band | $l$ (deg) | $b$ (deg) | $r$ (deg) | Distance (deg) | Distance (pc) |
|---|---|---|---|---|---|
| East low | $39.913\pm0.044$ | $-2.614\pm0.047$ | $0.125\pm0.022$ | $0.428\pm0.046$ | $41.148\pm4.424$ |
| East middle | $39.924\pm0.018$ | $-2.772\pm0.021$ | $0.085\pm0.015$ | $0.575\pm0.021$ | $55.212\pm2.007$ |
| East high | $39.840\pm0.031$ | $-2.643\pm0.038$ | $0.013\pm0.029$ | $0.424\pm0.037$ | $40.693\pm3.593$ |
| West low | $39.537\pm0.024$ | $-1.759\pm0.033$ | $0.080\pm0.016$ | $0.510\pm0.032$ | $48.946\pm3.089$ |
| West middle | $39.582\pm0.024$ | $-1.826\pm0.037$ | $0.095\pm0.018$ | $0.433\pm0.037$ | $41.590\pm3.552$ |
| West high | $39.560\pm0.010$ | $-1.951\pm0.011$ | Point | $0.323\pm0.011$ | $31.015\pm1.038$ |

Low–middle, middle–high and low–high separation significances including trials are $(0.97,2.6,5.3)\sigma$ west and $(2.6,3.3,0.1)\sigma$ east (L188–190). The eastern low-band excess lies outside the X-ray jet region and the profile prediction there agrees within $1\sigma$ (L1428–1430). Keep that bin.

**Fig. 4 extraction** (L1163–1174). Axis endpoints in Galactic degrees are $(40.246,-3.695)$ and $(39.340,-1.295)$. Slice a $0.7^\circ$ full-width strip into $19$ boxes of nominal length $0.14^\circ$ ($13.44\,\mathrm{pc}$). Fit each normalization with photon index $2.3$, checked at $2.2$ and $2.4$. The approximate PSF $68\%$ radius is $0.07^\circ$. The eastern high-band outlier near $0.7^\circ$ is attributed to background outside the jet. Preserve the wide extraction and negative flux measurements. Use released axis values for comparison, since the online excerpt shows only part of the grid at spacing about $0.135^\circ$.

**Errors** (L1032–1039, 1205–1218). Full-band off-mask Gaussian mean and width are $-0.0421\pm0.0054$ and $1.0830\pm0.0054$. Band widths are $1.0379\pm0.0068$, $1.0718\pm0.0062$, $1.018\pm0.015$. Vary responses in pseudo-data, omit the contaminant in half and refit with nominal responses. Include $20''$ pointing uncertainty in fitted coordinates. These errors differ from the injection-model systematic on speed.

### 3.5 Companion choices, ambiguities and missing inputs

The following file references are to inspected GitHub blobs on the default branch. They fill gaps in the TeX without establishing the exact production configuration.

- [Model setup](https://github.com/LauraOlivera/particle-transport-1D/blob/HEAD/ss433/make_model.py) L7–86, blob `8ab74890b6a9084cc73ccbdf8928c69be873ca37`. East and west read separate `radiation_5p5kpc_east.txt` and `radiation_5p5kpc_west.txt` tables and velocity profiles in pc. The example uses $v_0=0.08c$, $\alpha=0.00129$, $B_{\rm E,W}=(19.49,21.07)\,\mu\mathrm G$, $E_{\rm cut}=630.957\,\mathrm{TeV}$, $E_{\min}=10^{-5}\,\mathrm{TeV}$. **This cutoff is a forward-model choice.**
- [Transport](https://github.com/LauraOlivera/particle-transport-1D/blob/HEAD/spatial_model.py) L145–202, 315–349, 379–395, 430–540, 569–648, 818–847, blob `5fda0e42122dff6728c452f1a2c0cabbb18ec8cd`. The example's $D_0=5\times10^{27}\,\mathrm{cm^2\,s^{-1}}$ refers to $1\,\mathrm{TeV}$ with exponent $0.33$, giving $D_{100}=D_0\,100^{0.33}\simeq2.29\times10^{28}\,\mathrm{cm^2\,s^{-1}}$. The reference-energy conversion resolves the apparent discrepancy. The update uses $E'=E/(1+\Delta t/t_{\rm cool})$, exact for pure quadratic losses. Positions can cross zero, velocity interpolation holds endpoint values outside its table, the spatial range follows sample extrema and subthreshold energies fall out of the histogram.
- [Profile preparation](https://github.com/LauraOlivera/particle-transport-1D/blob/HEAD/ss433/prepare_model.py) L7–153, blob `54eae32c35baacae27faf608728075c831587b81`. Binary ICRS degrees $(287.9497,4.9806)$, eastern and western Galactic base coordinates $(39.79517695,-2.50072695)$ and $(39.61333002,-2.01249932)$. Use angular separations, opposite signs, high band $10$–$100\,\mathrm{TeV}$, $50$ log edges per band and log interpolation. Zero-pad, convert to flux per degree, interpolate to a common $500$-point axis, convolve each side separately, multiply by median data spacing and sum. This is a sampled approximation to the bin integral.
- In low-to-high order the companion uses Gaussian standard deviations $(0.05051,0.04927,0.064235)^\circ$ east and $(0.05064,0.04881,0.067575)^\circ$ west, described as spectrum-weighted containment widths for index $2.3$. It passes those values directly in pixel units. For a circular 2D Gaussian, $r_{68}=\sigma\sqrt{-2\ln(0.32)}$. Do not apply that conversion again to the script widths. Keep the map top hat, S14 smoothing and profile PSF distinct.
- [Figure script](https://github.com/LauraOlivera/particle-transport-1D/blob/HEAD/ss433/fig4.py) L19–59, 80–93, blob `6c1f75f088065de3ec7fdd078913fbbcd7df0c5d`. It reverses the released axis and flux arrays and reads a separate envelope. The Fig. 4 caption calls shading combined statistical parameter uncertainty, while the auxiliary page and filename say systematics. Do not infer a covariance or confidence construction from the file name.
- **Still unresolved.** Exact production seed, independent realizations, convergence, shock-crossing physics, escape conditions, outer truncation, expanding-area law for S13, raw width extraction, GAMERA numerical settings, full MWL point covariance and likelihood including upper limits, profile covariance, exact S15 selection and fixed diffusion value are unspecified or unverified. The release lists S9 and S14 inputs publicly. Their numerical contents were not validated here. The printed figures alone cannot supply a unique likelihood.

### 3.6 Acceleration and competing channels

**Eq. S1** (L1385–1399) uses shock-frame upstream and downstream speeds and diffusion, approximately equal residence times and $D_{\rm Bohm}=r_gc/3$, with $r_g\simeq E/(eB)$ in ultrarelativistic cgs.

$$
t_{\rm acc}=\frac{3}{u_1-u_2}\left(\frac{D_1}{u_1}+\frac{D_2}{u_2}\right)
\simeq\frac{8D_{\rm Bohm}}{\eta u_1^2},\qquad D=\frac{D_{\rm Bohm}}{\eta}.
$$

L1393 describes $\eta$ as mean free path divided by gyroradius, reciprocal to the displayed diffusion convention if $D=c\ell/3$. Use the equation for S13 and flag the prose. The paper requires $\eta[u_1/(0.26c)]^2\gg0.01$. It quotes $\chi=v_0/u_1=0.319\pm0.10_{\rm stat}\pm0.039_{\rm syst}$, compatible with about $0.25$, and shock displacement $\ll10\,\mathrm{pc}$ over the relevant lifetime (L269–277).

**Eq. S2** (L1543–1550) gives a confinement estimate using the X-ray base width,

$$
E_{\rm Hillas}\simeq10Z\left(\frac{B}{20\,\mu\mathrm G}\right)
\left(\frac{u_1}{0.26c}\right)\left(\frac{R}{1.6\,\mathrm{pc}}\right)\mathrm{PeV}.
$$

This bound is distinct from electron cooling. L1509–1539 give gas estimates $0.1$–$2\,\mathrm{cm^{-3}}$. Hadronic dominance requires more than the jet power below $3\,\mathrm{cm^{-3}}$, or density above $20\,\mathrm{cm^{-3}}$ for roughly $10\%$ power. Weakly energy-dependent proton losses and S16 also disfavour dominance. Accelerated nuclei remain possible. With $D_{\rm gal}=10^{28}(E/\mathrm{GeV})^{1/3}\,\mathrm{cm^2\,s^{-1}}$, $r\simeq\sqrt{4D_{\rm gal}t}\simeq0.6\,\mathrm{kpc}$ at $1\,\mathrm{PeV}$ and $30\,\mathrm{kyr}$, short of even $3.8\,\mathrm{kpc}$.

## 4. Target figures and panel-by-panel inventory

All twenty PDFs under `.cache/papers/2401.16019/src/figures/` appear once in active inclusions. The cover logo is outside that directory. L1378 is commented out. Caption summaries point to the exact TeX lines. Ranges denote visible major ticks or approximate plotted spans from the supplied PDFs. L, M and H denote the three bands in increasing order. SED means $E_\gamma^2d\Phi/dE_\gamma$ in $\mathrm{TeV\,cm^{-2}\,s^{-1}}$. Profile flux units are $10^{-14}\,\mathrm{cm^{-2}\,s^{-1}}$.

| Figure, file, caption lines | Panels, axes and physical reading |
|---|---|
| 1 · `Figure1.pdf` · 163–171 | **Gamma-ray observations of SS 433.** A shows pre-trial significance above $0.8\,\mathrm{TeV}$ after subtraction, Galactic $l$ decreasing from about $40.5^\circ$ to $39^\circ$, $b$ from $-3.5^\circ$ to $-1.5^\circ$, colour ticks $-2.5$ to $7.5\sigma$. X-ray contours, knots, PSF and Fermi position locate both jets. B west and C east show SED against $1$–$100\,\mathrm{TeV}$, $10^{-14}$–$10^{-12}$, H.E.S.S. and HAWC, power laws, errors and $95\%$ limits. |
| 2 · `Figure2.pdf` · 198 | **Observations by energy.** A L, B M, C H use the same sky axes, significance ticks $-2.5$ to $5\sigma$. High-band emission concentrates near both bases. Eastern L is weak and displaced from the X-ray jet. |
| 3 · `Figure3.pdf` · 218–225 | **Model schematic.** Rotated sky-plane twin shocks, precessing launch, outward $z$ arrows. Insets show injected and cooled $E^2dN/dE$ versus $E$ and declining $v_{\rm jet}$ versus $z$. No quantitative axes or diffusion drawing. |
| 4 · `Figure4.pdf` · 259–262 | **Flux profiles versus model.** A L, B M, C H plot signed angle $-0.8^\circ$ to $0.8^\circ$, top ticks $-60$ to $60\,\mathrm{pc}$. Flux ticks span $0$–$20$, $0$–$4$, $-0.5$–$1$ respectively, with negative data retained. Joint curves and bands, combined data errors and w2, w1, e1, e2 markers test transport. |
| S1 · `FigS1.pdf` · 990 | **HESS J1908+063 SED.** Roughly $1$–$63\,\mathrm{TeV}$, flux decade $10^{-12}$–$10^{-11}$. Statistical points compare curved and power-law foreground models. Use auxiliary table units. |
| S2 · `FigS2.pdf` · 1006–1009 | **Subtraction of HESS J1908+063.** A before and B after, $l$ ticks $42^\circ$ to $38^\circ$, $b$ ticks $-4^\circ$ to $0^\circ$, significance as Fig. 1. W50 radio contours, fitted contaminant centre and containment, spectral ellipses and extraction axis. |
| S3 · `FigS3.pdf` · 1025–1027 | **Contamination along jets.** A full band above $0.8\,\mathrm{TeV}$ with $0$–$10$ flux ticks, B L, C M, D H as Fig. 4. Squares before subtraction, circles after and dashed foreground show western bias. |
| S4 · `FigS4.pdf` · 1044–1045 | **Background significance distribution.** Off-mask histogram versus significance from $-4$ to $4\sigma$, logarithmic arbitrary counts $1$–$10^3$. Gaussian tests background mean and width. |
| S5 · `FigS5.pdf` · 1052 | **Bandwise background distributions.** A L, B M, C H as S4 up to $10^4$. Use L1039 for numerical widths. |
| S6 · `FigS6.pdf` · 1157–1158 | **Distance of peak emission from binary.** Photon energy ticks $1$–$100\,\mathrm{TeV}$ versus fitted centroid distance $25$–$55\,\mathrm{pc}$ or $0.25^\circ$–$0.60^\circ$. East squares, west circles, faint L symbols, dashed X-ray bases. Table S4 gives the values. |
| S7 · `FigS7.pdf` · 1201 | **Undetected-region limits.** Energy ticks $0.1$–$10\,\mathrm{TeV}$, SED $10^{-14}$–$10^{-12}$, $95\%$ arrows for binary and e3 versus earlier central limits. Index $2.7$, aperture radii $0.07^\circ$ and $0.2^\circ$ (L1192–1195). |
| S8 · `FigS8.pdf` · 1238 | **X-ray points.** Energy ticks $2$–$6\,\mathrm{keV}$, SED ticks $3\times10^{-12}$ to $6\times10^{-12}$. XMM east before and after e2 subtraction, Chandra west before and after coverage correction. |
| S9 · `FigS9.pdf` · 1278 | **Ambient radiation.** A central, east and west energy densities $10^{-15}$–$10^{-11}\,\mathrm{erg\,cm^{-3}}$ versus photon energy ticks $10^{-16}$–$10^{-12}\,\mathrm{erg}$. B ratios to centre, $0.8$–$1.4$. Tests uniformity. |
| S10 · `FigS10.pdf` · 1322 | **Multi-wavelength spectra and model.** A east, B west, energy ticks $10^{-15}$–$10^3\,\mathrm{TeV}$, SED $10^{-15}$–$10^{-11}$. Radio and GeV limits, X-rays, H.E.S.S., HAWC and total model. C east and D west residuals with ticks $-2.5,0,2.5$ in $\sigma$. |
| S11 · `FigS11.pdf` · 1338–1339 | **Injection duration.** A east, B west, $10^{-5}$–$10^3\,\mathrm{TeV}$, SED $10^{-15}$–$10^{-12}$. Compare $1,3,10,30,100\,\mathrm{kyr}$ curves with GeV limits and TeV data. |
| S12 · `FigS12.pdf` · 1367 | **Electron contributions to eastern SED.** Photon ticks $10^{-9}$–$10^1\,\mathrm{TeV}$, SED $10^{-14}$–$10^{-11}$, electron colour labels $1.91,4.29,9.64,21.68,48.75,109.65,246.6\,\mathrm{TeV}$. Total dashed, ROSAT shaded. Connects X-ray and IC bands. |
| S13 · `FigS13.pdf` · 1380–1381 | **Cooling and acceleration times.** Eastern electron energy ticks $10^{-3}$–$10^3\,\mathrm{TeV}$, time ticks $10$–$10^{11}\,\mathrm{yr}$. Synchrotron, IC, combined losses, acceleration at $u_1=0.26c$ with $\eta=0.01,0.1,1$, adiabatic guides at $v_0/c=0.01,0.1,0.26$. Shading and hatching test attainable energy. |
| S14 · `FigS14.pdf` · 1440 | **Deceleration shapes.** Binary-centred angle ticks $0.3^\circ$–$0.7^\circ$ versus normalized $\Lambda$ from $0$ to $1$. Red west and blue east are distinct geometric inputs. |
| S15 · `FigS15.pdf` · 1473 | **Velocity systematics.** A $v_0/c$ from $0$ to $0.20$, plotted $-2\log\mathcal L$ scale $0$–$10$, grey trials, black MWL, red H.E.S.S.-only and $1,2,3\sigma$ guides. B fitted speeds around $0.04$–$0.14$ in units of $c$, counts to $25$, statistical band and Gaussian systematic spread. |
| S16 · `FigS16.pdf` · 1528 | **Possible hadronic targets.** Rotated H significance, J2000 RA ticks $19^{\rm h}16^{\rm m}$ to $19^{\rm h}08^{\rm m}$, declination $4^\circ20'$–$5^\circ20'$. Compare $4,5,6\sigma$ contours with ionized gas, CO clouds N1–N4, neutral hydrogen and ROSAT. No close correspondence. |

**Three CPU targets in priority order**

1. **Fig. 4 A–C.** Compare six side-band shapes, absolute fluxes, modes, centroids, widths and tails with released curves and measured bins separately. Use S6 as a sky-fit diagnostic and S14 as geometry. Perturb $v_0,B,D_{100}$ individually and compare the alternative flows. S15 supplies a conditional speed benchmark.
2. **Fig. S10 A–B.** Use finite-age one-zone cooling and identical emission kernels. Compare the integrated jet calculation in the no-escape limit. Check age and electron-band trends against S11–S12. C–D require the original residual convention.
3. **Fig. S13.** Synchrotron, shock and IC timescales separate cooling from spatial transport. IC needs the released field. Exact adiabatic guides require an expansion prescription. CPU precision is feasible for the specified forward equations. Exact agreement with all curves and shaded regions remains unverified.

## 5. Paper scale and local CPU feasibility

**Companion scale, derived from the files in Section 3.5.** Each side uses $4\,\mathrm{yr}$ steps over $10^4\,\mathrm{yr}$, nominally $2500$ injections of $100$ weighted energy representatives, up to $2.5\times10^5$ live packets and about $3.13\times10^8$ packet advances per side. The $100$ logarithmic electron bins reach $10E_{\rm cut}$. The $200$ spatial edges give $199$ histogram cells. The $50$ photon nodes span $10^{-10}$–$150\,\mathrm{TeV}$ for the profile example, insufficient to cover S10 radio. The TeX does not specify this grid, precision or production runtime. At $20\,\mu\mathrm G$ and the top electron edge, the synchrotron lifetime is only about $5\,\mathrm{yr}$. Check time resolution explicitly.

**Proposed deterministic alternative.** Start empty, permit upstream spread on an extended domain, inject at an interior face or normalized cell, use open distant boundaries and track escape. At high energy impose no incoming flux and at low energy count cooling outflow. Extend the domain to test bias. A reflecting base would change the solution. Solve spatial drift and diffusion conservatively with an implicit tridiagonal step and cooling with a conservative characteristic remap using $\int dE/b$. With log energy use $EN=d^2N_e/(dz\,d\ln E)$. Split injection consistently and test splitting error. A steady high-to-low energy sweep works only where age exceeds the relevant relaxation time. Use finite age for radio and GeV.

For grid size $\Delta z$, define $\mathrm{Pe}=\lvert v\rvert\Delta z/D$, $C_z=\lvert v\rvert\Delta t/\Delta z$, $R=D\Delta t/\Delta z^2$ and $C_E=b\Delta t/(E\Delta\ln E)$. A local explicit upwind positivity condition for constant coefficients is $C_z+2R+C_E\le1$. For variable coefficients bound the sum of outgoing face rates per cell. Centred drift can oscillate for $\mathrm{Pe}>2$. Use limited upwinding or exponential fitting where needed. First-order upwind numerical diffusion of order $\lvert v\rvert\Delta z/2$ can mimic physical diffusion.

**Derived example.** At $100\,\mathrm{TeV}$ the central fit gives $v_0\simeq0.02545\,\mathrm{pc\,yr^{-1}}$, $D\simeq0.0762\,\mathrm{pc^2\,yr^{-1}}$. At $\Delta z=0.25\,\mathrm{pc}$, $\mathrm{Pe}\simeq0.084$, the drift limit is $9.8\,\mathrm{yr}$ and diffusion alone limits explicit steps to $0.41\,\mathrm{yr}$, about $0.10\,\mathrm{yr}$ at $6.31\,\mathrm{PeV}$. Near $10\,\mathrm{MeV}$ the same grid gives $\mathrm{Pe}\simeq18$. Implicit stability does not ensure accurate peaks.

| Proposed scale per side | Spatial cells, energy cells, steps | One float64 state and estimated working memory | Estimated CPU per forward solve |
|---|---|---|---|
| Test | $200\times96\times500$ | $0.15\,\mathrm{MiB}$, tens of MiB | Seconds to tens of seconds |
| Default | $800\times256\times2500$ | $1.56\,\mathrm{MiB}$, about $200\,\mathrm{MiB}$ with chunked kernels | Tens of seconds to several minutes |
| Refined | $1600\times512\times5000$ | $6.25\,\mathrm{MiB}$, about $0.5\,\mathrm{GiB}$ with chunking | Minutes to tens of minutes |

Estimates assume a $200\,\mathrm{pc}$ trial window, batched compiled solves, cached band kernels within a run and no time-history storage. They are unmeasured and exclude full fitting. At constant speed the oldest packet can travel $255\,\mathrm{pc}$, so widen the window for inventory or include escape explicitly. Precompute energy-only cooling and emissivity for each field, then project by matrix multiplication. The inclusive S15 grid has $17\times45=765$ candidates before selection. Benchmark before profiling accepted models.

## 6. Reusable primitives candidate list

The live index contains one verified method, thin-disk nuclear transport. Inspected modules and upstream public symbols support the following decisions.

| Existing or proposed unit | Scope and boundary |
|---|---|
| Existing `astrolab.cr_kinematics` | Nuclear momentum, rigidity, speed, Jacobians and power-law utilities. Avoid nuclear per-nucleon defaults for electron injection. |
| Existing `astrolab.cr_transport` | Thin-disk escape, axisymmetric transform, re-acceleration and steady density. No finite-age electron solver. |
| Existing `astrolab.cr_composition`, `astrolab._io`, `astrolab.__init__` | Positive log interpolation and composition moments, internal output handling and package entry. Never log-interpolate signed measured fluxes. |
| Upstream first | Astropy constants and units, SciPy `kv`, `quad`, `cumulative_trapezoid`, `solve_banded`, `ndtr`, `gaussian_filter1d`, `fftconvolve` and `find_peaks` are present. No installed `naima`, `gammapy` or `gappa` was found in the lab environment. |
| New small physical primitives | Isotropic synchrotron spectrum and losses, KN photon kernel and net energy transfer for arbitrary differential seed density, finite-age cooling characteristics and cutoff-power normalization. Declare total energy, cgs boundaries, angular convention and support. |
| New numerical candidates | Conservative 1D line-density fluxes, energy remap and boundary ledgers. Keep the complete split solver local until reuse or isolation with independent tests warrants extraction. |
| New observation candidates | Gaussian bin probabilities including finite apertures, normalized spatial moments, mode and downstream scale with explicit uncertainty and multiple-peak handling. Reuse upstream convolution where sufficient. |
| Paper-local | X-ray widths and base offsets, field tables, two-jet sign convention, knot corrections, named instruments, contamination, extraction boxes, selected bands, model ensembles and styling. |

## 7. Independent verification hooks

**Analytic controls for a future `verify.py`**

1. **Pure advection and cooling.** For $b=aE^2$, $D=0$, define $\tau(z)=\int_0^z dz'/v(z')$. A particle injected with $E_i$ has $E(z)=E_i/(1+aE_i\tau)$. For a continuous source, $E_i=E/(1-aE\tau)$ and $N=q(E_i)/[v(z)(1-aE\tau)^2]$ when $aE\tau<1$ and $\tau<T$, zero beyond support. With losses disabled, $vN=q$ downstream. This detects incorrect velocity divergence and energy Jacobians.
2. **Pure diffusion and losses.** For an impulsive monoenergetic source on an infinite line, spatial density is $\exp(-z^2/\lambda^2)/(\sqrt{\pi}\lambda)$ with variance $\lambda^2/2$. At constant drift translate by $vt$. With no losses recover variance $2Dt$. For $D=D_\ast(E/E_\ast)^\delta$ and $b=aE^2$,

$$
\lambda^2(E,E_i)=4\int_E^{E_i}\frac{D(E')}{\lvert\dot E(E')\rvert}\,dE'
=\frac{4D_\ast}{aE_\ast^\delta}
\begin{cases}
(E^{\delta-1}-E_i^{\delta-1})/(1-\delta),&\delta\ne1,\\
\ln(E_i/E),&\delta=1 .
\end{cases}
$$

3. **Finite-age integral.** With uniform losses, zero initial population and no escape, $\int N\,dz=b(E)^{-1}\int_E^{E_u}q(E_i)\,dE_i$, where $\int_E^{E_u}dE'/b(E')=T$ or $E_u$ reaches the injection ceiling. For quadratic cooling the slope steepens by one above $E_b=1/(aT)$ away from cutoffs. At $20\,\mu\mathrm G$ and $10\,\mathrm{kyr}$ the synchrotron-only break is about $3.13\,\mathrm{TeV}$.
4. **Radiative closure.** Integrate synchrotron power over frequency and recover $b_{\rm syn}$. Check $t_{\rm syn}\simeq313\,\mathrm{yr}$ at $100\,\mathrm{TeV}$ and $20\,\mu\mathrm G$. In the Thomson regime recover mean scattered energy about $4\gamma^2\epsilon/3$ and $b_{\rm IC}/b_{\rm syn}=U_{\rm ph}/U_B$. Deep in KN require suppression relative to Thomson and $k\le E\xi/(1+\xi)$. Compare independent quadrature with the photon energy moment after subtracting seed power.
5. **Number and energy.** Balance injected number against stored particles plus cumulative outward number through spatial and energy boundaries. For $W=\int EN\,dz\,dE$ require $dW/dt=L_e-\int bN\,dz\,dE-\oint E\mathbf J\cdot d\mathbf S$, with $\mathbf J=(J_z,J_E)$ and source counted once. Include adiabatic work and low-energy outflow separately from photon luminosity. Expose invalid or negative model populations.
6. **Projection.** A unit impulse must conserve full-domain flux under the PSF. For a Gaussian input check unchanged mean and variance increase $\sigma_{\rm PSF}^2$. Verify bin integrals using Gaussian CDF differences. On each outward side calculate $\bar s=\int sp\,ds/\int p\,ds$, variance, mode and the first downstream crossing of $p_{\rm peak}/e$ if defined. Report multiple crossings or truncation. Distinguish these derived scales from S4 centres and Gaussian radii.
7. **Convergence proposal.** Double space, electron, seed and photon resolutions independently, halve the time step, then extend both energy limits and spatial boundaries. Compare full profiles and integrated luminosity before fitting. Provisional goals are changes below $2\%$ in resolved band fluxes and $0.01^\circ$ in well-defined modes or centroids, with an absolute tolerance for faint tails. Repeat packet comparisons over recorded seeds. Check speed and diffusion shifts against their quoted errors.

**Published checks and a tension to retain.** Recover the S2 spectral slopes, S4 distances, S5 field asymmetry and the conditional transport fits in Section 3 only at the corresponding inference level. Raw full-band peak significances are $(7.8,6.8)\sigma$ east and west, corrected to $(7.2,6.3)\sigma$. Raw L, M, H peaks are $(4.4,7.6,5.9)\sigma$ east and $(4.7,5.6,6.6)\sigma$ west, corrected to $(4.2,7.0,5.8)\sigma$ and $(4.5,5.2,6.5)\sigma$. These are map checks, independent of a 1D forward solver.

L1495 states $D\ll t_{\rm cool}v_0^2/2$ throughout the relevant range. **Derived check.** At $100\,\mathrm{TeV}$ and $20\,\mu\mathrm G$, synchrotron alone gives $v_0t_{\rm syn}\simeq8.0\,\mathrm{pc}$ and $\sqrt{2D_{100}t_{\rm syn}}\simeq6.9\,\mathrm{pc}$. Thus $2D_{100}/(t_{\rm syn}v_0^2)\simeq0.75$. IC shortens the time further. Strong scale separation is not uniform at the central parameters. Evaluate this ratio over the IC-weighted electron energies and local speeds. The statistical rejection of zero advection remains a distinct claim.

**Planning handoff.** First validate field normalization, reference energies and sky offsets. Reproduce the cooling controls and S13, then S10 and Fig. 4 with manuscript and companion parameters labelled separately. Reserve likelihood and uncertainty claims until their construction can be verified.
