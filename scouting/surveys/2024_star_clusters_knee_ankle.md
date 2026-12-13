# Between the Cosmic-Ray “Knee” and the “Ankle” — Contribution from Star Clusters

**Deep Survey · 2024_star_clusters_knee_ankle · surveyed · 2026-12-13**

**Main result.** Bhadra et al. find that a second Galactic population can fill the $10^7$–$10^9$ GeV gap if clusters put about 5% of their wind power into cosmic rays (CRs) with a proton cutoff of 50 PeV. Their baseline wind termination shock (WTS) estimate gives about 6 PeV. The gap between these values, the uncertain fraction of compact clusters and the propagation kernel are central to interpreting the result.

**Reproduction assessment.** Prioritize Fig. 2 and Fig. 3, then Fig. 4 with independently specified backgrounds. CPU cost is modest. The literal off-centre kernel of Eq. (4) fails a large-wavenumber convergence check. Neither the absolute eight-species injection normalization nor the background spectra are fully specified here. Quantitative agreement with all panels remains unverified.

## 1. Citation & access

Sourav Bhadra, Satyendra Thoudam, Biman B. Nath & Prateek Sharma (2024), “Between the Cosmic-Ray ‘Knee’ and the ‘Ankle’: Contribution from Star Clusters,” *The Astrophysical Journal* **961**(2), 215. [DOI 10.3847/1538-4357/ad1605](https://doi.org/10.3847/1538-4357/ad1605) · [arXiv:2312.06992v1, 12 December 2023](https://arxiv.org/abs/2312.06992v1) · [PDF](https://arxiv.org/pdf/2312.06992) · [source](https://arxiv.org/src/2312.06992).

- Local evidence under `.cache/papers/2312.06992/` includes `2312.06992.pdf`, `source.tar.gz` and `src/`. The controlling text is `src/sample631.tex`, SHA-256 `8799e4733aeb988283be14bface34955b3b6fdc4ab02dbfd9300d7453226f4ce`. Line references below point to this file. Figure and equation numbers follow the arXiv PDF. Caption summaries use the active TeX inclusions. Axis limits and curve readings come from the corresponding rasters.
- No companion code repository or software license was identified in the paper, source bundle or public search by title and ID. Unpublished data are available on reasonable request to the first author (L762–763). A. Roy supplied stellar evolution data privately (L565, 612, 759). The bundle provides Table 1 and plots, with no raw wind histories or machine-readable spectra.
- **Evidence convention.** Numbered equations and quoted parameter choices below follow the source. “Derived”, “diagnostic”, “upstream” and “proposed” identify additions to the survey. Printed ambiguities are retained. The assessment concerns this source version.

## 2. Core methodological contribution

The knee steepens the measured slope from about $-2.7$ to $-3.1$ near 3 PeV. The ankle flattens it toward $-2.7$ near $4\times10^9$ GeV (L367). With rigidity-ordered cutoffs, ordinary Galactic supernova remnants (SNRs) run out of flux before the adopted extragalactic (EG) components take over. The paper asks whether shocks in young, massive clusters can supply the intervening flux **and** its mass composition.

1. Use the free wind, WTS and internal supernova shocks to estimate attainable energies. Both shock scenarios motivate one cluster source population. They have no separate fitted source terms.
2. Combine stellar mass loss and surface composition with an OB-association luminosity function. Assign eight source slopes, one characteristic rigidity cutoff and a common energetic budget.
3. Distribute the sources over the Galactic plane. Propagate each nucleus through a diffusive halo with thin-disk destruction and weak-shock re-acceleration. Evaluate the local density off the symmetry axis.
4. Add the ordinary SNR and alternative EG spectra at common energy per nucleus. Compare the intensity and its flux-weighted logarithmic mass moment with data. The mass moment tests mixtures that give similar total intensities.

This separates accelerator plausibility, source power, transport and composition. It also exposes degeneracies between diffusion, active source counts and efficiency. `methods/INDEX.md` is empty and `astrolab/` has only package and internal I/O infrastructure. This would provide a first transferable example of a distributed nuclear source and a joint spectrum–composition calculation. The paper reports model comparisons without a likelihood, parameter covariance or posterior.

## 3. Governing equations & exact parameters

### 3.1 Coordinates, source census and wind power

Use Galactocentric cylindrical coordinates $(r,z)$ with azimuthal symmetry. Earth is at $(R_0,0)=(8.5,0)$ kpc. The disk has radius $R=20$ kpc. Use $\rho$ for rigidity to distinguish it from these radii. The Gaussian width $\sigma$ in Eqs. (1)–(2) is unrelated to the collision cross-section $\sigma(p)$.

**Eqs. (1)–(2), L376–398.** Bronfman et al. observed 748 OB associations. The adopted smooth profile is

$$
dN_c(r)=\Sigma_0 e^{-(r-R_p)^2/\sigma^2}\,2\pi r\,dr,\qquad
\nu(r)=\frac{dN_c}{2\pi r\,dr}=\Sigma_0 e^{-(r-R_p)^2/\sigma^2}.
$$

$\Sigma_0\sim14\ {\rm kpc}^{-2}$, $\sigma=3$ kpc, $R_p=0.55R_0=4.675$ kpc (text and Fig. 2 use approximately 4.6 kpc). There is no factor of two in the exponent. The number of clusters per annulus includes the area factor. The assumed OB count is 10–1000 per cluster. The model treats all associations as young and compact, with ages $\lesssim10$ Myr motivating the selection. It does not classify individual objects by age or mass. The cited spiral-arm comparison reports flux changes below 2% above about 10 GeV. Local anisotropy can be more sensitive.

**Eq. (17), L588–594.** The cluster statistic is a mechanical luminosity function $\phi(L)\propto L^{-2}$ between $L_{\min}=10^{37}$ and $L_{\max}=10^{39}\ {\rm erg\,s^{-1}}$, associated with 10 and 1000 OB stars respectively.

$$
\langle L_w\rangle=
\frac{\int_{L_{\min}}^{L_{\max}}\phi(L)L\,dL}
{\int_{L_{\min}}^{L_{\max}}\phi(L)\,dL}
\sim4.5\times10^{37}\ {\rm erg\,s^{-1}}.
$$

**Missing.** No explicit cluster mass function $dN_c/dM_c$, mass-to-light relation, age distribution or rule for renormalizing $\Sigma_0$ at another OB threshold is supplied. The Salpeter law below describes stars within a population. Raising the minimum count to 30 reduces the number of eligible clusters and, according to L636, 729, increases the required efficiency. Changing only $L_{\min}$ at fixed cluster count would miss this effect.

### 3.2 Wind bubble and acceleration limits

**L370–372, 484–548, 705–722.** The core launches an adiabatically expanding free wind. The WTS at $R_s=R_{\rm WTS}$ separates it from shocked wind. The contact discontinuity $R_{\rm cd}$ separates shocked wind from swept-up shocked ISM inside the forward shock $R_{\rm fs}$. The discussion mentions acceleration in less than 1000 yr, multiple explosions after several hundred thousand years, bubbles of order 50 pc and mechanical power up to $\sim10^{38}\ {\rm erg\,s^{-1}}$ over 10 Myr. These are contextual scales. No time evolution for the radii, ambient-density law, hydrodynamic solution, entrainment rate, mass-loading factor or cluster escape function is specified.

**Eqs. (8)–(11).** Here $q$ denotes charge ($Ze$ in Gaussian cgs), $\zeta=3r_g/\lambda$ compares gyroradius with scattering mean free path, and $\zeta=3$ is the optimistic Bohm limit. These symbols change meaning in the transport and injection equations. Equate the diffusion length $\kappa/V_w$ to the WTS scale, with $\kappa=pc^2/(\zeta qB)$ as printed in this acceleration context.

$$
E_{\max}\sim\zeta q B_{\rm WTS}R_{\rm WTS}\frac{V_w}{c}.\tag{8}
$$

$$
B_c\sim150
\left(\frac{n_c}{10\,{\rm cm^{-3}}}\right)^{1/6}
\left(\frac{\eta_T}{0.1}\right)^{1/3}
\left(\frac{N_{\rm OB}}{100}\right)^{2/9}
\left(\frac{R_c}{1\,{\rm pc}}\right)^{-2/3}\,\mu{\rm G}.\tag{9}
$$

$n_c$ is core number density, $\eta_T$ the turbulence generation efficiency, $R_c$ the core radius and $N_{\rm OB}$ the OB count. Advection with $B\propto r^{-1}$ gives $B_cR_c=B_{\rm WTS}R_{\rm WTS}$, so

$$
E_{\max}\sim\zeta q B_cR_c\frac{V_w}{c}.\tag{10}
$$

$$
E_{\max}\sim6
\left(\frac{\zeta}{3}\right)
\left(\frac{n_c}{10\,{\rm cm^{-3}}}\right)^{1/6}
\left(\frac{\eta_T}{0.2}\right)^{1/3}
\left(\frac{N_{\rm OB}}{1000}\right)^{2/9}
\left(\frac{R_c}{1\,{\rm pc}}\right)^{1/3}
\left(\frac{v_w}{2000\,{\rm km\,s^{-1}}}\right)\,{\rm PeV}.\tag{11}
$$

Equation (11) gives a **proton** estimate. The reference $\eta_T$ and $N_{\rm OB}$ change between (9) and (11). At the reference values of (11), (9) gives $315.25\,\mu{\rm G}$ and (10) gives about 5.84 PeV. The paper rounds this to 6 PeV.

**Eq. (12).** For an SNR shock propagating through the free wind upstream of the WTS, the quoted estimate is

$$
E_{\max}\sim21
\left(\frac{V_c}{5000\,{\rm km\,s^{-1}}}\right)
\left(\frac{\zeta}{3}\right)
\left(\frac{R_c}{1\,{\rm pc}}\right)
\left(\frac{N_{\rm OB}}{1000}\right)^{2/9}
\left(\frac{n_c}{10\,{\rm cm^{-3}}}\right)^{1/6}
\left(\frac{\eta_T}{0.2}\right)^{1/3}
\left[1-\left(\frac{R_c}{R_{\rm WTS}}\right)^{1/7}\right]\,{\rm PeV}.\tag{12}
$$

Keep the linear $R_c$ factor as printed. Context identifies $V_c$ with the shock speed, without a velocity history. $R_{\rm WTS}/R_c=5$–30 gives a bracket of 0.2054–0.3848, hence 4.31–8.08 PeV for protons at the reference speed and 17.25–32.33 PeV at $2\times10^4$ km/s. A faster shock, faster wind or amplified field might help. No amplification factor is specified. The cited $E_{\rm CR}\simeq10E_\gamma$ and 1.4 PeV photon imply about 14 PeV on that approximation. None of these estimates independently fixes the **50 PeV** value adopted for spectral agreement. The paper itself notes the possible overestimate and composition dependence (L706–714).

### 3.3 Wind yields and eight species

**Eqs. (13)–(16), L550–577, 609–629, 734.** A coeval population at $t=0$ follows $dn/dm\propto m^{-2.35}$. The stellar tracks run from ZAMS to core carbon burning at a mass-dependent upper time, for rotation at 60% of critical speed. For initial stellar mass $m$ and element $X$,

$$
M_w(X,m,t)=\int_0^t\dot m_w(X,m,t')\,dt',\tag{13}
$$

$$
\dot m_w(X,m,t')={\rm mass\ fraction}(X,m,t')\,\dot m(m,t')
=f(X,m,t')\frac{dm_{\rm star}}{dt'},\tag{14}
$$

$$
f(X,m)=\frac{M_w(X,m,t)}{M_{w,\rm tot}(m,t)}
=\frac{\int_0^t\dot m_w(X,m,t')\,dt'}{\int_0^t\dot m(m,t')\,dt'},\tag{15}
$$

$$
\langle f(X)\rangle=
\frac{\int_0^m f(X,m)\,A m^{-2.35}\,dm}
{\int_0^m A m^{-2.35}\,dm}.\tag{16}
$$

$M_w$ is ejected mass, $\dot m_w$ mass per time, both fractions dimensionless. $A$ in (16) is an IMF normalization. The mass derivative in (14) would be negative for a decreasing stellar mass, so the positive ejection-rate convention needs clarification. The printed zero lower limit makes the IMF normalization divergent, and $m$ serves as both variable and upper limit. The authors call (16) mass-weighted. It weights the individual wind fractions by the IMF with no explicit extra $m$ or total ejecta mass. Physical mass bounds, track grid, metallicity and the averaging implementation are unavailable. A first reproduction can take Table 1 as an input. Rebuilding it from stellar evolution remains separate.

**Table 1** (`Table:1`, L614–630). The first three columns reproduce the source. The last two are derived from nuclear charge and the adopted cutoff. The paper does not tabulate isotope mass numbers.

| Element | $q$ | Fractional abundance in winds | $Z$ | $E_c$ (PeV per nucleus) |
|---|---:|---:|---:|---:|
| Proton | 2.25 | 0.86 | 1 | 50 |
| Helium | 2.23 | 0.13 | 2 | 100 |
| Carbon | 2.20 | $3.32\times10^{-3}$ | 6 | 300 |
| Oxygen | 2.24 | $8.51\times10^{-4}$ | 8 | 400 |
| Neon | 2.24 | $8.83\times10^{-5}$ | 10 | 500 |
| Magnesium | 2.28 | $3.62\times10^{-5}$ | 12 | 600 |
| Silicon | 2.24 | $3.42\times10^{-5}$ | 14 | 700 |
| Iron | 2.24 | $3.72\times10^{-5}$ | 26 | 1300 |

The fractions sum to **0.9943669**. The missing 0.0056331 is unassigned. Rounding and omitted species cannot be separated here. Do not silently rescale. Equations (13)–(16) describe mass fractions. A number fraction would require division by mass and a stated normalization. L734 reports 2–3% changes in mean log mass from rotation and 5–7% using other abundance calculations, without an energy-dependent error model.

### 3.4 Injection, efficiency and spectral variables

**Eq. (7), L475–481, 633–636, 706, 729–732.** Here $A$ is the nuclear mass number, $p$ momentum **per nucleon**, $Ap$ total nuclear momentum and $q$ the positive source index. The differential injection into $dp$ per cluster is

$$
Q(p)=Q_0(Ap)^{-q}\exp\left(-\frac{Ap}{Zp_{\max}}\right).\tag{7}
$$

The steady source has units of particles per time per unit $p$. At high energies $p_{\max}c\simeq5\times10^7$ GeV, giving $E_c(Z)\simeq5\times10^7 Z$ GeV per nucleus or $50Z/A$ PeV per nucleon. This is an exponential scale, with flux above it. No integration of a cluster-dependent cutoff distribution is specified.

| Symbol | Meaning | Value |
|---|---|---|
| $f$ | Fraction of cluster wind kinetic power injected into CRs, free | $\sim0.05$ |
| $\eta$ | Old SNR size/filling correction in the disk re-acceleration term | $1.02$ |
| $\eta_T$ | Turbulence efficiency in the field and acceleration estimates | 0.1 in (9), 0.2 in (11)–(12) as reference values |
| $f(X,m,t')$, $f(X,m)$ | Instantaneous and integrated wind mass fractions | See (14)–(16) |

**Normalization gap.** Only the proportionality of $Q_0$ to $f$ is stated. There is no prescription for mapping the eight abundances and unequal slopes to $Q_{0,i}$, no reference momentum for amplitude ratios, and no explicit kinetic-energy normalization integral or bounds. A proposed budget test with kinetic energy per nucleon $T_n$ is

$$
\sum_i\int_{p_0}^\infty A_i T_n(p) Q_i(p)\,dp
\stackrel{?}{=}f\langle L_w\rangle
\simeq2.25\times10^{36}\ {\rm erg\,s^{-1}}
$$

per cluster, if the full budget is assigned above threshold to these species. Convert GeV to erg with $1\,{\rm GeV}=1.602176634\times10^{-3}$ erg. This single equality cannot determine eight weights. The authors assume efficiency independent of membership and cite $L_\gamma\sim10^{-3}L_w$. At fixed source properties, a 20% active fraction would require roughly five times the efficiency, about 25%. Larger diffusion also raises the required $f$.


### 3.5 Thin-disk transport and interaction losses

**Eq. (3), L402–430, 606–607.** $N$ is the differential number per volume per unit $p$. Sources, interactions and weak old-SNR shocks lie at $z=0$. Above and below the plane only spatial diffusion remains. In the steady state,

$$
\nabla\cdot(D\nabla N)-[nv\sigma+\zeta]\delta(z)N
+\left[\zeta s p^{-s}\int_{p_0}^p N(u)u^{s-1}\,du\right]\delta(z)
=-Q(r,p)\delta(z).\tag{3}
$$

The unnumbered definitions are

$$
Q(r,p)=\nu(r)H[R-r]H[p-p_0]Q(p),\qquad
D(\rho)=D_0\beta(\rho/\rho_0)^\delta,\qquad
\rho=\frac{Apc}{Ze},\qquad \beta=\frac{v(p)}{c},
$$

$$
\zeta=\eta V\nu_{\rm SN},\qquad V=\frac{4\pi}{3}\mathfrak R^3 .
$$

$H[t]$ is 1 for positive arguments and 0 for negative arguments. Its value at zero is unspecified. Plain $H$ denotes halo half-height. $Q(r,p)$ is a surface rate per momentum. $\delta(z)$ supplies inverse length. Here $\zeta$ has dimensions of speed, unlike the Bohm parameter.

| Input | Value and convention |
|---|---|
| $H$, $R$ | $z=\pm5$ kpc, radial extent 20 kpc. The text calls $R$ a halo boundary and also truncates the source there. |
| $D_0,\rho_0,\delta$ | $9\times10^{28}\ {\rm cm^2\,s^{-1}}$, 3 GV, 0.33. $D_0,\delta,\eta,s$ adopted from the B/C analysis of Thoudam & Hörandel (2014). |
| $p_0$ | Low-energy truncation at 100 MeV/nucleon to approximate ionization. Interpreting this as kinetic energy gives $p_0c=\sqrt{T_n(T_n+2m_nc^2)}\simeq0.44458$ GeV for $m_nc^2=0.938272$ GeV. |
| $\mathfrak R,\nu_{\rm SN},\eta,s$ | 100 pc, 25 SNe Myr$^{-1}$ kpc$^{-2}$, 1.02, 4.5. Derived $\zeta=0.10681415$ kpc/Myr $\simeq1.04442\times10^7$ cm/s. L430 places the main re-acceleration effect below $10^5$ GeV. |
| $n$ | Hydrogen column $7.24\times10^{20}$ atoms cm$^{-2}$ plus 10% for He, hence $7.964\times10^{20}$ cm$^{-2}$. No explicit separate He reaction network. |
| $\sigma(p)$ | Inelastic destruction cross-section. $nv\sigma$ has units cm/s, $1$ mb $=10^{-27}$ cm$^2$. Only the proton prescription is attributed, to Kelner et al. (2006). |

**Spallation gap.** Equation (3) removes primaries. It contains no heavier-parent fragmentation source or continuous energy-loss operator. Heavy-nucleus fits, threshold handling and extrapolations are unspecified.

- [Kelner et al. (2006), Eqs. (73), (79)](https://arxiv.org/pdf/astro-ph/0606058) give $\sigma_{pp}=(34.3+1.88\ell+0.25\ell^2)$ mb at high energy, $\ell=\ln(E_p/1\,{\rm TeV})$. The threshold version multiplies by $[1-(E_{\rm th}/E_p)^4]^2$ above $E_{\rm th}\simeq1.22$ GeV in total proton energy. The pion-production channel closes below threshold. Bhadra et al. do not identify which expression they used.
- [Thoudam et al. (2016), Table 1 and surrounding text](https://www.aanda.org/articles/aa/pdf/2016/11/aa28894-16.pdf#page=5) use Letaw et al. (1983) for heavier nuclei. Its use for the cluster component is unconfirmed.

### 3.6 Green function, printed kernel and convergence risk

**L440–458.** The text joins the two half-halo solutions by the disk jump condition and writes
$N(r,z,p)=2\pi\int_0^\infty dp'\int_0^\infty r'\,dr'\,G(r,r',z,p,p')Q(r',p')$.
At $z=0$ the printed Eq. (4) can be grouped as follows, with $k$ dependence made explicit and the whole square bracket inside the $k$ integral.

$$
\begin{aligned}
N(r,p)&=\int_0^R r'\,dr'\,\Sigma_0 e^{-(r'-R_p)^2/\sigma^2}
\int_0^\infty k\,dk\,\frac{J_0[k(r-r')]}{L_k(p)}\,\mathcal B_k(p),\\
\mathcal B_k(p)&=Q(p)+\zeta s p^{-s}\int_{p_0}^p
p'^s Q(p')A_k(p')\exp\left(\zeta s\int_{p'}^p A_k(u)\,du\right)dp'.
\end{aligned}\tag{4}
$$

$$
L(p)=2D(\rho)k\coth(kH)+nv\sigma(p)+\zeta,\tag{5}
$$

$$
A(p)=\frac{1}{pL(P)}.\tag{6}
$$

$J_0$ is the order-zero Bessel function and $k$ is inverse length. Equation (6) prints uppercase $P$ without definition. Reading this as $L_k(p)$ gives a dimensionless exponent. This auxiliary $A_k$ is unrelated to mass number. With $D$ in cgs, convert $k$ to cm$^{-1}$ and $H$ to cm consistently.

**Critical diagnostic at Earth.** [Thoudam & Hörandel (2014), Eq. (6) and Appendix A.19–A.20](https://arxiv.org/pdf/1404.3630) use the radial difference expression and evaluate their uniform disk at $r=0$. Here $r=8.5$ kpc. The planar separation for a source at relative azimuth $\phi$ is $d=\sqrt{r^2+r'^2-2rr'\cos\phi}$. For a translationally invariant planar Green function, the axisymmetric average is

$$
\frac1{2\pi}\int_0^{2\pi}J_0(kd)\,d\phi=J_0(kr)J_0(kr').
$$

It agrees with $J_0[k(r-r')]$ at the centre but generally differs off axis. Define $S(k)=\int_0^R r'\nu(r')K(k,r,r')\,dr'$. At an interior point, the local contribution to the literal kernel gives $S(k)\sim2r\nu(r)/k$ because $\int_0^\infty J_0(x)\,dx=1$. For large $k$, $L_k\sim2Dk$ and $\mathcal B_k\to Q$. The resulting $kS(k)\mathcal B_k/L_k\sim r\nu(r)Q/(Dk)$ gives **logarithmic divergence with the upper cutoff**, even without re-acceleration.

Independent radial quadrature during this survey used the printed profile with $\Sigma_0=14$, $R_p=4.675$ kpc and a split at Earth for the difference kernel. The entries are $kS(k)$ in kpc$^{-1}$.

| $k$ (kpc$^{-1}$) | Printed difference kernel | Azimuth-averaged product |
|---:|---:|---:|
| 4 | 46.36029 | $2.3350\times10^{-3}$ |
| 16 | 46.81341 | $3.3925\times10^{-4}$ |
| 64 | 46.83461 | $1.0289\times10^{-5}$ |
| 256 | 46.83556 | $-1.1111\times10^{-7}$ |

The predicted first-column limit is $2r\nu(r)=46.83570$ kpc$^{-1}$. This tests the printed expression, without establishing what the authors' code evaluated. No $k_{\max}$, regularization or angular quadrature is reported. Compare successive $k_{\max}$ doublings at fixed resolved spatial accuracy. Keep the literal expression and the angle-averaged alternative separately labelled. A finite radial absorbing wall would require a further boundary choice, e.g. discrete $J_0$ zeros for $N(R)=0$. The continuous transform with a finite source disk does not impose that wall. Resolve the geometry before inferring $f$ from amplitudes.

### 3.7 Flux, Galactic backgrounds and composition

**Energy convention.** Fig. 4 (L584) defines $I(E)=(c/4\pi)N(E)$ at Earth and plots $E^3 I(E)$. All spectrum panels label $E$ in GeV and the ordinate in $\mathrm{GeV^2\,cm^{-2}\,sr^{-1}\,s^{-1}}$. The source omits the momentum-to-energy conversion and leaves kinetic versus total energy at low energy unclear. For a proposed common energy per nucleus, ignoring nuclear binding, $E_{\rm tot}=A\sqrt{(pc)^2+(m_nc^2)^2}$ and $T=E_{\rm tot}-Am_nc^2$. Either gives $dE/dp=A v$ in consistent physical units, so $N_E=N_p/(Av)$. In GeV and GeV/$c$ numerical coordinates the Jacobian is $1/(A\beta)$. At low energy explicitly distinguish the caption's $c$ from the isotropic $v$ convention. Preserve the separate $\beta$ in $D$.

**First Galactic component (L339–342, 642).** Ordinary SNRs are uniform in the plane, with diffusion and old-shock re-acceleration. The authors import the Thoudam et al. (2016) contribution. The fitted proton cutoff is $2.5\times10^6$ GeV and the Fe scale is $6.5\times10^7$ GeV. They report only about 30% of the observed intensity above roughly $2\times10^7$ GeV. This population and the fast shocks *inside* clusters play different roles.

For reconstruction, [the upstream Table 1](https://www.aanda.org/articles/aa/pdf/2016/11/aa28894-16.pdf#page=5) gives, in the eight-element order above, SNR indices $(2.24,2.21,2.21,2.25,2.25,2.29,2.25,2.25)$ and energies per SN $(6.95,0.79,0.0242,0.0252,0.00378,0.00517,0.00501,0.00495)\times10^{49}$ erg for $10^{51}$ erg per explosion. These upstream quantities are distinct from the wind fractions in Bhadra et al. Table 1.

**Extragalactic alternatives (L344–354, 643, 681–683).**

- **EG-UFA** follows [Unger et al. (2015)](https://doi.org/10.1103/PhysRevD.92.123001). Nuclei accelerated at GRB or tidal disruption shocks compete between escape and source photodisintegration. Fast escape at high energy and secondary protons below the ankle produce a smooth transition.
- **EG-MPCS** adds a minimal model to primordial cluster shocks (PCS). The [minimal component](https://doi.org/10.22323/1.236.0249) has sources uniform in comoving volume and a rigidity-limited power law. The steepening above $\sim3\times10^{10}$ GeV is mainly intrinsic. PCS accelerates primordial protons and He at galaxy-cluster accretion shocks, limited by CMB pair losses. The intersection produces a proton dip and structure near $10^9$ GeV. The key `Rachen2016` resolves to Rachen (2015) in `sample631.bbl`.
- The paper supplies no reproducible EG per-species flux tables, source evolution, complete indices, rigidity cutoffs, relative normalizations or revised $(f,p_{\max})$ pair for MPCS. An EG total alone cannot determine composition. The two EG options are mutually exclusive.

**Eqs. (18)–(19), L648–664.** The shower-depth conversion uses proton and iron mean depths at the same energy and with the same hadronic model, conventionally in g cm$^{-2}$.

$$
\ln A_i=\frac{X_{\max}^i-X_{\max}^{\rm p}}
{X_{\max}^{\rm Fe}-X_{\max}^{\rm p}}\ln A_{\rm Fe}.\tag{18}
$$

The operational reading of the numerator of (19) places the flux inside the sum, as indicated by L663. The TeX closes the summation group before the multiplication sign.

$$
\langle\ln A\rangle(E)=\frac{\sum_i I_i(E)\ln A_i}{\sum_i I_i(E)}.\tag{19}
$$

Here $I_i=I_{i,\rm SNR}+I_{i,\rm cluster}+I_{i,\rm EG}$ and $I_{\rm all}=\sum_i I_i$. Fig. 4 thin elemental curves include only the two Galactic terms. For an EG model with known total flux and mean log mass one may add its flux times that moment directly to the numerator. Missing inputs include the adopted isotope/group mapping, shower reference curves for EPOS-LHC and QGSJET-II-04, and experimental arrays. Negative inferred shower values can occur outside the reference interval. Preserve data and errors.

**Eq. (20), L716–720.** Diffusive anisotropy $\Delta=(3D/c)|\nabla N|/N$ is reported as 0.04–0.2 over 1–100 TeV, substantially above the measured $(0.5$–$1)\times10^{-3}$. The gradient prescription at the disk jump and the species combination are unspecified. L368 quotes $36/Z$ pc at $Z\times10^8$ GeV in $3\,\mu{\rm G}$. Since $r_g\propto E/Z$, the quoted $1/Z$ scaling holds at fixed $10^8$ GeV, while the stated charge-scaled energy gives about 36 pc independently of $Z$. L736–738 place the drift transition near $Z\times10^{17\text{–}18}$ eV and report little change in a ballistic-like test above $10^{17}$ eV. No modified $D$ law is given.

## 4. Target figures and panel inventory

All six active files are directly in `src/`. Ranges below approximate the **plot frames** from major tick spacing, including margins beyond the final labelled tick. Spectrum panels use log–log axes with the energy and intensity units in §3.7. Mass panels use log energy in GeV and linear dimensionless $\langle\ln A\rangle$.

| Figure, TeX label and caption location | Active image | Panel, axes and caption content |
|---|---|---|
| 1 · `fig:stellar_bubble` · L357–363 | `bubble.png` | Schematic only. Core, upstream wind, WTS $R_s$, downstream shocked wind, $R_{\rm cd}$, swept-up ISM and $R_{\rm fs}$. No numerical axes. |
| 2 top · `fig:dist_cluster` · L432–438 | `distribution.png` | Face-on schematic of clusters, Galactic centre, annulus and angle $d\alpha$. Star symbols illustrate geometry without a sampling prescription. |
| 2 bottom | `distribution.png` | Galactocentric distance 0–15 kpc versus $dN/dA$ in arbitrary units, 0–1.05. Peak labelled 4.6 kpc and Earth near 8.5 kpc. Compare $\nu/\Sigma_0$, excluding the annular area factor. Red marker near 0.1 lies below the model curve. |
| 3 · `fig:cluster_comp` · L539–545 | `final_all_particle_stellar_wind_50pev.png` | $1$–$3\times10^{11}$ GeV, $E^3I\approx0.02$–$10^3$. Thick maroon cluster total, eight thin species, $f\sim5\%$, 50 PeV proton cutoff. Demonstrates successive elemental turnovers. Caption calls thin curves dashed, while the raster shows solid p and dotted Mg among other styles. |
| 4 · `fig:all_comp` · L580–586 | `all_particle_UFA_50pev.png` | $1$–$3\times10^{11}$ GeV, $E^3I\approx0.2$–$2\times10^3$. Maroon solid SNR, dashed clusters, dotted UFA per caption, blue all-particle sum. Thin Galactic species combine SNR and clusters. Tests coverage across the knee and ankle. |
| 5 · `fig:log_mass` · L596–601 | `mean_mass_pcs_ufa_min_final.jpg` | $10^6$–$6\times10^{10}$ GeV, $-0.8$ to 5. Green SNR + clusters + UFA prediction. Compare the dip and recovery with shower-model-dependent data, optical envelope and KASCADE band. L664 discusses agreement to $10^{11}$ GeV beyond the visible frame and deviations at $2\times10^7$–$10^8$ GeV. |
| 6 top · `fig:extragalactic_compare` · L673–679 | `final_eg_comparison_2.jpg` | $10^6$–$2\times10^{11}$ GeV, $E^3I\approx5$–$8\times10^3$. Blue total, maroon SNR and clusters, green EG-MPCS, thin species. The transition has sharper structure than Fig. 4. |
| 6 bottom | `final_eg_comparison_2.jpg` | Same axes as Fig. 5. Red MPCS and green UFA each combined with both Galactic populations. Compare the depth and location of the mass minimum. |

**Observations.** Fig. 3 cites IceTop, Tibet III, Auger and HiRes II at high energy. Lower-energy points pool CREAM, ATIC-2, AMS-02, PAMELA, CRN, HEAO, TRACER, KASCADE and DAMPE by element. Proton and He use black and grey squares with errors, O purple pluses, C/Fe/Ne/Si red/blue/green/magenta circles, Mg black stars. Fig. 4 refers back to these data although its visible legend omits HiRes II. Fig. 6 top shows the four high-energy experiments. Figs. 5 and 6 bottom show TUNKA, Yakutsk and Auger with black EPOS-LHC and grey QGSJET-II-04 conversions, KASCADE shading and the Kampert & Unger (2012) optical bounds. The right-hand H, He, C, Si and Fe labels are mass guides.

**Other image files and caption status.** These files have no active scientific figure caption in `sample631.tex`. The associations below identify related names only.

| Location | Files | Relation |
|---|---|---|
| `src/` | `mean_mass_pcs_ufa_min_final_2.png` | Alternative mass image, unused for Fig. 5 |
| `src/` | `orcid-ID.png`, `samplefig.png` | Author icon and template asset |
| `src/image/` | `SB.png`, `stellar_bubble.png` | Bubble alternatives |
| `src/image/` | `cluster_distribution_MW_2.jpg` | Distribution alternative |
| `src/image/` | `final_all_particle_stellar_wind_9.28_0.05_50pev.jpg`, `final_all_particle_stellar_wind_9.28_0.05_50pev.png` | Cluster spectrum alternatives. The filename supplies no adopted parameter. |
| `src/image/` | `all_particle_UFA.jpg`, `all_particle_UFA_50pev.jpg`, `all_particle_PCS.jpg` | Alternative all-particle spectra |
| `src/image/` | `mean_mass_pcs_ufa_min_final_2.jpg`, `final_eg_comparison.jpg` | Alternative composition and EG comparison |

Two disabled `\iffalse` blocks refer to absent files. L460–467 associates `image/cluster_distribution.jpg` with a radial distribution, and L686–693 associates `image/mean_mass_9.28_0.05_300pev.pdf` with a Galactic-only wind versus cluster mass comparison. Neither contributes a numbered figure.

**Recommended CPU targets, in order.** Fig. 2 bottom with the top geometry as context directly tests the source measure. Fig. 3 is the primary physics target for all eight propagated spectra and their sum. Fig. 4 adds the most informative full-spectrum test once SNR and UFA inputs are independently fixed. Only Fig. 2's numerical curve is specified end to end here. Fig. 3 needs the kernel and normalization choices above. Fig. 4 additionally needs the backgrounds. Figs. 5–6 require EG composition or its first moment and should remain conditional. Observational overlays require separately sourced points.

## 5. Paper scale & compute feasibility

The authors use a steady, semi-analytic treatment with eight elements. They report no quadrature mesh, time steps, Monte Carlo draws, solver tolerances, precision, cutoff in $k$, runtime or memory. GADI and AVATAR are acknowledged in connection with the supplied abundance simulations (L759). Taking Table 1 as published avoids a stellar-evolution calculation. The following are **planning estimates**, with no production run or runtime benchmark.

| Proposed scale | Radial nodes, wavenumbers, momenta per species | Work for one cluster model | CPU and memory estimate |
|---|---|---|---|
| Test | 256, 256, 256 | $6.55\times10^4$ radial pairs and $5.24\times10^5$ species-mode-momentum cells | Seconds to tens of seconds, aim below 60 s, under 0.25 GiB with blocks |
| Default | 2048, 2048, 1024 | $4.19\times10^6$ pairs and $1.68\times10^7$ cells | Tens of seconds to a few minutes, roughly 0.1–0.5 GiB with blocks |
| Refinement | 4096, 4096, 2048 | $1.68\times10^7$ pairs and $6.71\times10^7$ cells | Minutes on CPU, target under 1 GiB with blocks |

Use float64, $r'\in[0,20]$ kpc, log momentum from $p_0$ to at least $3\times10^{11}$ GeV/$c$ per nucleon for full proton coverage, and an independently refined common nuclear energy grid. Extend the top boundary for energy integrals. Test the spatial transform initially over $k=0$–32 kpc$^{-1}$, then double the upper bound and refine both spatial grids to resolve oscillations. The survey's high-$k$ samples used adaptive quadrature. A coarse fixed grid may alias the tail. No finite grid cures the literal divergence.

Precompute the radial factor once for each profile and kernel. For fixed $k$, set $C(p)=\zeta s\int_{p_0}^p A_k(u)\,du$. Factor the exponential in (4) as $\exp[C(p)-C(p')]$ and accumulate the history on the log grid, using local rescaling if needed. The resulting work is $O(N_rN_k+8N_kN_p)$ instead of a nested momentum integral at every point. One default $N_k\times N_p$ double array occupies 16 MiB. A block of 128 modes at 1024 momenta uses 1 MiB per array. Process species sequentially. Additional background models and kernel comparisons add passes. No GPU is needed for these integrals. Runtime excludes reconstruction of an external EG propagation model.

## 6. Reusable primitives candidate list

| Candidate | Independent test and boundary |
|---|---|
| Nuclear kinematics and differential-spectrum conversion | Round-trip $p$ per nucleon, rigidity and energy per nucleus with Jacobian. Preserve integrated particle counts. Specify rest mass and kinetic or total energy. |
| Axisymmetric surface-source transform | Test uniform disks, direct azimuthal averaging and the central observer. Distinguish continuous Hankel transforms from a finite absorbing cylinder. |
| Thin-disk escape response $2Dk\coth(kH)$ | Test long- and short-wavelength limits and the vertical flux jump. Applies to homogeneous diffusion with the specified vertical escape condition. |
| Causal momentum integral for weak-shock re-acceleration | Compare cumulative and direct quadrature for a manufactured source. Require explicit spectral measure and lower boundary. |
| Flux-weighted logarithmic mass and multi-component sums | Check pure species, constant rescaling, regrouping and undefined zero total. Keep shower calibration separate. |
| Truncated power-law moments and rigidity cutoffs | Verify analytic normalization, logarithmic limiting cases and charge scaling. Use general bounds and indices. |

Existing SciPy primitives include `special.j0`, `j1`, `jn_zeros`, `erf` and `integrate.quad`, `simpson`, `cumulative_trapezoid`. Use upstream functions directly where sufficient. Extract only independently testable general operations or functionality needed by multiple reproductions. Keep the OB Gaussian, chosen population limits, core-field and shock calibrations, Table 1, $Q_0$ assumptions, EG choices, comparison data and plotting conventions local to this paper.

## 7. Independent verification hooks

### Analytic, dimensional and numerical checks

1. **Source measure.** With $b=R_p$ and $w=\sigma$, define
   $F(x)=\tfrac{w}{2}[\sqrt{\pi}b\,{\rm erf}((x-b)/w)-w e^{-(x-b)^2/w^2}]$.
   Then $N_c=2\pi\Sigma_0[F(R)-F(0)]\simeq2191.48$ for the nominal profile. Direct quadrature agrees. The 748 observed associations are the survey sample. The surface density peaks at 4.675 kpc, $dN_c/dr$ at $(b+\sqrt{b^2+2w^2})/2=5.4941$ kpc. At Earth $\nu/\Sigma_0=0.196789$ and $\nu=2.75504$ kpc$^{-2}$.
2. **Power budget.** The exact luminosity moment $\ln(L_{\max}/L_{\min})/(L_{\min}^{-1}-L_{\max}^{-1})=4.6516871\times10^{37}$ erg/s exceeds the quoted $4.5\times10^{37}$ by about 3.4% relative to the quoted value. Keep both baselines labelled. With the quoted value and all nominal clusters active, $L_{\rm CR,Gal}\simeq4.93\times10^{39}$ erg/s. Check §3.4 before propagation. Linear transport should double each cluster flux when $f$ doubles at fixed species weights.
3. **Shock and cutoff limits.** Verify $B r$ invariance, $E_{\max,\rm WTS}\propto R_c^{1/3}N_{\rm OB}^{2/9}v_w$ and the values in §3.2. Equation (12) vanishes for $R_{\rm WTS}=R_c$ and approaches its prefactor for large ratios. Divide the injection by its uncut power law to recover $e^{-1}$ at $Ap=Zp_{\max}$. Check Fe at $1.3\times10^9$ GeV for clusters and $6.5\times10^7$ GeV for SNRs. The peak of $E^3 I$ need not coincide with the cutoff.
4. **Spatial response.** A unit uniform disk gives $\int_0^R r'J_0(kr')dr'=R J_1(kR)/k\to R^2/2$. Compare the angular integral in §3.6 at $r=0$ and $8.5$ kpc. Check $k\coth(kH)\to1/H$ as $k\to0$ and $\to k$ at large $kH$. With no losses or re-acceleration, a uniform infinite sheet has $N(0)=Q_{\rm area}H/(2D)$ and $N(z)=N(0)(1-|z|/H)$. Outward diffusive fluxes through both faces sum to the injected surface rate.
5. **Re-acceleration and losses.** At $\zeta=0$ the history term vanishes and each mode is proportional to $Q/(2Dk\coth(kH)+nv\sigma)$. At $p=p_0$ only the history integral vanishes. Check the signed disk jump by integrating (3) across $z=0$. For a trial $N(u)=C u^{-a}$ the gain without the prefactor $\zeta$ is $sC p^{-s}(p^{s-a}-p_0^{s-a})/(s-a)$, with $sC p^{-s}\ln(p/p_0)$ at $a=s$. For the printed $dp$ measure the integral of this gain operator over $[p_0,\infty)$ is $s/(s-1)$ times the input integral for integrable nonnegative $N$. Do not impose exact particle conservation on this phenomenological term or silently change its prefactor.
6. **Spectral and composition limits.** For $\beta\simeq1$, diffusion domination and negligible cutoff, expect $I_i\propto E^{-(q_i+\delta)}$ at fixed species, e.g. $-2.58$ for protons. For nonnegative fluxes the mass moment lies between the smallest and largest contributing $\ln A$. Pure protons give zero, pure Fe gives $\ln A_{\rm Fe}$, equal flux gives the arithmetic mean of the logs. Equation (18) must map the p and Fe reference depths to those endpoints. Check nonzero denominators explicitly.
7. **Convergence.** Compare cumulative integration against direct nested quadrature at selected momenta. Refine $N_r,N_k,N_p$ individually and extend integration bounds independently. A proposed target is under 1% change in well-resolved fluxes and under 0.02 absolute change in the mass moment over $10^7$–$10^9$ GeV. Report absolute errors in tiny tails and any failed convergence separately. Use the divergent literal branch as a diagnostic. Do not absorb its cutoff dependence into $f$.

### Raster checks for independent comparison

Approximate readings from the **active model curves**, obtained from pixel positions and the major ticks. These are visual cross-checks, distinct from tabulated measurements and author-supplied numbers. Allow roughly 5–10% in intensity and 0.05 in log mass for reading and line thickness, with larger uncertainty on steep tails.

| $E$ (GeV) | Fig. 3 cluster $E^3I$ | Fig. 4 total $E^3I$ | Fig. 5 UFA mixture $\langle\ln A\rangle$ |
|---:|---:|---:|---:|
| $10^7$ | 280 | 445 | 2.15 |
| $10^8$ | 320 | 350 | 2.17 |
| $10^9$ | 65 | 197 | 1.30 |
| $2\times10^9$ | 21 | 153 | 1.00 |

Fig. 3 reaches about $3.6\times10^2$ near $5\times10^7$ GeV. Fig. 6 bottom should reproduce Fig. 5's green curve, while the red MPCS curve has a shallower minimum. Use the reported anisotropy excess and the tension around $2\times10^7$–$10^8$ GeV as checks on claims of agreement. Reserve digitized points for independent verification and plotting. Never use them to generate the computed source spectra.

**Planning handoff.** Establish the off-centre kernel and radial boundary, then document the species power allocation and nuclear loss law before assessing the 5% claim. Track external SNR and EG provenance separately. Until those inputs are resolved, the source profile and analytic checks are reproducible, while a unique absolute spectrum and composition remain underdetermined.

