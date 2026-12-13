# Pulse profile modelling of accreting millisecond pulsars with disc occultation and its impact on parameter inference

**Deep Survey · 2026_amsp_disc_occultation_pulse_profiles · surveyed · 2026-12-14**

**Finding.** The disc removes rays selectively in phase. The strongest change in a light curve need not give the largest inference bias. In the near-polar simulation, even the correct model fits the counts well while missing the injected mass at $68\%$ credibility (Run 4). In the two-peak simulation the profiles nearly coincide, yet fitting without blocking at fixed inclination gives a second solution near $2.27\,M_\odot$ and $15.75\,\mathrm{km}$ (Run 12). Run 13 includes blocking and finds only the near-truth solution. These are conditional results from simulated NICER counts.

**Recommendation.** Reproduce Fig. 2 first. It isolates the ray mask with a spherical star and a specified beam. Then test the four-dimensional survey in Fig. 3 and the phase dependence in Fig. 4. Reserve the posterior comparison in Figs. 5–9 for a calibrated count model and independently checked sampling. The reported $0.4\%$ agreement compares two codes using similar physics. It places no bound on the bias of an inferred radius.

## 1. Citation and access

Ying-Han Mao, Bas Dorsman, Anna L. Watts, Tuomo Salmi, Juri Poutanen and Xiang-Dong Li. [arXiv:2606.14493v1](https://arxiv.org/abs/2606.14493v1), 12 June 2026 · [PDF](https://arxiv.org/pdf/2606.14493v1) · [TeX source](https://arxiv.org/src/2606.14493v1). [MNRAS, DOI 10.1093/mnras/stag2157](https://doi.org/10.1093/mnras/stag2157), [online 11 November 2026](https://academic.oup.com/mnras/advance-article/doi/10.1093/mnras/stag2157/9032383), [volume 554, issue 1, January 2027](https://academic.oup.com/mnras/issue/554/1). The [queue](../queue.yaml) uses the preprint and online year. The template dates at L146–149 carry no publication information.

**Evidence key.** L numbers refer to `src/main.tex`. All numbered equations, tables, figures and page numbers below refer to cached v1. Its PDF metadata, title page, figure and table order were checked against the TeX and all nine source PNGs. **Supplement** gives equations from cited literature or their derivation where v1 delegates the physics. **Derived** marks independent calculations. Plot readings are approximate unless transcribed from printed labels. **Proposed** choices are for future work. No author software or inference was run.

| Local input under `.cache/papers/2606.14493/` | SHA-256 |
|---|---|
| `2606.14493.pdf`, 16 pages | `f0461f045337dd6422fb44e2d1f4b059cf33e9031091448dad588d221b234eae` |
| `source.tar.gz` | `85da341d3c28f1d8c50fbf55b312cda9e1d78cd910008fee39551ed0e495592d` |
| `src/main.tex` | `7d24586a22f9029e148e8d958daa44e0a146e48e5432be99feae692203e8465a` |

| Material | Reuse boundary for [Apache-2.0 AstroLab](../../LICENSE) |
|---|---|
| Cached manuscript and artwork | PDF rights metadata specifies the [arXiv non-exclusive distribution grant](https://arxiv.org/licenses/nonexclusive-distrib/1.0/). The source package contains manuscript material, bibliography, TeX build information and figures, with no general software license, ray tracer, posterior samples or detector files. L8 credits the RAS template. `mnras.cls` and `mnras.bst` separately declare LPPL 1.3 or later. Keep the cache private to the working tree. |
| Published article | The [OUP record](https://academic.oup.com/mnras/advance-article/doi/10.1093/mnras/stag2157/9032383) identifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute covered material, link the license, mark adaptations and check third-party credits. Do not extend article terms to code, separate data or a different version by assumption. |
| [Mao et al. data, DOI 10.5281/zenodo.20642751](https://zenodo.org/records/20642751) | L742–743 promises release on acceptance. The [journal manuscript](https://doi.org/10.1093/mnras/stag2157) reports public availability. The record, API and DataCite metadata were inaccessible in this check. File inventory, license, version, hashes, prior transforms, response matrices, synthetic counts and sample weights remain unverified. No separate downloadable independent comparison code (IC) is identified at L285–301. |
| [X-PSI](https://github.com/xpsi-group/xpsi) and [release history](https://github.com/xpsi-group/xpsi/blob/main/CHANGELOG.rst) | GPL-3.0. L275 and the v3.2 changelog identify the start of optional disc blocking. This does not pin the actual run commit, build, options or resolution. Implement from publications independently. Do not copy, translate or vendor GPL routines, tests or example scripts. Any external comparison should keep its environment and outputs separate and record their provenance. |
| [MultiNest](https://github.com/farhanferoz/MultiNest) and [PyMultiNest](https://github.com/JohannesBuchner/PyMultiNest) | The sampler requires its own agreement. The [distributed MultiNest license](https://github.com/JohannesBuchner/MultiNest/blob/master/LICENCE) restricts use to academic, research and similar non-commercial purposes under conditions. Verify the exact release. The Python wrapper is GPL-3.0 and its use here is unconfirmed. Bundle neither. Independently verify atmosphere tables, `tbnew` and NICER calibration rights before redistribution. |

## 2. Core methodological contribution

A photon can escape stellar self-eclipse through gravitational bending and still hit the disc. The observer sees a changing subset of the secondary cap. A larger hole admits more rays, while a line of sight nearer the disc plane usually moves the crossing farther out. A steady disc spectrum can dilute modulation but cannot represent this phase-selective loss. The experiment separates disc emission, blocking in the simulated data, and blocking in the fitted model (L180–195, 203–215, 555).

The new step in X-PSI is a visibility test following [Beloborodov 2002](https://arxiv.org/pdf/astro-ph/0201117) and [Ibragimov & Poutanen 2009, Appendix C](https://arxiv.org/pdf/0901.0073#page=17). A comparison against IC under matched assumptions precedes a geometry scan and staged recovery of up to 19 parameters. The [existing methods](../../methods/INDEX.md) handle cosmic-ray and jet transport and plasma scintillation. This problem adds relativistic surface transfer, a moving boundary in the visible image and a direct test of how model misspecification changes posterior modes.

## 3. Governing equations and conventions

### 3.1 Stellar frame, disc and spots

**Eq. 1, L186–193 and Table 2 notes.** Use gravitational mass $M$, circumferential equatorial radius $R_{\rm eq}$, spin frequency at infinity $f$, $\Omega=2\pi f$ and $R_{\rm g}=GM/c^2$. The paper's rounded scaling and its precise Newtonian corotation prescription are

$$
R_{\rm co}=\left(\frac{GM}{4\pi^2 f^2}\right)^{1/3}
\simeq31\,\mathrm{km}\left(\frac{M}{1.4M_\odot}\right)^{1/3}
\left(\frac{f}{400\,\mathrm{Hz}}\right)^{-2/3}.
$$

Typical values are $20$–$40\,\mathrm{km}$. The inference requires $R_{\rm eq}\lt R_{\rm in}\lt R_{\rm co}$ to avoid a propeller configuration. The single-spot scan has its own bounds. Assume a stationary, aligned, geometrically infinitesimal, opaque equatorial disc with an empty hole and unbounded blocking radius. Each intersected ray is lost. The treatment omits disc thickness, tilt, warps, transmission, scattered return, reflection and reprocessing. The outer limit for spectral emission is a separate input.

**Surface and coordinates, L203–211, 235–268.** Put the spin and disc normal along $+\hat{\mathbf z}$ and the distant observer in the $xz$ plane with $0\le i\lt\pi/2$. Colatitude $\theta$ increases southward. Use radians internally for instantaneous azimuth $\phi$, and cycles for spot phases and folded profiles. ST-U uses two circular regions of uniform local properties, ordered by $\theta_{\rm p}\lt\theta_{\rm s}$. Geometry and atmospheric parameters can differ. Only the injected configurations and the constrained geometry of Run 1 require antipodes.

**Derived cap convention.** A cap with centre direction $\hat{\mathbf s}_j$ includes $\hat{\mathbf r}\cdot\hat{\mathbf s}_j\ge\cos\zeta_j$. Reject centres separated by less than $\zeta_{\rm p}+\zeta_{\rm s}$. This uses central angles, including on the oblate surface. Confirm the authors' cap tessellation and edge treatment. For a positive rotation convention one may use $\phi=2\pi\Phi_{\rm em}+\ell$ for material longitude $\ell$. Record the fitted phase sign and meridian separately.

### 3.2 Supplement to L206–207 · oblate Schwarzschild transfer

The paper names the oblate Schwarzschild (OS) approximation and cites the transfer model. It prints neither the shape coefficients nor the Doppler, delay and flux kernels. The following reconstruction uses [AlGendy & Morsink 2014, Eq. 21 and Table 1](https://arxiv.org/pdf/1404.0609) and [Bogdanov et al. 2019, Sections 2–3](https://arxiv.org/pdf/1912.05707). Use a spherical Schwarzschild exterior, with rotation entering the surface shape and local special relativity. Frame dragging and the exterior mass quadrupole are omitted.

$$
r_{\rm s}=2R_{\rm g},\qquad A(r)=1-\frac{r_{\rm s}}r,\qquad
ds^2=-A(r)c^2dt^2+\frac{dr^2}{A(r)}
+r^2(d\theta^2+\sin^2\theta\,d\phi^2).
$$

$$
x=\frac{GM}{c^2R_{\rm eq}},\quad
\bar\Omega^2=\frac{\Omega^2R_{\rm eq}^3}{GM},\quad
o_2=\bar\Omega^2(-0.788+1.030x),\qquad
R=R_\theta=R_{\rm eq}(1+o_2\cos^2\theta).
$$

This empirical shape needs a validity check for extreme spins or compactness. For Fig. 2 set $o_2=0$ at the specified nonzero spin. Write $A_R=A(R)$ and use the static local orthonormal basis. The surface slope, outward unit normal and proper area in the static slice are

$$
q=\frac{dR/d\theta}{R\sqrt{A_R}},\qquad
\hat{\mathbf n}=\frac{\hat{\mathbf r}-q\hat{\boldsymbol\theta}}{\sqrt{1+q^2}},
\qquad dS=R^2\sin\theta\sqrt{1+q^2}\,d\theta\,d\ell .
$$

**Eq. 3, L228–233.** The emission angle $\alpha$ is measured from the local radial direction in the static frame. The conserved impact parameter has length units.

$$
u=\frac{r_{\rm s}}{R},\qquad b=\frac{R\sin\alpha}{\sqrt{1-u}} .
$$

**Supplement, null geodesic.** Denote the angular separation between emitter and observer by $\psi_{\rm e}$ to distinguish it from the decreasing angle along the path. For an outward direct ray use

$$
Q(r;b)=1-\frac{b^2 A(r)}{r^2},\qquad
\Psi(r;b)=\int_r^\infty\frac{b\,d\rho}{\rho^2\sqrt{Q(\rho;b)}},
\qquad \Psi(R;b)=\psi_{\rm e}.
$$

For $R\gt3GM/c^2$ bracket $b$ between zero and $R/\sqrt{A_R}$ on this branch. Test the maximum bending angle before inversion. The optional shortcut $\cos\alpha\simeq u+(1-u)\cos\psi_{\rm e}$ is a separate approximation. V1 specifies an approximate **crossing** formula and does not require this shortcut for the primary ray solver. With $\sin\psi_{\rm e}\ne0$ the initial direction and projection on the true surface normal are

$$
\hat{\mathbf p}=\cos\alpha\,\hat{\mathbf r}+
\sin\alpha\,\frac{\hat{\mathbf k}-\cos\psi_{\rm e}\,\hat{\mathbf r}}{\sin\psi_{\rm e}},
\qquad \mu=\hat{\mathbf n}\cdot\hat{\mathbf p}.
$$

Require $\mu\gt0$, escape and no re-intersection with the star. Use the radial limit at alignment. At exact antipodal alignment the ray plane needs separate treatment. An oblate element can emit with $\alpha\gt\pi/2$ and still have $\mu\gt0$. For an escaping inward ray find the outer turning point $r_{\rm t}$ solving $Q=0$ between the photon sphere and $R$. Replace the total sweep by $2\Psi(r_{\rm t};b)-\Psi(R;b)$ and select the inward angle. Check the whole path against the stellar surface. The polar compactness cut in v1 reaches below $3GM/c^2$. A direct, single-image solver cannot silently cover the entire prior. Flag unsupported branches, multiple windings and near-critical rays.

### 3.3 Eqs. 2 and 4–8 · where a visible ray crosses the disc

**Eqs. 4, 5 and 7, L235–266.** The ray lies in a plane through the stellar centre. Its unnormalized normal is $\mathbf N=\hat{\mathbf r}\times\hat{\mathbf k}$.

$$
\begin{aligned}
\hat{\mathbf r}&=(\sin\theta\cos\phi,\sin\theta\sin\phi,\cos\theta),\\
\hat{\mathbf k}&=(\sin i,0,\cos i),\\
\mathbf N&=(\sin\theta\sin\phi\cos i,\,
\cos\theta\sin i-\sin\theta\cos\phi\cos i,\,-\sin\theta\sin\phi\sin i),\\
C&=\cos\psi_{\rm e}=\hat{\mathbf r}\cdot\hat{\mathbf k}
=\cos i\cos\theta+\sin i\sin\theta\cos\phi .
\end{aligned}
$$

**Eqs. 6 and 8, L247–275.** The intersection is a line with two directions. For a southern emitter on the direct arc to a northern observer select the one lying between the endpoints.

$$
\begin{aligned}
H&=\sqrt{\cos^2 i+\cos^2\theta-2\cos i\cos\theta\,C},\\
\hat{\mathbf d}&=\frac{\cos i\,\hat{\mathbf r}-\cos\theta\,\hat{\mathbf k}}{H},
\qquad \cos\psi_{\rm d}=\frac{\cos i\,C-\cos\theta}{H}.
\end{aligned}
$$

**Sign check.** With the printed Eq. 5, Eq. 6 gives $\hat{\mathbf z}\times\mathbf N$ after normalization. L267 names the reverse cross product, which spans the same line and points the other way. Use the printed Eqs. 6 and 8 and require $0\le\psi_{\rm d}\le\psi_{\rm e}$ on the direct arc. For $\cos\theta\lt0$ the numerator of $\hat{\mathbf d}$ is a positive combination of both endpoints. Reversal can completely change the mask. Check $\hat{\mathbf d}\cdot\hat{\mathbf z}=\hat{\mathbf d}\cdot\mathbf N=0$. Resolve degenerate $H=0$ geometrically. Use a stable angle from the cross and dot products near alignment.

**Eq. 2, L218–228.** Angle $\psi$ is measured from the asymptotic escape direction, approaching zero at infinity. With $B$ introduced for clarity, evaluate

$$
B(\psi)=\frac{r_{\rm s}(1-\cos\psi)}{2(1+\cos\psi)},\qquad
r(\psi)=\sqrt{B(\psi)^2+\frac{b^2}{\sin^2\psi}}-B(\psi),
\qquad r_{\rm d}=r(\psi_{\rm d}).
$$

V1 uses this closed expression. **Derived** by squaring, it is the positive root of $r_{\rm d}^2+2B r_{\rm d}-b^2/\sin^2\psi_{\rm d}=0$. A cancellation-resistant form divides $b^2/\sin^2\psi_{\rm d}$ by $\sqrt{B^2+b^2/\sin^2\psi_{\rm d}}+B$. Handle collinear limits separately. The [original approximation](https://arxiv.org/pdf/astro-ph/0201117#page=2) is most reliable outside about $2r_{\rm s}$. Record any use closer in.

**Mask, L275, 329–336.** For the direct image and $i\lt90^\circ$ test the actual surface cell, even when its cap centre is north of the equator. A northern cell has no intervening equatorial crossing on this arc. It can still be eclipsed by the star. An equatorial emission point starts in the hole when $R_{\rm in}\gt R_{\rm eq}$. For a southern crossing the transmission is

$$
\mathcal T_{\rm d}=
\begin{cases}
1,&\text{no intervening crossing or }r_{\rm d}\lt R_{\rm in},\\
0,&r_{\rm d}\ge R_{\rm in}.
\end{cases}
$$

The equality rule above is proposed. L275 states only strict inequalities. At exactly edge-on inclination a zero-thickness plane has a singular limit. For higher images enumerate all intervening nodes and block on any occupied crossing. Never feed an absent crossing to Eq. 2.

**Independent root test.** For the outgoing segment solve $\Psi(r_{\rm d};b)-\psi_{\rm d}=0$ with a bracket starting at $R$ for outward launch, or $r_{\rm t}$ after turnaround. Grow the upper radius until the sign changes, or use inverse radius with infinity at zero. An inward crossing would require $2\Psi(r_{\rm t};b)-\Psi(r_{\rm d};b)=\psi_{\rm d}$ on $[r_{\rm t},R]$. In the aligned accreting geometry that inner segment lies inside the hole. For a direct outgoing crossing with $R_{\rm in}\ge R$, monotonicity gives the cheaper exact test $\psi_{\rm d}\le\Psi(R_{\rm in};b)$ for blocking. This supplies an independent check of the analytic mask. A flat-space check uses $s=-R\cos\theta/\cos i$ and $r_{\rm d}=\lVert R\hat{\mathbf r}+s\hat{\mathbf k}\rVert$ only for $s\ge0$.

### 3.4 Supplement · energy shifts, aberration, travel time and pulse integration

Follow [Bogdanov et al., Eqs. 23–32](https://arxiv.org/pdf/1912.05707#page=8) and [Poutanen & Beloborodov 2006, Appendix A](https://arxiv.org/pdf/astro-ph/0608663#page=8). Primes denote the surface comoving frame. Let $\xi$ be the static-frame angle of the ray to the positive azimuthal velocity. For the direct image

$$
\beta=\frac{\Omega R\sin\theta}{c\sqrt{A_R}},\quad
\gamma=(1-\beta^2)^{-1/2},\quad
\cos\xi=-\frac{\sin\alpha}{\sin\psi_{\rm e}}\sin i\sin\phi,\quad
\delta=\frac{1}{\gamma(1-\beta\cos\xi)} .
$$

$$
g=\frac{E}{E'}=\sqrt{A_R}\,\delta,\qquad
\mu'=\cos\alpha'=\delta\mu,\qquad
I_E(E)=g^3 I'_{E'}(E/g,\mu'),\qquad dS'=\gamma\,dS .
$$

Here $\alpha'$ is relative to the **normal**, matching Eq. 9. The aberration relation uses a surface velocity tangent to the star. Require $\beta\lt1$ and a physical $\mu'$. The Doppler sign changes on exchanging approaching and receding sides. Use a single radial photon from the equator as timing reference.

$$
\begin{aligned}
\Delta t_{\rm out}&=\frac1c\left[
\int_R^\infty\frac{Q(r;b)^{-1/2}-1}{A(r)}\,dr+
\int_R^{R_{\rm eq}}\frac{dr}{A(r)}\right],\\
\Delta t_{\rm in}&=\Delta t_{\rm out}+\frac2c\int_{r_{\rm t}}^R\frac{dr}{A(r)\sqrt{Q(r;b)}} .
\end{aligned}
$$

$$
\Phi_{\rm arr}=(\Phi_{\rm em}+f\Delta t)\bmod 1 .
$$

The second integral inside the brackets equals $R_{\rm eq}-R+r_{\rm s}\ln[(R_{\rm eq}-r_{\rm s})/(R-r_{\rm s})]$. Rationalize the distant integrand to $b^2/[r^2\sqrt Q(1+\sqrt Q)]$. Substitute a squared coordinate near an integrable turning point. Map each element's flux to common arrival phases with periodic interpolation before phase-bin averaging. Avoid counting the arrival-rate factor twice.

For a visible element let $\mathcal J=\lvert\partial\cos\alpha/\partial\cos\psi_{\rm e}\rvert_R$ on the selected branch. **Derived** by differentiating the outward sweep at fixed radius, away from the limb and alignment,

$$
\frac{\partial\Psi}{\partial b}=\int_R^\infty\frac{dr}{r^2Q(r;b)^{3/2}},
\qquad \mathcal J=\frac{b A_R}{R^2\cos\alpha\sin\psi_{\rm e}}
\left(\frac{\partial\Psi}{\partial b}\right)^{-1}.
$$

The radial limit is $\mathcal J\to A_R$. Use the limiting product at tangency rather than separately evaluating singular factors. With comoving area and energy-specific intensity the image solid angle and spectral flux are

$$
d\Omega_{\rm obs}=\frac{\mu'\mathcal J}{A_R}\frac{dS'}{D^2},\qquad
dF_E=\sqrt{A_R}\,\delta^3 I'_{E'}(E/g,\mu')\,\mu'\mathcal J\frac{dS'}{D^2}.
$$

$$
dF_{\rm bol}=A_R\delta^4 I'_{\rm bol}(\mu')\,\mu'\mathcal J\frac{dS'}{D^2}
=A_R\delta^5 I'_{\rm bol}(\mu')\,\mu\mathcal J\frac{dS'}{D^2}.
$$

$$
F_{E,\star}(\Phi_{\rm arr})=\sum_{j,\ {\rm images}}\int_{{\rm cap}\ j}
V_\star\,\mathcal T_{\rm d}\,dF_E .
$$

$V_\star$ labels escaping, outward-normal, stellar-visible trajectories. Evaluate each contribution at its retarded phase. Use consistent length units in $dS'/D^2$. Integrating photon number over energy uses $F_E/E$ with energy in matching units. The bolometric energy-flux exponent must not be carried directly into a photon-count profile.

### 3.5 Emission, absorption and the three forward experiments

**Full model, L203–215.** A homogeneous plane-parallel hot electron slab Comptonizes blackbody seed emission from below. [Bobrikova et al. 2023](https://arxiv.org/pdf/2309.02329) supplies the physical model for $I'_{E'}(\mu',T_{\rm bb},T_{\rm e},\tau)$. Thomson depth through the slab controls scattering and the angular pattern. Table 2 temperature entries mean thermal energies in keV. Equal injections do not tie the regions in inference. An isotropic blackbody or a linear beam misses the energy dependence.

**Supplement to `diskbb`.** For one visible face, radial temperature energy $\Theta(r)=\Theta_{\rm in}(r/R_{\rm in})^{-3/4}$, and Planck intensity per unit energy, use the ring integral equivalent to the temperature weighting of [Dorsman et al. 2025, Section 2.4](https://arxiv.org/pdf/2409.07908#page=4).

$$
B_E(\Theta)=\frac{2E^3}{h_{\rm P}^3c^2[\exp(E/\Theta)-1]},\qquad
F_{E,\rm disc}=\frac{2\pi\cos i}{D^2}
\int_{R_{\rm in}}^{R_{\rm out}}rB_E[\Theta(r)]\,dr .
$$

The resulting temperature weight is proportional to $(\Theta/\Theta_{\rm in})^{-11/3}$. Here $h_{\rm P}$ is Planck's constant. Verify the per-energy normalization, outer temperature, units and apparent versus physical radius convention against the run files. V1 specifies no colour correction or relativistic disc transfer. Apply the stated `tbnew` absorption to **both** components, with cross section per H nucleus in $\mathrm{cm^2}$ and column in $\mathrm{cm^{-2}}$.

$$
F_{E,\rm obs}(\Phi)=\exp[-\sigma(E)N_{\rm H}]
\left[F_{E,\star}(\Phi)+F_{E,\rm disc}\right].
$$

**Eqs. 9–10, L284–306, Fig. 2.** Use the IC comparison's simplified angular law and fractional difference for each profile $P$.

$$
I'(\mu')\propto1+h\mu',\qquad h=-0.65,\qquad
\sigma_P(\Phi)=\frac{P_{\rm XPSI}(\Phi)-P_{\rm IC}(\Phi)}{P_{\rm IC}(\Phi)} .
$$

Use a sphere of $1.4\,M_\odot$, $12\,\mathrm{km}$ at $447.9\,\mathrm{Hz}$ with $i=58^\circ$, primary colatitude $14^\circ$, antipodal secondary, both radii $33^\circ$, $R_{\rm in}=24.5\,\mathrm{km}$ and shift $0.45$ cycles. Match the common normalization and shift convention before scoring. The spectral weighting and normalization denominator are unspecified. The text reports $\lvert\sigma_P\rvert\lt0.004$ throughout. At a zero IC value the ratio is undefined. Report those bins and absolute errors against a shared nonzero flux scale.

**Eq. 11, L310–341, Fig. 3.** For one circular spot on an oblate $1.4\,M_\odot$, $R_{\rm eq}=12\,\mathrm{km}$ star, draw $20\,000$ independent parameter combinations uniformly in the following coordinates.

$$
\cos i\in(0,1),\quad \cos\theta\in(-1,1),\quad
R_{\rm in}\in(12,30)\,\mathrm{km},\quad\zeta\in(0^\circ,90^\circ),
\qquad RO=\frac{F_{\rm no}-F_{\rm o}}{F_{\rm no}} .
$$

Use paired total observed fluxes without and with blocking. Exclude and count $F_{\rm no}=0$ cases as self-eclipsed. Average individual ratios in projection bins. Taking a ratio of bin sums weights bright spots differently. V1 does not pin the scan spin, beam, band, disc dilution, integration grid, random seed, bin edges or precise scatter convention. Proposed baseline uses $447.9\,\mathrm{Hz}$, phase-integrated surface-only bolometric energy flux and Eq. 9, then tests atmosphere and steady-flux sensitivity. Adding constant disc flux $F_{\rm d}$ reduces the surface-only fraction by $F_{\rm no,\star}/(F_{\rm no,\star}+F_{\rm d})$. Do not apply the inference corotation rejection to this scan.

**Fig. 4 and the synthetic data** instead use two spots with the Table 2 setup. Keep this experiment distinct from the matched spherical test and the single-spot scan.

### 3.6 Table 2, p. 8 · injections and priors

L421–477 and 513–537 specify two synthetic scenarios based on one non-unique J1444 fit. Each uses $132\,\mathrm{ks}$ exposure. A places the caps near the poles. B changes only the two colatitudes. Write $U$ for uniform and $N(\mu,\sigma)$ for a Gaussian with standard deviation $\sigma$. For paired rows the order is primary, secondary.

| Parameter | A | B | Prior or constraint |
|---|---|---|---|
| $M/M_\odot$ | $1.4$ | $1.4$ | $U(1,3)$ |
| $R_{\rm eq}$ in km | $12$ | $12$ | $U(3R_{\rm g}(1),16\,\mathrm{km})$ with $R_{\rm g}(1)=GM_\odot/c^2$ |
| $D$ in kpc | $8$ | $8$ | $N(8,1)$ truncated to $[3,13]$ |
| $\cos i$ | $0.53$ | $0.53$ | $U(0,1)$ unless fixed |
| $f$ in Hz | $447.9$ | $447.9$ | fixed throughout |
| $(\phi_{\rm p},\phi_{\rm s})$ in cycles as printed | $(0,0)$ | $(0,0)$ | each $U(0,1)$, see phase ambiguity below |
| $(\cos\theta_{\rm p},\cos\theta_{\rm s})$ | $(0.97,-0.97)$ | $(0.5,-0.5)$ | each $U(-1,1)$ before geometry cuts or fixing |
| $(\zeta_{\rm p},\zeta_{\rm s})$ in degrees | $(33,33)$ | $(33,33)$ | each $U(0.001,90)$ |
| $(T_{\rm bb,p},T_{\rm bb,s})$ in keV | $(1,1)$ | $(1,1)$ | each $U(0.5,1.5)$ |
| $(T_{\rm e,p},T_{\rm e,s})$ in keV | $(50,50)$ | $(50,50)$ | each $U(20,100)$ |
| $(\tau_{\rm p},\tau_{\rm s})$ | $(1,1)$ | $(1,1)$ | each $U(0.5,3.5)$ |
| $T_{\rm in}$ in keV | $0.37$ | $0.37$ | $U(0.01,0.6)$ |
| $R_{\rm in}$ in km | $24.5$ | $24.5$ | $U(R_{\rm eq},R_{\rm co})$ as tabulated |
| $N_{\rm H}/(10^{21}\,\mathrm{cm^{-2}})$ | $29$ | $29$ | $N(29,4)$ truncated to $[9,49]$ |

Enforce $R_{\rm pole}/R_{\rm g}(M)\gt2.9$, cap ordering, non-overlap and the disc bounds. L529 associates $T_{\rm in}$ with an order-of-magnitude accretion rate $\dot M\sim10^{-10}M_\odot\,\mathrm{yr^{-1}}$, not an extra fit parameter. The two truncated normals both stop at five standard deviations. The mass, radius and inner edge are coupled. A normalized conditional uniform includes a factor $1/(R_{\rm co}-R_{\rm eq})$ in the joint density. Rejecting draws from a fixed independent box weights the accepted stellar marginal by the allowed width instead. Table 2 and L531 mention rejection. Recover the actual transform before comparing evidences.

**Phase and rounding checks.** L519, 543 and 555 require antipodal inputs with $\theta_{\rm s}=\pi-\theta_{\rm p}$ and physical $\phi_{\rm s}-\phi_{\rm p}=0.5$ modulo one. The two zero entries could be offsets about antipodal reference meridians. Literal equal longitudes in B separate the centres by $60^\circ$, smaller than the $66^\circ$ sum of radii. Use a half-cycle physical offset provisionally and verify the code convention before fitting. Treat periodic intervals crossing zero consistently. L527 and 537 give $14^\circ,166^\circ$ and $60^\circ,120^\circ$. The tabulated $0.97$ and $0.53$ imply $14.06987^\circ$ and $57.99455^\circ$. Retain both precision conventions in sensitivity tests. Fig. 2 explicitly uses degrees.

### 3.7 Eq. 12 and Fig. 6 · count model and inference

L400–417, 514, 555 and 574–575 specify synthetic NICER profiles, Poisson counts and MultiNest **nested sampling**. With observed counts $d$, model $\mathcal M$ and parameter vector $\boldsymbol\eta$,

$$
p(\boldsymbol\eta\mid d,\mathcal M)=
\frac{\mathcal L(d\mid\boldsymbol\eta,\mathcal M)\,\pi(\boldsymbol\eta\mid\mathcal M)}
{Z_{\mathcal M}},\qquad
Z_{\mathcal M}=\int\mathcal L\,\pi\,d\boldsymbol\eta .
$$

**Derived response model.** For uniform folded exposure $T$, phase bin $k$ in cycles, channel $a$, effective area $A_{\rm eff}$, redistribution probability $P_a(E)$ and any background counts $B_{ak}$,

$$
\lambda_{ak}=T\int_{\Phi_k}^{\Phi_{k+1}}d\Phi
\int dE\,P_a(E)A_{\rm eff}(E)\frac{F_{E,\rm obs}(\Phi)}{E}+B_{ak},
\qquad d_{ak}\sim{\rm Poisson}(\lambda_{ak}) .
$$

$$
\ln\mathcal L=\sum_{ak}\left[d_{ak}\ln\lambda_{ak}-\lambda_{ak}-\ln\Gamma(d_{ak}+1)\right],
\quad c_{ak}=\mathbb E[\lambda_{ak}\mid d,\mathcal M],\quad
r_{ak}=\frac{c_{ak}-d_{ak}}{\sqrt{c_{ak}}}.
$$

Use the phase integral once, and never fold a response that already contains effective area through a second area factor. Use a consistent energy-to-photon conversion. Evaluate the exact zero-count limit and flag any positive count at zero prediction. Fig. 6 uses **model minus data**, normalized by the square root of the posterior expectation. This differs from residuals of a best fit. Keep expected counts separate from Poisson draws. Do not infer a background prescription from earlier studies.

**Missing settings.** V1 gives neither response version and files, channel selection, energy and phase edges, exposure weighting, background treatment, ray and surface discretization, atmosphere interpolation, sampler stopping tolerance, number of repeats for convergence, sampling seeds, nor full mode-weight and credible-interval construction. The plotted steps suggest about 32 phase bins per cycle. Treat this as a visual estimate. Only Run 11 explicitly identifies data seeds. No Fisher matrix, MCMC chains, walkers, burn-in, thinning or chain diagnostics are reported.

**Optional local diagnostic.** For independent Poisson bins, a proposed Fisher check is

$$
\mathcal I_{mn}=\sum_{\lambda_{ak}\gt0}
\frac{\partial_m\lambda_{ak}\,\partial_n\lambda_{ak}}{\lambda_{ak}},
\qquad \partial_m=\frac{\partial}{\partial\eta_m}.
$$

Compare singular directions for A and B after scaling parameters. Refine both finite-difference steps and the surface mesh where the mask jumps. This diagnostic cannot resolve disconnected modes or replace nested evidences. An independent MCMC check would need dispersed starts in both basins, periodic phases, effective sample sizes and convergence diagnostics. Local chains would not establish their relative probabilities.

### 3.8 Table 1, p. 7 · all sampling configurations

L347–397, 555–615. Sampling efficiency is $0.1$ throughout. “Fixed” lists the two optional angular constraints. Spin is always fixed. Disc emission applies to data and fit together. Blocking is shown in **data / fit** order. “Multi” is the multimodal option. Only Run 1 ties the two positions antipodally. $N_{68}$ and $N_{90}$ count free parameters whose truths fall inside the specified marginal intervals. Slash-separated counts refer to modes 1 and 2. They are not coverage probabilities over repeated observations.

| Run | Fixed | Disc emission | Blocking | Multi | Live | Free | $N_{68}$ | $N_{90}$ |
|---|---|---|---|---|---:|---:|---:|---:|
| A1 | $i,\theta_{\rm p}$ | no | no / no | no | 1000 | 13 | 8 | 13 |
| A2 | $i,\theta_{\rm p}$ | no | no / no | yes | 1000 | 15 | 5/7 | 8/11 |
| A3 | $i,\theta_{\rm p}$ | yes | yes / no | no | 1000 | 17 | 10 | 13 |
| A4 | $i,\theta_{\rm p}$ | yes | yes / yes | no | 1000 | 17 | 10 | 12 |
| A5 | $i$ | yes | yes / no | no | 1000 | 18 | 7 | 9 |
| A6 | $i$ | yes | yes / yes | no | 1000 | 18 | 5 | 8 |
| A7 | none | yes | yes / yes | yes | 2000 | 19 | 6 | 7 |
| B8 | $i,\theta_{\rm p}$ | no | no / no | no | 1000 | 15 | 15 | 15 |
| B9 | $i,\theta_{\rm p}$ | yes | yes / no | no | 1000 | 17 | 15 | 15 |
| B10 | $i,\theta_{\rm p}$ | yes | yes / yes | no | 1000 | 17 | 15 | 16 |
| B11 | $i$ | yes | yes / no | no | 1000 | 18 | seed dependent | seed dependent |
| B12 | $i$ | yes | yes / no | yes | 2500 | 18 | 1/14 | 1/16 |
| B13 | $i$ | yes | yes / yes | yes | 1000 | 18 | 13 | 16 |
| B14 | none | yes | yes / no | no | 1000 | 19 | 15 | 17 |
| B15 | none | yes | yes / yes | no | 1000 | 19 | 16 | 17 |

### 3.9 Table 3, p. 8 · recovery by parameter

The following lossless transcription of L480–509 groups the 19 cells of each row. Each letter gives the smallest listed interval containing truth. `a` means $68\%$, `b` means $90\%$, `c` means $95\%$, `x` means outside $95\%$ and `-` marks an unsampled quantity. Read from left to right.

- Star order is $M,R_{\rm eq},D,\cos i$.
- Each cap uses $\phi,\cos\theta,\zeta,T_{\rm bb},T_{\rm e},\tau$.
- Disc and ISM use $R_{\rm in},T_{\rm in},N_{\rm H}$, reversing the disc row order of Table 2.

| Run and mode | Star | Primary | Secondary | Disc and ISM |
|---|---|---|---|---|
| 1 | `aaa-` | `a-bbbb` | `--aaaa` | `--b` |
| 2 (mode 1) | `baa-` | `a-abcx` | `xxxxax` | `--b` |
| 2 (mode 2) | `aba-` | `b-xaxx` | `abaaab` | `--c` |
| 3 | `baa-` | `a-acaa` | `bxcaac` | `aab` |
| 4 | `caa-` | `a-axaa` | `axxaax` | `bab` |
| 5 | `cxa-` | `bxxxaa` | `axxcab` | `axa` |
| 6 | `xxa-` | `bxxxab` | `axxaac` | `bxx` |
| 7 | `xxax` | `bxxxaa` | `xxxxaa` | `xxa` |
| 8 | `aaa-` | `a-aaaa` | `aaaaaa` | `--a` |
| 9 | `aaa-` | `a-aaaa` | `aaxaaa` | `aac` |
| 10 | `aaa-` | `a-aaaa` | `aabaaa` | `aax` |
| 12 (mode 1) | `xxx-` | `xxxxxx` | `xxxxxx` | `axx` |
| 12 (mode 2) | `aaa-` | `abaaaa` | `abxaaa` | `aac` |
| 13 | `aaa-` | `abaaaa` | `abcaaa` | `abx` |
| 14 | `aaaa` | `abaaaa` | `aaxbaa` | `aac` |
| 15 | `aaaa` | `abaaaa` | `aacaaa` | `aax` |

Recounting `a` and `a` plus `b` reproduces the two Table 1 counts in every reported mode. Run 11 has no Table 3 row. L644 discusses pooled modes for disc-free runs 1, 2 and 8. Do not apply this to each mode of Run 2. L646 generalizes the difficulty of recovering both stellar parameters in A, but Table 3 specifically puts the **radius** inside $68\%$ for Runs 3 and 4. L609 groups Runs 9 and 10 together. Only Run 10 includes blocking in the **fit**.

## 4. Target figures and interpretation

### 4.1 Geometry and profiles

| Figure, PDF page and source | Panel inventory and test |
|---|---|
| 1 · p. 3 · `Ray_Trajectory.png` · L278–282 | Projected polar schematic with $0^\circ$ north, $180^\circ$ south, radial guides at $10,25,40,60\,\mathrm{km}$, star outline and two black disc segments. Solid and dashed rays start at $45^\circ$ and $135^\circ$. Red, green, blue and purple give $\alpha=20^\circ,40^\circ,60^\circ,90^\circ$. The blue example meets the disc and purple passes through the hole. The labelled radius belongs to the blue example. Projected vectors need not be coplanar or to scale. The TeX filename differs in capitalization. |
| 2 · p. 4 · `Cross_check.png` · L284–308 | Two cycles, phase $0$–$2$. **Top** normalized total with occultation in black and primary in red, scale $0.8$–$1.2$. A broad maximum near phase $0.23$ reaches about $1.10$, while the primary minimum is about $0.85$. **Middle** secondary with and without blocking, scale $0$–$0.5$, peaks about $0.10$ and $0.38$. Light grey IC curves underlie both panels. **Bottom** four signed fractional differences about zero, ticks from $-0.004$ to $0.004$. Check the common scale by summing the blocked contributions. |
| 3 · p. 5 · `Relative_Obscuration.png` · L310–341 | Lower triangle ordered by $i,\theta,R_{\rm in},\zeta$ over Section 3.5 ranges. **Four diagonals** show mean $RO$ on $[0,1]$ with a band labelled $\pm1\sigma$. The mean rises to roughly $0.5$ at high $i$, approaches $0.6$ near the south pole, falls with hole size and changes little with cap radius. **Six maps** show cell means with labelled colour ticks $0.10$–$0.35$. The $(i,\theta)$ panel concentrates loss in the high-inclination south. $(i,R_{\rm in})$ and $(\theta,R_{\rm in})$ show relief at larger radii. $(i,\zeta)$ and $(\theta,\zeta)$ retain the angular trends. $(R_{\rm in},\zeta)$ shows weak size dependence and sampling scatter. Check cell counts, empty bins and possible colour saturation. |
| 4 · p. 9 · `Geometry.png` · L519, 537, 541–545 | Rows 1 and 2 show A and B caps, equator, far-side boundaries, poles and centres. The drawing uses direction $(0,1,0.5)$ for clarity. Rows 3 and 4 compare black blocked and dashed red unblocked normalized bolometric profiles over $0$–$2$ cycles. A has one broad peak near $1.28$ and a trough near phase $0.45$ at roughly $0.77$ versus $0.83$. B has a main peak near $1.7$, a smaller peak near $0.87$ and minima near $0.62$. The curves separate slightly around phase $0.4$. |

The scan shows a transition near $i\sim50^\circ$–$60^\circ$, conditional on its sampling measure. At fixed geometry blocking decreases monotonically with $R_{\rm in}$ for a fixed surface field. Marginal trends mix many geometries. A northern cap can lose flux if $\theta+\zeta\gt90^\circ$. Weak average dependence on $\zeta$ does not imply every finite spot behaves like its centre.

### 4.2 Posterior and residual panels

For each corner plot, the parameter order below defines every panel. Diagonals show 1D posterior densities with $68\%$ shading and prior curves. Every lower cell displays the row variable against the column variable. Truth guides mark the injection. Fig. 5 defines $68,95,99.7\%$ contours. These are distinct from the $68,90,95\%$ marginal checks in Table 3. The following ranges describe visible ticks or plotted spans, not prior endpoints.

| Figure and source | Panels, comparison and physical reading |
|---|---|
| 5 · p. 10 · `run_2_corner.png` · L557, 565–569 | Six marginals and 15 pairs. Displayed ticks span roughly $1.2$–$1.8\,M_\odot$, $10$–$13\,\mathrm{km}$, $7$–$9\,\mathrm{kpc}$, $30^\circ$–$40^\circ$, $50^\circ$–$150^\circ$, $20^\circ$–$60^\circ$ in the first six rows below. Red mode 1 places the secondary in the north. Blue mode 2 favours the south. The plotted modes are not evidence weighted. The local log-evidence separation is $0.712$ in this **disc-free** run. |
| 6 · p. 11 · `run_3_4_residual.png` · L559, 572–578 | Left Run 3, right Run 4, both against occulted A data. Each column spans $0$–$2$ cycles. Row 1 overlays black summed data and blue posterior expectation with a $16$–$84\%$ band, about $53\,000$–$77\,000$ counts. Rows 2 and 3 show the noisy and expected channel images, channel ticks $100$–$500$, colour ticks $0$–$400$ counts per cycle, bright near channels $170$–$220$. Row 4 shows signed residuals with ticks $-2,0,2$ and a divider at cycle 1. The halves differ visually. Check the rendering convention before duplicating a residual map or interpreting the colour offset. |
| 7 · p. 12 · `run_3_4_corner.png` · L561, 582–587 | Eight marginals and 28 pairs. Blue Run 3 omits blocking, red Run 4 includes it. Approximate tick spans in table order are $1.35$–$1.85$, $12$–$14$, $8$–$9$, $30$–$35$, $50$–$150$, $20$–$40$, $22$–$30$, $0.36$–$0.38$. Both have high mass centres, a broad secondary location and a small inferred secondary radius despite clean-looking residuals. Note the positive mass–radius and negative inner-radius–temperature correlations. |
| 8 · p. 13 · `run_12_13_corner.png` · L591–596, 611–615 | Same eight projections. Tick spans about $1.5$–$2.0$, $12$–$14$, $7$–$8$, $25$–$35$, $120$–$140$, $30$–$40$, $20$–$30$, $0.34$–$0.38$, with peaks beyond some ticks. Blue Run 12 mode 1 favours a massive, large, nearer star and a larger, more southerly secondary. Yellow mode 2 lies near red Run 13. V1 gives no numeric mode evidence ratio here. |
| 9 · p. 14 · `run_13_residual.png` · L599–604 | One column for B13 with the four Fig. 6 rows. Two cycles show two peaks per cycle at about $106\,000$ and $67\,000$ counts with minima around $52\,000$–$54\,000$. Noisy and expected channel maps have ticks $100$–$500$ with colour ticks $0,150,300,450$. The bottom panel uses the same residual sign and scale as Fig. 6. Compare peak separation, relative heights and channel-dependent structure. |

**Printed diagonal summaries, Figs. 5 and 7.** Values and offsets are the displayed $68\%$ intervals. Use the original unrounded samples to decide whether a truth on a rounded boundary is inside.

| Quantity | 2 mode 1 | 2 mode 2 | 3 | 4 |
|---|---|---|---|---|
| $M/M_\odot$ | $1.53\pm0.08$ | $1.41^{+0.08}_{-0.09}$ | $1.54^{+0.09}_{-0.08}$ | $1.53\pm0.08$ |
| $R_{\rm eq}$ in km | $11.5\pm0.5$ | $11.5\pm0.5$ | $12.2\pm0.5$ | $12.0\pm0.5$ |
| $D$ in kpc | $7.9^{+0.6}_{-0.5}$ | $8.2\pm0.5$ | $8.1\pm0.5$ | $8.2\pm0.4$ |
| $\zeta_{\rm p}$ in degrees | $34.9\pm2.7$ | $37.2^{+2.3}_{-2.2}$ | $32.3^{+1.9}_{-2.0}$ | $32.9^{+1.6}_{-1.8}$ |
| $\theta_{\rm s}$ in degrees | $46^{+12}_{-7}$ | $160^{+4}_{-8}$ | $137^{+17}_{-60}$ | $117^{+23}_{-50}$ |
| $\zeta_{\rm s}$ in degrees | $13.2^{+2.4}_{-2.5}$ | $34^{+7}_{-6}$ | $10^{+11}_{-5}$ | $6.9^{+8.0}_{-2.8}$ |
| $R_{\rm in}$ in km | absent | absent | $26.2^{+1.8}_{-1.9}$ | $26.5^{+1.6}_{-1.7}$ |
| $T_{\rm in}$ in keV | absent | absent | $0.365\pm0.006$ | $0.365\pm0.005$ |

**Printed diagonal summaries, Fig. 8.** L611 rounds the high-mass solution to about $2.2\,M_\odot$ and $15.7\,\mathrm{km}$. Use the labelled values below for comparison.

| Quantity | 12 mode 1 | 12 mode 2 | 13 |
|---|---|---|---|
| $M/M_\odot$ | $2.27^{+0.03}_{-0.04}$ | $1.42\pm0.04$ | $1.41\pm0.04$ |
| $R_{\rm eq}$ in km | $15.75^{+0.18}_{-0.30}$ | $11.7\pm0.3$ | $11.7\pm0.3$ |
| $D$ in kpc | $6.9\pm0.4$ | $7.8\pm0.5$ | $7.8^{+0.5}_{-0.4}$ |
| $\zeta_{\rm p}$ in degrees | $28.1\pm1.6$ | $33.0^{+1.5}_{-1.7}$ | $33.0\pm1.5$ |
| $\theta_{\rm s}$ in degrees | $146.0^{+1.3}_{-1.4}$ | $115^{+4}_{-5}$ | $115\pm5$ |
| $\zeta_{\rm s}$ in degrees | $37.2^{+1.7}_{-1.6}$ | $30.7^{+1.2}_{-1.1}$ | $31.1^{+1.1}_{-1.0}$ |
| $R_{\rm in}$ in km | $24.5^{+1.8}_{-1.6}$ | $25.5\pm1.8$ | $25.5^{+1.7}_{-1.6}$ |
| $T_{\rm in}$ in keV | $0.354\pm0.006$ | $0.364\pm0.006$ | $0.365\pm0.005$ |

### 4.3 What the comparisons establish

- **Geometry alone can cause ambiguity.** A1 recovers all 13 at $90\%$. A2 relaxes antipodality and finds two modes before introducing any disc. In A3–4 a nearly persistent primary produces a broad peak while the secondary fills its minimum. The secondary area and location can compensate each other. A5–7 lose more constraints as angles are freed. A7 misses both mass and radius even at $95\%$.
- **Two peaks help distinguish the caps.** B8 recovers all 15 at $68\%$. B9–10 recover 15 of 17. B11 gives the near-truth branch with Poisson seed 1 and the high-mass branch with seeds 2 and 42. B12 resolves both. Only $R_{\rm in}$ is within $95\%$ in mode 1. B13 finds one solution with roughly $3\%$ mass and radius precision, yet misses $N_{\rm H}$ at $95\%$. These tests do not measure population bias or repeated-data calibration.
- **Failure to find a second mode is conditional.** B12 and B13 differ in live-point budget. B14–15 free $i$ and disable multimodal sampling. A secondary solution could lose weight on marginalization or escape detection. Repeat at matched budgets with fixed, tightly constrained and free inclination, common Poisson realizations, separate sampler seeds and full as well as mode-specific evidences.
- **External applicability, L620–646, 703–715, 726–733.** The J1808 inclination range of about $30^\circ$–$70^\circ$ straddles the transition. The J1444 Stokes example gives $i=74.1^\circ$, $\theta_{\rm p}=11.8^\circ$, $\theta_{\rm s}=172.6^\circ$. Neither source is measured in this experiment. Two geometries, NICER alone, simple spot shapes and a thin `diskbb` disc cannot establish robustness for real accretion flows. Broader energy coverage, polarimetry and flexible background tests are natural controls.

## 5. Paper scale and local feasibility

**Table 4, p. 15, L649–700, 717–722.** Snellius representative runs with 1000 live points and multimodal sampling off. Each pair uses the same synthetic data. Values are approximate and always ordered **without / with** model blocking. Do not assign the B row with fixed $i$ alone to the multimodal Runs 12–13.

| Scenario and fixed angles | Samples in millions | Seconds per likelihood | CPU core-hours |
|---|---:|---:|---:|
| A, $i,\theta_{\rm p}$ | 23 / 17 | 0.40 / 0.43 | 2500 / 2100 |
| A, $i$ | 31 / 60 | 0.48 / 0.51 | 4100 / 8500 |
| B, $i,\theta_{\rm p}$ | 50 / 77 | 0.35 / 0.41 | 4800 / 8700 |
| B, $i$ | 80 / 99 | 0.43 / 0.36 | 9400 / 9700 |
| B, neither | 340 / 650 | 0.37 / 0.35 | 35000 / 64000 |

The cost per call changes in both directions. L722 summarizes the last four pairs as about $20$–$90\%$ more samples and $3$–$110\%$ more compute. The first pair costs less. **Derived** for the largest pair, $650\times10^6\times0.35/3600\simeq63\,194$ core-hours, consistent with rounding and overhead. Even ideal scaling of $64\,000$ core-hours across 8 equivalent cores gives $333$ days. Storing just 19 doubles for every one of those evaluations would take about $92\,\mathrm{GiB}$. This is a hypothetical storage cost, since evaluation counts need not equal retained posterior draws.

**Proposed local CPU path.** Build angle and delay tables afresh from compactness and emission angle, with extra resolution near the limb. Reuse them across phases and paired masks. Use cap quadrature uniform in cap-centred azimuth and cosine of angular distance with the oblate area correction. Run Figs. 2–4 through the same path at each scale, recording which beam is used. For the single-cap scan, the work proxy below counts cell-phase evaluations before visibility cuts, irrespective of the number of masks.

| Scale | Geometries | Cells per cap | Phases | Evaluations | One dense `float64` field |
|---|---:|---:|---:|---:|---:|
| `test` | 64 | 128 | 32 | $262\,144$ | $2\,\mathrm{MiB}$ |
| `default` | 2048 | 512 | 64 | $67\,108\,864$ | $512\,\mathrm{MiB}$ |
| `paper` scan | 20000 | 2048 | 128 | $5\,242\,880\,000$ | $39.06\,\mathrm{GiB}$ |

Only the full draw count comes from Fig. 3. The other grid sizes, double precision and proposed `PCG64` seed $260614493$ are local choices. Stream batches of at most $262\,144$ cell-phases, about $32\,\mathrm{MiB}$ for 16 floating arrays before temporaries and tables. At an assumed effective $10^5$–$10^6$ evaluations per second the scan alone would take about $0.26$–$2.6\,\mathrm{s}$, $67$–$671\,\mathrm{s}$ and $1.46$–$14.6\,\mathrm{h}$ respectively. These are conditional estimates. Benchmark actual cold table generation, interpolation, phase remapping and plotting before selecting scales. Keep `test` under a minute. No GPU is required for the first tests. The full response and posterior runs have a separate budget.

## 6. Reusable primitives for `astrolab/gr_pulse_profile.py`

Inspected [the package](../../astrolab/), [method index](../../methods/INDEX.md), [dependencies](../../pyproject.toml) and installed public symbols with `dir()` under `./.conda/bin/python` (Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Astropy 8.0.3). The nuclear, transport, leptonic and scintillation modules contain no OS ray solver. In particular `leptonic_radiation.blackbody_photon_density` gives a photon density and cannot serve directly as an emitting specific intensity. Keep `astrolab._io` for scale-specific output. No X-PSI, PyMultiNest or dynesty Python package was found in this environment. No dependencies were added.

**Proposed interfaces under the [extraction rules](../../docs/architecture.md).** Start with the small independently testable functions. Make the frame, units, branch and approximation explicit in each interface. Use physical quantities at entry, then consistent km, s, radians and `float64` arrays inside. Return explicit visibility or failure reasons for excluded paths.

| Candidate | Inputs and outputs | Independent test |
|---|---|---|
| `schwarzschild_ray` | Mass, local radius, separation, radial branch and reference radius to $b,\alpha,\mathcal J,\Delta t$ and escape status | Flat and radial limits, direct quadrature against interpolation and derivatives |
| `equatorial_crossing` | Emitter and observer directions, $b,r_{\rm s}$ and image branch to crossing status, $\psi_{\rm d},r_{\rm d}$. Keep the edge comparison separate to scan hole sizes | Cartesian line intercept, exact geodesic inversion, signed direction and threshold tests |
| `oblate_surface` | $M,R_{\rm eq},f,\theta$ and shape prescription to $R,dR/d\theta$, normal, static area weight and surface speed | Sphere limit, equatorial reflection and independent area quadrature |
| `surface_transfer` | Local ray, normal, velocity, redshift and comoving area to $g,\mu'$ and solid-angle weight | Nonrotating uniform star, approaching/receding symmetry and integrated spectral flux |

Use `astropy.constants.GM_sun`, `c` and `astropy.units.Quantity` at boundaries. SciPy supplies `integrate.quad`, `special.roots_legendre`, `optimize.brentq` and `interpolate.PchipInterpolator` for quadrature, inversion and monotone branch tables. Disable extrapolation and check the angular derivative independently near the limb. `special.xlogy` and `gammaln` support the Poisson calculation. Use NumPy `SeedSequence` to separate geometry, photon and sampler randomness.

Keep ST-U phase offsets and priors, the specific atmosphere, disc and absorption tables, channel responses, scan bins, profile normalization, sampling and posterior plots inside the future reproduction. Extract more only after a second use or an independent physical test. A new dependency would require a separate decision record and package declaration.

## 7. Independent verification hooks and reproduction route

### 7.1 Derived numerical controls

Computed in memory with `./.conda/bin/python -B` and the versions above. Use $GM=1.4\,GM_\odot=185797416000\,\mathrm{km^3\,s^{-2}}$, $c=299792.458\,\mathrm{km\,s^{-1}}$, $R_{\rm eq}=12\,\mathrm{km}$ and $f=447.9\,\mathrm{Hz}$. These controls are independent of the plotted profile points.

| Quantity | Derived value |
|---|---|
| $r_{\rm s}$, $u_{\rm eq}$, $\sqrt{A_{\rm eq}}$ | $4.13455011\,\mathrm{km}$, $0.34454584$, $0.80960123$ |
| Exact $R_{\rm co}$ and rounded Eq. 1 scaling | $28.62678674$ and $28.74844198\,\mathrm{km}$, both above $24.5\,\mathrm{km}$ |
| $\bar\Omega^2$, $R_{\rm pole}$ for the supplemental shape, $\beta_{\rm eq}$ | $0.07365902$, $11.46032197\,\mathrm{km}$, $0.13913946$ |
| Spherical tangent $b_{\max}$ and $\Psi(R;b_{\max})$ | $14.82211180\,\mathrm{km}$ and $120.634762^\circ$ |

**Decisive crossing test.** Use the spherical Fig. 2 star, $i=58^\circ$ and $\phi=0$. For each row invert the outward sweep by Brent's method using $t=R/r$ to integrate from zero to one. Compute the approximate and exact crossings at the **same** impact parameter. The exact column solves $\Psi(r_{\rm d};b)=\psi_{\rm d}$ by a second inversion. The quadrature used absolute and relative tolerances $2\times10^{-13}$ for the angular integral. All three rows have $\psi_{\rm d}=32^\circ$.

| $\theta$ | $\psi_{\rm e}$ | $\alpha$ | $b$ in km | Eq. 2 in km | Exact in km | Delay in $\mu\mathrm{s}$ | At $24.5\,\mathrm{km}$ |
|---|---|---|---:|---:|---:|---:|---|
| $120^\circ$ | $62^\circ$ | $49.299143^\circ$ | 11.237007 | 21.035835 | 21.035746 | 21.818670 | passes |
| $135^\circ$ | $77^\circ$ | $60.567366^\circ$ | 12.909082 | 24.191085 | 24.191008 | 32.400331 | passes |
| $166^\circ$ | $108^\circ$ | $82.132995^\circ$ | 14.682613 | 27.537808 | 27.537740 | 57.630323 | blocked |

At $\theta=150^\circ$ bracket the edge in $\phi\in[45^\circ,90^\circ]$. Solving $r_{\rm d}=24.5\,\mathrm{km}$ gives $\phi=84.210392^\circ$ from Eq. 2 and $84.205993^\circ$ from exact bending. The two masks differ in the narrow interval between these roots. Repeat across the full grid and measure the **flux** misclassified, including grazing cells. One crossing cannot establish a global error bound.

### 7.2 Tests for the future reproduction

1. **Geometry.** For $r_{\rm s}\to0$ recover $\alpha=\psi_{\rm e}$ on the outward branch, $\mathcal J=1$ and $r_{\rm d}=b/\sin\psi_{\rm d}$. On a sphere the flat delay is $R(1-\cos\psi_{\rm e})/c$. For $b=0$ the spherical delay vanishes. At the grazing branch join check continuity in angle and delay. Verify the sample radii above to $2\times10^{-6}\,\mathrm{km}$ and the edge to $10^{-5}$ degrees before using a lookup table. These are proposed tolerances for direct quadrature.
2. **Surface and flux.** At zero spin require $dS'=dS$ and integrated area $4\pi R^2$. For a static, isotropic, spherical star outside the photon sphere with no disc, the apparent radius is $R/\sqrt{A_R}$. Integrating the redshifted image gives $F_{\rm bol}=\pi I'_{\rm bol}A_R(R/D)^2$. Check $D^{-2}$, constancy for pole-on viewing, half-cycle repetition for identical equatorial antipodes, and invariance of a full-cycle integral to a global phase offset.
3. **Mask.** Preserve the unblocked flux of wholly northern caps, including any stellar self-eclipse. As $R_{\rm in}\to\infty$ recover the unmasked signal. At common flux normalization require $0\le F_{\rm o}\le F_{\rm no}$ and $0\le RO\le1$ where defined. Increasing the hole must never increase the blocked surface flux. Compare the analytic mask against the independent radius-free inequality in Section 3.3. Track missing crossings, invalid branches, negative intensities and zero denominators separately.
4. **Numerical convergence.** Independently double cap resolution in each direction, ray-table density and phase resolution. Check peak phases, harmonics, integrated lost flux and absolute errors near zero. Proposed Fig. 2 threshold for successive refinements is a maximum change below $10^{-3}$ of mean total flux. It is distinct from the IC fractional comparison. For Fig. 3 hold draws fixed during mesh tests, then repeat with independent draws, report occupancy, sample scatter and standard error, and compare changes with Monte Carlo uncertainty. Do not tune a beam to match the transition.
5. **Counts and inference.** Check that summing the response conserves detected counts for normalized redistribution over all channels. With a fixed positive expectation, Poisson draws give mean-zero, unit-variance signed residuals before fitting. Posterior residuals reuse data and need simulation-based calibration. Validate the likelihood first with a known single-normalization Poisson problem. Then check prior marginals after cuts, periodic wrapping, evidence stability, retained mode weights and recovery across repeated data realizations. Compare the actual $68\%$ and $90\%$ coverage over trials with the per-vector counts reported here.

**Planning handoff for Antigravity.** Follow the [workflow](../../docs/workflow.md) and [reproduction contract](../../reproductions/README.md). First establish the spherical comparison and independent ray tests, then the single-spot scan and A/B bolometric shapes. Report conditional or qualitative agreement wherever emission inputs are missing. Advance to paired count fits only after verifying the archive, rights, parameter transform, responses and compute budget. Generate cold calculations from documented inputs. Keep published comparisons and digitized points in sourced `reference/` files for `verify.py` and `figures.py` only. Keep summaries below $2\,\mathrm{MiB}$ per file. A successful survey or forward check alone provides no posterior validation.
