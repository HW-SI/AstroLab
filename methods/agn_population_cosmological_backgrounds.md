# AGN Demographics & Cosmological Diffuse Backgrounds

- **Domain**: Population Inference & Survey Selection
- **Tags**: `multi-messenger`, `numerical-methods`, `statistical-inference`, `radiative-processes`
- **Source Reproduction(s)**: `reproductions/2026_agn_corona_eddington_neutrinos/`
- **Primary Reference(s)**: Wei, Al-Fadhel & Murase (2026), `arXiv:2612.49088v1`; Wright et al. (2018), *MNRAS* 480, 3491; Ueda et al. (2014), *ApJ* 786, 104; Zou et al. (2024), *ApJ* 964, 183 (`doi:10.5281/zenodo.10729248`); Zou et al. (2025), *ApJ* 992, 176
- **Linked Toolkit Components**: `astrolab.agn_population`, `astrolab.cosmological_backgrounds`
- **Verification Level**: `L4`
- **Related Playbooks**: [AGN Corona Multi-Messenger Emission & Detector Folding](agn_corona_multimessenger.md), [Galactic Multi-Messenger Population Synthesis & Survey Selection](galactic_source_population_synthesis.md)

---

## 1. Problem & Physical Setting

Forecasting extragalactic multi-messenger backgrounds (CXB, EGB, ENB) from an evolving AGN population—and identifying which black hole masses, luminosities, Eddington ratios, and redshifts dominate at each observed energy—requires decoupling **empirical AGN demographics** from **single-source emission physics**. Replacing a single luminosity-to-Eddington-ratio mapping $\lambda_{\mathrm{Edd}}^{\mathrm{eff}}(L_X)$ with a full 3D joint comoving density

$$
\tilde{\rho}_{\mathrm{AGN}}(x, u; z) \equiv \frac{d^2 \rho_{\mathrm{AGN}}}{d\log_{10} L_X\,d\log_{10}\lambda_{\mathrm{Edd}}}(z)
\qquad [\mathrm{Mpc^{-3}\,dex^{-2}}],
$$

where $x = \log_{10}(L_X / \mathrm{erg\,s^{-1}})$ ($2\text{–}10\,\mathrm{keV}$ intrinsic) and $u = \log_{10}\lambda_{\mathrm{Edd}}$ (bolometric), exposes broad intrinsic scatter in individual-source luminosities and shifts high-energy neutrino dominance toward nearby, lower-luminosity, lower-$\lambda_{\mathrm{Edd}}$ AGNs.

This playbook distills the complete, emission-agnostic demographic synthesis and cosmological background integration pipeline validated at L4 (`2.32%` max ERDF residual across $z = 0.3, 2.0, 3.5$; `0.000%` XLF error; `0.060 dex` max $\lambda_{\mathrm{Edd}}^{\mathrm{eff}}$ residual across $10^{42}\text{–}10^{46}\,\mathrm{erg\,s^{-1}}$; and $10^{-15}$ marginal closure).

---

## 2. Governing Equations & Numerical Architecture

### 2.1 Hybrid Bolometric Correction, Mass Mapping & Exact Jacobian

1. **Implicit bolometric correction** (`bolometric_correction_hybrid`): Solve $L_{\mathrm{bol}} = k_X(L_{\mathrm{bol}}) L_X$ in $\log_{10} L_{\mathrm{bol}}$ via bracketed Brent root-finding using Duras et al. (2020) for $L_X \le 10^{45}\,\mathrm{erg\,s^{-1}}$ and Hopkins et al. (2007) for $L_X > 10^{45}\,\mathrm{erg\,s^{-1}}$. This preserves the exact **$5.40\%$ branch jump** at $L_X = 10^{45}\,\mathrm{erg\,s^{-1}}$ (`99.08 -> 104.42`) while preventing Duras extrapolation blowup at $10^{46}\,\mathrm{erg\,s^{-1}}$ (`1123 -> 244.9`).
2. **Luminosity-dependent black-hole mass inversion & analytic Jacobian** (`invert_stellar_mass_from_bh`, `log_stellar_mass_jacobian`): Given $M_{\mathrm{BH}}(M_\star, L_X) = 10^{7.45} M_\odot (M_\star / 10^{11} M_\odot)^{1.05} + \Delta M(L_X)$ with additive linear correction $\Delta M(L_X) = A_M (L_X / 10^{44})^{\beta_M}$ ($A_M = 1.29\times 10^7 M_\odot, \beta_M = 0.83$), physical support requires $M_{\mathrm{BH}} > \Delta M(L_X)$ and $9.5 \le \log_{10}(M_\star/M_\odot) \le 12.0$. Because $\log_{10}\lambda_X = x - m$, the 2D transformation Jacobian collapses identically to

$$
\mathcal{J}
= \left\lvert\frac{\partial(\log_{10} M_\star, \log_{10}\lambda_X)}{\partial(\log_{10} L_X, \log_{10}\lambda_{\mathrm{Edd}})}\right\rvert
= \left\lvert\frac{\partial m}{\partial u}\right\rvert_x
= \frac{M_{\mathrm{BH}}}{1.05\,(M_{\mathrm{BH}} - \Delta M(L_X))}.
$$

### 2.2 Hybrid sARDF Synthesis, XLF Renormalization & 8-EDF Curvature Smoothing

1. **Per-point continuous Box–Cox matching** (`solve_hybrid_accretion_parameters`, `_refine_hybrid_mu_vectorized`): Combine Zou et al. (2024) semiparametric broken power-law maps ($v = \log_{10}\lambda_X \ge 31.5$) with Zou et al. (2025) Box–Cox profiles ($27 \le v < 31.5$, $\sigma = 1.0$, $\xi = -4.67$). At **every evaluated $(M_\star, z)$ point** (not merely coarse table nodes!), solve $(\mu, \ln A_{\mathrm{lo}})$ by vectorized damped Newton refinement so continuity at $v = 31.5$ holds to `< 1e-15` and $\int_{27}^\infty p_{\mathrm{hybrid}}\,dv = 1$ holds to `< 4e-5` across all $45{,}000+$ active grid cells.
2. **XLF normalization & sequential B-spline smoothing** (`construct_joint_agn_population`, `smooth_1d_penalized_bspline`): Form $\rho_i = \mathcal{J}\,\phi_{\star,\mathrm{W18}}(m, z)\,p_{\mathrm{hybrid}}(x - m \mid m, z)$, normalize per $(x, z)$ to obtain the per-dex CERPDF $(\ln 10)\lambda_{\mathrm{Edd}} P_{\lambda_{\mathrm{Edd}}}$, and smooth $\ln[(\ln 10)\lambda_{\mathrm{Edd}} P_{\lambda_{\mathrm{Edd}}}]$ sequentially along $x \to u \to \log_{10}(1+z)$ on positive support using **uniform-knot cubic B-splines with exact Gauss–Legendre integrated squared curvature penalty** $P_{ij} = \int B_i''(t) B_j''(t)\,dt$ trace-normalized and tuned by root-finding $\mathrm{tr}[(B^T B + \lambda P)^{-1} B^T B] = 8$. Renormalize per $(x, z)$ and multiply by the Ueda et al. (2014) LDDE XLF $\phi_{X,\mathrm{U14}}(x, z)$.

### 2.3 Flat-ΛCDM Cosmological Integration & Contributor Attribution

For flat $\Lambda$CDM with $h(z) = [\Omega_m(1+z)^3 + \Omega_\Lambda]^{1/2}$ and rest-frame source SED $S(\varepsilon; x, u) = \varepsilon L_\varepsilon$ (`astrolab.cosmological_backgrounds`):

$$
E^2 \Phi(E)
= \frac{c}{4\pi H_0} \int_0^{z_{\max}} \frac{dz}{h(z)(1+z)^2}
\int dx \int du\,
f_{\mathrm{CT}}\,\tilde{\rho}_{\mathrm{AGN}}(x, u; z)\,S\bigl[(1+z)E;\; x, u\bigr],
$$

algebraically equivalent to the differential-flux form $\Phi(E) = \frac{c}{4\pi H_0}\int \frac{dz}{h(z)}\iint dx\,du\,f_{\mathrm{CT}}\tilde{\rho}\,L_\varepsilon[(1+z)E]/[(1+z)E]$ (verified to $1.3\times 10^{-14}$).

Given differential weights $\mathcal{W}(E; z, x, u) = d^3(E^2\Phi)/(dz\,dx\,du)$, energy-dependent effective source properties are the marginal modes

$$
Y^{\mathrm{eff}}(E) = \operatorname*{arg\,max}_Y \left[\frac{d(E^2\Phi)}{d\log_{10} Y}\right],
\qquad
Y \in \{\lambda_{\mathrm{Edd}}, L_X, z\},
\qquad
\frac{d(E^2\Phi)}{d\log_{10} z} = (\ln 10)\,z \iint \mathcal{W}\,dx\,du.
$$

---

## 3. Failure Boundaries & Numerical Pitfalls

1. **Interpolating nonlinear Box–Cox parameters instead of refining**: Linearly interpolating pre-solved $(\mu, \ln A_{\mathrm{lo}})$ across $M_\star$ introduces up to `5.2%` continuity jumps and `1.9%` normalization drift at cell midpoints; always evaluate $(A, \lambda_c, \gamma_1, \gamma_2)$ at the target $M_\star$ and run vectorized refinement of $(\mu, \ln A_{\mathrm{lo}})$.
2. **Unweighted second-difference penalties on clamped B-splines**: Applying naive coefficient differences $D_2 c$ on clamped (repeated-endpoint) B-spline knots fails to preserve affine functions and blows up when interior knots are placed at irregular quantiles; use uniform interior knots with the true integrated curvature matrix $\int B_i'' B_j''\,dt$ and trace normalization.
3. **Never renormalize $\tilde{\rho}_{\mathrm{AGN}}$ after applying physical domain cuts**: Restricting nonthermal emission to $3\times 10^{-3} \le \lambda_{\mathrm{Edd}} \le 10$ (standard thin-disk regime) must leave the statistical weight of excluded RIAF / super-Eddington sources untouched, while thermal CXB integrates over the full unclipped $\lambda_{\mathrm{Edd}}$ support.
4. **Non-grid-aligned integration limits & hidden marginal masks**: Zero-padding restricted marginals back onto a full grid causes downstream `np.trapezoid` calls to add spurious boundary half-trapezoids (6–10% closure error) and shrinks non-aligned intervals inward; insert exact linearly interpolated boundary endpoints and expose self-contained active grids (`log_lambda_active`, `log_lx_active`) alongside their marginals.
5. **Forgetting the mandatory $(\ln 10)z$ redshift Jacobian**: Maximizing $d(E^2\Phi)/dz$ instead of $d(E^2\Phi)/d\log_{10} z = (\ln 10)z\,d(E^2\Phi)/dz$ systematically biases $z^{\mathrm{eff}}(E)$ toward $z \to 0$.
6. **Conflating population mode $\lambda_{\mathrm{Edd}}^{\mathrm{eff}}(L_X)$ with individual sources**: An individual galaxy with a known $M_{\mathrm{BH}}$ (such as NGC 1068 with $\lambda_{\mathrm{Edd}} = 0.46$ at $L_X = 4\times 10^{43}\,\mathrm{erg\,s^{-1}}$) naturally deviates from the population mode (`0.124`) at the same luminosity.
