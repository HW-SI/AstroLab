# Resistive relativistic magnetohydrodynamics without Ampère's Law

**Deep Survey · 2025_resistive_rmhd_without_ampere · surveyed · 2026-12-14**

**Finding.** Lier et al. move resistive dissipation from a rapidly relaxing electric field to the flux of a conserved two-form current. A second-order correction gives finite propagation speeds and an explicit evolution equation for the comoving field. The cleanest evidence is the rotated telegraph wave. The paper reports second order in both norms. Independent fits to the four plotted points give orders $2.015$ and $1.917$. Agreement with traditional resistive MHD is strongest at low resistivity.

**Recommendation.** Reproduce Figs. 1–2 and the two primitive inversions first. Use Fig. 3 as a shock and conservation test with a separate causal audit. Two issues materially affect a larger reproduction. The literal vortex velocity exceeds light speed on about $16\%$ of the grid. An inferred normalization recovers all three initial energy fractions. Also, some published parameter sets admit superluminal magnetosonic fronts even after a likely typographical error in Eq. (B9d) is repaired. Sections 3.5 and 4.5 give independent tests. No nonlinear evolution was run for this survey.

## 1. Citation, access and reuse rights

**Ruben Lier, Akash Jain, Jay Armas and Oliver Porth**, in the order on the title page (L56–76). [Physical Review D 112, 083059 (2025)](https://doi.org/10.1103/stvc-tzfh) · [journal text at UvA](https://pure.uva.nl/ws/files/286465052/Resistive_relativistic_magnetohydrodynamics_without_Amp_re_s_law.pdf) · [arXiv:2501.04638](https://arxiv.org/abs/2501.04638), v1 8 January, v2 9 September 2025 · [v2 PDF](https://arxiv.org/pdf/2501.04638v2) · [source](https://arxiv.org/src/2501.04638v2) · [dataset](https://doi.org/10.5281/zenodo.17303431). The [queue](../queue.yaml) identifies the same paper by slug and arXiv ID with a different author order.

**Evidence key.** L numbers refer to cached v2 `src/main.tex`. Equation and figure numbers follow the 18-page preprint. Checked ten standalone PDFs, the reconnection schematic and the figure sequence. There are nine figures and no numerical tables. **Reported** denotes manuscript statements, **vector** denotes approximate readings from paths in the original figures, **derived** denotes independent calculations, and **proposed** identifies choices for future runs. No author code was imported or executed.

| Input under `.cache/papers/2501.04638/` | SHA-256 |
|---|---|
| `2501.04638.pdf` | `0aa645d06d8ad5f86924a12c3201a125f181c6fcea6849eb3cb227bf8b587cce` |
| `source.tar.gz` | `b4904a685c0ca555006705254c01e451a86bd7f16455635e3815a66818973d85` |
| `src/main.tex` | `82b3ff0b1a7ee9e3245e913226e4e444aaf179a971eacda68586c79f58b8afad` |

| Material | Evidence and boundary for [Apache-2.0 AstroLab](../../LICENSE) |
|---|---|
| Preprint | The arXiv license link and local PDF license metadata identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the authors, link the source and license, mark adaptations, and check separate third-party credits. Keep the source cache separate from software. |
| Public solver | [BHAC](https://bhac.science/) distinguishes the public release from private development. The [public repository](https://gitlab.itp.uni-frankfurt.de/BHAC-release/bhac/-/tree/master?ref_type=heads) carries GPLv3. The [v1.2 core header](https://gitlab.itp.uni-frankfurt.de/BHAC-release/bhac/-/blob/v1.2/src/amrvac.t) explicitly allows GPL-3.0-or-later. [Ripperda et al.](https://arxiv.org/abs/1907.07197) describe the traditional resistive IMEX module. |
| One-form implementation | L206 says the authors added a BHAC physics module. Neither the paper nor the public release documentation and indexed repository results inspected identify a reproducible public branch, commit or separately licensed one-form solver. The public status and exact license of that addition remain unverified. |
| Author data | [Zenodo v1, 3 October 2025](https://zenodo.org/records/17303431) declares CC BY 4.0 for the dataset. Its manifest lists raw outputs, logs, CSV files and eight plotting notebooks for Figs. 1–6, 8 and 9. It lists no one-form evolution source or complete parameter decks. The record names BHAC and GPLv3 separately. Only the manifest and metadata were inspected. The $1.6\,\mathrm{GB}$ archive `reproduction-package.tgz` has published MD5 `a9bd86c8cf74bae69787ae367260fab3`, unverified locally. |

**Reuse decision.** Implement the mathematics independently with NumPy and SciPy. Do not port BHAC routines, link the GPL solver into the package, or copy notebook code. [Apache's compatibility guidance](https://www.apache.org/licenses/GPL-compatibility.html) explains why the direction of reuse matters. Attribute future numerical extracts separately, with record version, member path, checksum, units and transformations. Use them only for comparisons. Priority targets are the initial and final VTI fields in `fig1-data` and `fig2-data`, the `bdnk`, `rmhd` and `rrmhd` runs in `fig3-data`, `fig4-data/output/data0000.vtu`, the three `fig6-data/*/output-1024/data_analysis.csv` series and `fig9-data/*/cut0060.csv` with `cut.pvsm`.

## 2. Core methodological contribution

Magnetic flux through a surface measures the charge of a global one-form symmetry. A line can pierce the surface, so a conserved antisymmetric rank-two current carries this charge. Absence of magnetic monopoles constrains its divergence. Flux freezing additionally requires the flux to move with the matter. This distinction allows lines to diffuse and reconnect while magnetic Gauss law remains exact.

In Appendix A (L707–769), transport $\Sigma$ to $\Sigma'$ along $u^\mu$ and call the swept boundary $\mathcal W$. With the paper's orientation,

$$
\begin{aligned}
\Phi[\Sigma]&=\int_\Sigma J^{\mu\nu}\,dS_{\mu\nu},&
\Phi[\Sigma]-\Phi[\Sigma']&=-\int_{\mathcal W}J_{(1)}^{\mu\nu}\,dS_{\mu\nu},\\
\delta_u\Phi[\Sigma]&=\int_{\partial\Sigma}3J_{(1)}^{[\mu\nu}u^{\rho]}\,dS_{\mu\nu\rho},&
\delta_u\Phi_0[\Sigma]&=\int_\Sigma 2\nabla_\mu J_{(1)}^{\mu[\nu}u^{\rho]}\,dS_{\nu\rho}.
\end{aligned}
$$

Here $\Phi_0$ uses $J_{(0)}$ only, and the last expression is at first dissipative order. Terms of the form $u\wedge X$ vanish on the swept side since $u$ is tangent there. In an $xy$ plane the actual flux density is $J^{tz}$, whereas $\Gamma b^z-u^zb^t$ depends on the fluid frame. **Fig. 7**, `reconnection1.png`, illustrates the dashed sheet and changing field connectivity. It has no axes, time series or reconnection rate.

The [methods index](../../methods/INDEX.md) covers particle diffusion and radiative transport but has no causal magnetic-flux evolution. The transferable result is a way to test transport with finite signal speed, tensor constraints and a nonlinear relativistic state inversion. The benchmarks span an exact smooth wave, shock formation and dissipation in dynamically formed sheets. There is no standalone Harris sheet, linear tearing-rate calculation, pure diffusion experiment or three-dimensional turbulent run in this paper.

## 3. Governing equations and conventions

### 3.1 Fields, units and ideal constitutive relations

Use Minkowski coordinates $(t,x,y,z)$, $g_{\mu\nu}=\mathrm{diag}(-1,+1,+1,+1)$, $c=1$, $\epsilon^{txyz}=+1$ and $2A^{[\mu}B^{\nu]}=A^\mu B^\nu-A^\nu B^\mu$. Greek indices include time. Latin spatial indices use the Euclidean metric. Eqs. (1)–(5) imply rationalized Heaviside–Lorentz normalization through the magnetic pressure $b^2/2$ and unit Maxwell coupling. This is inferred from the equations. In Gaussian units divide fields by $\sqrt{4\pi}$ at equal energy-density units, so $B_{\rm G}^2/(8\pi)=B^2/2$. No absolute astrophysical scales are supplied.

With length unit $L$ and energy-density unit $P_*$, time scales as $L/c$, $\rho$ represents rest energy in code units, $p,\epsilon,w,b^2$ scale as $P_*$, and $E,B,b$ as $\sqrt{P_*}$. The coefficients $r,\eta,\tau$ have length units when $c=1$, $\sigma$ inverse length. Restoring dimensions, the diffusion coefficient scales as $Lc$ and relaxation time as $L/c$.

$$
\begin{aligned}
u^\mu&=\Gamma(1,\mathbf v),&
\Gamma&=(1-\mathbf v^2)^{-1/2}=\sqrt{1+\mathbf u^2},\\
E_i&=F_{it},&
B^i&=J^{ti}=\tfrac12\epsilon^{ijk}F_{jk},\\
J^{\mu\nu}&=\tfrac12\epsilon^{\mu\nu\rho\sigma}F_{\rho\sigma},\\
e^\mu&=\Gamma(\mathbf E\cdot\mathbf v,\mathbf E+\mathbf v\times\mathbf B),&
b^\mu&=\Gamma(\mathbf B\cdot\mathbf v,\mathbf B-\mathbf v\times\mathbf E).
\end{aligned}
$$

The last line gives the Maxwell decomposition. The paper calls the magnetic variable $b^\mu$. In notation using a unit string direction, $h^\mu=\hat b^\mu=b^\mu/\sqrt{b^2}$, so $b^\mu=\sqrt{b^2}h^\mu$. A convention using $h^\mu$ for the full field must retain its magnitude. Enforce $u^2=-1$, $u\cdot b=0$, $b^t=\mathbf u\cdot\mathbf b/\Gamma$ and $b^2=\mathbf b^2-(b^t)^2$. For the completed model evolve $J^{ti}$ and $b^i$ independently. In the ideal reduction $\mathbf E=\mathbf B\times\mathbf v$ gives $b^t=\mathbf B\cdot\mathbf u$ and $\mathbf b=(\mathbf B+b^t\mathbf u)/\Gamma$.

$$
\begin{aligned}
\nabla_\nu T^{\mu\nu}&=0,&\nabla_\nu J^{\mu\nu}&=0,&\nabla_\nu\rho^\nu&=0,\\
T_{(0)}^{\mu\nu}&=(w+b^2)u^\mu u^\nu+(p+b^2/2)g^{\mu\nu}-b^\mu b^\nu,\\
J_{(0)}^{\mu\nu}&=2u^{[\mu}b^{\nu]},&\rho^\mu&=\rho u^\mu,\\
\epsilon&=\rho+\frac{p}{\hat\gamma-1},&
w&=\epsilon+p=Ts+\mu\rho,& dp&=s\,dT+\rho\,d\mu .
\end{aligned}
$$

Magnetic free energy is additive, $P_{\rm tot}=p(T,\mu)+b^2/2$. The numerical gas has $T\propto p/\rho$ (Eq. 16), so $\partial\ln T=\partial\ln p-\partial\ln\rho$. The proportionality constant cancels. The massless reduction in Appendices C–E uses $d\ln T=dp/w$ instead. Never evaluate $p/\rho$ at zero mass density.

### 3.2 Maxwell–Ohm evolution and its stiff limit

L126–131 and Appendix C use $P^{\mu\nu}=g^{\mu\nu}+u^\mu u^\nu$ and $\mathcal B^{\mu\nu}=P^{\mu\nu}-h^\mu h^\nu$. Write $j^\mu$ for the electric four-current to distinguish it from $J^{\mu\nu}$.

$$
\begin{aligned}
F^{\mu\nu}&=2u^{[\mu}e^{\nu]}-\epsilon^{\mu\nu\rho\sigma}u_\rho b_\sigma,\\
J^{\mu\nu}&=2u^{[\mu}b^{\nu]}+\epsilon^{\mu\nu\rho\sigma}u_\rho e_\sigma,\\
\nabla_\nu F^{\mu\nu}&=j^\mu=q u^\mu+
(\sigma_\parallel h^\mu h^\nu+\sigma_\perp\mathcal B^{\mu\nu})e_\nu,\qquad q=-u_\mu j^\mu,\\
T_{\rm trad}^{\mu\nu}&=T_{(0)}^{\mu\nu}
-2u^{(\mu}\epsilon^{\nu)\rho\sigma\lambda}e_\rho u_\sigma b_\lambda
+\mathcal O(\partial^2).
\end{aligned}
$$

The last line is the first-gradient expansion in Eq. (C1a). A full Maxwell comparator retains the quadratic electric stress, equivalently $T_{\rm fluid}^{\mu\nu}+F^{\mu\alpha}F^\nu{}_\alpha-g^{\mu\nu}F^{\alpha\beta}F_{\alpha\beta}/4$ with $T_{\rm fluid}^{\mu\nu}=wu^\mu u^\nu+pg^{\mu\nu}$. The charge diffusion correction $-T\partial_\nu(\mu_q/T)$ to $e_\nu$ is dropped since $q=\mathcal O(\partial)$.

In flat space, $\partial_t\mathbf B=-\nabla\times\mathbf E$, $\partial_t\mathbf E=\nabla\times\mathbf B-\mathbf j$, $\nabla\cdot\mathbf B=0$ and $\nabla\cdot\mathbf E=j^t$. For scalar conductivity eliminate $q$ using the time component,

$$
\mathbf j=j^t\mathbf v+\sigma\Gamma
\left[\mathbf E+\mathbf v\times\mathbf B-(\mathbf E\cdot\mathbf v)\mathbf v\right].
$$

A homogeneous rest-frame perturbation decays as $\exp(-\sigma t)$. As $\eta=1/\sigma\to0$, explicit time integration must resolve an electric transient of duration $\eta$ even when the advective step is much longer. IMEX treats the fast source implicitly. One-form MHD removes the electric update, but its own relaxation scale still warrants a stability check.

### 3.3 Dissipative one-form current, entropy and frame transformation

Eqs. (6)–(11), (14), L133–192 keep $T^{\mu\nu}=T_{(0)}^{\mu\nu}$ and $\rho^\mu=\rho u^\mu$. Define the thermal curl $K_{\rho\sigma}=2T\partial_{[\rho}(b_{\sigma]}/T)$. To first order,

$$
\begin{aligned}
J^{\mu\nu}_{(1)}
&=-\left(2r_\perp\mathcal B^{\rho[\mu}h^{\nu]}h^\sigma+
r_\parallel\mathcal B^{\mu\rho}\mathcal B^{\nu\sigma}\right)K_{\rho\sigma},\\
T S^\mu&=Ts u^\mu-b_\nu J^{\mu\nu}_{(1)},\\
\nabla_\mu S^\mu&=-J_{(1)}^{\mu\nu}\partial_\mu(b_\nu/T)+\mathcal O(\partial^3)\geq0,\qquad
r_\parallel,r_\perp\geq0 .
\end{aligned}
$$

The names refer to the dual electric response. The plane perpendicular to the field carries the parallel coefficient. For $r_\parallel=r_\perp=r$ combine the projectors **before** taking $b^2\to0$. A preferred direction for anisotropic transport at zero field requires a separate prescription.

$$
\begin{aligned}
J^{\mu\nu}&=J_{(0)}^{\mu\nu}+J_{(1)}^{\mu\nu}
-2\tau u^{[\mu}\nabla_\lambda J_{(0)}^{\nu]\lambda}
+\mathcal O(\partial^3),\\
J^{\mu\nu}_{(1),\mathrm{iso}}&=-rP^{\mu\rho}P^{\nu\sigma}K_{\rho\sigma}.
\end{aligned}
$$

On solutions, $\nabla J_{(0)}=-\nabla J_{(1)}+\cdots=\mathcal O(\partial^2)$. This is a **BDNK** completion with relaxation time $\tau$ (sometimes denoted $\tau_R$). Müller–Israel–Stewart is discussed as an alternative with new relaxing tensor fields. The authors add no independent MIS stress or electric current. The small-gradient equivalence does not extend automatically to short wavelengths.

**Appendix D, L893–1030.** In the massless limit $e^\mu=\mathcal O(\partial)$. Project $-\partial_\nu(\epsilon^{\mu\nu\rho\sigma}u_\rho b_\sigma)$ along and across the field, invert the conductivity in each subspace, and remove the acceleration using ideal momentum balance. For normalized brackets a convenient consistent notation is

$$
\begin{aligned}
X_{\mu\nu}&=P_\mu{}^\alpha P_\nu{}^\beta K_{\alpha\beta},&
f&=\frac{w}{w+b^2},&
Y^\mu&=\mathcal B^{\mu\nu}b^\rho X_{\nu\rho},\\
\Delta T^{\mu\nu}&=-\frac{2f}{\sigma_\perp}u^{(\mu}Y^{\nu)},&
\delta u^\mu&=\frac{w}{\sigma_\perp(w+b^2)^2}Y^\mu .
\end{aligned}
$$

These expressions use a full curl throughout. Substitution $u\mapsto u+\delta u$ cancels the transverse energy flux and changes the mixed coefficient of $J$ from $f/\sigma_\perp$ to $f^2/\sigma_\perp$. The consistent first-order identification inferred from (D13b), (C3) and (E4) is

$$
r_\perp=\frac{f^2}{\sigma_\perp},\qquad r_\parallel=\frac{1}{\sigma_\parallel}.
$$

**Source conflict.** L1029 (D14) prints $1/\sigma_\perp$ also for $r_\parallel$. The purely transverse two-index projector at L1023 carries $1/\sigma_\parallel$. There is also a normalization issue. L1001 defines $X'$ with a half curl under the brackets fixed by Eq. (2b), whereas L154 uses the full curl. Literal comparison of (D13b) with (9) then introduces a factor of two. Test the longitudinal response directly with a rest-frame transverse magnetic gradient, for which $J^{xy}=-e_z$ and $e_z=(\partial_x b_y-\partial_y b_x)/\sigma_\parallel$ at constant temperature to this order. Preserve the printed version in any comparison. The finite-density simulations simply match $r=\eta$ by choice.

### 3.4 Modes, characteristic speeds and causal limits

Take equilibrium $u^\mu=(1,0,0,0)$, $\mathbf b_0=b_0\hat{\mathbf z}$ and perturbations $\exp(-i\omega t+i\mathbf k\cdot\mathbf x)$, with $\mathbf k=\kappa(\sin\theta,0,\cos\theta)$. Set $s_\omega=-i\omega$, $H=b_0^2$, $w=w_0$, $C_\theta=\cos\theta$, $S_\theta=\sin\theta$. Stability requires $\mathrm{Re}\,s_\omega\leq0$. For each propagating branch require real $W=\lim_{\kappa\to\infty}\omega/\kappa$ with $\lvert W\rvert\leq1$ in every direction. A phase or group velocity at finite $\kappa$ cannot replace this test.

$$
c_s^2=\frac{\hat\gamma p}{w},\qquad v_A^2=\frac{H}{w+H},\qquad
c_{\rm tel}^2=\frac r\tau,\qquad W_A^2=v_A^2 C_\theta^2+\frac r\tau .
$$

The last equality is Eq. (15) or (B8) for isotropic transport. With $w,p,\tau>0$, $1<\hat\gamma\leq2$, the first two speeds are subluminal. The inert wave needs $\tau\geq r$. All-angle Alfvén causality needs $\tau\geq r(1+H/w)$. The magnetosonic condition is separate.

**Derived finite-wavelength Alfvén check.** For the $y$ polarization the momentum and induction equations give

$$
\begin{aligned}
(w+H)s_\omega\,\delta u_y-i\kappa b_0 C_\theta\,\delta b_y&=0,\\
(1+\tau s_\omega)(s_\omega\delta b_y-i\kappa b_0 C_\theta\,\delta u_y)
+r\kappa^2\delta b_y&=0,\\
(1+\tau s_\omega)(s_\omega^2+a\kappa^2)+r\kappa^2s_\omega&=0,\qquad a=v_A^2 C_\theta^2 .
\end{aligned}
$$

This cubic specifies the exact three roots of the linearized truncated model. Equivalently use eigenvalues of the companion matrix with rows $(0,1,0)$, $(0,0,1)$, $(-a\kappa^2/\tau,-(a+r/\tau)\kappa^2,-1/\tau)$. For $a>0$ the low-frequency pair has $s_\omega=\pm i\sqrt a\,\kappa-r\kappa^2/2+\mathcal O(\kappa^3)$ and the third root starts at $-1/\tau+r\kappa^2$. For $a=0$ one zero root remains and the other two are exactly the telegraph roots in Section 4.1. Taking $r=0$ at finite $\tau$ gives the ideal Alfvén pair and a decoupled transient.

**Exact finite-$\kappa$ roots, derived.** For $\tau>0$ let $B_c=1/\tau$, $C_c=(a+r/\tau)\kappa^2$, $D_c=a\kappa^2/\tau$. Set $p_c=C_c-B_c^2/3$, $q_c=2B_c^3/27-B_c C_c/3+D_c$ and $\Delta_c=(q_c/2)^2+(p_c/3)^3$. Choose a cube root $V$ of the larger-modulus member of $-q_c/2\pm\sqrt{\Delta_c}$ and $\zeta=e^{2\pi i/3}$. Then

$$
s_j=-\frac{B_c}{3}+\zeta^j V-\frac{p_c}{3\zeta^j V},
\qquad \omega_j=i s_j,\qquad j=0,1,2 .
$$

If both radicands vanish the triple root is $-B_c/3$. Compare unordered sets to avoid branch swaps. For the Alfvén example in Section 7, the maximum nearest-root absolute difference from the companion solve at $\kappa=2\pi$ was below $2\times10^{-14}$. At $10^{-4}$ it rose to $3.42\times10^{-10}$ or less, significant relative to the tiny oscillation frequency. Prefer the matrix or asymptotic check near degeneracy.

**Appendices C and E.** In the massless gas $c_s^2=dp/d\epsilon=\hat\gamma-1$. Define $Q=H(1+c_s^2 C_\theta^2)+c_s^2 w$. The long-wavelength fast and slow branches in (C5) are

$$
v_\pm^2=\frac{Q\pm\sqrt{Q^2-4c_s^2H C_\theta^2(w+H)}}{2(w+H)} .
$$

The propagating frequencies start at $\pm\kappa v_A C_\theta$ and $\pm\kappa v_\pm$ up to $\mathcal O(\kappa^2)$. For traditional Maxwell–Ohm and for the special **anisotropic** massless model of (E1)–(E4),

$$
r_\perp=f\tau,\quad r_\parallel=\tau,\quad
\sigma_\perp=f/\tau,\quad \sigma_\parallel=1/\tau,\qquad
W_A=\pm1,\quad W_{\rm ms}\in\{\pm1,\pm c_s\}.
$$

| Channel | Traditional gaps at $\kappa=0$ in $\omega$ | One-form gaps for this choice |
|---|---|---|
| Alfvén | $-i\sigma_\parallel,\ -i\sigma_\perp/f$ | $-i/\tau$ |
| Magnetosonic | $-i\sigma_\perp/f$ | $-i/\tau$ twice |

Thus even when rates and fronts coincide, the gap multiplicities differ by channel. The special choice does not prove causality of the isotropic finite-density tests. L441 explicitly leaves full hyperbolicity open. Real front speeds alone establish neither a complete eigenbasis nor a well-posed nonlinear initial-value problem.

### 3.5 Magnetosonic polynomial and an independent test of Eq. (B9)

Use local equilibrium $\rho,p$, $g=\hat\gamma$, $m=g-1$, $z=gp+m\rho$, $C=C_\theta^2$, $S=1-C$, $R=r/\tau$ and $X=W_{\rm ms}^2$. Divide the coefficients in L821–843 by $\tau$. Write (B9a) as $A_0+A_1 X+A_2 X^2+A_3 X^3=0$ to distinguish the coefficients from the angular factors.

$$
\begin{aligned}
A_0={}&-m^3H^2pRCS,\\
A_1={}&m\left[g^2p^3R+mgp^2\{\rho R+H(C+R(2S+1))\}\right]\\
&+m^2S\left[HpR\{H(mC+g)+3m\rho\}+mH^2\rho R\right],\\
A_2={}&-mp\left[H\{gp(mC+1)+m\rho\}+gpz\right]\\
&-Rz\left(mH+gp+m\chi\right)(mHS+p),\\
A_3={}&pz(mH+z).
\end{aligned}
$$

**Printed** L838 has $\chi=1$. **Derived** $\chi=\rho$ restores a homogeneous density scale. For $H=0$ the independent gas and magnetic waves require $A_3 X(X-c_s^2)(X-R)$. With $(\rho,p,g,R)=(2,1,4/3,1/2)$ the printed version instead gives $X=0,\,0.319444\pm0.095217i$. The replacement gives $0,2/9,1/2$. The typo is invisible at unit density.

**Independent derivation.** Linearize mass, energy, both in-plane momenta and the transverse induction equation. For propagating modes Gauss law removes the field parallel to $\mathbf k$. Let $d=\delta\rho/\rho$, $P_1=\delta p$, $U=\delta u_x$, $V=\delta u_z$, $\delta\mathbf b=\beta(-C_\theta,0,S_\theta)$ and $q_1=W\beta-b_0U$. The leading large-$\kappa$ equations are a generalized eigenvalue problem linear in $W$,

$$
\begin{aligned}
Wd&=S_\theta U+C_\theta V,\\
W(\rho d+P_1/m+b_0 S_\theta\beta)&=(w+H)S_\theta U+w C_\theta V,\\
W(w+H)U&=S_\theta P_1+b_0\beta,\qquad WwV=C_\theta P_1,\\
W\beta&=b_0U+q_1,\qquad
Wq_1=R\left[\beta-b_0 S_\theta(P_1/p-d)\right].
\end{aligned}
$$

The last term comes from the temperature gradient. Omitting it changes the front. The mass and energy equations must remain independent. This test uses $u\cdot b=0$, hence $\delta b^t=b_0\delta u^z$.

**Derived numerical audit.** Solved this six-variable problem by `scipy.linalg.eigvals` and compared the even coefficients of the monic characteristic polynomial against the cubic with $\chi=\rho$ on $101$ points $C=0,0.01,\ldots,1$ per state. Across the following states, plus $(\rho,p,g,H,R)=(1,10,4/3,1,1/2)$ and the zero-field example, the maximum absolute coefficient difference was $4.14\times10^{-14}$ or less. All sampled eigenvalues were real. Speeds are rounded, with the Alfvén maximum along the field. The magnetosonic maxima below occur perpendicular to it.

| Initial state | $R$ | $c_s$ | $v_A$ | $c_{\rm tel}$ | $\max\lvert W_A\rvert$ | $\max\lvert W_{\rm ms}\rvert$ |
|---|---:|---:|---:|---:|---:|---:|
| Tube left, $\tau=2r$ | $0.5$ | $0.81650$ | $0.27735$ | $0.70711$ | $0.75955$ | $0.83205$ |
| Tube right, $\tau=2r$ | $0.5$ | $0.78446$ | $0.65938$ | $0.70711$ | $0.96684$ | **$1.32288$** |
| Tube right, $\tau=4r$ | $0.25$ | $0.78446$ | $0.65938$ | $0.50000$ | $0.82752$ | $0.93541$ |
| Blast exterior | $0.2$ | $0.51640$ | $0.81650$ | $0.44721$ | $0.93095$ | **$1.02995$** |
| Blast interior | $0.2$ | $0.57663$ | $0.04988$ | $0.44721$ | $0.44999$ | $0.57948$ |

At the tube right state with $\tau=2r$ the perpendicular squared roots are exactly $0,18/23,7/4$. This counterexample needs no angular interpolation. The blast exterior gives $0,0.561420,1.060802$. These are local high-frequency limits of the specified closure. They do not measure a numerical shock speed or establish instability in BHAC. Preserve published settings in a labeled benchmark, flag violations, and keep any run with a larger $\tau$ separate. A light-speed Riemann bound is unsafe as a universal assumption.

### 3.6 Flat-space $3+1$ balance law and explicit source

Eqs. (17)–(23), L204–282 specialize to Minkowski space. Use $D=\rho\Gamma$, $m^k=T^{tk}$, $\mathcal E=T^{tt}$ including rest mass, and $B^k=J^{tk}$. The eleven entries are ordered as follows, with $k$ running over all three spatial components even in reduced dimension.

$$
\begin{aligned}
\partial_t\mathbf U+\partial_i\mathbf F^i&=\mathbf S,\qquad \partial_i B^i=0,\\
\mathbf U&=(D,m^k,\mathcal E,B^k,b^k)^{\mathsf T},\\
\mathbf F^i&=(\rho u^i,T^{ik},T^{it},J^{ik},0)^{\mathsf T},\\
\mathbf S&=(0,0,0,0,\dot b^k)^{\mathsf T},\\
\mathbf P&=(\rho,u^i,p,B^i,b^i),\qquad
\mathbf A=(\dot u^i,\dot\epsilon,\dot\rho).
\end{aligned}
$$

The magnetic face flux uses $J^{ik}$ with the face index first. Antisymmetry converts the paper's divergence convention to this order. The last three entries evolve auxiliary fields, without a conservation claim. Set $J'^{ti}$ equal to the full constitutive expression with all coefficients multiplying $\partial_t b^j$ removed, retaining all other derivatives. Then

$$
\begin{aligned}
J^{ti}&=J'^{ti}+M^i{}_j\dot b^j,\qquad
M^i{}_j=r[(1-\Gamma^2)\delta^i_j+u^iu_j]-\tau[u^iu_j-\Gamma^2\delta^i_j],\\
\dot{\mathbf b}&=M^{-1}(\mathbf B-\mathbf J'^{\,t}),\\
M&=\left[\tau+(\tau-r)\mathbf u^2\right]I+(r-\tau)\mathbf u\mathbf u^{\mathsf T}.
\end{aligned}
$$

**Derived.** Eigenvalues along and across $\mathbf u$ are $\tau$ and $\tau+(\tau-r)\mathbf u^2$ twice. At rest $M=\tau I$. For $\tau=r$ it is scalar in every frame. Use a solve or rank-one formula and track both eigenvalues, the residual and the condition number. The simultaneous ideal limit is singular even if the condition number stays finite. Switch to an actual ideal system for the ideal reference. At rest and constant uniform $u,T$, $\dot{\mathbf b}=(\mathbf B-\mathbf b)/\tau$. The homogeneous mismatch decays on $\tau$. For explicit two-stage second-order Runge–Kutta this scalar mode alone requires $\Delta t/\tau\leq2$ for absolute stability. It does not guarantee stability of the coupled system.

| Numerical detail | What L239–282 specifies | What remains to be declared |
|---|---|---|
| Finite volumes | Second-order TVD time stepping and spatial reconstruction with Koren limiter | Exact stages, limiting conventions, startup and floors |
| Derivatives | Second-order centered gradients of reconstructed interface states for left/right dissipative fluxes, unlimited centered source gradients | Transverse stencils, ghost cells and time centering |
| Auxiliary time derivatives | Differences of current and previous states for $\mathbf A$ | First step and Runge–Kutta stage history. Differentiate $b^t=\mathbf b\cdot\mathbf u/\Gamma$ consistently when forming $J'$ |
| Upwinding | Approximate Riemann solver with characteristic speeds set to light speed, $\Delta t=\mathrm{CFL}\min_i(\Delta x^i/c)$ | Specific solver unnamed. No published WENO order or HLL variant |
| Constraints | Tóth cell-centered flux-constrained transport (FCT) or Balsara–Spicer staggered CT for $\partial_i J^{it}=0$ to machine precision | Use the divergence paired with each curl and boundary rule. Electric charge conservation is not explicitly imposed discretely |

### 3.7 Conservative-to-primitive recovery

Appendix F (L1062–1150) holds $\mathbf b,\mathbf B$ fixed. Define $G=\Gamma$, $z_b=b^t$, $K_b=\mathbf b\cdot\mathbf b$, $a_g=\hat\gamma/(\hat\gamma-1)$ and $\xi=G^2w$. The following two independent residuals use the same gas law.

**Preferred `3Dui`, Eqs. (F5)–(F6).** For trial $\mathbf u$ compute $G=\sqrt{1+\mathbf u^2}$, $z_b=\mathbf b\cdot\mathbf u/G$ and $\rho=D/G$. Solve

$$
\begin{aligned}
p(\mathbf u)&=\frac{\mathcal E-GD-(G^2-\tfrac12)K_b+(G^2+\tfrac12)z_b^2}{a_gG^2-1},\\
\mathbf 0&=D\mathbf u+G\mathbf u(a_gp+K_b-z_b^2)-z_b\mathbf b-\mathbf m .
\end{aligned}
$$

Reported Newton–Krylov convergence is about $3$–$4$ iterations with no failures in the reported tests. The authors do not specify residual thresholds, initial guess or line search.

**`3D-Gamma-xi-bt`, Eqs. (F1)–(F4).** Set $Z=\xi+G^2(K_b-z_b^2)$ and $p=(\xi-GD)/(a_g G^2)$. Find simultaneous zeros using Newton–Raphson or Newton–Krylov,

$$
\begin{aligned}
F_1&=z_b(Z-K_b)-\mathbf m\cdot\mathbf b,\\
F_2&=(1-G^{-2})Z^2-z_b^2(2Z-K_b)-\mathbf m^2,\\
F_3&=\xi+(G^2-\tfrac12)K_b-(G^2+\tfrac12)z_b^2-p-\mathcal E,\\
\mathbf u&=G(\mathbf m+z_b\mathbf b)/Z,\qquad \rho=D/G .
\end{aligned}
$$

A compact way to obtain the Jacobian $J_{AB}=\partial F_A/\partial x_B$ for $x=(G,\xi,z_b)$ is to use the differentials below with the three Cartesian basis increments. This independently checks the expanded (F4b–c).

$$
\begin{aligned}
dZ&=d\xi+2G(K_b-z_b^2)dG-2G^2z_b\,dz_b,\\
dp&=(d\xi-D\,dG)/(a_gG^2)-2p\,dG/G,\\
dF_1&=(Z-K_b)\,dz_b+z_b\,dZ,\\
dF_2&=2Z^2G^{-3}dG+2[(1-G^{-2})Z-z_b^2]dZ-2z_b(2Z-K_b)\,dz_b,\\
dF_3&=dZ-z_b\,dz_b-dp .
\end{aligned}
$$

Check all candidate roots by reconstituting the original $T^{t\mu}$ and $D$, enforcing $G\geq1$, $\rho,p>0$, timelike velocity and orthogonality. Preserve failed cells and solver diagnostics. Replacing $\mathbf b$ by the ideal expression during inversion discards the nonideal degree of freedom.

## 4. Analytic solutions, numerical benchmarks and figure targets

### 4.1 Inert limit and boosted 1D wave, Fig. 1

L289–315, Eqs. (24)–(26), `b2-128.pdf`. Freeze the fluid in the limit $\rho,p\gg b^2$ with constant temperature. Use $t_*,x_*$ for rest coordinates. In this frame

$$
\begin{aligned}
J_*^{ti}&=b_*^i+\tau\partial_{t_*}b_*^i,\qquad
J_*^{ij}=-r(\partial_i b_*^j-\partial_j b_*^i),\\
(1+\tau\partial_{t_*})\nabla_*\cdot\mathbf b_*&=0,\\
\tau\partial_{t_*}^2\mathbf b_*+\partial_{t_*}\mathbf b_*&=r\nabla_*^2\mathbf b_* \qquad(\nabla_*\cdot\mathbf b_*=0).
\end{aligned}
$$

The second line allows divergence proportional to $\exp(-t_*/\tau)$. Set it to zero initially to obtain the third. Otherwise include $-r\nabla_*(\nabla_*\cdot\mathbf b_*)$ on the right. L302 prints $b^j$ where the free index requires $b^i$.

**Derived exact modes.** For rest wavenumber $k$,

$$
s_\pm=\frac{-1\pm\sqrt{1-4r\tau k^2}}{2\tau},\quad
\omega_\pm=i s_\pm,\quad
\Theta=\sqrt{\frac{rk^2}{\tau}-\frac{1}{4\tau^2}} .
$$

For initial Fourier amplitude $f_0$ and derivative $g_0$ the solution is

$$
f(t_*)=\frac{(g_0-s_-f_0)e^{s_+t_*}+(s_+f_0-g_0)e^{s_-t_*}}{s_+-s_-}.
$$

At $4r\tau k^2=1$ use $[f_0+(g_0+f_0/(2\tau))t_*]e^{-t_*/(2\tau)}$. For small $k$, evaluate the slow root as $-2rk^2/(1+\sqrt{1-4r\tau k^2})$. It tends to $-rk^2$, while the fast branch tends to $-1/\tau$. In the diffusion limit the Fourier amplitude decays as $e^{-rk^2t_*}$. A **supplementary** infinite-line check for an initial step from $B_L$ to $B_R$ is $(B_L+B_R)/2+(B_R-B_L)\operatorname{erf}(x_*/\sqrt{4rt_*})/2$. This checks the parabolic limit only.

**Published wave.** Let $f=e^{-t_*/(2\tau)}\sin(kx_*-\Theta t_*)$. The positive real frequency is inferred from the PDE and verified against Fig. 1. L311 uses $\Theta$ without defining it. Set

$$
t_*=\Gamma t-u^x x,\quad x_*=\Gamma x-u^x t,\quad
b^y=f,\quad u^x=1,\quad \Gamma=\sqrt2,\quad v_x=1/\sqrt2 .
$$

The other spatial field and velocity components vanish. Use $L_x=1$, $k=2\pi/L_x$, $r=\tau=0.1$, $\rho=10^{12}$, $p=10^{10}$, $128$ cells, $\mathrm{CFL}=0.3$. The plot implies cell centers on $[-0.5,0.5]$. Compare $t=0,0.4$. The source specifies continuously updated analytic boundaries. Periodic wrapping fails because the boost changes the envelope. The inert solution does not require an adiabatic index, which is unspecified here.

**Derived consistent initial and boundary fluxes.** Let $A=f+\tau f_{,t_*}$ and $D_f=-r f_{,x_*}$. The rest tensor has $J_*^{ty}=A$, $J_*^{xy}=D_f$ and antisymmetric partners. The boost along $x$ gives

$$
J^{ty}=\Gamma A+u^xD_f,\qquad J^{xy}=u^x A+\Gamma D_f.
$$

Use the same transformation for ghost cells at each time. For Fig. 1 the horizontal axis is $x$, with major ticks $-0.4$ to $0.4$, and the ordinate is $b^y$, ticks $-6$ to $2$. Blue and green crosses show numerical states, red and magenta dashes the exact states. **Vector check.** At $t=0$ the sampled minimum is about $-6.90425$ at $x=0.40234375$. At $t=0.4$, $x=0.49609375$, the analytic and numerical values are about $0.70489$ and $0.77431$. The paper describes good agreement without an error norm here. At the retained analytic path vertices, evaluation with $\Theta=3.80505159024$ agrees to better than $3\times10^{-7}$ using the plotted coordinate transforms.

### 4.2 Rotated, boosted 2D wave, Fig. 2

Eqs. (27)–(29), L317–348, `Telegraph2DboostedConvergence.pdf`. Use the same $f$ and invert the spatial rotation before evaluating the phase,

$$
\begin{aligned}
x'&=x\cos\alpha+y\sin\alpha,\qquad y'=y\cos\alpha-x\sin\alpha,\\
t_*&=\Gamma t-u^y y',\qquad x_*=x',\qquad
\tan\alpha=2,\quad u^y=0.5,\quad \Gamma=\sqrt{1.25},\\
b'^\mu&=(u^y f,0,\Gamma f,0),\qquad u'^\mu=(\Gamma,0,u^y,0).
\end{aligned}
$$

Use the first-quadrant angle and rotate both vectors forward by $\alpha$ in the plane. **Derived** before rotation $J'^{ty}=A$, $J'^{tx}=-u^yD_f$, $J'^{xy}=\Gamma D_f$ from the boost along $y$. Here primes denote rotated coordinates, unrelated to the derivative omission in Section 3.6. Transform both tensor indices. This excites two lab magnetic components, nonzero $b^t$ and transverse derivatives.

Use $\rho=10^{12}$, $p=10^{10}$, $r=\tau=0.2$, $x\in[-1/2,1/2]$, $y\in[-1/4,1/4]$, $N_x=2N_y$, $\mathrm{CFL}=0.3$, cell-centered FCT and final time $0.8$. **Inferred** retain $k=2\pi$ from 1D and analytic time-dependent boundaries on all sides. The text does not restate $k$ or the 2D boundary algorithm. It gives no component, normalization, cell-average convention or boundary exclusions for the errors. Determine these from `fig2.ipynb` before claiming absolute error replication.

The log–log panel shows blue $L_1$ plus signs, red $L_\infty$ crosses and a dashed $N_x^{-2}$ guide. The labeled error decades run from $10^{-5}$ to $10^{-3}$. Reported order is **second in both norms**. The following are independent **vector** values, rounded from the four marker positions, with $p_N=\log_2(e_{N/2}/e_N)$.

| $N_x\times N_y$ | $L_1$ | $p_N$ | $L_\infty$ | $p_N$ |
|---|---:|---:|---:|---:|
| $64\times32$ | $5.0732\times10^{-4}$ | — | $1.7029\times10^{-3}$ | — |
| $128\times64$ | $1.2497\times10^{-4}$ | $2.0214$ | $4.5839\times10^{-4}$ | $1.8933$ |
| $256\times128$ | $3.0966\times10^{-5}$ | $2.0128$ | $1.2659\times10^{-4}$ | $1.8564$ |
| $512\times256$ | $7.6857\times10^{-6}$ | $2.0104$ | $3.1184\times10^{-5}$ | $2.0213$ |

For audit, PDF ordinate $Y$ in points maps to $\log_{10}e=-5+(Y-51.641023)/53.720080$. Unweighted straight-line fits to $\log_2 e$ versus $\log_2 N_x$ give negative slopes of magnitude $2.01465$ and $1.91695$. No such decimal fits are printed in the article.

### 4.3 Transverse relativistic Brio–Wu-type tube, Fig. 3

Eq. (30), L350–372, `BriuWu.pdf`. Discontinuity at $x=0$, domain $[-0.5,0.5]$, $1024$ uniform cells, $\mathrm{CFL}=0.3$, $t_{\rm end}=0.4$, $\hat\gamma=2$. The normal field is **zero**. Importing a longitudinal field from another Brio–Wu problem changes the wave family. The source sets all other quantities to zero and $J^{ty}=B^y$. Use initially static ideal-compatible $b^y=B^y$ in each constant state, with $b^t=0$, $\mathbf E=0$. This last initialization of the extra variable is inferred from the homogeneous constitutive law and Fig. 3. At the interface derivatives need a numerical stencil. The boundary condition is unspecified. Proposed constant exterior states or zero-gradient outflow should be compared. The nominal light cone from the interface has not reached either end by $t=0.4$.

| Side | $\rho$ | $p$ | $B^y=b^y$ | $\epsilon$ | $w$ | $D$ | $\mathcal E$ | $T^{xx}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Left | $1$ | $1$ | $1/2$ | $2$ | $3$ | $1$ | $2.125$ | $1.125$ |
| Right | $1/8$ | $1/10$ | $-1/2$ | $0.225$ | $0.325$ | $0.125$ | $0.35$ | $0.225$ |

**Derived.** The last five columns follow from the EOS and the tensor, with $\mathcal E=\rho+p+b^2/2$ and $T^{xx}=p+b^2/2$. In the exact ordering of Section 3.6 the full states are

$$
\begin{aligned}
\mathbf U_L&=(1,0,0,0,2.125,0,0.5,0,0,0.5,0),\\
\mathbf U_R&=(0.125,0,0,0,0.35,0,-0.5,0,0,-0.5,0).
\end{aligned}
$$

Only the normal momentum flux is nonzero in either uniform reservoir. Initial integrals per unit transverse area are $0.5625$ for mass, $1.2375$ for energy and zero for signed $B^y$. With undisturbed fixed reservoirs, the integrated normal momentum grows as $(1.125-0.225)t$, reaching $0.36$. In an actual run check all changes against accumulated boundary fluxes.

| Panel column | Traditional $\eta$ | One-form $r$ | $\tau$ | $\Delta t/\tau$ at nominal step |
|---|---:|---:|---:|---:|
| Left | $10^{-2}$ | $10^{-2}$ | $0.02$ | $0.01465$ |
| Center | $10^{-3}$ | $10^{-3}$ | $0.002$ | $0.14648$ |
| Right | $10^{-4}$ | $10^{-4}$ | $0.0004$ | $0.73242$ |

L366 gives $\tau=2\eta$ except for the near-ideal run, identified with the smallest $\eta$, where stability required $4\eta$. All three columns show the same ideal reference. Top row plots $B^y$ or $J^{ty}$ over approximately $[-0.8,0.6]$. Bottom row plots $p$ over $[0,1.1]$. Blue solid, red dashed and magenta dotted denote one-form, traditional and ideal. The left rarefaction spans roughly $x=-0.335$ to $-0.235$. The sharp ideal reversal is near $0.13$ and the right fast jump near $0.375$. L369 prints $x\simeq1.5$ outside the domain. Do not substitute $0.15$ as an exact shock coordinate.

**Vector diagnostics.** Linear interpolation on drawn paths at $x=0.15$ probes the layer. Values near jumps depend strongly on sampling and line simplification.

| $\eta$ | One-form $(J^{ty},p)$ | Traditional $(B^y,p)$ | Ideal $(B^y,p)$ |
|---|---|---|---|
| $10^{-2}$ | $(-0.454,0.382)$ | $(-0.268,0.443)$ | $(-0.771,0.215)$ |
| $10^{-3}$ | $(-0.581,0.326)$ | $(-0.492,0.370)$ | $(-0.771,0.215)$ |
| $10^{-4}$ | $(-0.732,0.242)$ | $(-0.770,0.215)$ | $(-0.771,0.215)$ |

At $x=0.30$ both dissipative solutions already have $B^y\simeq-0.771$ and $p\simeq0.214$ for $\eta\leq10^{-3}$. The paper reports broad agreement there and near-ideal behavior at $10^{-4}$. At $10^{-2}$ the solutions differ between the tangential discontinuity and the right-going wave. Inspect the sharp blue excursion near $x=0.374$ with raw data before interpreting it, since the path extends below the frame. At large $\eta$ traditional RMHD approaches electrovacuum while one-form fields remain coupled. No quantitative shock convergence order is reported.

### 4.4 Komissarov cylindrical explosion, Fig. 4

L374–391, `fig-komissarov.pdf`. This is a blast on a uniform horizontal field. Let $\varpi=\sqrt{x^2+y^2}$ denote radius to avoid collision with $r$. Initially the fluid is at rest, $b^x=J^{tx}=0.1$, with other field components taken zero. Inside $\varpi<0.8$ set $(\rho,p)=(0.01,1)$. Outside $\varpi\geq1$ use $(0.001,0.001)$. Adopt $\hat\gamma=4/3$, $r=0.018$, $\tau=5r=0.09$, $\mathrm{CFL}=0.2$, staggered CT, $[-6,6]^2$, a $128^2$ base mesh plus two refinements to effective $512^2$, $16^2$ cells per block, and $t=4$.

**Unresolved taper.** L385 prescribes multiplication by $\exp[-(\varpi-0.8)]$ on $0.8<\varpi<1$. Multiplying each inner value literally leaves $(\rho,p)\simeq(0.0081873,0.81873)$ just inside the outer edge. That introduces a large jump. A continuous exponential alternative for $q\in\{\rho,p\}$ is

$$
q(\varpi)=q_{\rm in}\exp\left[\frac{\varpi-0.8}{0.2}\ln\frac{q_{\rm out}}{q_{\rm in}}\right].
$$

[The related blast test in Mignone et al.](https://academic.oup.com/mnras/article/486/3/4252/5479252) specifies continuous exponential matching and zero-gradient boundaries. These are comparison choices only. L385–390 omit boundary conditions, interface equality handling, AMR indicators, regridding schedule and CT prolongation. Inspect the deposited initial VTU radial profile before selecting either taper. Uniform fine grids can isolate the PDE while leaving AMR fidelity open.

| Panel | Observable and labeled ticks | Target at $t=4$ |
|---|---|---|
| Upper left | $J^{tx}$, $0.05$ to $0.30$, field lines | Weak cavity, compressed upper and lower arcs, ambient value $0.1$ |
| Upper right | $J^{ty}$, $-0.2$ to $0.2$, field lines | Opposite signs across both axes, positive upper left and lower right |
| Lower left | $\log_{10}p$, $-3.0$ to $-1.6$ | Thin outer orange ring in shocked region and corresponding small magnetic depression, reported absent in the monotone comparison cases |
| Lower right | $\Gamma$, $1.0$ to $3.5$, block overlay | Fastest material near the two horizontal flanks, refined shell |

All axes cover $x,y\in[-6,6]$. Colorbar ticks are neither exact extrema nor tabulated shock radii. Test both axial profiles and reflection symmetries. The paper provides no error norm or AMR convergence order.

### 4.5 Relativistic Orszag–Tang vortex, Figs. 5, 6, 8 and 9

L393–432 and Appendix G, L1153–1174. The same doubly periodic $[0,2\pi]^2$ problem underlies all four figures. Use $1024^2$ cells, $\rho=1$, $p=10$, $r=0.002$, $\tau=0.004$, $\mathrm{CFL}=0.2$, cell-centered FCT. Evolve to $t=10$ and retain $t=6,10$. The traditional run uses $\eta=0.002$ and the Bucciantini–Del Zanna first-second IMEX integrator specified at L423. The ideal run has only numerical resistivity. The stated initial conditions are

$$
\begin{aligned}
(u^x,u^y)&=\Gamma v_{\max}(-\sin y,\sin x),\qquad v_{\max}=0.8,\\
(B^x,B^y)&=(J^{tx},J^{ty})=(-\sin y,\sin 2x),\\
b^t&=B^iu_i,\qquad b^i=(B^i+b^tu^i)/\Gamma .
\end{aligned}
$$

The last line neglects initial gradient corrections. Take out-of-plane components of velocity and magnetic field zero. The analytic in-plane divergence vanishes and $j^z=2\cos(2x)+\cos y$ initially, hence $\max\lvert j^z\rvert=3$.

**Initial-state blocker and independent resolution test.** Eq. (31) literally gives $\max\lVert\mathbf v\rVert=0.8\sqrt2=1.13137$. On cell centers $x_i=y_i=2\pi(i+1/2)/1024$, $165840$ of $1048576$ cells violate $\mathbf v^2<1$. The journal text also prints the component amplitude $0.8$. A hard speed cap would change the smooth initial data. The vortex subsection supplies no explicit $\hat\gamma$.

**Derived hypothesis, independently constrained by Fig. 6.** Use component amplitude $a=0.8/\sqrt2$ so the maximum total speed is $0.8$, with $\mathbf v=a(-\sin y,\sin x,0)$ and $\hat\gamma=4/3$. Use the rest-mass-subtracted energy split

$$
\begin{aligned}
E_{\rm EM}&=\Gamma^2 b^2-(b^t)^2-b^2/2,\\
E_{\rm PAKE}&=\rho\Gamma(\Gamma-1),\\
E_{\rm EN}&=\frac{\hat\gamma}{\hat\gamma-1}p\Gamma^2-p,\\
E_{\rm EM}+E_{\rm PAKE}+E_{\rm EN}&=T^{tt}-D .
\end{aligned}
$$

Initially $E_{\rm EM}=(\mathbf B^2+\lVert\mathbf v\times\mathbf B\rVert^2)/2$. For full Maxwell evolution use $(\mathbf E^2+\mathbf B^2)/2$. L431 references an external decomposition and writes a sum equal to $T^{tt}$. The above kinetic convention explicitly removes $D$, a conserved contribution in a periodic box. Report both totals and check the actual analysis definition against the deposited CSV and notebook.

**Derived grid averages** of the three parts are $(0.58000000,0.32354631,52.56116963)$. Divide by their summed mean. This gives $(0.01084828,0.00605159,0.98310014)$ against the **vector** one-form starting fractions $(0.01084827,0.00605159,0.98310017)$. Taking the coefficient $0.8$ directly on the spatial four-velocity instead gives $(0.01037357,0.00646557,0.98316087)$. Keeping $a=0.8/\sqrt2$ but changing $\hat\gamma$ to $5/3$ gives $(0.01933058,0.01078334,0.96988608)$. The agreement supports the first interpretation. It cannot uniquely recover unpublished input parameters.

#### Fig. 5 and Fig. 8 spatial panels

Each figure has two rows, $t=6$ above $t=10$, and three columns ordered ideal, one-form and traditional resistive. Axes span the full periodic square. The current proxy is $\mathbf j=\nabla\times\mathbf B$ with $\mathbf B=\mathbf J^t$ for one-form. In Maxwell theory it omits displacement current, so a direct comparison to the conduction current would be misleading.

| Source | Left, ideal | Middle, one-form | Right, traditional |
|---|---|---|---|
| Fig. 5, `threepanel_rho060.pdf` | Sharp diagonal sheet near $(4,5.5)$ and four curved shocks | Main shocks retained, broader diagonal | Similar bulk flow, most diffuse diagonal |
| Fig. 5, `threepanel_rho100.pdf` | Multiple dense islands along fragmenting sheets | Smooth long sheets and spiral shocks | Similar dissipative pattern with local shifts |
| Fig. 8, `threepanel_jz060.pdf` | Narrow high-current diagonals | Broadened peaks | Comparable broadening |
| Fig. 8, `threepanel_jz100.pdf` | Fragmentation and ejected plasmoids | Fewer fine structures | Large sheets similar to one-form |

Fig. 5 maps $\rho$ from $0.50$ to $2.50$. Fig. 8 maps $\log_{10}\lvert j^z\rvert$ from $-1$ to $2$. Record zeros and out-of-range pixels before display masking. The upper color limit hides peaks above $100$. No fitted tearing growth rate, Lundquist threshold, plasmoid count or reconnection inflow speed is supplied. The late ideal morphology is resolution sensitive.

#### Fig. 6 energy and current history

`energetics.pdf` spans $t=0$ to $10$. The left logarithmic axis labels $E/E_{\rm tot}$ from $10^{-3}$ to $1$. Red is electromagnetic, blue particle kinetic and magenta enthalpy. Black uses the linear right axis labeled $0$ to $1000$. Solid denotes one-form, dashed traditional and dotted ideal. **Reported** total energy is conserved to machine precision. Only the numerical outputs can test that precision. The magnetic buildup and kinetic decline reverse near $t\simeq3$. The early current maximum is local.

**Vector** samples from the $101$ vertices per trace. Use $\log_{10}(E/E_{\rm tot})=(Y-167.582928)/42.750896$ and $j_{\max}=(Y-43.365994)/0.118347387$ for PDF ordinate $Y$. The last column is the largest plotted current sample over the whole interval.

| Model | $E_{\rm EM}/E_{\rm tot}$ at $t=3,6,10$ | $E_{\rm PAKE}/E_{\rm tot}$ at $10$ | $E_{\rm EN}/E_{\rm tot}$ at $10$ | $j_{\max}$ at $3,6,10$ | Peak and time |
|---|---|---:|---:|---|---|
| One-form | $0.02411,0.01828,0.02349$ | $0.001429$ | $0.97508$ | $127.7,152.6,137.9$ | $248.1$ at $8.7$ |
| Traditional | $0.02429,0.01873,0.02527$ | $0.001417$ | $0.97331$ | $118.2,151.9,122.3$ | $295.3$ at $8.6$ |
| Ideal | $0.02850,0.02906,0.05813$ | $0.001290$ | $0.94058$ | $271.4,319.8,906.9$ | $1046.9$ at $9.0$ |

The dissipative magnetic energies track much more closely than either tracks the ideal run. Their late peak currents differ appreciably. Compare time windows and extrema separately, without treating the paper's qualitative agreement as an equality constraint.

#### Fig. 9 sheet cut

`cuts0060.pdf`, $t=6$. The caption gives $A=(\pi,2\pi)$ and $B=(0,\pi)$. Plot signed $j^z$ in magenta, $b^2$ in blue and $p$ in cyan versus $\lambda\in[0,0.6]$, vertical range $[-20,100]$, line styles as in Fig. 6. The affine normalization is unspecified. The plotted spacing near $0.0022214$ is consistent with arc length $\pi\sqrt2/2000$ and $\mathbf x=A-\lambda(1,1)/\sqrt2$. Confirm against `cut.pvsm` and the CSV coordinates. Wrap the periodic endpoint at $2\pi$.

| Vector reading | $j^z(0)$ | Positive peak in view | Descending half-height $\lambda$ | Maximum $b^2$ | $p(0)$ | $p(0.6)$ |
|---|---:|---|---:|---:|---:|---:|
| One-form | $66.04$ | $68.44$ near $0.020$ | $0.0532$ | $15.60$ | $15.40$ | $16.20$ |
| Traditional | $61.99$ | $61.99$ at $0$ | $0.0699$ | $18.09$ | $15.47$ | $16.27$ |
| Ideal | Clipped | Above $100$ | Unresolved | $26.64$ | $16.15$ | $17.44$ |

For the cut $Y=37.54375+1.155(q+20)$ for plotted value $q$. Peak and half-height estimates use the drawn polyline with a zero baseline. The displayed interval lacks the opposite crossing. Do not call these positions full widths. Extract both sides on a periodic continuation, check whether the central dip splits the peak, and report a signed upstream baseline. The paper claims similar dissipative widths and gas–magnetic balance qualitatively. For instance at $\lambda=0.1$ the vector values give $p+b^2/2\simeq15.50$ and $15.55$ for one-form and traditional, respectively. The full relativistic normal stress also contains flow and tension terms.

## 5. Paper scale and local feasibility

**Derived work estimates.** Use the published light-speed CFL step, round the step count up and shorten the final step. Count cell updates per full step before TVD stages, primitive iterations, ghost zones, CT and implicit solves. Actual steps, precision, hardware, wall times and AMR occupancy are unspecified.

| Target | Nominal $\Delta t$ | Steps | Cell updates per run |
|---|---:|---:|---:|
| Fig. 1 | $0.00234375$ | $171$ | $21888$ |
| Fig. 2, $N_x=64,128,256,512$ | $0.3/N_x$ | $171,342,683,1366$ | $350208,\ 2801664,\ 22380544,\ 179044352$ |
| Fig. 3, each solver and parameter | $0.00029296875$ | $1366$ | $1398784$ |
| Fig. 4, uniform finest equivalent | $0.0046875$ | $854$ | $223870976$ |
| Figs. 5–6 and 8–9, each solver | $0.00122718463$ | $8149$ | $8544845824$ |

All four Fig. 2 grids cost about $2.046\times10^8$ cell steps together. Fig. 3 requires seven distinct histories for one ideal and three runs of each dissipative model. Three full vortex histories require about $2.56\times10^{10}$ cell steps. One eleven-field `float64` array occupies $11\,\mathrm{MiB}$ on the largest wave grid, $22\,\mathrm{MiB}$ on the fine blast grid and $88\,\mathrm{MiB}$ on the vortex grid. Ten to thirty such arrays cost roughly $0.86$–$2.58\,\mathrm{GiB}$ at $1024^2$ before nonlinear solver workspaces. A single $1024^3$ state would need $88\,\mathrm{GiB}$.

**Proposed scope.** Keep one code path per benchmark across scales. Time the reduced case before committing scale choices. For a measured throughput $Q$ in full cell updates per second, estimate runtime by dividing the last column by $Q$. At an illustrative $10^5$ updates per second a full vortex history takes about $23.7$ hours. Actual throughput remains unmeasured.

| Scale | CPU target for a first reproduction | Evidence boundary |
|---|---|---|
| `test` | Analytic modes, tensor transforms, both inversions, $32$-cell 1D wave, $16\times8$ and $32\times16$ rotated runs, $64$-cell short tube. Start with $t=0.04$ and $\eta=10^{-2}$ for the tube. | Cold target about $60\,\mathrm{s}$ including plotting and verification. Exercise boundaries, history, CT and failure checks. Insufficient for asymptotic order. |
| `default` | Fig. 1 at $128$, Fig. 2 at $N_x=32,64,128$ to $0.8$ in the inert limit, Fig. 3 at $256$ to $0.4$ for a resolved subset. Use an ideal reference and declare any missing Maxwell comparator. | Local vectorized CPU target. At $256$ cells and $\tau=0.0004$, nominal $\Delta t/\tau\simeq2.93$. Omit that case at this resolution or label a source-limited timestep explicitly. |
| `paper` | Full Fig. 1, all four Fig. 2 grids and $1024$-cell Fig. 3 scan, including separately validated Maxwell IMEX and ideal baselines if available. | Plausible locally in batches for frozen waves and vectorized 1D recovery. Time the largest wave grid separately. No claim of exact BHAC equivalence. |

A second milestone could test the blast on uniform $64^2$ and $128^2$ meshes, and the vortex on $64^2$–$128^2$ through the initial compression with the inferred normalization. At $128^2$ the nominal vortex step is about $0.00982$, larger than $2\tau=0.008$. A coarser grid alone can destabilize a fixed relaxation model. Resolve $\tau$ in the time integrator and document the altered CFL. Keep full AMR, the three $1024^2$ nonlinear histories, resolution studies of plasmoids, and any larger long-duration 2D or 3D turbulence campaign outside the routine local gate. The last campaigns are extensions. No remote job is required for the initial milestones.

## 6. Candidate components for `astrolab/resistive_rmhd.py`

**Inventory.** Inspected [the current toolkit](../../astrolab/), [transport_1d.py](../../astrolab/transport_1d.py) and the method index. The existing 1D particle solver couples advection, diffusion and energy losses, with a specialized cooling limiter. It has no relativistic tensor state, two-form flux, constrained transport or MHD recovery. Public symbol checks with `dir()` found NumPy `einsum`, `roll`, `roots`, `linalg.solve` and `linalg.cond`, SciPy `optimize.root`, `optimize.newton_krylov`, `linalg.eigvals`, `linalg.expm` and `special.erf`. No matching one-form solver was found in the inspected namespaces. No new package is needed for the proposed kernels.

| Candidate | Contract and independent test | Priority |
|---|---|---|
| `telegraph_modes`, `telegraph_amplitude` | Inputs $k,r,\tau,t,f_0,g_0$ in one rest frame. Handle zero, decaying, repeated and oscillating roots. Compare to a two-state matrix exponential and the slow diffusion limit. | First |
| `magnetic_four_vector`, `ideal_stress_energy` | Inputs spatial four-velocity, spatial comoving field, $\rho,p,\hat\gamma$. Return $b^t,b^2,T^{\mu\nu}$ and mass current. Check orthogonality, boosts and field-sign reversal. | First |
| `one_form_current`, `magnetic_time_source` | Accept explicitly indexed gradients of $u,b,\ln T$, coefficients and the lab magnetic state. Return antisymmetric $J$, $J'$, $M$ and solved $\dot b^i$. Differentiate the tensor independently to recover $M$. | First |
| `primitive_to_conserved`, `conserved_to_primitive` | Arrays with final spatial axis of length three. Hold lab and comoving fields separately. Return residuals, convergence mask and iterations. Test independent `3Dui` and scalar-system round trips. | First |
| `front_speeds`, `one_form_flux` | Accept unit face normal, gas state and derivatives. Declare rest-frame versus lab bounds. Return all roots, admissibility flags, directional physical flux and auxiliary source separately. Compare the polynomial to the independent generalized eigenproblem. | First |
| `hll_flux`, TVD stages, face reconstruction, CT | Small independently tested operations only. Keep grid topology, boundary scheduling, initial states, adaptive refinement and case-specific history in the reproduction until reuse is demonstrated. | Later |

**Proposed numerical experiment.** Start with a uniform mesh and double precision. Reconstruct face states with a documented Koren ratio convention, evaluate centered derivatives, recover magnetic time derivatives and form the two physical face fluxes. For a conserved block with waves straddling the face, an independent HLL choice is

$$
\widehat F=\frac{s_R F_L-s_L F_R+s_Ls_R(U_R-U_L)}{s_R-s_L},
\qquad s_L<0<s_R .
$$

Use the left or right physical flux in the appropriate one-sided case. With $s_L=-1,s_R=1$ this reduces to local Lax–Friedrichs at unit speed. Validate the bound first. Never apply the HLL jump term to the zero-flux auxiliary $\mathbf b$ block. A face diffusion term there would change Eq. (17). In 2D construct a shared corner electromotive force for both magnetic updates. A compatible discrete curl then cancels under the matching divergence. Check boundary injection and CT at every stage.

For a cell average use $\mathcal L(U)=-\sum_i(\widehat F^i_{+}-\widehat F^i_{-})/\Delta x^i+S$. A concrete second-order TVD option is

$$
U^{(1)}=U^n+\Delta t\,\mathcal L(U^n),\qquad
U^{n+1}=\tfrac12 U^n+\tfrac12[U^{(1)}+\Delta t\,\mathcal L(U^{(1)})].
$$

These are proposed choices where the paper leaves implementation detail open. Use WENO only as a separate reconstruction sensitivity experiment. A higher-order stencil does not remove second-order time, gradient or boundary errors. For the traditional comparator split off the Maxwell–Ohm source and solve its implicit stage consistently with matter momentum and energy. Verify the homogeneous exponential decay before applying it to the tube. Compare explicit one-form and IMEX at matched resolution, resistivity and output times. Record accepted steps, work per cell, inversion failures, conservation residuals and wall time. No speedup factor follows from the article.

## 7. Independent verification and reproduction route

### 7.1 Checks performed in memory

Used `./.conda/bin/python` with bytecode writing disabled, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Astropy 8.0.3. All numerical checks used deterministic double precision or complex double precision, without sampling, parameter fitting or an evolution code. The inputs below and in Sections 3–4 specify the calculations.

| Check | Independent result |
|---|---|
| Telegraph roots | At $r=\tau=0.1$, $k=1$, $s_\pm\simeq-0.10102051,-9.89897949$. At $k=2\pi$, $s_\pm=-5\pm3.80505159i$. At $r=\tau=0.2$, $k=2\pi$, $s_\pm=-2.5\pm5.76440956i$. Both inert fronts are luminal. |
| Repeated root and diffusion | For each $r=\tau\in\{0.1,0.2\}$, $k\in\{1,1/(2\tau),2\pi\}$ and $(f_0,g_0)=(1,0)$, compared the closed form at $t_*=0.4$ with the first entry of $\exp(t_* M)(1,0)^{\mathsf T}$, $M$ with rows $(0,1)$ and $(-rk^2/\tau,-1/\tau)$. Largest absolute difference $1.78\times10^{-15}$. At the critical point direct subtraction under a square root can yield spurious imaginary parts around $10^{-8}$. |
| Boosted 2D solution | Complex-step derivatives with increment $10^{-24}i$, $9$ equally spaced $x$ and $7$ equally spaced $y$ including endpoints, $t=0,0.4,0.8$. Maximum absolute residuals for $\partial_x B^x+\partial_y B^y$, $\partial_t B^x-\partial_y J^{xy}$ and $\partial_t B^y+\partial_x J^{xy}$ were $2.11,5.33,2.67$ in units of $10^{-15}$. At the origin at $t=0$, $\mathbf b=0$ while $(B^x,B^y,J^{xy})\simeq(1.31216,0.04640,-1.40496)$. |
| Alfvén cubic | Tube left background, $C_\theta^2=1/2$, $r=0.01$, $\tau=0.02$, $a=1/26$. At $\kappa=2\pi$ the roots are $-49.60230$ and $-0.198852\pm1.221079i$. The propagating speed $\lvert\mathrm{Im}\,s_\omega\rvert/\kappa$ changes from $0.196116$ at $10^{-4}$ to $0.733799$ at $10^6$, as predicted by $\sqrt a$ and $\sqrt{a+r/\tau}$. |
| Tube tensor and recovery | Constructed $T$ and $J_{(0)}$ by outer products for each reservoir. Eq. (F5) solved from $\mathbf u=(0.04,-0.01,0.03)$ with `scipy.optimize.root` recovered rest to roundoff and zero momentum residual in both states. Section 4.3 gives the independent energy and momentum-flux checks. |
| Magnetosonic and vortex tests | Section 3.5 compares the independent six-variable system to both readings of (B9d). Section 4.5 tests the literal velocity and three candidate interpretations against Fig. 6. These are analytic and initial-state controls only. |

### 7.2 Pitfalls ranked by impact

| Impact and location | Failure and decisive check |
|---|---|
| Blocking, L414–421 | Literal vortex produces imaginary Lorentz factors. Require a subluminal grid and all three initial energy fractions, then confirm the normalization and EOS from author material. |
| Blocking for a causal claim, L785, L807–811, L838, L845 | The printed $\delta b^t=-\delta u^z$ violates linearized orthogonality. (B6) labels the full current $J_{(1)}$. The density factor in (B9d) fails the field-free scaling test. Rebuild the principal equations and reject superluminal states as causal examples even when simulations finish. |
| High, L1001–1029 | Ambiguous curl normalization and conductivity subscript change anisotropic transport. Check the parallel rest-frame response and (E1)–(E4) together. Preserve the distinction between transport matching and front matching. |
| High, L385 | The literal taper fails to meet the ambient state. Extract the initial radial profile and compare integrated excess pressure before any late-time image comparison. |
| High, L300–312, L348 | Divergence requires compatible initial data, $\Theta$ is undefined, the 2D error variable is unnamed and the Laplacian has the wrong free index. Use the tensor boost, test the PDE residual, and verify the diagnostic definition before fitting absolute errors. |
| High, L101, L156, L192 | With a full Einstein sum L101 omits $1/2$ in the magnetic dual. The projector definitions mix free indices. Check $F_{xy}=B^z$, $P^{\mu\nu}u_\nu=0$, $\mathcal B^{\mu\nu}h_\nu=0$ and the rest pressure $b^2/2$. |
| Interpretive, L369, L431, L1155–1172 | Outside-domain shock coordinate, rest-energy convention and one-sided sheet cut can bias validation. Locate both jumps, conserve the actual $\mathcal E$ and $D$, and recover a two-sided cut before reporting a width. |

These are survey findings against v2, without an assertion of a formal published erratum.

### 7.3 Proposed acceptance tests and handoff

1. **Analytic controls.** Check the tensor identities, analytic boundary values and both branches of the telegraph solution, including $k=0$ and the repeated root. Verify damping and the high-frequency limit separately. Require scaled residuals below $10^{-11}$ for well-conditioned moderate test states. Report conditioning separately in extreme states.
2. **Smooth evolution.** Use the same fields and times for every grid. Until the notebook establishes the plotted quantity, report mean absolute and maximum absolute errors per component of $\mathbf b$ and $\mathbf B$, including all physical cells, and repeat with exact cell averages. A proposed convergence gate is fitted order above $1.8$ and a final refinement ratio near four. Track CT divergence using the implemented stencil.
3. **Nonlinear recovery and shocks.** Cross-check the two inversions on moving parallel and oblique states, nearly vanishing field, strong magnetization and both tube states. Record failed steps, pressure positivity, signal bounds and integral changes after subtracting signed face fluxes. For shocks use front positions and integrated profile errors under refinement. Smooth-wave order is inapplicable across a discontinuity.
4. **Multidimensional comparisons.** Resolve the taper and vortex normalization first. Check parity, total mass, energy and magnetic flux before interpreting late-time images. Compare the same current operator, energy definitions and sample times. Keep sub-grid plasmoid morphology qualitative unless convergence is demonstrated.
5. **Planning boundary.** Start with the independently testable primitives and Figs. 1–3. The later planner should document uncertainty choices and measured runtime in the reproduction metadata. A cold `main.py` must never read stored outputs or external reference data. Any compact author data or digitized paths used by `verify.py` or `figures.py` require source declarations, attribution and the repository's file-size limit. This survey makes no reproduction or evidence-level claim.
