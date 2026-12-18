# Scouting Survey — Hughes et al. (2026)

- **Title**: *Spectropolarimetric detection of baryonic mass loading in a transient relativistic jet: application to the black hole X-ray binary Swift J1727.8–1613*
- **Authors**: A. K. Hughes, R. P. Fender, G. R. Sivakoff, F. J. Cowie, I. Heywood, J. H. Matthews, K. Savard, F. Carotenuto, T. D. Russell, C. M. Wood, M. C. Baglio, S. Corbel, S. E. Motta
- **Venue**: *MNRAS* **551**(1), stag1283 (2026) · `arXiv:2607.05182` · DOI: `10.1093/mnras/stag1283`
- **Slug**: `2026_jet_spectropolarimetry_mass_loading`
- **Target Method Playbook**: Merge into `methods/self_absorbed_jet_lag_inversion.md` (`Relativistic Jets & Radiation`)

## 1. Scientific Contribution & Transferable Methods

Hughes et al. (2026) apply broadband MeerKAT L-band (0.89–1.67 GHz) time-domain radio spectropolarimetry across the 2023–2024 outburst of the black hole X-ray binary Swift J1727.8–1613 (18 core epochs + 4 resolved-ejecta epochs). They detect **transient Faraday-complex emission** tightly coincident with the brightest radio flares (2023 Sep 23 – Oct 16), bracketed by stable, high-SNR Faraday-simple epochs with a constant Galactic foreground $\phi_{\rm rm,ISM} = -1.0 \pm 0.3\,\mathrm{rad\,m^{-2}}$. Because pure symmetric $e^\pm$ pair plasmas exhibit exact cancellation in Faraday depth ($\phi_f \propto q^3 m^{-2}$), internal Faraday rotation requires a dominant electron–proton (baryonic) component.

Three transferable physical/numerical methods stand out for AstroLab:
1. **Broadband RM synthesis ($\lambda_0^2 = 0$), 1D RM-CLEAN, and parametric super-Gaussian $QU$-fitting**: Unifying Faraday-thin (`S`), super-Gaussian Faraday-thick (`T`, bridging Gaussian external dispersion $N=2$ to Burn top-hat slab $N\to\infty$), and power-law (`P`) models in Cartesian $(q_0, u_0)$ space, with exact shape-independent 99% Faraday-width containment $W_{\rm rm,99}(\sigma_\phi, N)$.
2. **Internal Faraday rotation + SSA-anchored baryonic mass-loading inversion**: Combining $W_{\rm rm,99} \sim 100\,\mathrm{rad\,m^{-2}}$ with homogeneous synchrotron self-absorption (SSA) constraints on $(B_\perp, R)$ and ordered-plus-turbulent magnetic depolarization ($\langle B_\parallel \rangle = \sqrt{\mathcal{D}}\,B_\perp \cot\theta_B$) to infer $M_{\rm rot} \sim 1.3\times 10^{21}\,\mathrm{g}$ and accreted mass fraction $f_{\rm rot} = M_{\rm rot}/M_{\rm acc} \sim 10^{-3}$.
3. **Relativistic Faraday rotativity suppression & electron acceleration efficiency**: Applying Jones & O'Dell (1977) Eq. (10) ($n_{e,\rm rel}/n_{e,\rm cold} = \frac{1-\alpha}{-2\alpha(1.5-\alpha)}\frac{\gamma_{\min}^2}{\ln\gamma_{\min}} \simeq 5\text{–}45$) to show that synchrotron-emitting electrons alone cannot supply the observed internal rotation, requiring a co-spatial cold baryonic plasma and constraining $\epsilon_{\rm acc} = n_{e,\rm rel}/(n_{e,\rm rel} + n_{e,\rm rot}/\kappa_M)$.

## 2. Primary Source & Data Audit

- **Primary TeX/Tables**: `arXiv:2607.05182` (`main.tex` with 36 `align` equation blocks, `table_body.tex` with 6 key epochs, `table_appendix_ejecta_two_rows.tex` with all 18 core + 4 resolved-ejecta epochs).
- **Public Observational Spectra**: Per-epoch MeerKAT L-band Stokes $(I, Q, U, V)$ channel spectra for all 6 Table 1 epochs (`2023-09-04`, `2023-09-23`, `2023-10-06`, `2023-10-14`, `2023-10-16`, `2023-10-22`) are publicly archived in the companion data release (`AKHughes1994/SwJ1727_2023_Outburst`).
- **Analytical & Prior Verification**:
  - Exact CGS Faraday constant: $K_{\rm RM} = e^3/(2\pi m_e^2 c^4) \times 10^4 = 811.90\,\mathrm{rad\,m^{-2}\,cm^3\,mG^{-1}\,pc^{-1}}$ (paper Eq. 648 rounds to `810`), reproducing $n_{e,\rm rot} = 3.80\times 10^3\,\mathrm{cm^{-3}}$ and $M_{\rm rot}(\text{cube } V=l^3) = 6.36\times 10^{21}\,\mathrm{g}$ (paper `6.4e21 g`; spherical volume $V = \frac{\pi}{6} l^3$ is $0.5236\times$ smaller).
  - Exact super-Gaussian $W_{\rm rm,99} = 2\sigma_\phi [2 P^{-1}(1/N, 0.99)]^{1/N}$ matches all 6 published Table 1 thick-component intervals (`63.3`, `48.7`, `94.1`, `109.1`, `78.0`, `36.1 rad m^-2`).
  - Prior-audit finding: `main.tex` §4.3.1 quotes $\gamma_{\min} \in [3, 30]$ and $\gamma_{\max} \in [10^3, 10^5]$, whereas the companion `inputs.yaml` samples $\gamma_{\min} \in [3, 100]$ (capped at $\gamma_{\rm char}$) and $\gamma_{\max} \in [10^3, 10^{10}]$ log-uniformly, with `equip_deviation` log-normal ($\sigma_{\log_{10}} = 0.5$, i.e. $3\sigma = 31.6\times$, quoted as up to $50\times$). Both prior conventions will be explicitly tested and compared.

## 3. Proposed Reusable Toolkits

1. `astrolab.faraday_spectropolarimetry`: Ricean/Hales debiasing, $\lambda_0^2 = 0$ RM synthesis, 1D RM-CLEAN + second moment, super-Gaussian Faraday profiles & exact $W_{\rm rm,q}$, analytic/numerical `S`/`T`/`P` $QU$ forward models, and multi-start Cartesian $(q_0, u_0)$ $QU$-fitting with Gaussian log-likelihood & Laplace evidence/BIC.
2. `astrolab.faraday_mass_loading`: Internal Faraday density/mass inversion (cube vs. sphere geometry), ordered+turbulent depolarization $\langle B_\parallel \rangle$, homogeneous SSA sphere equipartition (exact $\tau_{\rm peak}(p)$ vs. asymptotic $\tau=1$ cross-checked with `astrolab.jet_synchrotron`), accreted mass budget $f_{\rm rot}$, Jones & O'Dell (1977) relativistic rotativity suppression, electron acceleration efficiency $\epsilon_{\rm acc}$, and subluminal approaching–receding beaming ratio $R_F$.
