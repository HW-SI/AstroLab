# Method Playbooks

Problem-first, cross-paper methodological playbooks distilled from reproduced papers. Unlike individual **Paper** pages (which archive one paper's figures, quantitative benchmarks, and caveats) or the **Toolkit** reference (which documents `astrolab` Python APIs), each **Method Playbook** captures a transferable physical or numerical framework—its governing equations, unit conventions, failure boundaries, and numerical pitfalls. Related papers are consolidated into a single living playbook as the library expands.

## Playbooks by Problem Domain

### Particle Transport & Escape

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Galactic CR Transport](thin_disk_cr_transport.md) | Time-dependent SNR shock acceleration, magnetic amplification, exact Lagrangian cooling characteristics & cumulative $p/e$ escape; finite-age 3D escape-shell diffusion breaks & halo projection; and steady axisymmetric Galactic disk CR spectra & $\langle\ln A\rangle(E)$ with re-acceleration | Cristofari, Blasi & Caprioli (2021); Bhadra et al. (2024); Ohira (2025) | `astrolab.spherical_blast_wave`, `astrolab.diffusive_shock_acceleration`, `astrolab.momentum_characteristics`, `astrolab.cr_kinematics`, `astrolab.cr_transport`, `astrolab.cr_composition`, `astrolab.cr_diffusion_3d`, `astrolab.spherical_projection` | SNR late-time $B_d(s, t)$/CSM closure sensitivity & Thomson cooling; lossless hadronic diffusion in local/disk regimes (no lepton cooling or secondary fragmentation), age–diffusion–radius degeneracy, trans-ballistic breakdown |
| [Leptonic Transport & Dynamical-Radiative Bubbles](leptonic_1d_jet_transport.md) | Finite-age 1D electron advection–diffusion–cooling PDE with PSF-convolved $\gamma$-ray morphology; coupled 0D SNR–PWN thin-shell dynamics, flux-conserving magnetic work, and exact simultaneous adiabatic–radiative Lagrangian lepton cooling | H.E.S.S. / Olivera-Nieto (2024); Gelfand, Slane & Zhang (2009) | `astrolab.leptonic_radiation`, `astrolab.transport_1d`, `astrolab.snr_interior`, `astrolab.thin_shell_bubble`, `astrolab.leptonic_bubble` | Non-relativistic bulk flow ($\Gamma_{\mathrm{bulk}}\approx 1$), isotropic seeds, no SSC or $\gamma\gamma$ absorption; 0D spherical uniform-$B$ bubble inside non-radiative SNR ($t < t_{\mathrm{rad}}$, no 2D/3D RT mixing) |

### Relativistic Jets & Radiation

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Compact-Jet Synchrotron & Lags](self_absorbed_jet_lag_inversion.md) | Multi-wavelength broken power-law jet-break SED fitting, soft-state disc subtraction, scale-invariant HS03 scaling laws, equipartition $(B_{\rm eq}, R_{\rm FAZ}, Z)$ calibration, cooling-break & ZDCF lag speed inversion, and broadband super-Gaussian Faraday QU fitting with baryonic mass-loading inversion | Russell et al. (2013); Russell, Degenaar et al. (2024); Hughes et al. (2026) | `astrolab.broken_powerlaw_sed`, `astrolab.scale_invariant_jet`, `astrolab.jet_synchrotron`, `astrolab.time_series_ccf`, `astrolab.faraday_spectropolarimetry`, `astrolab.faraday_mass_loading` | Broken global $\nu_{\rm b}$ scale invariance; lags constrain only $s \propto Z(1/\beta-\cos\theta)$; RM-CLEAN resolves out $W > \pi/\lambda_{\min}^2$; SSA MC must condition on $\gamma_{\min} \le \gamma_{\rm char} \le \gamma_{\max}$ |
| [Relativistic Jet Mass-Loading & Enthalpy](relativistic_jet_mass_loading.md) | Pair-proton specific enthalpy, finite-$h$ steady Bernoulli acceleration, GRMHD baryonic mass loading with grid-independent guards, $h_{\rm crit}$ proton budgets, and stationary-frame SED scaling | Kantzas et al. (2023) | `astrolab.jet_thermodynamics`, `astrolab.jet_mass_loading`, `astrolab.cr_kinematics`, `astrolab.jet_synchrotron`, `astrolab.leptonic_radiation`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation` | Hot vs. cold $\sigma$ switch; raw B10 $x=2$ jump (`-24.5%` $h$); open wind energy flux; symmetric guard flips TeV reversal (`846x -> 0.76x`); optically thin SEDs lack global cooling closure |
| [Hadronic Gamma-Ray Emission](hadronic_pp_gamma_emission.md) | Threshold-to-PeV $pp \to \pi^0 \to 2\gamma$ differential cross-sections across 4 interaction models, Glauber nuclear enhancement, and singularity-free proton-spectrum emissivity convolution | Kafexhiu et al. (2014) | `astrolab.two_body_decay`, `astrolab.hadronic_pp`, `astrolab.nuclear_enhancement`, `astrolab.hadronic_radiation`, `astrolab.cr_kinematics` | $\sigma_{1\pi}>\sigma_{\mathrm{inel}}$ below $0.2833\,\mathrm{GeV}$; Glauber $\epsilon(T_p)$ diverges below $1\,\mathrm{GeV/n}$; QGSJET-I $+70.3\%$ jump at $100\,\mathrm{GeV}$; no secondary neutrinos/leptons |

### Compact Objects & Timing

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Two-Screen Scintillation](two_screen_scintillation_lensing.md) | Two-screen mutual-coherence ceilings, finite-source emission-region size inversion, and RFI-masked spectral ACF fitting | Nimmo, Pleunis et al. (2025) | `astrolab.scintillation`, `astrolab.spectral_acf` | Thin isotropic screens ($g, h \ll D$ for endpoint limit); orthogonal 1D plasma sheets weaken the $g h$ ceiling |
| [GR Pulse Profile Modelling](gr_pulse_profile_disc_occultation.md) | Oblate Schwarzschild ray-bending pulse profiles, equatorial thin-disc geometric occultation masks, and inference bias checks | Mao et al. (2026) | `astrolab.schwarzschild_rays`, `astrolab.pulse_profile` | Single-image Schwarzschild exterior ($\Psi_{\max}<\pi$, no frame dragging), aligned razor-thin opaque disc, edge-on $i\to 90^\circ$ limit |
| [Intrabinary Shock Emission & Companion Irradiation](intrabinary_shock_emission.md) | Exact CRW96 thin-shell IBS surfaces with Coriolis sweep-back, Komissarov-Lyutikov oblique MHD jumps, exact CGS synchrotron cooling, 2D X-ray skymaps & spider light curves, 3D Roche-lobe asymmetric companion irradiation, and evaporation/shock-flux budgets | Romani & Sanchez (2016); Roberts et al. (2014) | `astrolab.intrabinary_shock`, `astrolab.irradiated_companion` | 107× CGS slow-cooling vs. printed fast-cooling discrepancy; blackbody vs. PHOENIX absolute $L_H$; $\eta > 1$ vs. $\Delta\phi_V$ prescription tension; printed §5 missing $(1+q)$ & §2 wind prefactor `3` vs. `3/2` |

### Relativistic MHD & Numerics

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Higher-Form Resistive RMHD](resistive_rmhd_higher_form.md) | Causal BDNK resistive relativistic MHD without stiff Ampère solves, Tóth FCT divergence control, and scale-invariant primitive recovery | Lier, Jain, Armas & Porth (2025) | `astrolab.fv_schemes`, `astrolab.rmhd_constitutive`, `astrolab.rmhd_waves` | Explicit $\dot{\mathbf{b}}$ still incurs $\Delta t \propto \tau$ at tiny $\eta$; high-frequency magnetosonic fronts can exceed $c$; breaks in electrovacuum |

### Statistical & Catalog Inference

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [High-Energy Catalog Association & Censored Stats](catalog_association_censored_stats.md) | Doubly-censored small-sample Kendall $\tau_K$, Galactic-plane KDE/WStat & empirical nulls, shifted error-ellipse Galactic-longitude scrambling, and exact Poisson-multinomial multiplicity profile likelihoods | Olivera-Nieto et al. (2026); Giommi et al. (2020) | `astrolab.censored_stats`, `astrolab.catalog_association`, `astrolab.error_region_association`, `astrolab.multiplicity_likelihood` | Multi-bin $\sum TS_i$ as 1-d.o.f. & pair clustering ($\mathrm{Var}/\mathrm{Mean}\approx 1.6\text{–}1.7$) overstate WStat; coordinate ellipses deform at $\lvert\delta\rvert\gtrsim 85^\circ$; finite-MC tail resolution at $p\lesssim 10^{-3}$ |

### Population Inference & Survey Selection

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Galactic Multi-Messenger Population Synthesis & Survey Selection](galactic_source_population_synthesis.md) | Exact 3D Galactic disc/GC/triaxial boxy-bulge normalizations & separable sampling, two-sided relativistic jet spectral boosting with paired orientation priors, wrapped ROI accumulation & union-grid sensitivity crossing, and Galactic thin-disc CR budget auditing | Kantzas & Calore (2024) | `astrolab.galactic_population`, `astrolab.relativistic_spectra`, `astrolab.survey_selection`, `astrolab.jet_thermodynamics`, `astrolab.jet_synchrotron`, `astrolab.hadronic_pp`, `astrolab.hadronic_radiation`, `astrolab.cr_transport` | One-sided disc $2\times$ & spherical $4.51\times$ normalization errors; uniform $\theta$ inflates small-angle jets by $4.11\times$ and CTAO detections by $6.1\times$; IceCube per-flavour $3\times$ convention; semi-analytic surrogate vs. proprietary multi-zone jet solver |
