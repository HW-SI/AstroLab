# Method Playbooks

Problem-first, cross-paper methodological playbooks distilled from reproduced papers. Unlike individual **Paper** pages (which archive one paper's figures, benchmarks, and caveats) or the **Toolkit** reference (which documents `astrolab` Python APIs), each **Method Playbook** captures a transferable physical or numerical framework—its equations, failure boundaries, and implementation pitfalls—and **merges related papers** as the library grows.

## Active Playbooks by Problem Domain

### Particle Transport & Escape

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Galactic CR Transport](thin_disk_cr_transport.md) | Steady axisymmetric Galactic CR spectra & $\langle\ln A\rangle(E)$ from distributed disk sources with weak-shock re-acceleration | Bhadra et al. (2024) | `astrolab.cr_kinematics`, `astrolab.cr_transport`, `astrolab.cr_composition` | No radiative cooling (leptons), no secondary fragmentation network, breaks down in trans-ballistic regime |
| [1D Leptonic Transport](leptonic_1d_jet_transport.md) | Finite-age 1D electron advection–diffusion–cooling PDE, synchrotron + KN IC SEDs, and PSF-convolved $\gamma$-ray morphology | H.E.S.S. / Olivera-Nieto (2024) | `astrolab.leptonic_radiation`, `astrolab.transport_1d` | Non-relativistic bulk flow ($\Gamma_{\mathrm{bulk}}\approx 1$), isotropic seeds, no SSC or $\gamma\gamma$ absorption |

### Relativistic Jets & Radiation

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Compact-Jet Synchrotron & Lags](self_absorbed_jet_lag_inversion.md) | Self-absorbed conical-jet speed inversion from multi-band flare lags, equipartition break-scale calibration, and irregular ZDCF timing | Russell, Degenaar et al. (2024) | `astrolab.jet_synchrotron`, `astrolab.time_series_ccf` | Lags constrain only slope $s \propto Z(1/\beta - \cos\theta)$; absolute $\beta$ depends on $C_1$, $\kappa_{\rm geom}$, $k$, $q$, and $\Gamma_{\max}$ |

### Compact Objects & Timing

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Two-Screen Scintillation](two_screen_scintillation_lensing.md) | Two-screen mutual-coherence ceilings, finite-source emission-region size inversion, and RFI-masked spectral ACF fitting | Nimmo, Pleunis et al. (2025) | `astrolab.scintillation`, `astrolab.spectral_acf` | Thin isotropic screens ($g, h \ll D$ for endpoint limit); orthogonal 1D plasma sheets weaken the $g h$ ceiling |
| [GR Pulse Profile Modelling](gr_pulse_profile_disc_occultation.md) | Oblate Schwarzschild ray-bending pulse profiles, equatorial thin-disc geometric occultation masks, and inference bias checks | Mao et al. (2026) | `astrolab.schwarzschild_rays`, `astrolab.pulse_profile` | Single-image Schwarzschild exterior ($\Psi_{\max}<\pi$, no frame dragging), aligned razor-thin opaque disc, edge-on $i\to 90^\circ$ limit |

### Relativistic MHD & Numerics

| Playbook | Problem Solved | Validated By | Toolkit Modules | Key Failure Boundary |
|---|---|---|---|---|
| [Higher-Form Resistive RMHD](resistive_rmhd_higher_form.md) | Causal BDNK resistive relativistic MHD without stiff Ampère solves, Tóth FCT divergence control, and scale-invariant primitive recovery | Lier, Jain, Armas & Porth (2025) | `astrolab.fv_schemes`, `astrolab.rmhd_constitutive`, `astrolab.rmhd_waves` | Explicit $\dot{\mathbf{b}}$ still incurs $\Delta t \propto \tau$ at tiny $\eta$; high-frequency magnetosonic fronts can exceed $c$; breaks in electrovacuum |

## Planned Multi-Paper Merges (Queue Roadmap)

As the [Paper Queue](../scouting/index.md) grows from 6 to 16 papers, new reproductions **merge into existing playbooks** whenever they extend the same physical or numerical family rather than spawning near-duplicate 1:1 method cards (16 papers $\to$ 9 living playbooks):

| Action | Method Playbook | Queued Papers Feeding This Playbook |
|---|---|---|
| **Merge into existing** | [Galactic CR Transport](thin_disk_cr_transport.md) | Cristofari, Blasi & Caprioli (2021) (SNR proton/electron escape); Ohira (2025) (3D finite-region microquasar diffusion halos) |
| **Merge into existing** | [Compact-Jet Synchrotron & Lags](self_absorbed_jet_lag_inversion.md) | Russell et al. (2013 / 2023) (jet spectral-break inversion); Hughes et al. (2026) (Faraday spectropolarimetry & mass loading) |
| **Merge into existing** | [1D Leptonic Transport](leptonic_1d_jet_transport.md) | Gelfand, Slane & Zhang (2009) (dynamical–radiative PWN evolution inside an SNR reverse shock) |
| **New shared family** | Hadronic $pp$ Gamma & Neutrino Emission | Kafexhiu et al. (2014) ($pp \to \gamma$ cross-sections); Kantzas et al. (2023 / 2024) (lepto-hadronic jet composition & mass loading) |
| **New shared family** | High-Energy Catalog Association & Censored Stats | Olivera-Nieto et al. (2026) (censored Kendall $\tau_K$ & Galactic-plane association); Giommi et al. (2020) (IceCube neutrino–blazar counterpart tests) |
| **New shared family** | Intrabinary Shock Emission | Romani & Sanchez (2016) / Roberts et al. (2014) (Canto thin-shell shock & Doppler-boosted spider pulsar light curves) |

## Editorial & Merge Rules

- **Short problem-first titles**: Name playbooks after the reusable physical or computational problem (2–5 words, no `Method:` prefix or paper subtitle). Keep filenames stable to preserve URLs.
- **Many-to-one by default**: When a new reproduction uses or extends an existing framework, add a new regime/subsection and register it in `Source Reproduction(s)` inside the owning playbook rather than creating a parallel 1:1 file.
- **New playbook threshold**: Create a new file from [TEMPLATE.md](TEMPLATE.md) only when a paper introduces a genuinely distinct mathematical or observational family not covered by an existing playbook.
