# Method Knowledge Base Index

A curated, growing library of **verified scientific methods, algorithms, and modeling techniques** distilled from reproduced and surveyed papers.

When starting a new study or solving a technical bottleneck, search this index first to identify proven ideas, applicability bounds, and ready-to-use `astrolab/` primitives.

## Distilled Methods

| Method | Category | Source Paper(s) | Linked `astrolab/` Components | Best Used For | Key Failure Boundary |
|---|---|---|---|---|---|
| [Thin-Disk Diffusive-Halo CR Transport with Weak-Shock Re-Acceleration](thin_disk_cr_transport.md) | `cosmic-rays`, `particle-transport` | Bhadra et al. (2024), `arXiv:2312.06992` | `astrolab.cr_kinematics`, `astrolab.cr_transport`, `astrolab.cr_composition` | Steady axisymmetric Galactic CR spectra & $\langle\ln A\rangle(E)$ from distributed disk sources | No radiative cooling (leptons), no secondary fragmentation network, breaks down in trans-ballistic regime; off-axis $J_0[k(r-r')]$ is UV-divergent |
| [Finite-Age 1D Leptonic Advection–Diffusion–Cooling Transport & Morphology Inversion](leptonic_1d_jet_transport.md) | `relativistic-jets`, `particle-transport`, `radiative-processes` | H.E.S.S. Collaboration (2024), `arXiv:2401.16019` | `astrolab.leptonic_radiation`, `astrolab.transport_1d` | Extended non-thermal jets, PWNe & SNR halos: synchrotron + KN IC SEDs and energy-dependent 1D $\gamma$-ray morphology | Non-relativistic bulk flow ($\Gamma_{\mathrm{bulk}}\approx 1$), isotropic seeds, no SSC or $\gamma\gamma$ absorption, spatially uniform $B$ and seed field per channel |
| [Two-Screen Scintillation Lensing & Finite-Source Decoherence Inversion](two_screen_scintillation_lensing.md) | `compact-objects`, `plasma-physics`, `statistical-inference` | Nimmo, Pleunis et al. (2025), `arXiv:2406.11053` | `astrolab.scintillation` | FRB/pulsar emission-region size bounds, two-screen distance ceilings & exact RFI-masked spectral ACF analysis | Thin isotropic screens ($g, h \ll D$ for endpoint limit), orthogonal 1D plasma sheets weaken $g h$ ceiling, unresolved $m_{\min}\to 1$ extrapolation can exceed $h > D$ |
| [Oblate Schwarzschild Pulse Profile Modelling & Thin-Disc Geometric Occultation](gr_pulse_profile_disc_occultation.md) | `compact-objects`, `accretion-physics`, `statistical-inference`, `numerical-methods` | Mao et al. (2026), `arXiv:2606.14493` | `astrolab.gr_pulse_profile` | AMXP/MSP relativistic pulse profiles, equatorial thin-disc occultation masks & model-misspecification bias checks | Single-image Schwarzschild exterior ($\Psi_{\max}<\pi$, no frame dragging), aligned razor-thin opaque disc, edge-on $i\to 90^\circ$ singular limit |
| [Self-Absorbed Compact-Jet Lag Inversion & Irregular ZDCF Timing](self_absorbed_jet_lag_inversion.md) | `relativistic-jets`, `compact-objects`, `radiative-processes`, `statistical-inference` | Russell, Degenaar et al. (2024), `arXiv:2403.18135` | `astrolab.jet_timing` | Multi-band compact-jet speed inversion (XRB/AGN/TDE), one-zone synchrotron-break scale calibration & irregular ZDCF + Eq. (13) peak likelihood | Lags constrain only slope $s \propto Z(1/\beta - \cos\theta)$; absolute $\beta$ is sensitive to $C_1$, $\kappa_{\rm geom}$, Doppler exponent $k$, opacity $q$, and $\Gamma_{\max}$ |

## Maintenance Rules

- Every completed reproduction must add or update at least one method card in `methods/` (using [TEMPLATE.md](TEMPLATE.md)) and register it in the table above.
- When two papers use variants of the same underlying method, merge or cross-link them into one coherent method card rather than creating near-duplicates.
