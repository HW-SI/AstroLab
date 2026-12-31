# Internal Three-Track Scouting & Capability-Gap Roadmap (Not Published to Public Site)

Internal planning compass shared by the **Weekly arXiv Radar** (`scouting/radar_inbox.md`) and **Batch 6–9 Paper Portfolio Scouting** (`scouting/queue.yaml`).

## 1. Three-Track Portfolio Quota (Target: 6–9 Candidates per Batch)

| Track | Share | Sources | Selection Rule |
|---|---:|---|---|
| **Track A — Frontier** | 1/3 (2–3) | `scouting/radar_inbox.md` (weekly `astro-ph.HE` / `astro-ph.IM` radar) + recent 12–18 mo top journals | Must introduce a **reproducible model, inversion, statistical, or numerical method** (skip pure observational discovery/flux-reporting papers). |
| **Track B — Foundational Classics** | 1/3 (2–3) | High-citation methodological pillars (10–30 yr classics) | Must distill into **high-fan-in `astrolab/` base primitives** with clear analytic or published numerical benchmarks. |
| **Track C — Transferable Methods & Zotero** | 1/3 (2–3) | Half from cross-domain astrophysics/stats (AGN, GRB, clusters, timing, SBI/Bayes), half from local Zotero un-reproduced gems | Balances active research relevance with deliberate expansion outside the Galactic XRB/SNR/Fermi-Bubbles comfort zone. |

## 2. Prioritized Capability Gaps (Current Baseline: 19 Papers · 12 Playbooks · 46 Modules)

| Priority | Gap / Target Capability | Current Coverage | Target Reusable `astrolab/` Primitives |
|---|---|---|---|
| **G1** | **Photohadronic $p\gamma$, $\gamma\gamma$ Absorption & EM Cascades** | Strong $pp$ (`hadronic_pp`, `nuclear_enhancement`), zero $p\gamma$ or $\gamma\gamma$/EBL pair cascades | `photohadronic_pgamma`, `pair_opacity_gg`, `ebl_attenuation`, `em_cascade_1d` |
| **G2** | **Momentum-Space Diffusion & Implicit Fokker–Planck (Stochastic / Reconnection Acceleration)** | Steady/characteristic cooling & spatial diffusion only; no momentum-diffusion PDE | `fokker_planck_cc` (Chang–Cooper conservative implicit solver), `stochastic_acceleration`, `nonlinear_dsa` |
| **G3** | **High-Energy Polarimetry & Polarized Radiative Transfer (IXPE / Multi-Band)** | Radio Faraday RM only (`faraday_spectropolarimetry`); no synchrotron/IC X-ray or relativistic polarization transport | `synchrotron_polarimetry`, `compton_polarimetry`, `relativistic_polarization_swing` |
| **G4** | **Modern Statistical Inference, Forward Instrument Folding & Time-Domain GP** | $\chi^2$, profile likelihood, censored $\tau_K$, WStat; no RMF/ARF forward folding, GP timing, or hierarchical/SBI inference | `instrument_folding`, `gp_time_series`, `hierarchical_bayes`, `sbi_diagnostics` |
| **G5** | **Extragalactic & Trans-Relativistic Systems (GRB Afterglows, Blazar Multi-Zone, Cluster Halos)** | Mostly Galactic sources (XRB, PWN, SNR, Fermi Bubbles, FRB, AMSP) | `relativistic_blast_wave`, `blazar_ssc_ec`, `cluster_cr_reacceleration` |

## 3. Completed Playbook Baseline (12 Living Playbooks)

- **Particle Transport & Escape**: `thin_disk_cr_transport.md`, `leptonic_1d_jet_transport.md`, `galactic_bubble_transport_inversion.md`
- **Relativistic Jets & Radiation**: `self_absorbed_jet_lag_inversion.md`, `relativistic_jet_mass_loading.md`, `hadronic_pp_gamma_emission.md`
- **Compact Objects & Timing**: `two_screen_scintillation_lensing.md`, `gr_pulse_profile_disc_occultation.md`, `intrabinary_shock_emission.md`
- **Relativistic MHD & Numerics**: `resistive_rmhd_higher_form.md`
- **Statistical & Catalog Inference**: `catalog_association_censored_stats.md`
- **Population Inference & Survey Selection**: `galactic_source_population_synthesis.md`
