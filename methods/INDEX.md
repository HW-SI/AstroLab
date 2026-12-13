# Method Knowledge Base Index

A curated, growing library of **verified scientific methods, algorithms, and modeling techniques** distilled from reproduced and surveyed papers.

When starting a new study or solving a technical bottleneck, search this index first to identify proven ideas, applicability bounds, and ready-to-use `astrolab/` primitives.

## Distilled Methods

| Method | Category | Source Paper(s) | Linked `astrolab/` Components | Best Used For | Key Failure Boundary |
|---|---|---|---|---|---|
| [Thin-Disk Diffusive-Halo CR Transport with Weak-Shock Re-Acceleration](thin_disk_cr_transport.md) | `cosmic-rays`, `particle-transport` | Bhadra et al. (2024), `arXiv:2312.06992` | `astrolab.cr_kinematics`, `astrolab.cr_transport`, `astrolab.cr_composition` | Steady axisymmetric Galactic CR spectra & $\langle\ln A\rangle(E)$ from distributed disk sources | No radiative cooling (leptons), no secondary fragmentation network, breaks down in trans-ballistic regime; off-axis $J_0[k(r-r')]$ is UV-divergent |

## Maintenance Rules

- Every completed reproduction must add or update at least one method card in `methods/` (using [TEMPLATE.md](TEMPLATE.md)) and register it in the table above.
- When two papers use variants of the same underlying method, merge or cross-link them into one coherent method card rather than creating near-duplicates.
