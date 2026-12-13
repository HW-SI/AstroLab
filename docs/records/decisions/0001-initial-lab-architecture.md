# 0001. Initial Self-Contained AstroLab Architecture

Date: 2026-12-13. Status: accepted.

## Context

We are establishing AstroLab as an independent, objective research laboratory dedicated to scouting and reproducing high-value scientific papers and distilling their methods into reusable computational primitives (`astrolab/`) and methodology knowledge cards (`methods/`).

## Decision

1. **Full self-containment**: Keep the dedicated conda environment (`.conda/`), paper cache (`.cache/`), toolkit (`astrolab/`), reproductions (`reproductions/`), method cards (`methods/`), scouting queue (`scouting/`), and verification scripts inside the single `AstroLab/` root directory.
2. **Base environment**: Start with a minimal Python 3.12 stack from `conda-forge` (`numpy`, `scipy`, `matplotlib`, `astropy`, `pyyaml`, `pytest`, `black`, `ruff`, `pip`). Add specialized dependencies only when a paper reproduction justifies them, with a new ADR.
3. **Dual compounding layer**: Pair executable components (`astrolab/`) with structured methodology playbooks (`methods/`) so future research can leverage both verified code and verified scientific ideas/failure boundaries.
4. **Tri-agent separation**: Codex owns paper scouting/survey, independent one-round read-only review, and periodic Gardener audits; Antigravity owns reproduction planning, Computational Unit Inventory, and method distillation; Claude (or AGY's built-in Claude fallback) owns implementation and toolkit engineering.

## Alternatives

- Sharing an existing global/external conda environment: rejected to keep AstroLab strictly isolated and reproducible on its own.
- Installing heavy specialized packages (e.g., JAX, PyTorch, emcee, numba) upfront: rejected to keep the base environment lean and let dependencies grow strictly from real reproduction needs.

## Consequences

Every reproduction starts from a reproducible, isolated environment with automated cold-run verification (`scripts/run_reproductions.py`) and structural checks (`scripts/check_lab.py`).
