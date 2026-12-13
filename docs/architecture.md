# Architecture

## Layering & Dependency Direction

```text
scouting/               Paper discovery queue & Codex survey briefs
    |
    v
reproductions/          One self-contained folder per paper: plan, main, figures, verify, meta
    |         \
    |          +------> methods/      Distilled methodology cards + searchable INDEX.md
    v
astrolab/               Reusable scientific primitives (general interfaces, unit-tested)
    |
    v
Dedicated .conda/       Public APIs only (NumPy, SciPy, Astropy, Matplotlib, ...)
```

- **Strict downward imports**: `reproductions/` imports from `astrolab/` and installed packages. `astrolab/` never imports from `reproductions/`. One reproduction never imports from another. `scripts/check_lab.py` enforces this automatically.
- **Internal modules**: Modules in `astrolab/` prefixed with `_` (e.g., `astrolab._io`) are internal tooling, excluded from public component reuse counts.

## Component Extraction Rules (`astrolab/`)

- **Earn abstraction through reuse**: Extract an operation into `astrolab/` when **at least two reproductions** need it, OR when it is a **small, self-contained general primitive** with a clear concept-driven interface and an independent unit test.
- **No fake modularization**: Moving a paper-specific solver into `astrolab/` solely to shrink `main.py` is forbidden. Single-paper logic stays in `reproductions/<YYYY>_<slug>/main.py` (with `budget_note` in `meta.yaml` if over 400 counted lines).
- **Shape after the concept, not the paper**: Paper constants stay in `reproductions/`; components accept general physical parameters as arguments.
- **Explicit physical boundaries, lean numerical cores**:
  - Public component functions document and check physical units, reference frames, energy/spectral conventions (e.g., kinetic vs. total energy, `dN/dE` vs. `dN/dlnE`), and validity ranges.
  - Inner numerical loops operate on clean `float64` arrays without defensive clutter or silent NaN/negative clipping.
- **No compatibility shims**: `astrolab/` is allowed to evolve freely; any interface change updates all callers and tests in the same commit.

## Reproductions (`reproductions/<YYYY>_<slug>/`)

Allowed tracked files in each reproduction folder:
- `meta.yaml` — single source of truth (paper metadata, target figures, status, scales, `paper_scale` estimate, components, linked method cards, external reference provenance).
- `plan.md` — Antigravity's pre-implementation plan (Computational Unit Inventory, component plan, scales, verification checks).
- `main.py` — computation script with module-level `SCALES` (`test`, `default`, optional `paper`) and identical code path across scales.
- `figures.py` — all plotting, styled closely after the paper's target figures panel by panel.
- `verify.py` — independent verification checks (analytic limits, conservation laws, numerical convergence, or comparison against cited external data); runs on CPU in about a minute.
- `README.md` — optional extended discussion.
- `outputs/` — default-scale figures and compact numerical outputs (`.npz`/`.json`), max 2 MiB per file. Never read by `main.py`.
- `reference/` — optional citable external data (published tables or digitized figure points), each file declared with its `source` in `meta.yaml`, max 2 MiB per file. Read only by `verify.py` and `figures.py`.

## Method Knowledge Base (`methods/`)

Each validated reproduction (and optionally high-value theoretical surveys) distills its generalizable methodology into `methods/<topic_slug>.md` using `methods/TEMPLATE.md`, indexed in `methods/INDEX.md`. A method card explicitly records:
- Core physical/mathematical idea and governing equations
- Explicit assumptions, approximations, and **failure boundaries**
- Hidden numerical/implementation pitfalls discovered during reproduction
- Linked reusable `astrolab/` components and source reproductions
- General domains and problem classes where the method transfers

## Environment & Dependencies

- Everything executes with `./.conda/bin/python`.
- Adding a new package to `.conda/` requires updating `pyproject.toml` and writing a brief Architecture Decision Record in `docs/records/decisions/`.
