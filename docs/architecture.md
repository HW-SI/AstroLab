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

## Method Playbooks (`methods/`)

Each validated reproduction distills its generalizable methodology into a **problem-first Method Playbook** in `methods/<topic_slug>.md` using `methods/TEMPLATE.md`, indexed by problem domain in `methods/INDEX.md`.
- **Many-to-one by default**: Related papers merge into one shared living playbook (adding new regimes, approximations, or validation cases) rather than creating 1:1 paper-specific duplicates. Titles stay concise (2–5 words, problem-first) while filenames remain stable for URL compatibility.
- **Clear separation from Paper and Toolkit pages**:
  - **Papers** (`reproductions/<slug>/`): paper-specific figures, paper-vs-reproduction comparisons, `verify.py` ledgers, parameters, and paper-specific caveats.
  - **Methods** (`methods/<slug>.md`): cross-paper equations, physical assumptions, **failure boundaries**, implementation pitfalls, and transferable use cases.
  - **Toolkit** (`astrolab/<module>.py`): ready-to-import Python API reference grouped by domain.

## Portal Information Architecture

The static site (`scripts/website.py` + `docs/site/mkdocs.yml`) exposes five non-overlapping top-level tabs: `Papers` (home gallery + individual paper reproduction pages), `Methods` (problem-first playbooks + merge roadmap), `Toolkit` (domain-grouped `astrolab` API reference), `Queue` (upcoming papers with target method merges + completed surveys), and `About` (vision, architecture, workflow, and lab records).

## Environment & Dependencies

- Everything executes with `./.conda/bin/python`.
- Adding a new package to `.conda/` requires updating `pyproject.toml` and writing a brief Architecture Decision Record in `docs/records/decisions/`.
