# Reproductions

Each folder under `reproductions/<YYYY>_<slug>/` reproduces one or more key figures, tables, or algorithms from a paper using `astrolab/` components. Everything reusable belongs in `astrolab/`; everything paper-specific stays here.

## Folder Layout

```text
reproductions/
├── README.md
├── taxonomy.yaml
└── <YYYY>_<slug>/
    ├── meta.yaml       # Single source of truth for metadata, scales, status, and provenance
    ├── main.py         # Runs simulation/computation; --scale {test,default,paper}
    ├── figures.py      # Plotting styled after the paper's target figures
    ├── verify.py       # Independent physical/analytic/convergence checks (CPU, ~1 min)
    ├── README.md       # Optional extended notes
    ├── outputs/        # Figures & compact data (.npz/.json) at default scale (<= 2 MiB/file)
    └── reference/      # Optional citable external data declared in meta.yaml (<= 2 MiB/file)
```

## Scales

`main.py` defines a module-level `SCALES` dictionary and runs the exact same code path at every scale:
- `test`: completes cold in <= ~60 s on CPU; exercises the full pipeline (used by `scripts/run_reproductions.py`).
- `default`: produces the stored figures and numerical arrays in `outputs/`.
- `paper` (optional): full paper parameters when heavier than `default`.

Use `astrolab._io.add_output_argument` and `astrolab._io.output_directory` so non-default scales never overwrite `outputs/`.

## `meta.yaml` Schema

```yaml
title: "Paper Title in Title Case"
arxiv_id: "2501.01234"
journal: "ApJ ..."                      # optional
url: "https://arxiv.org/abs/2501.01234"
year: 2025
authors:
  - "First Author"
tags:                                   # keys from taxonomy.yaml
  - "radiative-processes"
  - "numerical-methods"
components:                             # public astrolab.* modules imported by main.py
  - "astrolab.example"
methods:                                # distilled method cards in methods/
  - "methods/example_method.md"
status: "reproduced"                    # reproduced | partial | qualitative
evidence_level: "L3"                    # L1 | L2 | L3 | L4 | L5
scales:
  test: {device: cpu, runtime: "15 s"}
  default: {device: cpu, runtime: "3 min"}
summary: "One sentence describing what is reproduced and why the method matters."
setup: >-
  Model, numerical/analytical method, and computed quantities.
description: >-
  Target panels, simplifications, missing parameters chosen, and any discrepancies.
paper_scale: >-
  Paper's full parameters and measured/extrapolated compute & memory feasibility.
outputs:
  - target: "Figure 2(a,b)"
    path: outputs/fig2.png
# caveats:                                # optional brief notes on paper gaps, typos, or tensions (use LaTeX $...$)
#   - "Brief caveat with proper LaTeX math."
# references:
#   - {path: reference/fig2_points.csv, source: "Digitized from Fig. 2 of arXiv:2501.01234v2"}
# cold_run_reference: "Reason main.py needs declared published scientific inputs."
# cold_run_reference_files:               # required whenever cold_run_reference is set (isolates benchmarks)
#   - "reference/published_catalog.npz"
# budget_note: "Required if counted lines in main.py exceed 400."
```

**Formatting rule for portal text**: Use proper LaTeX (`$...$` and `$$...$$`) in all `meta.yaml` Markdown fields (`summary`, `setup`, `description`, `paper_scale`, `caveats`) and `methods/*.md`. Never write bare HTML-like angle brackets (e.g., `<L_w>`, `<ln A>`) or bare ASCII math (`kpc^-2`, `Q_i(p)`) outside code spans or LaTeX delimiters (`scripts/check_lab.py` enforces this).

## Evidence Levels

- **L1 (Execution)**: Cold run finishes cleanly without errors.
- **L2 (Implementation Agreement)**: Matches paper curves/tables or independent formula implementation.
- **L3 (Numerical Convergence)**: Stable under grid/timestep/sample refinement.
- **L4 (Physical Admissibility)**: Passes conservation laws, analytic limits, unit/frame checks, and validity domain bounds.
- **L5 (Statistical Inference)**: Full forward response / uncertainty / posterior diagnostics (when applicable).
