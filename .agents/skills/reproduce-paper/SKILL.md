---
name: reproduce-paper
description: Implement a planned paper reproduction in AstroLab, growing reusable components in astrolab/ with unit tests, cold-runnable scripts, paper-styled figures, and independent verification.
---

# Reproduce a Paper (Claude / AGY-Claude Implementer Role)

A reproduction has **two equal deliverables**: the verified scientific reproduction AND the clean, general-purpose primitives left behind in `astrolab/`.

Read `AGENTS.md`, `docs/architecture.md`, `reproductions/README.md`, `.agents/memory/index.md`, and the target `reproductions/<YYYY>_<slug>/plan.md` before writing code.

## Steps

1. **Build or Extend Components First (`astrolab/` & `tests/`)**:
   - Implement planned reusable primitives in `astrolab/` following concept-driven interfaces, explicit physical units/conventions at boundaries, and clean `float64` numerical cores.
   - Add targeted unit tests in `tests/` checking analytic limits, conservation laws, and main-path accuracy (`np.testing.assert_allclose`).
   - If modifying an existing component, update every caller across `astrolab/`, `reproductions/`, and `tests/`.
2. **Write the Reproduction (`reproductions/<YYYY>_<slug>/`)**:
   - `main.py`: thin orchestration over `astrolab/` components with module-level `SCALES`, using `astrolab._io.add_output_argument` and `output_directory`. Never read `outputs/` or external verification/figure benchmark files in `reference/`; if `main.py` consumes published scientific input data staged in `reference/`, declare both a rationale (`cold_run_reference`) and the exact input subset (`cold_run_reference_files`) in `meta.yaml`. Save numerical arrays (`.npz`/`.json`) alongside figures.
   - `figures.py`: reproduce the target figure(s) panel by panel with matching axes, quantities, units, and overall visual readability. Keep simulation logic out of `figures.py`.
   - `verify.py`: independent CPU checks (analytic limits, conservation, convergence, or declared `reference/` comparison) using `astrolab._io` so `--out DIR` works on cold reruns.
   - `meta.yaml`: complete metadata, honest `status` (`reproduced | partial | qualitative`), honest `evidence_level` (`L1–L5`), measured runtimes, `paper_scale` extrapolation, declared `outputs` and `references`.
3. **Run & Verify Locally (Always use `./.conda/bin/python`)**:
   ```bash
   ./.conda/bin/black astrolab reproductions tests scripts
   ./.conda/bin/ruff check astrolab reproductions tests scripts
   ./.conda/bin/python -m pytest
   ./.conda/bin/python scripts/check_lab.py
   ./.conda/bin/python scripts/run_reproductions.py
   ```
   Then run `default` scale (`./.conda/bin/python reproductions/<YYYY>_<slug>/main.py`) and `./.conda/bin/python reproductions/<YYYY>_<slug>/verify.py`.
4. **Address Independent Review**:
   After Codex completes its single-round read-only review, address every numbered finding explicitly (`Fixed`, `Declined`, or `Deferred`), rerun the full check suite above, and record any durable technical pitfalls in `.agents/memory/`.
