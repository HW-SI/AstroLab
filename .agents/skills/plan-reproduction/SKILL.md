---
name: plan-reproduction
description: Convert a Codex paper survey into a concrete, component-driven reproduction plan with Computational Unit Inventory, scales, and independent verification checks.
---

# Plan a Reproduction (Antigravity Role)

Your job is to bridge Codex's deep paper survey and Claude's implementation by producing an unambiguous, zero-guesswork blueprint in `reproductions/<YYYY>_<slug>/plan.md`.

Read `AGENTS.md`, `docs/architecture.md`, `reproductions/README.md`, `methods/INDEX.md`, and `.agents/memory/index.md` first.

## Steps

1. **Read the Survey & Inspect Existing Assets**:
   - Read `scouting/surveys/<YYYY>_<slug>.md`.
   - Inspect every existing module in `astrolab/` and check `methods/INDEX.md` for overlapping concepts.
   - Inspect public exports (`dir()`) of relevant installed libraries in `./.conda/bin/python` (e.g., `scipy.integrate`, `astropy.constants`, `astropy.units`, etc.) so nothing already available upstream is reinvented.
2. **Build the Computational Unit Inventory**:
   Break the paper's computation down to fine-grained units (including short observables/diagnostics) and classify each:
   - `Reuse`: existing `astrolab/` component or upstream public API.
   - `Extend`: generalize an existing `astrolab/` component (list callers to update).
   - `New component`: belongs in `astrolab/` (justify via >=2 papers OR small standalone general primitive with independent test; specify exact function signature, units, and conventions).
   - `Paper-specific`: stays in `reproductions/<YYYY>_<slug>/main.py`.
   Include an estimated cost column at the paper's full scale for every unit.
3. **Define Scales (`test`, `default`, optional `paper`)**:
   - Ensure `test` runs cold on CPU in <= ~60 s and exercises the full pipeline.
   - Ensure `default` reproduces the core physics and target figures cleanly.
   - Ensure the algorithm itself scales to the paper's parameters (no toy-only methods that explode at paper scale).
4. **Design Independent Verification (`verify.py`)**:
   Specify concrete checks targeting Evidence Level L3–L4 (analytic limits, conservation laws, convergence under resolution refinement, unit/frame round-trips, or comparison against cited external data in `reference/`).
5. **Define Target Method Card**:
   State which file in `methods/<slug>.md` will be created or updated after the reproduction passes Codex's independent review.
6. **Write `reproductions/<YYYY>_<slug>/plan.md` & Handoff Brief**:
   Write a crisp English implementation brief for Claude (`claude-bridge`, or AGY built-in Claude fallback) specifying exact allowed files, protected files, interfaces, and the full acceptance command suite.
