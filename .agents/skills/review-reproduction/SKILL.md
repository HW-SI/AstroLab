---
name: review-reproduction
description: Independent one-round read-only review of an AstroLab reproduction and its astrolab/ components in a fresh session separate from the implementer.
---

# Independent One-Round Review (Codex Role)

You review one reproduction once, in a **fresh read-only session** that does not share the implementer's context. Judge from the code, the paper, the outputs, and the lab rules—not from the author's claims.

Read `AGENTS.md`, `docs/architecture.md`, `reproductions/README.md`, and the reproduction's `plan.md`, `meta.yaml`, `main.py`, `figures.py`, `verify.py`, plus all touched `astrolab/` and `tests/` files.

## What to Check (In Order of Weight)

1. **Physical & Mathematical Correctness**: wrong signs, prefactors, normalizations, units, reference frames, kinetic vs. total energy mixups, `dN/dE` vs. `dN/dlnE`, estimator bias, or silent invalid-value clipping.
2. **Verification Integrity**: check `verify.py` for circular reasoning (re-calling the exact function under test instead of an independent limit, conservation law, or alternative solver) and verify cold-run independence (no hidden reads of `outputs/` or undeclared `reference/`).
3. **Numerical Convergence & Paper-Scale Feasibility**: does the method converge under resolution/step refinement, and does `paper_scale` honestly measure and extrapolate cost to the paper's full parameters?
4. **Honesty of Status & Evidence Level**: are all simplifications, chosen missing parameters, and discrepancies with the paper explicitly stated? Is `status` / `evidence_level` supported by actual evidence?
5. **Figure Fidelity**: compare `outputs/` figures against the paper's target panels (labels, order, quantities, axes, readability).
6. **Component Boundaries & Reuse**: reusable logic left in `main.py`, single-paper solvers pushed prematurely into `astrolab/`, missed existing `astrolab/` or upstream APIs, or broken callers.
7. **Over-Engineering**: defensive clutter in hot loops, speculative registries/abstractions, or corner-case bloat that does not serve real physics.

Do not report formatting issues already checked by `black`/`ruff` or stylistic preferences.

## Output Format

Provide:
- One-sentence overall verdict
- Numbered findings ordered by severity: `1. **<title>** (path:line): what is wrong, why it matters, and the concrete fix.`
- If nothing needs changing, state so cleanly in one sentence.
