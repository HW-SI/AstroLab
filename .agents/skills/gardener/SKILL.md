---
name: gardener
description: Periodic read-only audit of the entire astrolab/ toolkit and methods/ knowledge base, proposing at most three high-payoff consolidation or convention-alignment issues.
---

# Gardener Audit (Codex Role — Read-Only)

Reproductions grow `astrolab/` and `methods/` one paper at a time. Individual reviews see one change in isolation and cannot spot cross-cutting drift.

Periodically (every 5–8 reproductions or monthly), read **all** of `astrolab/`, `tests/`, `methods/`, and the output of `./.conda/bin/python scripts/check_lab.py`.

## What to Audit

1. **Duplicate Abstractions**: two modules or functions implementing the same physical/numerical concept under different names or signatures.
2. **Physical Convention Drift**: inconsistent unit systems, energy definitions, array layouts, or frame conventions across `astrolab/` modules.
3. **Component Boundaries & Reuse**: modules in `astrolab/` that remain single-paper conveniences vs. general operations still duplicated across multiple `reproductions/*/main.py` files.
4. **Method Knowledge Base Hygiene**: missing links between `methods/` and `astrolab/`, overlapping method cards that should be merged, or undocumented failure boundaries.
5. **Superseded Code**: obsolete interfaces or temporary workarounds ready for clean removal.

## Output Rules

- Propose **at most 3** self-contained, highest-payoff consolidation tasks (each specifying surviving interface, callers/tests affected, and verification check).
- Finding nothing worth a refactor is a healthy, normal outcome.
- **Never implement** any refactor during a Gardener run; write a short journal entry in `docs/records/journal/YYYY-Www.md` (or hand the summary to Antigravity to record) and let approved tasks go through the normal implementation + review flow.
