# Tri-Agent Research Workflow

AstroLab runs on a clear separation of responsibilities across three specialized AI agents and the human researcher.

## Role Allocation

| Role | Agent | Responsibilities | Hard Boundaries |
|---|---|---|---|
| **Research Director** | **Human** | Sets broad curiosity areas or drops manual papers; approves major scope changes and external exports. | Final authority on scientific priorities and exports. |
| **Scout, Reviewer & Gardener** | **Codex** (`gpt-6.3-astra`, `high` / `max`) | 1. **Scout & Survey**: Autonomous/manual paper discovery, reading arXiv LaTeX/PDFs, analyzing equations & reuse potential.<br>2. **Independent Review**: Separate read-only session (1 round) verifying physics, units, scale, convergence, and figure fidelity.<br>3. **Gardener**: Periodic whole-lab audit proposing ≤3 consolidation/convention issues. | Review and Gardener runs are strictly `read-only` in fresh, isolated contexts; Gardener never implements its own proposals. |
| **Planner & Knowledge Synthesizer** | **Antigravity** (`Gemini 4 Neon High`) | 1. **Reproduction Planning**: Runs Computational Unit Inventory against `astrolab/`, `methods/`, and upstream APIs; writes `plan.md` with target panels, component design, scales, and verification checks.<br>2. **Method Distillation**: Extracts validated methodology cards into `methods/` and updates `methods/INDEX.md`.<br>3. **Coordination**: Manages handoffs and external exports. | Never alters physical assumptions silently; verifies diffs and tests before accepting completion. |
| **Implementer & Toolkit Engineer** | **Claude** (Primary: `claude-bridge` `claude-opus-5-5`; Fallback: **AGY built-in Claude model** when Claude Code is quota-limited) | Implements `astrolab/` components + unit tests, writes `main.py`, `figures.py`, `verify.py`, `meta.yaml`, runs cold tests & `default` scale, and addresses review findings. | Exclusive writer on active target files during implementation; never weakens tolerances or skips verification checks; fallback model obeys the exact same `AGENTS.md` and acceptance criteria. |

## End-to-End Paper Pipeline

```text
1. SCOUT & SURVEY (Codex)
   Autonomous arXiv scan or manual paper drop -> survey brief in scouting/
        |
2. REPRODUCTION PLAN (Antigravity)
   Search astrolab/ + methods/ + upstream dir() -> Computational Unit Inventory
   -> Write reproductions/<YYYY>_<slug>/plan.md (panels, components, scales, verify checks)
        |
3. IMPLEMENT & EXTRACT (Claude / AGY-Claude fallback)
   Build/extend astrolab/ + tests/ -> write main.py, figures.py, verify.py, meta.yaml
   -> Run black, ruff, pytest, check_lab.py, cold run_reproductions.py, and default scale
        |
4. INDEPENDENT REVIEW (Codex, fresh read-only session, 1 round)
   Audit physics, units, paper-scale feasibility, convergence, figure match, boundaries
   -> Numbered findings; Claude responds Fixed / Declined / Deferred and re-verifies
        |
5. DISTILL OR MERGE METHOD PLAYBOOK (Antigravity)
   Merge into an existing methods/<family>.md playbook when extending a covered family,
   or create a concise (2–5 word) problem-first playbook only for a genuinely new family
   -> Update methods/INDEX.md & scouting/queue.yaml -> Commit clean green state on main
```

## Review & Anti-Drift Rules

- **Independence = isolated context**: Codex reviews in a fresh read-only session that does not share the implementation conversation.
- **Strictly one review round**: Repeated review loops rarely converge. After the single round, the implementer resolves each numbered finding explicitly (`Fixed`, `Declined`, or `Deferred`). Declining corner-case over-engineering is expected.
- **Orthogonal toolkit & figure comparison gate**: Every paper plan and review must explicitly verify (a) reusable algorithms are decomposed into orthogonal `astrolab/` modules rather than bundled into a single paper-specific file or trapped in `main.py`, (b) figures overlay or annotate explicit paper targets alongside `"This work"`, and (c) portal prose/tables/equations are scannable and human-readable.
- **Periodic Gardener cadence**: Every 5–8 completed reproductions (or monthly), Codex performs one read-only whole-lab audit of `astrolab/`, `tests/`, and `methods/`, surfacing at most 3 high-payoff consolidation or convention-alignment tasks.
