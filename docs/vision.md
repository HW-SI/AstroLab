# Vision

AstroLab is an **independent, objective research laboratory** designed to continuously scout high-value scientific papers (automatically or manually), reproduce their core results, and distill them into compounding research capital.

## Core Thesis

Reading a paper passively is consumable; reproducing it and extracting its reusable mechanics is compounding. Every paper that enters AstroLab produces **two durable deliverables**:

1. **Executable Toolkit (`astrolab/`)** — fast, clean, general-purpose computational primitives extracted out of reproductions so each subsequent reproduction and future study starts from a stronger base.
2. **Method Knowledge Base (`methods/`)** — structured, battle-tested methodology cards capturing the physical/mathematical idea, explicit equations, assumptions, failure boundaries, and hidden numerical pitfalls that papers often omit.

## Strict Objectivity & Isolation

- **Unbiased Exploration**: AstroLab operates as a clean-room laboratory decoupled from external ongoing projects. Paper selection and component design optimize for scientific merit, methodological elegance, and broad reusability—not the ad-hoc quirks of any single downstream project.
- **Self-Contained**: Everything lives inside `AstroLab/`, including its dedicated conda environment (`.conda/`), paper cache (`.cache/`), toolkit, reproductions, method cards, and records.
- **Pull-Out Export Model**: External research projects never intrude into `AstroLab/`. Only when a new or external study explicitly wants to adopt a proven component or method is it exported cleanly (as a versioned release, copy, or explicit dependency).

## Priorities

1. **Genuine, honest scientific results** — state every approximation, missing parameter, and discrepancy clearly.
2. **Every reproduction on `main` runs cold** — no hidden reliance on precomputed outputs.
3. **Compounding reuse** — both reusable code (`astrolab/`) and reusable scientific methodology (`methods/`).
4. **Clean, minimal engineering** — strict physical checks at boundaries, lean and fast code in numerical cores.
5. **Sustainable throughput** — steady accumulation of high-leverage methods rather than low-signal volume.
