# AstroLab

**AstroLab** is a self-contained, objective research laboratory dedicated to discovering high-value scientific papers (automatically or manually), reproducing their core results, and distilling two compounding assets:

1. **A Reusable Computational Toolkit (`astrolab/`)** — clean, tested, general-purpose scientific primitives grown organically from paper reproductions.
2. **A Method Knowledge Base (`methods/`)** — structured, battle-tested methodology cards capturing core ideas, mathematical formulations, assumptions, failure boundaries, and hidden numerical pitfalls.

Everything inside `AstroLab/`—including its dedicated Python environment (`.conda/`), paper cache (`.cache/`), toolkit, reproductions, method cards, and records—is completely isolated from external projects. Components and methods are exported outward only when a future project explicitly pulls them.

## Layout

```text
AstroLab/
├── .conda/                 # Dedicated isolated conda environment (gitignored)
├── .cache/                 # Downloaded arXiv sources, PDFs, scratch runs (gitignored)
├── astrolab/               # Reusable scientific toolkit package
├── reproductions/          # One self-contained folder per reproduced paper
├── methods/                # Distilled methodology cards + searchable INDEX.md
├── scouting/               # Paper discovery queue & Codex survey briefs
├── tests/                  # Unit tests for astrolab/ and lab invariants
├── scripts/                # Metadata/invariant checker & cold test runner
├── docs/                   # Vision, architecture, tri-agent workflow, ADRs, journals
└── .agents/                # Agent skills and durable technical memory
```

## Quick Start

Use the lab's isolated environment directly (no activation needed):

```bash
./.conda/bin/python -m pytest
./.conda/bin/python scripts/check_lab.py
./.conda/bin/python scripts/run_reproductions.py

# Launch the local visual portal (http://127.0.0.1:8000)
./.conda/bin/mkdocs serve -f docs/site/mkdocs.yml
```

## Core Documents

- [AGENTS.md](AGENTS.md) — Rules of conduct and operational guide for AI agents
- [docs/vision.md](docs/vision.md) — Lab mission, objectivity principle, and scope
- [docs/architecture.md](docs/architecture.md) — Layering, component rules, verification, and knowledge base
- [docs/workflow.md](docs/workflow.md) — Tri-agent division of labor (Codex, Antigravity, Claude) and review gates
- [docs/records/README.md](docs/records/README.md) — Architecture decision records (ADRs) and periodic journals
- [reproductions/README.md](reproductions/README.md) — Reproduction structure, scales, and `meta.yaml` schema
- [methods/INDEX.md](methods/INDEX.md) — Index of distilled methods

**Live Portal**: [hw-si.github.io/AstroLab](https://hw-si.github.io/AstroLab/) · Licensed under the [Apache License 2.0](LICENSE).
