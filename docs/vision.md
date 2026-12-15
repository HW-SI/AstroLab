# Vision

AstroLab is an **independent, open-source astrophysics laboratory** that reproduces landmark scientific papers from scratch to distill compounding research capital.

## Core Thesis

Reading a paper passively is consumable; reproducing it independently and extracting its reusable mechanics is compounding. Every validated reproduction in AstroLab produces **two durable public deliverables**:

1. **Executable Toolkit (`astrolab/`)** — fast, clean, unit-tested computational primitives extracted out of paper reproductions so future studies start from a verified, modular base.
2. **Method Playbooks (`methods/`)** — concise, problem-first methodology references capturing physical models, explicit equations, unit conventions, failure boundaries, and hidden numerical pitfalls that papers often omit.

## Scientific Principles

- **Clean-Room Independence**: Every reproduction is implemented independently from published equations and standard scientific libraries (`NumPy`, `SciPy`, `Astropy`, `Matplotlib`), with explicit provenance for any digitized reference curves.
- **Cold Reproducibility**: Every reproduction on `main` executes cleanly from scratch without hidden reliance on precomputed outputs and ships with an independent `verify.py` check suite.
- **Honest Accounting**: Approximations, missing parameters, numerical convergence, and quantitative discrepancies against original paper figures are documented transparently.
- **Compounding Reuse**: Reusable physics and numerical primitives live in `astrolab/` (`pip install`), while related papers consolidate into shared living Method Playbooks rather than fragmented 1:1 notes.
