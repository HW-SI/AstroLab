# 0002. MkDocs Material Visual Portal

Date: 2026-12-13. Status: accepted.

## Context

AstroLab accumulates reproductions (with figures, metadata, and verification scripts), reusable `astrolab/` components, distilled methodology cards in `methods/`, and Codex scouting surveys in `scouting/`. Browsing raw directories does not provide a visual overview of reproduced figures, cross-paper component reuse, or searchable methods.

## Decision

Adopt **MkDocs Material** (`mkdocs-material`, `mkdocstrings-python`, `pymdown-extensions`) inside the isolated `.conda/` environment, driven by a repository-reading hook (`scripts/website.py`) and configuration under `docs/site/`.

- Nothing generated is committed to Git (`site/` is gitignored).
- Every merged reproduction, method card, component module, scouting survey, and ADR appears automatically on build/serve.
- Local viewing command: `./.conda/bin/mkdocs serve -f docs/site/mkdocs.yml` (`http://127.0.0.1:8000`).
- Strict build check: `./.conda/bin/mkdocs build --strict -f docs/site/mkdocs.yml`.

## Alternatives

- Hand-written zero-dependency static HTML generator: lighter on dependencies, but higher long-term maintenance cost for Markdown tables, LaTeX math, full-text search, and Python API docstrings.

## Consequences

Adds `mkdocs-material`, `mkdocstrings-python`, and `pymdown-extensions` to `.conda/` and `pyproject.toml` `[project.optional-dependencies].docs`. The same configuration can later publish directly to GitHub Pages with no structural changes.
