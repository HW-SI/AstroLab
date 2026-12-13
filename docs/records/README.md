# Lab Records

AstroLab maintains lightweight, permanent records so the reasoning behind every architectural choice and periodic audit remains transparent over time.

## Structure

```text
docs/records/
├── README.md
├── decisions/      NNNN-short-title.md   Architecture Decision Records (ADRs)
└── journal/        YYYY-Www.md           Periodic Gardener & progress summaries
```

## When to Write a Decision Record

Write a numbered record in `decisions/NNNN-short-title.md` whenever a choice has lasting impact:
- Adding a new package dependency to `.conda/` and `pyproject.toml`
- Establishing a shared physical/numerical convention across `astrolab/`
- Restructuring `astrolab/` or `methods/`
- Changing a workflow or verification rule

Include: **Context**, **Decision**, **Alternatives**, and **Consequences**. Never delete superseded records—mark them as superseded with a link to the replacement.
