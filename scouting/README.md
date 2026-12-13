# Paper Scouting & Survey Queue

This directory holds candidate papers discovered autonomously by **Codex** or dropped manually by the researcher.

## Layout

```text
scouting/
├── README.md
├── queue.yaml                  # Master tracking list of candidates (proposed | planned | active | completed | archived)
└── surveys/
    └── <YYYY>_<slug>.md        # Deep Codex survey card for a candidate paper
```

## Selection Criteria for Strong Candidates

A paper is a high-value AstroLab candidate when it has:
1. **A transferable method, model, or numerical/statistical technique** that can generalize beyond one specific object or dataset.
2. **A concrete, verifiable computational target** (key figures, tables, scaling laws, or algorithms reproducible on local compute at full or well-connected reduced scale).
3. **High toolkit leverage**: it either exercises and stress-tests existing `astrolab/` primitives or introduces a genuinely useful new primitive.
4. **Sufficient specification** (or clearly identifiable missing parameters that can be stated honestly).
