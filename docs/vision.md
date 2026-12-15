# About AstroLab

**AstroLab** is an independent, open-source astrophysics laboratory that reproduces landmark papers from scratch to distill verified figures, reusable Python primitives ([`astrolab`](../toolkit/index.md)), and cross-paper [Method Playbooks](../methods/index.md). Every reproduction runs cold from standard scientific libraries (`NumPy`, `SciPy`, `Astropy`, `Matplotlib`) and ships under the Apache License 2.0.

## Motivation

Reading a scientific paper passively is consumable; independently reproducing its core results and extracting its underlying mechanics is **compounding**:

- **Equations alone are rarely turnkey.** Crucial unit conventions, normalization factors, numerical stability tricks, and boundary conditions are often spread across appendices or left implicit in original papers.
- **Single-paper scripts do not scale.** Re-implementing standard radiative kernels, transport solvers, ray-bending integrators, or timing estimators from scratch for every new project wastes effort and invites silent bugs.
- **Methods deserve honest boundaries.** Knowing *where* a physical approximation breaks down is just as valuable as knowing where it succeeds.

AstroLab turns each reproduced paper into durable research infrastructure—so every subsequent study starts from a stronger, independently verified foundation.

## Core Workflow

Every paper added to AstroLab passes through a four-stage scientific pipeline designed for rigor, honesty, and reuse:

<div class="al-workflow-steps">
  <div class="al-wf-step">
    <div class="al-wf-num">01</div>
    <div class="al-wf-title">Audit &amp; Scoping</div>
    <p>Verify governing equations, units, reference frames, and missing parameters directly from the paper, and separate general physical algorithms from paper-specific setup.</p>
  </div>
  <div class="al-wf-step">
    <div class="al-wf-num">02</div>
    <div class="al-wf-title">Clean-Room Build &amp; Extraction</div>
    <p>Implement general primitives in unit-tested <code>astrolab/</code> modules and write self-contained reproduction scripts (<code>main.py</code>, <code>figures.py</code>) that run cold across <code>test</code>, <code>default</code>, and <code>paper</code> scales.</p>
  </div>
  <div class="al-wf-step">
    <div class="al-wf-num">03</div>
    <div class="al-wf-title">Independent Verification (L1–L5)</div>
    <p>Run <code>verify.py</code> against analytic limits, conservation laws, grid/time convergence, and digitized paper curves, documenting every approximation and discrepancy transparently.</p>
  </div>
  <div class="al-wf-step">
    <div class="al-wf-num">04</div>
    <div class="al-wf-title">Method Consolidation</div>
    <p>Distill transferable equations, failure boundaries, and numerical pitfalls into problem-first <strong>Method Playbooks</strong>, merging related papers into shared living playbooks over time.</p>
  </div>
</div>

## How the Site Is Organized

| Section | Purpose | Best Entry Point When You Want To… |
|---|---|---|
| [**Papers**](../index.md) | Paper-specific figures, paper-vs-code comparisons, `verify.py` check ledgers, caveats, and runnable commands | Inspect how closely a published paper was reproduced and run its code locally |
| [**Methods**](../methods/index.md) | Problem-first, cross-paper methodology playbooks grouped by physics/numerical domain | Learn an algorithm's governing equations, validity limits, and implementation pitfalls |
| [**Toolkit**](../toolkit/index.md) | Domain-grouped API reference for the installable `astrolab` Python package | `pip install` and import verified scientific functions directly in your own code |

## Scientific Principles

- **Clean-Room Independence**: Every solver is implemented independently from published equations and standard open-source libraries, with explicit provenance for any digitized reference curves.
- **Cold Reproducibility**: Every reproduction on `main` runs from scratch without hidden reliance on precomputed outputs and is checked continuously by automated tests.
- **Honest Accounting**: Missing parameters, numerical trade-offs, and quantitative differences relative to original figures are reported openly rather than hidden.
- **Further Reading**: See [Architecture](architecture.md) for package layering and import rules, and [Reproduction Standards](reproductions.md) for folder layout, scale conventions, and `L1–L5` evidence definitions.
