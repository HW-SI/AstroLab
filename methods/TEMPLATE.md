# <Short Problem-First Title (2–5 Words)>

- **Domain**: `Particle Transport & Escape` | `Relativistic Jets & Radiation` | `Compact Objects & Timing` | `Relativistic MHD & Numerics` | `<New Domain>`
- **Tags**: `<tag-1>`, `<tag-2>`
- **Source Reproduction(s)**: `reproductions/<YYYY>_<slug>/`
- **Primary Reference(s)**: `<Author (Year), Journal (arXiv:XXXX.XXXXX)>`
- **Linked Toolkit Components**: `astrolab.<module>` (or `none yet — single-paper solver`)
- **Verification Level**: `L2` / `L3` / `L4` / `L5`
- **Planned Extensions (Queue Merges)**: *(optional — list queued papers expected to merge into this playbook)*

## 1. Core Idea (What Problem It Solves)

In 2–4 sentences: what scientific or computational problem does this method solve, and what is the central insight that makes it better, faster, or cleaner than standard alternatives? Keep this section **problem-focused rather than paper-specific** so future related papers can merge into the same playbook.

## 2. Mathematical & Physical Formulation

Write the governing equations, key definitions, and explicit unit/frame conventions (e.g., CGS vs. SI, kinetic vs. total energy, `dN/dE` vs. `dN/dlnE`). When multiple papers extend the method, organize variants as clear subsections (e.g., steady vs. time-dependent, thin-disk vs. 3D halo).

## 3. Assumptions & Failure Boundaries

Be ruthlessly explicit about **when this method works and when it breaks**:
- Physical regime where it holds:
- Asymptotic / analytic limits verified in `verify.py`:
- Regimes where it breaks down or becomes biased:

## 4. Implementation Pitfalls & Paper Omissions

Record every non-obvious numerical trick, stability condition, normalization subtlety, or parameter omitted in the source paper(s) that was uncovered during reproduction.

## 5. Transferable Use Cases (Where Else This Applies)

List general classes of future research problems where this method or its `astrolab/` primitives can be plugged in directly.

## 6. Minimal Usage Example

```python
# Minimal runnable snippet calling astrolab.<module>
```
