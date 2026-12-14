"""MkDocs hook that generates the AstroLab portal dynamically from repository files."""

from __future__ import annotations

import csv
import html
import json
import pathlib
import posixpath
import re

import yaml
from mkdocs.structure.files import File

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPRO_DIR = ROOT / "reproductions"
METHODS_DIR = ROOT / "methods"
ASTROLAB_DIR = ROOT / "astrolab"
SCOUTING_DIR = ROOT / "scouting"
DOCS_DIR = ROOT / "docs"
IMAGES = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"}
DOWNLOADABLE = IMAGES | {".json", ".npz", ".csv"}
MD_LINK = re.compile(r"(\]\()([^)\s]+)(\))")
INLINE_TEX_STRIP = re.compile(r"\$+([^$]+)\$+")

ABOUT_DOCS = [
    ("Vision", "docs/vision.md", "about/vision.md"),
    ("Architecture", "docs/architecture.md", "about/architecture.md"),
    ("Tri-Agent Workflow", "docs/workflow.md", "about/workflow.md"),
    ("Reproduction Format", "reproductions/README.md", "about/reproductions.md"),
    ("Agent Guide", "AGENTS.md", "about/agents.md"),
]


def _public_components() -> list[str]:
    comps: list[str] = []
    for py_file in sorted(ASTROLAB_DIR.glob("*.py")):
        if py_file.stem != "__init__" and not py_file.stem.startswith("_"):
            comps.append(f"astrolab.{py_file.stem}")
    return comps


def _load_reproductions() -> list[dict]:
    items: list[dict] = []
    if not REPRO_DIR.exists():
        return items
    for folder in sorted(REPRO_DIR.iterdir(), reverse=True):
        meta_path = folder / "meta.yaml"
        if folder.is_dir() and meta_path.exists():
            meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
            meta["_slug"] = folder.name
            meta["_dir"] = folder
            items.append(meta)
    return items


def _load_methods() -> list[pathlib.Path]:
    if not METHODS_DIR.exists():
        return []
    return sorted(p for p in METHODS_DIR.glob("*.md") if p.name not in {"INDEX.md", "TEMPLATE.md"})


def _load_scouting() -> tuple[list[dict], list[pathlib.Path]]:
    queue_path = SCOUTING_DIR / "queue.yaml"
    candidates: list[dict] = []
    if queue_path.exists():
        data = yaml.safe_load(queue_path.read_text(encoding="utf-8")) or {}
        candidates = data.get("candidates", []) or []
    surveys_dir = SCOUTING_DIR / "surveys"
    surveys = sorted(surveys_dir.glob("*.md")) if surveys_dir.exists() else []
    return candidates, surveys


def _first_title(md_path: pathlib.Path, fallback: str) -> str:
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _generated_file(path: str, content: str, config) -> File:
    return File.generated(config, path, content=content)


def _relink(text: str, source_repo_path: str, site_page: str, mapping: dict[str, str]) -> str:
    """Rewrite repo-relative Markdown links to their generated site pages."""

    def repl(match: re.Match[str]) -> str:
        target = match.group(2)
        if re.match(r"^[a-z]+:|^#|^/", target):
            return match.group(0)
        path_part, sep, anchor = target.partition("#")
        repo_target = posixpath.normpath(
            posixpath.join(posixpath.dirname(source_repo_path), path_part)
        )
        if repo_target in mapping:
            dest = mapping[repo_target]
        elif repo_target.startswith("astrolab/") and repo_target.endswith(".py"):
            dest = "toolkit/index.md"
        else:
            return match.group(0)
        if dest.startswith(("http://", "https://")):
            return f"{match.group(1)}{dest}{sep}{anchor}{match.group(3)}"
        rel = posixpath.relpath(dest, posixpath.dirname(site_page) or ".")
        return f"{match.group(1)}{rel}{sep}{anchor}{match.group(3)}"

    return MD_LINK.sub(repl, text)


def _plain_for_search(text: str) -> str:
    return INLINE_TEX_STRIP.sub(r"\1", text).replace("\\", "")


def _short_journal(journal: str) -> str:
    """Extract a clean journal name (without volume/issue/year) for compact gallery cards."""
    cleaned = re.sub(r"\s*\(\d{4}(?:/\d{4})?\)\s*$", "", journal.strip())
    # Strip trailing volume/issue/page numbers like "627(8005), 763-766" or "112, 083059".
    cleaned = re.sub(r"\s+\d+.*$", "", cleaned).strip(" ,;·")
    return cleaned or journal.strip()


def _short_authors(authors: list[str]) -> str:
    """Format an author list compactly for gallery cards (e.g., 'Bhadra et al.')."""
    if not authors:
        return ""
    first = authors[0].strip()
    if "Collaboration" in first:
        collab = (
            first.split("(")[0].replace("Collaboration", "").strip() or first.split("(")[0].strip()
        )
        if len(authors) > 1 and "(lead)" in authors[1]:
            lead_last = authors[1].replace("(lead)", "").strip().split()[-1]
            return f"{collab} / {lead_last}"
        return first.split("(")[0].strip()
    clean_names = [a.strip() for a in authors if not a.strip().lower().startswith("et al")]
    last_names = [n.split()[-1] for n in clean_names if n]
    if not last_names:
        return first
    has_et_al = any(a.strip().lower().startswith("et al") for a in authors)
    if len(last_names) == 1 and not has_et_al:
        return last_names[0]
    if len(last_names) == 2 and not has_et_al:
        return f"{last_names[0]} & {last_names[1]}"
    return f"{last_names[0]} et al."


def _format_card_citation(r: dict) -> str:
    """Build compact human-friendly citation for gallery cards: 'Author (Year) · Journal'."""
    if r.get("card_citation"):
        return str(r["card_citation"]).strip()
    authors_str = _short_authors(r.get("authors", []))
    year = str(r.get("year", "")).strip()
    journal_str = _short_journal(str(r.get("journal", "")))
    head = f"{authors_str} ({year})" if authors_str and year else (authors_str or year)
    parts = [p for p in (head, journal_str) if p]
    return " · ".join(parts)


def _facet_row(label: str, group: str, values: list[tuple[str, str]]) -> str:
    if not values:
        return ""
    pills = [
        f'<button class="al-pill active" data-facet-group="{group}" '
        'data-filter-value="all">All</button>'
    ]
    for value, display in values:
        pills.append(
            f'<button class="al-pill" data-facet-group="{group}" '
            f'data-filter-value="{html.escape(value)}">{html.escape(display)}</button>'
        )
    return (
        '<div class="al-facet-row">'
        f'<span class="al-facet-label">{html.escape(label)}</span>'
        f'{"".join(pills)}'
        "</div>"
    )


def _render_home(
    repros: list[dict],
    methods: list[pathlib.Path],
    components: list[str],
    candidates: list[dict],
) -> str:
    all_statuses = sorted({r.get("status", "") for r in repros if r.get("status")})
    all_evidence = sorted({r.get("evidence_level", "") for r in repros if r.get("evidence_level")})
    all_tags = sorted({t for r in repros for t in r.get("tags", [])})
    all_comps = sorted({c for r in repros for c in r.get("components", [])})

    facet_rows = [
        _facet_row("Status", "status", [(f"status:{s}", s.title()) for s in all_statuses]),
        _facet_row("Evidence", "evidence", [(f"evidence:{e}", e) for e in all_evidence]),
        _facet_row("Topic", "tag", [(f"tag:{t}", t) for t in all_tags]),
        _facet_row(
            "Toolkit",
            "comp",
            [(f"comp:{c}", c.removeprefix("astrolab.")) for c in all_comps],
        ),
    ]
    facet_html = "\n  ".join(row for row in facet_rows if row)

    cards: list[str] = []
    for r in repros:
        slug = r["_slug"]
        title = html.escape(r.get("title", slug))
        summary_raw = r.get("summary", "")
        status = r.get("status", "partial")
        evidence = r.get("evidence_level", "L1")
        year = r.get("year", "")
        arxiv = r.get("arxiv_id", "")
        journal = r.get("journal", "")
        authors = r.get("authors", [])
        tags = r.get("tags", [])
        comps = r.get("components", [])
        m_cards = r.get("methods", [])

        thumb_html = ""
        for out in r.get("outputs", []):
            p = out.get("path", "")
            if pathlib.Path(p).suffix.lower() in IMAGES:
                thumb_html = (
                    f'<img class="al-card-thumb" src="reproductions/{slug}/{p}" '
                    f'alt="{title}" loading="lazy">'
                )
                break

        facets = [f"status:{status}", f"evidence:{evidence}"]
        facets.extend(f"tag:{t}" for t in tags)
        facets.extend(f"comp:{c}" for c in comps)
        search_blob = _plain_for_search(
            " ".join(
                [
                    slug,
                    r.get("title", ""),
                    summary_raw,
                    str(year),
                    str(journal),
                    str(arxiv),
                    *authors,
                    *tags,
                    *comps,
                ]
            )
        )

        badge_cls = f"al-badge al-badge-{html.escape(status)}"
        badges = [
            f'<span class="{badge_cls}">{html.escape(status)}</span>',
            f'<span class="al-badge al-badge-evidence">{html.escape(evidence)}</span>',
        ]
        for t in tags[:3]:
            badges.append(f'<span class="al-badge">{html.escape(t)}</span>')

        card_cit = _format_card_citation(r)
        meta_parts = [p for p in [card_cit] if p]
        if comps:
            meta_parts.append(f"{len(comps)} toolkit module(s)")
        if m_cards:
            meta_parts.append(f"{len(m_cards)} method card(s)")

        cards.append(
            f'<div class="al-card" markdown="1" data-search="{html.escape(search_blob)}" '
            f'data-facets="{html.escape(",".join(facets))}">\n'
            f'<a href="reproductions/{slug}/">{thumb_html}</a>\n'
            f'<div class="al-card-body" markdown="1">\n'
            f'<div class="al-badges">{"".join(badges)}</div>\n'
            f'<h3 class="al-card-title"><a href="reproductions/{slug}/">{title}</a></h3>\n'
            f'<div class="al-card-summary" markdown="1">\n\n{summary_raw}\n\n</div>\n'
            f'<div class="al-card-meta">{" · ".join(meta_parts)}</div>\n'
            f"</div>\n"
            f"</div>"
        )

    if cards:
        gallery_block = (
            '<div class="al-filters">\n'
            '  <div class="al-filter-bar">\n'
            '    <input id="al-gallery-search" class="al-search" type="search" '
            'placeholder="Search author, title, journal, arXiv, topic, toolkit...">\n'
            '    <span id="al-gallery-count" class="al-filter-count"></span>\n'
            '    <button id="al-gallery-reset" class="al-reset-btn" type="button">Reset</button>\n'
            "  </div>\n"
            f"  {facet_html}\n"
            "</div>\n\n"
            '<div class="al-grid" markdown="1">\n' + "\n".join(cards) + "\n</div>"
        )
    else:
        gallery_block = (
            "> No paper reproductions merged yet. Check the [Scouting Queue](scouting/index.md) "
            "to follow papers currently being surveyed and reproduced."
        )

    return f"""---
hide:
  - navigation
  - toc
---

<div class="al-hero">
  <h1>AstroLab</h1>
  <p>
    An independent, objective research laboratory that surveys and reproduces scientific papers
    to distill reusable <strong>computational toolkits</strong> and
    <strong>methodology playbooks</strong>.
  </p>
  <div class="al-stats">
    <div class="al-stat">
      <div class="al-stat-num">{len(repros)}</div>
      <div class="al-stat-label">Reproductions</div>
    </div>
    <div class="al-stat">
      <div class="al-stat-num">{len(methods)}</div>
      <div class="al-stat-label">Distilled Methods</div>
    </div>
    <div class="al-stat">
      <div class="al-stat-num">{len(components)}</div>
      <div class="al-stat-label">Toolkit Modules</div>
    </div>
    <div class="al-stat">
      <div class="al-stat-num">{len(candidates)}</div>
      <div class="al-stat-label">Scouted Papers</div>
    </div>
  </div>
</div>

## Reproduction Gallery

{gallery_block}
"""


def _benchmark_table_md(folder: pathlib.Path) -> list[str]:
    """Build a compact benchmark table when summary.json + a reference CSV are present."""
    summary_path = folder / "outputs" / "summary.json"
    ref_csv = folder / "reference" / "fig3_raster_points.csv"
    if not (summary_path.exists() and ref_csv.exists()):
        return []

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    computed_map = summary.get("cluster_total_e3i_at_ref_energies")
    if not isinstance(computed_map, dict):
        return []

    rows: list[str] = [
        "### Benchmark Comparison (Default Scale vs. Paper Raster)",
        "",
        "| Energy ($\\mathrm{GeV}$) | Computed $E^3 I$ | Paper Raster (±10%) | Ratio |",
        "|---:|---:|---:|---:|",
    ]
    with ref_csv.open(encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            e_val = float(rec["energy_gev"])
            paper_val = float(rec["total_e3i_gev2_cm2_s_sr"])
            key = f"{e_val:.0e}"
            comp_val = computed_map.get(key)
            if comp_val is None:
                continue
            ratio = comp_val / paper_val if paper_val else 0.0
            rows.append(f"| `{key}` | `{comp_val:.2f}` | `{paper_val:.0f}` | `{ratio:.3f}×` |")
    if len(rows) <= 4:
        return []
    rows.append("")
    return rows


def _verification_table_md(folder: pathlib.Path) -> tuple[str, list[str]]:
    """Load real verification.json generated by verify.py (never hardcoded)."""
    ver_path = folder / "outputs" / "verification.json"
    if not ver_path.exists():
        return "—", []
    data = json.loads(ver_path.read_text(encoding="utf-8"))
    checks = data.get("checks", [])

    def _is_ok(item: dict) -> bool:
        if "ok" in item:
            return bool(item["ok"])
        return bool(item.get("passed", False))

    total = int(data["total"]) if "total" in data else len(checks)
    passed = int(data["passed"]) if "passed" in data else sum(1 for c in checks if _is_ok(c))
    elapsed = data.get("elapsed_s", "-")
    kpi = f"{passed}/{total} pass"
    lines = [
        f"### Independent Verification (`verify.py`, {passed}/{total} passed in {elapsed} s)",
        "",
        "| Status | Check | Measured Result |",
        "|:---:|---|---|",
    ]
    for item in checks:
        icon = "PASS" if _is_ok(item) else "FAIL"
        name = str(item.get("name", "")).replace("|", "\\|")
        detail = str(item.get("detail", "")).replace("|", "\\|")
        lines.append(f"| `{icon}` | {name} | `{detail}` |")
    lines.append("")
    return kpi, lines


REPO_URL = "https://github.com/HW-SI/AstroLab"
GITHUB_TREE = f"{REPO_URL}/tree/main"
GITHUB_BLOB = f"{REPO_URL}/blob/main"

CITATION_LINK_SEP = " · "


def _repro_run_commands(folder: pathlib.Path, slug: str) -> str:
    """Build exact, runnable reproduction commands for a given paper folder."""
    main_src = (
        (folder / "main.py").read_text(encoding="utf-8") if (folder / "main.py").exists() else ""
    )
    fig_path = folder / "figures.py"
    needs_fig_step = (
        fig_path.exists()
        and 'if __name__ == "__main__"' in fig_path.read_text(encoding="utf-8")
        and "import figures" not in main_src
        and "from figures import" not in main_src
    )
    cmds = [
        f"git clone {REPO_URL}.git && cd AstroLab",
        "pip install -e .",
        f"python reproductions/{slug}/main.py --scale default",
    ]
    if needs_fig_step:
        cmds.append(f"python reproductions/{slug}/figures.py")
    cmds.append(f"python reproductions/{slug}/verify.py")
    return "\n".join(cmds)


def _render_reproduction_page(r: dict) -> str:
    slug = r["_slug"]
    folder: pathlib.Path = r["_dir"]
    title = r.get("title", slug)
    authors = ", ".join(r.get("authors", []))
    url = r.get("url", "")
    arxiv = r.get("arxiv_id", "")
    journal = r.get("journal", "")
    status = r.get("status", "partial")
    evidence = r.get("evidence_level", "L1")
    tags = r.get("tags", [])
    comps = r.get("components", [])
    methods = r.get("methods", [])
    outputs = r.get("outputs", [])
    scales = r.get("scales", {})

    ver_kpi, ver_lines = _verification_table_md(folder)
    fig_outputs = [o for o in outputs if pathlib.Path(o.get("path", "")).suffix.lower() in IMAGES]
    data_outputs = [
        o for o in outputs if pathlib.Path(o.get("path", "")).suffix.lower() not in IMAGES
    ]
    default_rt = scales.get("default", {}).get("runtime", "—") if isinstance(scales, dict) else "—"

    lines = [f"# {title}", ""]

    citation_bits = [b for b in [authors, journal, f"arXiv:{arxiv}" if arxiv else ""] if b]
    if url:
        citation_bits.append(f'<a href="{html.escape(url)}" target="_blank">Paper Link</a>')
    gh_folder = f"{GITHUB_TREE}/reproductions/{slug}"
    citation_bits.append(f'<a href="{html.escape(gh_folder)}" target="_blank">Source on GitHub</a>')
    if citation_bits:
        lines.append(f'<div class="al-citation">{" · ".join(citation_bits)}</div>')
        lines.append("")

    badge_cls = f"al-badge al-badge-{html.escape(status)}"
    badge_html = [
        f'<span class="{badge_cls}">{html.escape(status)}</span>',
        f'<span class="al-badge al-badge-evidence">Evidence {html.escape(evidence)}</span>',
    ]
    badge_html.extend(f'<span class="al-badge">{html.escape(t)}</span>' for t in tags)
    lines.append(f'<div class="al-badges">{"".join(badge_html)}</div>')
    lines.append("")

    if r.get("summary"):
        lines.extend([f"> {r['summary']}", ""])

    lines.extend(
        [
            '<div class="al-kpi-strip">',
            f'  <div class="al-kpi"><div class="al-kpi-val">{len(fig_outputs)}</div>'
            '<div class="al-kpi-label">Figures</div></div>',
            f'  <div class="al-kpi"><div class="al-kpi-val">{html.escape(ver_kpi)}</div>'
            '<div class="al-kpi-label">Verification</div></div>',
            f'  <div class="al-kpi"><div class="al-kpi-val">{len(comps)}</div>'
            '<div class="al-kpi-label">Toolkit Modules</div></div>',
            f'  <div class="al-kpi"><div class="al-kpi-val">{len(methods)}</div>'
            '<div class="al-kpi-label">Method Cards</div></div>',
            f'  <div class="al-kpi"><div class="al-kpi-val">{html.escape(str(default_rt))}</div>'
            '<div class="al-kpi-label">Default Runtime</div></div>',
            "</div>",
            "",
        ]
    )

    # 1. Reusable Assets first (learning & toolkit focus)
    if methods or comps:
        lines.extend(["## Reusable Assets Extracted", ""])
        lines.append('<div class="al-assets-grid">')
        if methods:
            m_items = []
            for m in methods:
                m_path = ROOT / m
                m_slug = pathlib.Path(m).stem
                m_title = _first_title(m_path, m_slug) if m_path.exists() else m_slug
                m_items.append(
                    f'<li><a href="../../methods/{html.escape(m_slug)}/">'
                    f"{html.escape(m_title)}</a></li>"
                )
            lines.append(
                '<div class="al-asset-card">'
                "<h4>Method Playbooks</h4>"
                f'<ul>{"".join(m_items)}</ul>'
                "</div>"
            )
        if comps:
            c_items = [
                f'<li><a href="../../toolkit/{c.removeprefix("astrolab.")}/">'
                f"<code>{html.escape(c)}</code></a> "
                f'(<a href="{GITHUB_BLOB}/astrolab/{c.removeprefix("astrolab.")}.py" '
                'target="_blank">GitHub</a>)</li>'
                for c in comps
            ]
            lines.append(
                '<div class="al-asset-card">'
                "<h4>Toolkit Primitives (<code>astrolab</code>)</h4>"
                f'<ul>{"".join(c_items)}</ul>'
                "</div>"
            )
        src_links = [
            f'<li><a href="{GITHUB_BLOB}/reproductions/{slug}/{fname}" target="_blank">'
            f"<code>{fname}</code></a></li>"
            for fname in ("main.py", "figures.py", "verify.py")
            if (folder / fname).exists()
        ]
        if src_links:
            lines.append(
                '<div class="al-asset-card">'
                "<h4>Reproduction Source (GitHub)</h4>"
                f'<ul>{"".join(src_links)}</ul>'
                "</div>"
            )
        lines.append("</div>")
        lines.append("")

    # Quick Start install & reproduce commands
    run_cmds = _repro_run_commands(folder, slug)
    lines.extend(
        [
            '??? tip "Quick Start: Install `astrolab` or Run This Reproduction Locally"',
            "",
            "    Install only the reusable `astrolab` toolkit:",
            "",
            "    ```bash",
            f"    pip install git+{REPO_URL}.git",
            "    ```",
            "",
            "    Or clone and run this full reproduction + verification cold:",
            "",
            "    ```bash",
            "\n".join(f"    {ln}" for ln in run_cmds.splitlines()),
            "    ```",
            "",
        ]
    )

    # 2. Reproduced Figures + Downloadable Artifacts
    if fig_outputs or data_outputs:
        lines.extend(["## Reproduced Figures & Outputs", ""])
        for out in fig_outputs:
            target = out.get("target", "")
            path = out.get("path", "")
            lines.extend(
                [
                    '<div class="al-figure-card">',
                    '  <div class="al-figure-header">',
                    f'    <span class="al-figure-title">{html.escape(target)}</span>',
                    '    <span class="al-figure-hint">Click figure to zoom</span>',
                    "  </div>",
                    f'  <img class="al-figure-img" src="{html.escape(path)}" '
                    f'alt="{html.escape(target)}" data-caption="{html.escape(target)}" '
                    'loading="lazy">',
                    "</div>",
                    "",
                ]
            )
        dl_links = []
        for out in outputs:
            path = out.get("path", "")
            fname = pathlib.Path(path).name
            dl_links.append(
                f'<a class="al-dl-link" href="{html.escape(path)}" download>'
                f"{html.escape(fname)}</a>"
            )
        if dl_links:
            lines.append(f'<div class="al-downloads">{"".join(dl_links)}</div>')
            lines.append("")

    # 3. Physical Setup & Equations
    if r.get("setup"):
        lines.extend(["## Physical Setup & Governing Equations", "", r["setup"], ""])

    # 4. Results, Benchmarks, Verification & Calm Paper Notes
    lines.extend(["## Results & Verification", ""])
    if r.get("description"):
        lines.extend([r["description"], ""])
    lines.extend(_benchmark_table_md(folder))
    lines.extend(ver_lines)

    caveats = r.get("caveats", [])
    if caveats:
        lines.append('!!! note "Paper Notes & Caveats"')
        lines.append("")
        for item in caveats:
            lines.append(f"    - {item}")
        lines.append("")

    # 5. Scales & Paper-Scale Feasibility
    if scales or r.get("paper_scale"):
        lines.extend(["## Scales & Paper-Scale Feasibility", ""])
        if scales:
            lines.extend(["| Scale | Device | Runtime | Peak Memory |", "|---|---|---|---|"])
            for sname, sinfo in scales.items():
                if isinstance(sinfo, dict):
                    lines.append(
                        f"| `{sname}` | {sinfo.get('device', '-')} | "
                        f"{sinfo.get('runtime', '-')} | {sinfo.get('memory', '-')} |"
                    )
            lines.append("")
        if r.get("paper_scale"):
            lines.extend([r["paper_scale"], ""])

    readme_path = folder / "README.md"
    if readme_path.exists():
        lines.extend(["## Extended Notes", "", readme_path.read_text(encoding="utf-8"), ""])

    # 6. Collapsible Plan & Source Code
    plan_path = folder / "plan.md"
    if plan_path.exists():
        lines.extend(
            [
                '??? note "Reproduction Plan (`plan.md`)"',
                "",
                "\n".join(f"    {ln}" for ln in plan_path.read_text(encoding="utf-8").splitlines()),
                "",
            ]
        )

    for code_name in ("main.py", "verify.py", "figures.py"):
        code_path = folder / code_name
        if code_path.exists():
            code_txt = code_path.read_text(encoding="utf-8")
            lines.extend(
                [
                    f'??? code "Source: `{code_name}`"',
                    "",
                    "    ```python",
                    "\n".join(f"    {ln}" for ln in code_txt.splitlines()),
                    "    ```",
                    "",
                ]
            )

    return "\n".join(lines)


def _render_scouting_index(candidates: list[dict], surveys: list[pathlib.Path]) -> str:
    lines = [
        "# Scouting Queue & Paper Surveys",
        "",
        "Papers discovered autonomously by Codex or submitted manually for survey & reproduction.",
        "",
    ]
    if candidates:
        lines.extend(
            [
                "| Paper | Year | arXiv / DOI | Status | Survey |",
                "|---|---|---|---|---|",
            ]
        )
        for c in candidates:
            title = c.get("title", c.get("slug", "Untitled"))
            year = c.get("year", "-")
            ref = c.get("arxiv_id") or c.get("doi") or "-"
            status = c.get("status", "proposed")
            slug = c.get("slug", "")
            survey_rel = c.get("survey", "")
            if survey_rel and (ROOT / survey_rel).exists():
                survey_link = f"[Survey]({pathlib.Path(survey_rel).name})"
            elif slug and (SCOUTING_DIR / "surveys" / f"{slug}.md").exists():
                survey_link = f"[Survey]({slug}.md)"
            else:
                survey_link = "-"
            lines.append(f"| {title} | {year} | `{ref}` | `{status}` | {survey_link} |")
        lines.append("")
    else:
        lines.append("> No papers in the scouting queue yet.")
        lines.append("")

    if surveys:
        lines.append("## Deep Survey Cards")
        lines.append("")
        for s in surveys:
            title = _first_title(s, s.stem)
            lines.append(f"- [{title}]({s.name})")
        lines.append("")
    return "\n".join(lines)


def on_files(files, config):
    repros = _load_reproductions()
    methods = _load_methods()
    components = _public_components()
    candidates, surveys = _load_scouting()

    fan_in: dict[str, list[str]] = {c: [] for c in components}
    for r in repros:
        for c in r.get("components", []):
            if c in fan_in:
                fan_in[c].append(r["_slug"])

    # 1. Home / Gallery
    files.append(
        _generated_file("index.md", _render_home(repros, methods, components, candidates), config)
    )

    # 2. Reproductions + output assets (figures + downloadable data)
    repro_nav: list[dict[str, str]] = []
    for r in repros:
        slug = r["_slug"]
        folder: pathlib.Path = r["_dir"]
        page_path = f"reproductions/{slug}/index.md"
        files.append(_generated_file(page_path, _render_reproduction_page(r), config))
        repro_nav.append({r.get("title", slug): page_path})

        out_dir = folder / "outputs"
        if out_dir.exists():
            for asset in sorted(out_dir.rglob("*")):
                if asset.is_file() and asset.suffix.lower() in DOWNLOADABLE:
                    rel = asset.relative_to(folder).as_posix()
                    files.append(
                        File.generated(
                            config,
                            f"reproductions/{slug}/{rel}",
                            content=asset.read_bytes(),
                        )
                    )

    page_map: dict[str, str] = {
        "methods/INDEX.md": "methods/index.md",
        "methods/TEMPLATE.md": "methods/TEMPLATE.md",
        "scouting/README.md": "scouting/index.md",
        "scouting/queue.yaml": "scouting/index.md",
        "astrolab": "toolkit/index.md",
        "docs/records/README.md": "records/index.md",
        "LICENSE": "https://github.com/HW-SI/AstroLab/blob/main/LICENSE",
        "pyproject.toml": "https://github.com/HW-SI/AstroLab/blob/main/pyproject.toml",
    }
    for _label, src_rel, dest_rel in ABOUT_DOCS:
        page_map[src_rel] = dest_rel
    for m in methods:
        page_map[f"methods/{m.name}"] = f"methods/{m.name}"
    for r in repros:
        r_slug = r["_slug"]
        page_map[f"reproductions/{r_slug}"] = f"reproductions/{r_slug}/index.md"
        page_map[f"reproductions/{r_slug}/index.md"] = f"reproductions/{r_slug}/index.md"

    # 3. Methods Knowledge Base
    methods_index = _relink(
        (METHODS_DIR / "INDEX.md").read_text(encoding="utf-8"),
        "methods/INDEX.md",
        "methods/index.md",
        page_map,
    )
    files.append(_generated_file("methods/index.md", methods_index, config))
    template_path = METHODS_DIR / "TEMPLATE.md"
    if template_path.exists():
        files.append(
            _generated_file(
                "methods/TEMPLATE.md", template_path.read_text(encoding="utf-8"), config
            )
        )
    method_nav: list = ["methods/index.md"]
    for m in methods:
        files.append(
            _generated_file(
                f"methods/{m.name}",
                _relink(
                    m.read_text(encoding="utf-8"),
                    f"methods/{m.name}",
                    f"methods/{m.name}",
                    page_map,
                ),
                config,
            )
        )
        method_nav.append({_first_title(m, m.stem): f"methods/{m.name}"})

    # 4. Toolkit Component Reference
    tk_lines = [
        "# Toolkit Reference (`astrolab`)",
        "",
        "Reusable scientific primitives extracted from paper reproductions "
        f"([browse `astrolab/` on GitHub]({GITHUB_TREE}/astrolab)).",
        "",
        "## Quick Install",
        "",
        "```bash",
        f"pip install git+{REPO_URL}.git",
        "```",
        "",
        "## Public Modules",
        "",
    ]
    tk_nav: list = ["toolkit/index.md"]
    if components:
        tk_lines.extend(["| Module | Used By (Fan-in) | Source |", "|---|---|---|"])
        for comp in components:
            short = comp.removeprefix("astrolab.")
            users = fan_in.get(comp, [])
            user_str = (
                ", ".join(f"[`{u}`](../reproductions/{u}/index.md)" for u in users)
                if users
                else "—"
            )
            gh_src = f"{GITHUB_BLOB}/astrolab/{short}.py"
            tk_lines.append(
                f"| [`{comp}`]({short}.md) | {len(users)} ({user_str}) | "
                f"[`{short}.py`]({gh_src}) |"
            )

            comp_md = (
                f"# `{comp}`\n\n"
                f"**Used by ({len(users)}):** {user_str} · "
                f"[View source on GitHub]({gh_src})\n\n"
                "```bash\n"
                f"pip install git+{REPO_URL}.git\n"
                "```\n\n"
                f"::: {comp}\n"
            )
            files.append(_generated_file(f"toolkit/{short}.md", comp_md, config))
            tk_nav.append({comp: f"toolkit/{short}.md"})
    else:
        tk_lines.append("> No public toolkit modules extracted yet.")
    files.append(_generated_file("toolkit/index.md", "\n".join(tk_lines), config))

    # 5. Scouting Queue
    files.append(
        _generated_file("scouting/index.md", _render_scouting_index(candidates, surveys), config)
    )
    scouting_nav: list = ["scouting/index.md"]
    for s in surveys:
        survey_md = _relink(
            s.read_text(encoding="utf-8"),
            f"scouting/surveys/{s.name}",
            f"scouting/{s.name}",
            page_map,
        )
        files.append(_generated_file(f"scouting/{s.name}", survey_md, config))
        scouting_nav.append({_first_title(s, s.stem): f"scouting/{s.name}"})

    # 6. Records (ADRs & Journal)
    rec_readme = (DOCS_DIR / "records" / "README.md").read_text(encoding="utf-8")
    files.append(_generated_file("records/index.md", rec_readme, config))
    rec_nav: list = ["records/index.md"]

    decisions_dir = DOCS_DIR / "records" / "decisions"
    decision_nav: list[dict[str, str]] = []
    if decisions_dir.exists():
        for d in sorted(decisions_dir.glob("*.md")):
            files.append(
                _generated_file(
                    f"records/decisions/{d.name}", d.read_text(encoding="utf-8"), config
                )
            )
            decision_nav.append({_first_title(d, d.stem): f"records/decisions/{d.name}"})
    if decision_nav:
        rec_nav.append({"Decisions": decision_nav})

    journal_dir = DOCS_DIR / "records" / "journal"
    journal_nav: list[dict[str, str]] = []
    if journal_dir.exists():
        for j in sorted(journal_dir.glob("*.md"), reverse=True):
            files.append(
                _generated_file(f"records/journal/{j.name}", j.read_text(encoding="utf-8"), config)
            )
            journal_nav.append({_first_title(j, j.stem): f"records/journal/{j.name}"})
    if journal_nav:
        rec_nav.append({"Journal": journal_nav})

    # 7. About docs
    about_nav: list[dict[str, str]] = []
    for label, src_rel, dest_rel in ABOUT_DOCS:
        src = ROOT / src_rel
        if src.exists():
            txt = _relink(src.read_text(encoding="utf-8"), src_rel, dest_rel, page_map)
            files.append(_generated_file(dest_rel, txt, config))
            about_nav.append({label: dest_rel})

    nav: list = [{"Gallery": "index.md"}]
    if repro_nav:
        nav.append({"Reproductions": repro_nav})
    nav.append({"Methods": method_nav})
    nav.append({"Toolkit": tk_nav})
    nav.append({"Scouting": scouting_nav})
    nav.append({"Records": rec_nav})
    nav.append({"About": about_nav})
    config["nav"] = nav

    return files
