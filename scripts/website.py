"""MkDocs hook that generates the AstroLab portal dynamically from repository files."""

from __future__ import annotations

import ast
import csv
import html
import json
import pathlib
import posixpath
import re
import unicodedata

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

# Display order of method-playbook domains (read from `- **Domain**: ...` in methods/*.md).
METHOD_DOMAIN_ORDER = [
    "Particle Transport & Escape",
    "Relativistic Jets & Radiation",
    "Compact Objects & Timing",
    "Relativistic MHD & Numerics",
]
OTHER_METHODS = "Other Methods"

# Toolkit module grouping (short module name -> domain); unmapped modules fall into OTHER_MODULES.
TOOLKIT_DOMAINS: dict[str, list[str]] = {
    "Cosmic Rays": ["cr_kinematics", "cr_transport", "cr_composition"],
    "Leptonic & Jet Radiation": ["leptonic_radiation", "transport_1d", "jet_synchrotron"],
    "Compact Objects & GR": ["schwarzschild_rays", "pulse_profile", "scintillation"],
    "Relativistic MHD & Numerics": ["fv_schemes", "rmhd_constitutive", "rmhd_waves"],
    "Timing & Spectral Inference": ["time_series_ccf", "spectral_acf"],
}
OTHER_MODULES = "Other Modules"

METHOD_DOMAIN_RE = re.compile(r"^\s*[-*]\s*\*\*Domain\*\*\s*:\s*(.+?)\s*$", re.MULTILINE)
METHOD_COMPONENTS_RE = re.compile(
    r"^\s*[-*]\s*\*\*Linked Toolkit Components\*\*\s*:(.*)$", re.MULTILINE
)
SMALL_WORDS = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
SMALL_WORDS |= {"without", "from", "via", "vs"}
SHORT_TOPIC_MAX = 36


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
    """Return the first H1 heading (without a legacy ``Method: `` prefix) or ``fallback``."""
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return re.sub(r"^Method:\s*", "", line[2:].strip()) or fallback
    return fallback


def _method_title(method_rel: str) -> str:
    """Short playbook title for a repo-relative ``methods/<stem>.md`` path."""
    path = ROOT / method_rel
    stem = pathlib.Path(method_rel).stem
    return _first_title(path, stem) if path.exists() else stem


def _method_domain(md_path: pathlib.Path) -> str:
    """Domain from the ``- **Domain**: ...`` metadata bullet ("" if absent)."""
    match = METHOD_DOMAIN_RE.search(md_path.read_text(encoding="utf-8"))
    return match.group(1).strip() if match else ""


def _method_components(md_path: pathlib.Path) -> list[str]:
    """``astrolab.<mod>`` names listed on the ``Linked Toolkit Components`` bullet."""
    match = METHOD_COMPONENTS_RE.search(md_path.read_text(encoding="utf-8"))
    if not match:
        return []
    return [f"astrolab.{m}" for m in re.findall(r"`astrolab\.(\w+)`", match.group(1))]


def _group_methods(methods: list[pathlib.Path]) -> list[tuple[str, list[pathlib.Path]]]:
    """Group method cards by domain: known order first, new domains alphabetically, then other."""
    groups: dict[str, list[pathlib.Path]] = {}
    for m in methods:
        groups.setdefault(_method_domain(m) or OTHER_METHODS, []).append(m)
    extra = sorted(d for d in groups if d not in METHOD_DOMAIN_ORDER and d != OTHER_METHODS)
    order = [*METHOD_DOMAIN_ORDER, *extra, OTHER_METHODS]
    return [(d, groups[d]) for d in order if d in groups]


def _group_components(components: list[str]) -> list[tuple[str, list[str]]]:
    """Group ``astrolab.<mod>`` names by TOOLKIT_DOMAINS, keeping the mapping's order."""
    groups: list[tuple[str, list[str]]] = []
    placed: set[str] = set()
    for domain, shorts in TOOLKIT_DOMAINS.items():
        members = [f"astrolab.{s}" for s in shorts if f"astrolab.{s}" in components]
        if members:
            groups.append((domain, members))
            placed.update(members)
    rest = [c for c in components if c not in placed]
    if rest:
        groups.append((OTHER_MODULES, rest))
    return groups


def _module_summary(short: str) -> str:
    """First line of ``astrolab/<short>.py``'s module docstring ("" if unavailable)."""
    try:
        source = (ASTROLAB_DIR / f"{short}.py").read_text(encoding="utf-8")
        doc = ast.get_docstring(ast.parse(source)) or ""
    except (OSError, SyntaxError, ValueError):
        return ""
    return doc.strip().splitlines()[0].strip() if doc.strip() else ""


def _md_cell(text: str) -> str:
    """Make free text safe inside a Markdown table cell."""
    return " ".join(str(text).split()).replace("|", "\\|")


def _ascii_fold(word: str) -> str:
    return unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode().lower()


def _short_topic(r: dict) -> str:
    """Compact, distinct topic label for a reproduction (``short_title`` or slug keywords).

    Slug keywords are re-cased against the paper's own text: words that appear there as
    upper-case acronyms (``AMSP``, ``RMHD``) stay upper case, accents are restored from title
    words (``ampere`` -> ``Ampère``), and vowel-less or numeric tokens (``frb``, ``ss433``) are
    treated as acronyms.
    """
    if r.get("short_title"):
        return str(r["short_title"]).strip()
    slug = r.get("_slug", "")
    words = [w for w in re.sub(r"^\d{4}_", "", slug).split("_") if w]
    if not words:
        return str(r.get("title", slug))
    ref_parts = [str(r.get(k, "")) for k in ("title", "summary", "description", "setup")]
    folder = r.get("_dir")
    if isinstance(folder, pathlib.Path) and (folder / "plan.md").exists():
        ref_parts.append((folder / "plan.md").read_text(encoding="utf-8"))
    ref_text = " ".join(ref_parts)
    acronyms = {w.rstrip("s").lower() for w in re.findall(r"\b[A-Z][A-Z0-9]+s?\b", ref_text)}
    title_forms = {_ascii_fold(w): w for w in re.findall(r"\w+", str(r.get("title", "")))}

    def fmt(i: int, word: str) -> str:
        low = word.lower()
        is_acronym = (len(low) <= 5 and low in acronyms) or not re.search(r"[aeiouy]", low)
        if is_acronym or any(ch.isdigit() for ch in low):
            return low.upper()
        if i > 0 and low in SMALL_WORDS:
            return low
        original = title_forms.get(low, low)
        return original[:1].upper() + original[1:]

    out = ""
    for i, word in enumerate(words):
        candidate = f"{out} {fmt(i, word)}".strip()
        if out and len(candidate) > SHORT_TOPIC_MAX:
            return f"{out}…"
        out = candidate
    return out


def _author_year(r: dict) -> str:
    authors = _short_authors(r.get("authors", []))
    year = str(r.get("year", "")).strip()
    if authors and year:
        return f"{authors} ({year})"
    return authors or year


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
    # Drop trailing editorial notes like "(paired with ...)" or "(arXiv:...)".
    cleaned = re.sub(r"\s+\(.*$", "", cleaned)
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

    topic_row = _facet_row("Topic", "tag", [(f"tag:{t}", t) for t in all_tags])
    more_rows = [
        _facet_row("Status", "status", [(f"status:{s}", s.title()) for s in all_statuses]),
        _facet_row("Evidence", "evidence", [(f"evidence:{e}", e) for e in all_evidence]),
        _facet_row(
            "Toolkit",
            "comp",
            [(f"comp:{c}", c.removeprefix("astrolab.")) for c in all_comps],
        ),
    ]
    more_html = "\n    ".join(row for row in more_rows if row)
    facet_html = topic_row
    if more_html:
        facet_html += (
            '\n  <details class="al-more-filters">\n'
            "    <summary>More filters (Status, Evidence, Toolkit)"
            '<span id="al-more-filters-badge" class="al-more-badge" hidden></span></summary>\n'
            f'    <div class="al-more-filters-body">\n    {more_html}\n    </div>\n'
            "  </details>"
        )
    n_completed = sum(1 for c in candidates if c.get("status") == "completed")
    n_upcoming = len(candidates) - n_completed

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
        meta_parts = [html.escape(card_cit)] if card_cit else []
        for m in m_cards:
            meta_parts.append(
                f'<a href="methods/{html.escape(pathlib.Path(m).stem)}/">'
                f"{html.escape(_method_title(m))}</a>"
            )
        if comps:
            meta_parts.append(f"{len(comps)} module{'s' if len(comps) != 1 else ''}")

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
            "> No paper reproductions merged yet. Check the [Paper Queue](scouting/index.md) "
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
    <a class="al-stat al-stat-link" href="#papers">
      <div class="al-stat-num">{len(repros)}</div>
      <div class="al-stat-label">Reproduced Papers</div>
    </a>
    <a class="al-stat al-stat-link" href="methods/">
      <div class="al-stat-num">{len(methods)}</div>
      <div class="al-stat-label">Method Playbooks</div>
    </a>
    <a class="al-stat al-stat-link" href="toolkit/">
      <div class="al-stat-num">{len(components)}</div>
      <div class="al-stat-label">Toolkit Modules</div>
    </a>
    <a class="al-stat al-stat-link" href="scouting/">
      <div class="al-stat-num">{n_upcoming}</div>
      <div class="al-stat-label">Queued Papers</div>
    </a>
  </div>
  <div class="al-entrypoints">
    <a class="al-entry" href="#papers">
      <span class="al-entry-title">Papers</span>
      <span class="al-entry-desc">Reproduced figures, paper-vs-code benchmarks,
        <code>verify.py</code> checks &amp; caveats.</span>
    </a>
    <a class="al-entry" href="methods/">
      <span class="al-entry-title">Methods</span>
      <span class="al-entry-desc">Problem-first equations, failure boundaries &amp;
        multi-paper playbooks.</span>
    </a>
    <a class="al-entry" href="toolkit/">
      <span class="al-entry-title">Toolkit (<code>astrolab</code>)</span>
      <span class="al-entry-desc">Ready-to-import Python primitives (<code>pip install</code>)
        &amp; source links.</span>
    </a>
  </div>
</div>

## Paper Reproductions {{ #papers }}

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

    lines = [
        '<div class="al-backlink"><a href="../../">← All Papers</a></div>',
        "",
        f"# {title}",
        "",
    ]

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
                m_slug = pathlib.Path(m).stem
                m_title = _method_title(m)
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


def _queue_slug(c: dict) -> str:
    return str(c.get("slug") or pathlib.Path(str(c.get("reproduction", ""))).name)


def _queue_paper_cell(c: dict) -> str:
    title = _md_cell(c.get("title", c.get("slug", "Untitled"))).replace("[", "(").replace("]", ")")
    url = str(c.get("url", "")).strip()
    return f"[{title}]({url})" if url else title


def _queue_survey_link(c: dict) -> str:
    slug = _queue_slug(c)
    survey_rel = str(c.get("survey", ""))
    if survey_rel and (ROOT / survey_rel).exists():
        return f"[Survey]({pathlib.Path(survey_rel).name})"
    if slug and (SCOUTING_DIR / "surveys" / f"{slug}.md").exists():
        return f"[Survey]({slug}.md)"
    return "—"


def _queue_method_plan(c: dict) -> str:
    action = str(c.get("method_action", "")).strip().lower()
    target = str(c.get("target_method", "")).strip()
    target_file = str(c.get("target_method_file", "")).strip()
    if action == "merge":
        if target_file and (ROOT / target_file).exists():
            label = _md_cell(target or _method_title(target_file))
            return f"Merge → [{label}](../methods/{pathlib.Path(target_file).stem}.md)"
        if target:
            return f"Merge → {_md_cell(target)}"
    if action == "new" and target:
        return f"New family: {_md_cell(target)}"
    return "—"


def _render_scouting_index(
    candidates: list[dict], surveys: list[pathlib.Path], repros: list[dict] | None = None
) -> str:
    repro_by_slug = {r["_slug"]: r for r in (repros or [])}
    upcoming = [c for c in candidates if c.get("status", "proposed") != "completed"]
    completed = [c for c in candidates if c.get("status", "proposed") == "completed"]
    n_merges = sum(1 for c in upcoming if str(c.get("method_action", "")).lower() == "merge")
    lines = [
        "# Paper Queue & Surveys",
        "",
        f"**{len(upcoming)} upcoming · {len(completed)} completed · "
        f"{n_merges} planned method merges**",
        "",
        "Papers discovered autonomously by Codex or submitted manually for survey & reproduction. "
        "Upcoming papers list the method playbook they will extend (merge) or start (new family).",
        "",
    ]
    if not candidates:
        lines.extend(["> No papers in the queue yet.", ""])

    if upcoming:
        lines.extend(
            [
                "## Upcoming Papers",
                "",
                "| Paper | Author (Year) | Focus | Method Plan |",
                "|---|---|---|---|",
            ]
        )
        for c in upcoming:
            paper = _queue_paper_cell(c)
            status = str(c.get("status", "proposed"))
            if status != "proposed":
                paper += f" · `{_md_cell(status)}`"
            focus = _md_cell(c.get("focus", "")) or "—"
            lines.append(
                f"| {paper} | {_md_cell(_format_card_citation(c)) or '—'} | {focus} | "
                f"{_queue_method_plan(c)} |"
            )
        lines.append("")

    if completed:
        lines.extend(
            [
                "## Completed Papers",
                "",
                "| Paper | Author (Year) | Reproduction | Method Playbook | Survey |",
                "|---|---|---|---|---|",
            ]
        )
        for c in completed:
            slug = _queue_slug(c)
            repro = repro_by_slug.get(slug)
            repro_link = f"[Reproduction](../reproductions/{slug}/index.md)" if repro else "—"
            method_rels = c.get("methods") or (repro or {}).get("methods") or []
            if isinstance(method_rels, str):
                method_rels = [method_rels]
            method_links = [
                f"[{_md_cell(_method_title(m))}](../methods/{pathlib.Path(m).stem}.md)"
                for m in method_rels
                if (ROOT / m).exists()
            ]
            lines.append(
                f"| {_queue_paper_cell(c)} | {_md_cell(_format_card_citation(c)) or '—'} | "
                f"{repro_link} | {', '.join(method_links) or '—'} | {_queue_survey_link(c)} |"
            )
        lines.append("")

    if surveys:
        lines.append("## Deep Survey Cards")
        lines.append("")
        for s in surveys:
            title = _first_title(s, s.stem)
            lines.append(f"- [{title}]({s.name})")
        lines.append("")
    return "\n".join(lines)


def _component_method_map(
    components: list[str], repros: list[dict], methods: list[pathlib.Path]
) -> dict[str, list[str]]:
    """Map ``astrolab.<mod>`` -> ordered repo-relative method cards that use it.

    Sources: each reproduction's ``components`` x ``methods`` in meta.yaml, plus each method
    card's own ``Linked Toolkit Components`` bullet. Only existing method files are kept.
    """
    mapping: dict[str, list[str]] = {c: [] for c in components}

    def add(comp: str, method_rel: str) -> None:
        if comp in mapping and method_rel not in mapping[comp] and (ROOT / method_rel).exists():
            mapping[comp].append(method_rel)

    for r in repros:
        for comp in r.get("components", []) or []:
            for m in r.get("methods", []) or []:
                add(comp, str(m))
    for m in methods:
        for comp in _method_components(m):
            add(comp, f"methods/{m.name}")
    return mapping


def _toolkit_user_links(users: list[str], repros: list[dict]) -> str:
    by_slug = {r["_slug"]: r for r in repros}
    links = [
        f"[{_md_cell(_author_year(by_slug[u]) or u)}](../reproductions/{u}/index.md)"
        for u in users
        if u in by_slug
    ]
    return ", ".join(links) if links else "—"


def _toolkit_method_links(method_rels: list[str]) -> str:
    links = [
        f"[{_md_cell(_method_title(m))}](../methods/{pathlib.Path(m).stem}.md)" for m in method_rels
    ]
    return ", ".join(links) if links else "—"


def _render_toolkit_index(
    components: list[str],
    fan_in: dict[str, list[str]],
    comp_methods: dict[str, list[str]],
    repros: list[dict],
) -> str:
    groups = _group_components(components)
    lines = [
        "# Toolkit Reference (`astrolab`)",
        "",
        "Reusable scientific primitives extracted from paper reproductions, grouped by domain "
        f"([browse `astrolab/` on GitHub]({GITHUB_TREE}/astrolab)). Each module links to the "
        "method playbook that explains when to use it and the reproductions that exercise it.",
        "",
        "## Quick Install",
        "",
        "```bash",
        f"pip install git+{REPO_URL}.git",
        "```",
        "",
    ]
    if not components:
        lines.extend(["> No public toolkit modules extracted yet.", ""])
        return "\n".join(lines)

    sample = [members[0].removeprefix("astrolab.") for _domain, members in groups[:3]]
    lines.extend(
        [
            "```python",
            "import astrolab",
            f"from astrolab import {', '.join(sample)}",
            "print(astrolab.__version__)",
            "```",
            "",
            "## Modules by Domain",
            "",
        ]
    )
    for domain, members in groups:
        lines.extend(
            [
                f"### {domain}",
                "",
                "| Module | Summary | Method Playbook | Used By | Source |",
                "|---|---|---|---|---|",
            ]
        )
        for comp in members:
            short = comp.removeprefix("astrolab.")
            gh_src = f"{GITHUB_BLOB}/astrolab/{short}.py"
            lines.append(
                f"| [`{short}`]({short}.md) | {_md_cell(_module_summary(short)) or '—'} | "
                f"{_toolkit_method_links(comp_methods.get(comp, []))} | "
                f"{_toolkit_user_links(fan_in.get(comp, []), repros)} | "
                f"[`{short}.py`]({gh_src}) |"
            )
        lines.append("")
    return "\n".join(lines)


def _render_toolkit_page(
    comp: str, users: list[str], method_rels: list[str], repros: list[dict]
) -> str:
    short = comp.removeprefix("astrolab.")
    gh_src = f"{GITHUB_BLOB}/astrolab/{short}.py"
    return (
        f"# `{comp}`\n\n"
        f"**Method Playbook(s):** {_toolkit_method_links(method_rels)}\n\n"
        f"**Used by ({len(users)}):** {_toolkit_user_links(users, repros)} · "
        f"[View source on GitHub]({gh_src})\n\n"
        "```bash\n"
        f"pip install git+{REPO_URL}.git\n"
        "```\n\n"
        f"::: {comp}\n"
    )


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
    seen_labels: set[str] = set()
    for r in repros:
        slug = r["_slug"]
        folder: pathlib.Path = r["_dir"]
        page_path = f"reproductions/{slug}/index.md"
        files.append(_generated_file(page_path, _render_reproduction_page(r), config))
        head = _author_year(r)
        label = f"{head} · {_short_topic(r)}" if head else _short_topic(r)
        if label in seen_labels:
            label = f"{label} ({slug})"
        seen_labels.add(label)
        repro_nav.append({label: page_path})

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
    method_groups = _group_methods(methods)
    method_nav: list = ["methods/index.md"]
    if len(method_groups) == 1 and method_groups[0][0] == OTHER_METHODS:
        # No card declares a Domain yet: keep a flat list rather than one "Other" bucket.
        method_nav.extend({_first_title(m, m.stem): f"methods/{m.name}"} for m in methods)
    else:
        for domain, members in method_groups:
            method_nav.append(
                {domain: [{_first_title(m, m.stem): f"methods/{m.name}"} for m in members]}
            )

    # 4. Toolkit Component Reference
    comp_methods = _component_method_map(components, repros, methods)
    tk_nav: list = ["toolkit/index.md"]
    for domain, members in _group_components(components):
        tk_nav.append(
            {
                domain: [
                    {c.removeprefix("astrolab."): f"toolkit/{c.removeprefix('astrolab.')}.md"}
                    for c in members
                ]
            }
        )
    for comp in components:
        short = comp.removeprefix("astrolab.")
        files.append(
            _generated_file(
                f"toolkit/{short}.md",
                _render_toolkit_page(
                    comp, fan_in.get(comp, []), comp_methods.get(comp, []), repros
                ),
                config,
            )
        )
    files.append(
        _generated_file(
            "toolkit/index.md",
            _render_toolkit_index(components, fan_in, comp_methods, repros),
            config,
        )
    )

    # 5. Paper Queue
    files.append(
        _generated_file(
            "scouting/index.md", _render_scouting_index(candidates, surveys, repros), config
        )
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

    config["nav"] = [
        {"Papers": ["index.md", *repro_nav]},
        {"Methods": method_nav},
        {"Toolkit": tk_nav},
        {"Queue": scouting_nav},
        {"About": [*about_nav, {"Records": rec_nav}]},
    ]

    return files
