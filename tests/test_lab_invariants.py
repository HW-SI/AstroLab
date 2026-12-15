"""Core unit tests for AstroLab internal utilities and repository invariants."""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
from html.parser import HTMLParser

import pytest

from astrolab._io import add_output_argument, output_directory

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_lab  # noqa: E402


def test_output_directory_defaults_and_protection(tmp_path: pathlib.Path) -> None:
    """Non-default scales default away from outputs/ and reject writing into outputs/."""
    fake_script = tmp_path / "main.py"
    fake_script.write_text("", encoding="utf-8")

    parser = argparse.ArgumentParser()
    add_output_argument(parser)

    default_out = output_directory(parser, fake_script, None, scale="default")
    assert default_out == (tmp_path / "outputs").resolve()
    assert default_out.is_dir()

    test_out = output_directory(parser, fake_script, None, scale="test")
    assert test_out == (tmp_path / "test_output").resolve()
    assert test_out.is_dir()

    with pytest.raises(SystemExit):
        output_directory(parser, fake_script, tmp_path / "outputs", scale="test")

    for main_py in (ROOT / "reproductions").glob("*/main.py"):
        src = main_py.read_text(encoding="utf-8")
        assert "scale=" in src, f"{main_py} must forward scale= to output_directory"


def test_check_lab_passes() -> None:
    """Structural and metadata validator passes on the current repository state."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_lab.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_markdown_math_hygiene_catches_garbled_and_allows_latex() -> None:
    """Math hygiene check flags swallowed HTML tags, bare ASCII math, and unclosed $."""
    good = (
        "Mean power $\\langle L_w \\rangle = 4.5\\times 10^{37}\\,\\mathrm{erg\\,s}^{-1}$ "
        "on a $20\\,\\mathrm{kpc}$ disk (`kpc^-2` inside code is fine)."
    )
    errs: list[str] = []
    check_lab.check_markdown_math_hygiene(good, "good", errs)
    assert errs == []

    bad_cases = [
        "quoted <L_w> = 4.5e37 erg/s",
        "Galactic <ln A>(E) composition",
        "surface density in kpc^-2 units",
        "injection Q_i(p) power law",
        "unclosed $E = mc^2 formula",
        "- item:\n\n  $$\n  x = 1\n  $$\n",
        "- item:\n    $$\n    x = 1\n    $$\n",
    ]
    for sample in bad_cases:
        errs = []
        check_lab.check_markdown_math_hygiene(sample, "bad", errs)
        assert errs, f"Expected hygiene failure for: {sample}"


_RAW_LATEX_LEAK_RE = re.compile(
    r"\\(?:alpha|beta|gamma|delta|epsilon|theta|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|chi|psi|omega"
    r"|Gamma|Delta|Theta|Lambda|Pi|Sigma|Omega|frac|mathrm|mathbf|mathcal|mathsf|text|times|approx|sim"
    r"|propto|partial|sqrt|left|right|langle|rangle|le|ge|neq|to|ell)\b"
)


class _PortalHTMLAuditor(HTMLParser):
    """Stdlib HTML scanner verifying built MkDocs pages have clean math and badges."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_stack: list[str] = []
        self.arith_depth = 0
        self.in_td = False
        self.in_code = False
        self.cur_td_code: list[str] = []
        self.cur_arith: list[str] = []
        self.issues: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())
        if tag in {"script", "style", "pre"}:
            self.skip_stack.append(tag)
            return
        if self.arith_depth > 0:
            self.issues.append(f"nested <{tag}> inside .arithmatex")
            self.arith_depth += 1
            return
        if "arithmatex" in classes:
            self.arith_depth = 1
            self.cur_arith = []
            return
        if tag == "td":
            self.in_td = True
        elif tag == "code":
            self.in_code = True
            self.cur_td_code = []

    def handle_endtag(self, tag: str) -> None:
        if self.skip_stack and self.skip_stack[-1] == tag:
            self.skip_stack.pop()
            return
        if self.arith_depth > 0:
            self.arith_depth -= 1
            if self.arith_depth == 0:
                expr = "".join(self.cur_arith)
                cleaned = expr.replace(r"\{", "").replace(r"\}", "")
                if cleaned.count("{") != cleaned.count("}"):
                    self.issues.append(f"unbalanced braces in .arithmatex: {expr[:80]!r}")
                if "--" in expr:
                    self.issues.append(f"literal '--' inside .arithmatex: {expr[:80]!r}")
            return
        if tag == "code" and self.in_code:
            text = "".join(self.cur_td_code).strip()
            if self.in_td and text == "FAIL":
                self.issues.append("FAIL badge rendered in table cell")
            self.in_code = False
            self.cur_td_code = []
        elif tag == "td":
            self.in_td = False

    def handle_data(self, data: str) -> None:
        if self.skip_stack:
            return
        if self.arith_depth > 0:
            self.cur_arith.append(data)
            return
        if self.in_code:
            self.cur_td_code.append(data)
            return
        if "$$" in data or "$" in data:
            self.issues.append(f"raw '$' outside .arithmatex: {data.strip()[:90]!r}")
        m = _RAW_LATEX_LEAK_RE.search(data)
        if m:
            self.issues.append(
                f"raw LaTeX command '{m.group(0)}' outside .arithmatex: {data.strip()[:90]!r}"
            )
        if "0/0 pass" in data or "passed in - s" in data:
            self.issues.append(f"broken verification KPI text: {data.strip()[:90]!r}")


def test_built_site_html_has_no_raw_math_or_fail_badges(tmp_path: pathlib.Path) -> None:
    """Strict MkDocs build produces zero raw math leaks, FAIL badges, or broken KPIs."""
    site_dir = tmp_path / "site"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mkdocs",
            "build",
            "--strict",
            "-f",
            str(ROOT / "docs" / "site" / "mkdocs.yml"),
            "-d",
            str(site_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"mkdocs build --strict failed:\n{proc.stderr}\n{proc.stdout}"

    html_files = sorted(site_dir.rglob("*.html"))
    assert len(html_files) >= 15, f"Expected >= 15 built HTML pages, got {len(html_files)}"

    all_issues: list[str] = []
    for html_path in html_files:
        rel = html_path.relative_to(site_dir)
        auditor = _PortalHTMLAuditor()
        auditor.feed(html_path.read_text(encoding="utf-8"))
        for issue in auditor.issues:
            all_issues.append(f"{rel}: {issue}")

    assert not all_issues, "Built HTML audit failed:\n" + "\n".join(all_issues)

    # Confirm Toolkit index and reproduction pages expose direct GitHub source & pip install
    tk_html = (site_dir / "toolkit" / "index.html").read_text(encoding="utf-8")
    tk_text = re.sub(r"<[^>]+>", "", tk_html)
    assert "pip install git+https://github.com/HW-SI/AstroLab.git" in tk_text
    assert "https://github.com/HW-SI/AstroLab/blob/main/astrolab/rmhd_waves.py" in tk_html
    for domain in ("Cosmic Rays", "Relativistic MHD", "Timing &amp; Spectral Inference"):
        assert domain in tk_html, f"Missing toolkit domain heading: {domain}"
    assert "Relativistic cosmic-ray nuclear kinematics" in tk_html

    # Confirm streamlined 4-tab public IA (no internal Queue, Records, Agent Guide, or Workflow)
    idx_html = (site_dir / "index.html").read_text(encoding="utf-8")
    top_tabs = re.findall(r'class="md-tabs__link[^"]*"[^>]*>\s*([^<]+?)\s*</a>', idx_html)
    assert top_tabs == ["Papers", "Methods", "Toolkit", "About"], f"Unexpected tabs: {top_tabs}"
    assert "<title>Index -" not in idx_html
    assert "al-entrypoints" in idx_html
    assert "al-more-filters" in idx_html
    assert 'href="methods/"' in idx_html
    assert 'href="toolkit/"' in idx_html
    assert "Verified Checks" in idx_html

    # Confirm internal planning/governance pages are NOT published to the public portal
    for forbidden_dir in (
        "scouting",
        "records",
        "about/agents",
        "about/workflow",
        "methods/TEMPLATE",
    ):
        assert not (site_dir / forbidden_dir).exists(), f"Internal page published: {forbidden_dir}"

    # Confirm zero internal agent/review/queue disclosure leaks on any built HTML page
    internal_leak_re = re.compile(
        r"(?i)\b(?:codex|claude|antigravity|gpt-6|opus|gemini|tri-agent|gardener|"
        r"agent guide|agents\.md|queue roadmap|planned multi-paper|planned extensions|"
        r"internal review|nyuad|zotero)\b|scouting/"
    )
    leak_hits: list[str] = []
    for html_path in html_files:
        raw_html = html_path.read_text(encoding="utf-8")
        no_scripts = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
        visible = re.sub(r"<[^>]+>", " ", no_scripts)
        matches = sorted(set(m.group(0).lower() for m in internal_leak_re.finditer(visible)))
        if matches:
            leak_hits.append(f"{html_path.relative_to(site_dir)}: {matches}")
    assert not leak_hits, "Internal disclosure leaked onto public site:\n" + "\n".join(leak_hits)

    # Confirm Methods index has short domain-grouped playbooks and no internal roadmap
    meth_html = (site_dir / "methods" / "index.html").read_text(encoding="utf-8")
    assert "Galactic CR Transport" in meth_html
    assert "Planned Multi-Paper Merges" not in meth_html

    # Confirm public About landing page explains site motivation and scientific workflow
    about_html = (site_dir / "about" / "index.html").read_text(encoding="utf-8")
    assert "Motivation" in about_html
    assert "Core Workflow" in about_html
    assert "al-workflow-steps" in about_html

    rmhd_html = (
        site_dir / "reproductions" / "2025_resistive_rmhd_without_ampere" / "index.html"
    ).read_text(encoding="utf-8")
    rmhd_text = re.sub(r"<[^>]+>", "", rmhd_html)
    assert "All Papers" in rmhd_html
    assert "Reproduction Plan" not in rmhd_html
    assert "Source on GitHub" in rmhd_html
    assert (
        "python reproductions/2025_resistive_rmhd_without_ampere/main.py --scale default"
        in rmhd_text
    )
    assert "python reproductions/2025_resistive_rmhd_without_ampere/figures.py" in rmhd_text


def test_gallery_card_citation_uses_author_year_journal() -> None:
    """Gallery card metadata displays Author (Year) · Journal instead of raw arXiv IDs."""
    import website  # noqa: E402

    sample = {
        "authors": ["Kenzie Nimmo", "Ziggy Pleunis", "et al. (29 authors)"],
        "year": 2025,
        "journal": "Nature 637(8044), 48–51 (2025)",
        "arxiv_id": "2406.11053",
    }
    cit = website._format_card_citation(sample)
    assert cit == "Nimmo et al. (2025) · Nature"
    assert "arXiv" not in cit

    collab = {
        "authors": ["H.E.S.S. Collaboration (F. Aharonian et al.)", "Laura Olivera-Nieto (lead)"],
        "year": 2024,
        "journal": "Science 383(6681), 402–406 (2024)",
    }
    assert website._format_card_citation(collab) == "H.E.S.S. / Olivera-Nieto (2024) · Science"
