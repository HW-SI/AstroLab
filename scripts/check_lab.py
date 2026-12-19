"""Structural, metadata, import-direction, and reuse checker for AstroLab."""

from __future__ import annotations

import ast
import io
import json
import pathlib
import re
import sys
import tokenize

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from astrolab._io import resolve_cold_reference_file  # noqa: E402

ASTROLAB_DIR = ROOT / "astrolab"
REPRO_DIR = ROOT / "reproductions"
METHODS_DIR = ROOT / "methods"
TAXONOMY_PATH = REPRO_DIR / "taxonomy.yaml"

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB
ALLOWED_REPRO_FILES = {
    "plan.md",
    "meta.yaml",
    "main.py",
    "figures.py",
    "verify.py",
    "README.md",
}
ALLOWED_REPRO_DIRS = {"outputs", "reference"}
IGNORED_REPRO_DIRS = {"test_output", "paper_output", "scratch", "__pycache__"}
REQUIRED_META_KEYS = {
    "title",
    "url",
    "year",
    "authors",
    "tags",
    "components",
    "methods",
    "status",
    "evidence_level",
    "scales",
    "summary",
    "setup",
    "description",
    "paper_scale",
    "outputs",
}

FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
URL_RE = re.compile(r"https?://\S+")
DISPLAY_MATH_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\\)\$[^$\n]+?(?<!\\)\$")
ANGLE_TAG_RE = re.compile(r"</?([A-Za-z][A-Za-z0-9_ -]{0,24})>")
SAFE_HTML_TAGS = {"a", "br", "code", "em", "strong", "sub", "sup", "span", "div"}
BARE_ASCII_MATH_RE = re.compile(
    r"\b(?:kpc|cm|pc|GeV|TeV|PeV|erg|sr|s)\^[-+]?\d+\b" r"|\b[QBLN]_[A-Za-z0-9]+\([A-Za-z0-9_, ]+\)"
)


def check_markdown_math_hygiene(text: str, label: str, errors: list[str]) -> None:
    """Catch unclosed math delimiters, malformed $$ blocks, swallowed tags, and bare ASCII math."""
    lines = text.splitlines()
    in_fence = False
    in_display = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped == "$$":
            indent = len(line) - len(line.lstrip(" "))
            if indent > 0 and indent % 4 != 0:
                errors.append(
                    f"{label}: line {idx + 1} display math '$$' has {indent}-space indent "
                    "(use 0 or a multiple of 4 spaces inside list items)."
                )
            if not in_display:
                if idx > 0 and lines[idx - 1].strip() != "":
                    errors.append(
                        f"{label}: line {idx + 1} opening '$$' must be preceded by a blank line."
                    )
                in_display = True
            else:
                if idx + 1 < len(lines) and lines[idx + 1].strip() != "":
                    errors.append(
                        f"{label}: line {idx + 1} closing '$$' must be followed by a blank line."
                    )
                in_display = False
        elif stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            indent = len(line) - len(line.lstrip(" "))
            if indent > 0 and indent % 4 != 0:
                errors.append(
                    f"{label}: line {idx + 1} display math '$$...$$' has {indent}-space indent "
                    "(use 0 or a multiple of 4 spaces inside list items)."
                )

    cleaned = FENCED_CODE_RE.sub(" ", text)
    cleaned = INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = DISPLAY_MATH_RE.sub(" ", cleaned)
    cleaned = INLINE_MATH_RE.sub(" ", cleaned)

    unescaped_dollars = re.findall(r"(?<!\\)\$", cleaned)
    if unescaped_dollars:
        errors.append(f"{label}: unbalanced or unclosed '$' math delimiter.")

    for match in ANGLE_TAG_RE.finditer(cleaned):
        tag_name = match.group(1).strip().split()[0].lower()
        if tag_name not in SAFE_HTML_TAGS:
            errors.append(
                f"{label}: bare angle-bracket expression '{match.group(0)}' outside math/code "
                "(wrap in LaTeX e.g. $\\langle ... \\rangle$ so HTML does not swallow it)."
            )

    for match in BARE_ASCII_MATH_RE.finditer(cleaned):
        errors.append(
            f"{label}: bare ASCII math '{match.group(0)}' outside LaTeX delimiters "
            "(wrap in $...$)."
        )


def check_verification_json(folder: pathlib.Path, rel: pathlib.Path, errors: list[str]) -> None:
    """Validate canonical outputs/verification.json schema and all-pass status."""
    ver_path = folder / "outputs" / "verification.json"
    if not ver_path.exists():
        errors.append(f"{rel}/outputs/verification.json: missing tracked verification report.")
        return
    try:
        data = json.loads(ver_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"{rel}/outputs/verification.json: invalid JSON ({exc}).")
        return

    if not isinstance(data, dict):
        errors.append(f"{rel}/outputs/verification.json: root must be a JSON object.")
        return
    for key in ("passed", "total", "elapsed_s", "checks"):
        if key not in data:
            errors.append(f"{rel}/outputs/verification.json: missing required key '{key}'.")
    checks = data.get("checks")
    if not isinstance(checks, list) or not checks:
        errors.append(f"{rel}/outputs/verification.json: 'checks' must be a non-empty list.")
        return
    ok_count = 0
    for idx, item in enumerate(checks):
        if not isinstance(item, dict):
            errors.append(f"{rel}/outputs/verification.json: checks[{idx}] must be an object.")
            continue
        if not isinstance(item.get("ok"), bool):
            errors.append(
                f"{rel}/outputs/verification.json: checks[{idx}] must define boolean 'ok'."
            )
        elif item["ok"]:
            ok_count += 1
        if not isinstance(item.get("name"), str) or not item["name"].strip():
            errors.append(f"{rel}/outputs/verification.json: checks[{idx}] missing 'name'.")
        if not isinstance(item.get("detail"), str):
            errors.append(f"{rel}/outputs/verification.json: checks[{idx}] missing 'detail'.")

    total = data.get("total")
    passed = data.get("passed")
    elapsed_s = data.get("elapsed_s")
    if not isinstance(total, int) or total != len(checks):
        errors.append(
            f"{rel}/outputs/verification.json: 'total' ({total}) "
            f"must equal len(checks) ({len(checks)})."
        )
    if not isinstance(passed, int) or passed != ok_count or passed != len(checks):
        errors.append(
            f"{rel}/outputs/verification.json: 'passed' ({passed}) "
            f"must equal all {len(checks)} passing checks ({ok_count} ok)."
        )
    if not isinstance(elapsed_s, (int, float)) or isinstance(elapsed_s, bool) or elapsed_s < 0:
        errors.append(
            f"{rel}/outputs/verification.json: 'elapsed_s' ({elapsed_s!r}) "
            "must be a non-negative number."
        )


def count_code_lines(path: pathlib.Path) -> int:
    """Count non-blank, non-comment, non-docstring lines in a Python file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    docstring_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                stmt = node.body[0]
                start = stmt.lineno
                end = stmt.end_lineno or start
                docstring_lines.update(range(start, end + 1))

    code_lines: set[int] = set()
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for tok_type, _tok_str, (srow, _scol), _end, _line in tokens:
        if tok_type in {
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
            tokenize.ENCODING,
            tokenize.ENDMARKER,
        }:
            continue
        if srow not in docstring_lines:
            code_lines.add(srow)
    return len(code_lines)


def imported_modules(path: pathlib.Path) -> set[str]:
    """Return dotted module names imported by a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def check_astrolab_imports(errors: list[str]) -> list[str]:
    """Verify astrolab/ never imports from reproductions/ and return public component names."""
    public_components: list[str] = []
    for py_file in sorted(ASTROLAB_DIR.glob("*.py")):
        if py_file.stem != "__init__" and not py_file.stem.startswith("_"):
            public_components.append(f"astrolab.{py_file.stem}")
        for mod in imported_modules(py_file):
            if mod == "reproductions" or mod.startswith("reproductions."):
                errors.append(f"{py_file.relative_to(ROOT)}: forbidden upward import '{mod}'.")
    return public_components


def check_reproductions(
    taxonomy: dict, public_components: list[str], errors: list[str]
) -> dict[str, list[str]]:
    """Validate all reproduction folders, metadata, imports, sizes, and method links."""
    fan_in: dict[str, list[str]] = {comp: [] for comp in public_components}
    repro_folders = sorted(
        p for p in REPRO_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")
    )

    if not repro_folders:
        print("Reproductions: 0 (lab initialized cleanly)")
        return fan_in

    valid_tags = set(taxonomy["tags"])
    valid_statuses = set(taxonomy["statuses"])
    valid_evidence = set(taxonomy["evidence_levels"])

    for folder in repro_folders:
        rel = folder.relative_to(ROOT)
        for item in folder.iterdir():
            if item.name.startswith("."):
                continue
            if item.is_dir():
                if item.name not in ALLOWED_REPRO_DIRS | IGNORED_REPRO_DIRS:
                    errors.append(f"{rel}: unexpected subdirectory '{item.name}'.")
            elif item.name not in ALLOWED_REPRO_FILES:
                errors.append(f"{rel}: unexpected file '{item.name}'.")

        meta_path = folder / "meta.yaml"
        if not meta_path.exists():
            errors.append(f"{rel}: missing meta.yaml.")
            continue

        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        missing = sorted(REQUIRED_META_KEYS - set(meta.keys()))
        if missing:
            errors.append(f"{rel}/meta.yaml: missing required keys {missing}.")
            continue

        for tag in meta["tags"]:
            if tag not in valid_tags:
                errors.append(f"{rel}/meta.yaml: unknown tag '{tag}'.")
        if meta["status"] not in valid_statuses:
            errors.append(f"{rel}/meta.yaml: invalid status '{meta['status']}'.")
        if meta["evidence_level"] not in valid_evidence:
            errors.append(f"{rel}/meta.yaml: invalid evidence_level '{meta['evidence_level']}'.")

        for field in ("summary", "setup", "description", "paper_scale"):
            if isinstance(meta.get(field), str):
                check_markdown_math_hygiene(meta[field], f"{rel}/meta.yaml:{field}", errors)

        plan_path = folder / "plan.md"
        if plan_path.exists():
            check_markdown_math_hygiene(
                plan_path.read_text(encoding="utf-8"), f"{rel}/plan.md", errors
            )

        check_verification_json(folder, rel, errors)

        if "caveats" in meta:
            caveats = meta["caveats"]
            if not isinstance(caveats, list) or not all(
                isinstance(c, str) and c.strip() for c in caveats
            ):
                errors.append(f"{rel}/meta.yaml: caveats must be a list of non-empty strings.")
            else:
                for idx, item in enumerate(caveats):
                    check_markdown_math_hygiene(item, f"{rel}/meta.yaml:caveats[{idx}]", errors)

        for comp in meta["components"]:
            if comp not in public_components:
                errors.append(f"{rel}/meta.yaml: unknown public component '{comp}'.")
            else:
                fan_in[comp].append(folder.name)

        for method_rel in meta["methods"]:
            if not (ROOT / method_rel).exists():
                errors.append(f"{rel}/meta.yaml: linked method card '{method_rel}' missing.")

        for out_item in meta["outputs"]:
            out_path = folder / out_item["path"]
            if not out_path.exists():
                errors.append(f"{rel}/meta.yaml: declared output '{out_item['path']}' missing.")
            elif out_path.stat().st_size > MAX_FILE_BYTES:
                errors.append(f"{rel}/{out_item['path']}: exceeds 2 MiB limit.")

        ref_dir = folder / "reference"
        declared_refs = {r["path"]: r for r in meta.get("references", [])}
        if ref_dir.exists():
            for ref_file in ref_dir.rglob("*"):
                if ref_file.is_file():
                    ref_rel = str(ref_file.relative_to(folder))
                    if ref_rel not in declared_refs or not declared_refs[ref_rel].get("source"):
                        errors.append(
                            f"{rel}/{ref_rel}: reference file missing declared 'source' "
                            "in meta.yaml."
                        )
                    if ref_file.stat().st_size > MAX_FILE_BYTES:
                        errors.append(f"{rel}/{ref_rel}: exceeds 2 MiB limit.")

        if "cold_run_reference" in meta or "cold_run_reference_files" in meta:
            crf = meta.get("cold_run_reference_files")
            crr = meta.get("cold_run_reference")
            if not isinstance(crr, str) or not crr.strip():
                errors.append(
                    f"{rel}/meta.yaml: cold_run_reference must be a non-empty string rationale "
                    "paired with cold_run_reference_files."
                )
            if not isinstance(crf, list) or not crf or not all(isinstance(x, str) for x in crf):
                errors.append(
                    f"{rel}/meta.yaml: cold_run_reference requires a non-empty list of paths "
                    "in cold_run_reference_files."
                )
            else:
                for ref_rel in crf:
                    try:
                        resolve_cold_reference_file(folder, ref_rel)
                    except ValueError as exc:
                        errors.append(f"{rel}/meta.yaml: {exc}")
                        continue
                    if ref_rel not in declared_refs:
                        errors.append(
                            f"{rel}/meta.yaml: cold_run_reference_files entry '{ref_rel}' "
                            "must be declared in references."
                        )

        for py_name in ("main.py", "figures.py", "verify.py"):
            py_path = folder / py_name
            if not py_path.exists():
                errors.append(f"{rel}: missing required file '{py_name}'.")
                continue
            for mod in imported_modules(py_path):
                if mod == "reproductions" or mod.startswith("reproductions."):
                    errors.append(
                        f"{rel}/{py_name}: cross-reproduction import '{mod}' is forbidden."
                    )

        main_lines = count_code_lines(folder / "main.py") if (folder / "main.py").exists() else 0
        fig_lines = (
            count_code_lines(folder / "figures.py") if (folder / "figures.py").exists() else 0
        )
        ver_lines = count_code_lines(folder / "verify.py") if (folder / "verify.py").exists() else 0
        if main_lines > 400 and not meta.get("budget_note"):
            errors.append(
                f"{rel}/main.py: {main_lines} counted lines (>400) without budget_note "
                "in meta.yaml."
            )
        print(
            f"  {folder.name:36} status={meta['status']:11} {meta['evidence_level']} "
            f"lines(main/fig/ver)={main_lines}/{fig_lines}/{ver_lines}"
        )

    return fan_in


def main() -> int:
    """Run all AstroLab metadata, structure, and dependency checks."""
    errors: list[str] = []
    taxonomy = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
    public_components = check_astrolab_imports(errors)
    fan_in = check_reproductions(taxonomy, public_components, errors)

    if METHODS_DIR.exists():
        for m_path in sorted(METHODS_DIR.glob("*.md")):
            if m_path.name in {"INDEX.md", "TEMPLATE.md"}:
                continue
            check_markdown_math_hygiene(
                m_path.read_text(encoding="utf-8"),
                str(m_path.relative_to(ROOT)),
                errors,
            )

    if public_components:
        print("\nComponent fan-in:")
        for comp, users in sorted(fan_in.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            print(f"  {comp:32} {len(users)} uses ({', '.join(users) or '-'})")

    if errors:
        print("\nFAILED checks:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("\nAll AstroLab structural and metadata checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
