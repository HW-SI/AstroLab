"""Shared CLI output-directory helpers for AstroLab reproductions."""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_DIRS = {
    "default": "outputs",
    "test": "test_output",
    "paper": "paper_output",
}


def add_output_argument(parser: argparse.ArgumentParser) -> None:
    """Register the standard --out argument on a reproduction CLI parser."""
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination directory for generated outputs (defaults depend on --scale).",
    )


def output_directory(
    parser: argparse.ArgumentParser,
    script_file: str | Path,
    out_arg: Path | None,
    *,
    scale: str = "default",
) -> Path:
    """Resolve and create the output directory, protecting outputs/ from non-default runs."""
    script_dir = Path(script_file).resolve().parent
    protected = (script_dir / "outputs").resolve()

    if out_arg is None:
        target = (script_dir / DEFAULT_DIRS.get(scale, f"{scale}_output")).resolve()
    else:
        target = out_arg.resolve()

    if scale != "default" and (target == protected or protected in target.parents):
        parser.error(
            f"Non-default scale '{scale}' must not write inside protected directory '{protected}'."
        )

    target.mkdir(parents=True, exist_ok=True)
    return target


def resolve_cold_reference_file(repro_folder: Path, rel_ref: str) -> tuple[Path, Path]:
    """Validate a `cold_run_reference_files` path stays strictly inside `repro_folder/reference/`.

    Rejects non-strings, absolute paths, `..`/`.` traversal segments, non-`reference/`
    prefixes, symlinks resolving outside `repro_folder/reference/`, and non-regular files.

    Returns:
        Tuple `(resolved_src_file, rel_inside_reference)` where `rel_inside_reference` is
        a safe relative path under `reference/` for staging into a cold work directory.
    """
    if not isinstance(rel_ref, str) or not rel_ref.strip():
        raise ValueError("cold_run_reference_files entry must be a non-empty string.")
    if "\\" in rel_ref:
        raise ValueError(f"cold_run_reference_files entry '{rel_ref}' must use '/' separators.")
    raw_segments = rel_ref.split("/")
    raw = Path(rel_ref)
    if (
        raw.is_absolute()
        or any(part in ("..", ".", "") for part in raw_segments)
        or any(part in ("..", ".", "") for part in raw.parts)
    ):
        raise ValueError(
            f"cold_run_reference_files entry '{rel_ref}' must be a normalized relative path "
            "without '..' or '.' segments."
        )
    if len(raw.parts) < 2 or raw.parts[0] != "reference":
        raise ValueError(
            f"cold_run_reference_files entry '{rel_ref}' must lie directly under 'reference/'."
        )
    ref_dir = repro_folder / "reference"
    if ref_dir.is_symlink() or not ref_dir.is_dir():
        raise ValueError(
            f"cold_run_reference_files requires a real non-symlink directory '{ref_dir}'."
        )
    # Reject any symlink along the path from reference/ down to the target file so neither
    # external escapes nor alias rewrites can occur during cold staging.
    cursor = ref_dir
    for part in raw.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(
                f"cold_run_reference_files entry '{rel_ref}' must not traverse symlinks."
            )
    ref_root = ref_dir.resolve()
    resolved = cursor.resolve()
    if not resolved.is_relative_to(ref_root) or resolved == ref_root:
        raise ValueError(
            f"cold_run_reference_files entry '{rel_ref}' resolves outside '{ref_root}'."
        )
    if not resolved.is_file():
        raise ValueError(f"cold_run_reference_files entry '{rel_ref}' does not exist as a file.")
    rel_inside_ref = Path(*raw.parts[1:])
    return resolved, rel_inside_ref
