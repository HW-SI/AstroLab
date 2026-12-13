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
