"""Core unit tests for AstroLab internal utilities and repository invariants."""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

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
    ]
    for sample in bad_cases:
        errs = []
        check_lab.check_markdown_math_hygiene(sample, "bad", errs)
        assert errs, f"Expected hygiene failure for: {sample}"
