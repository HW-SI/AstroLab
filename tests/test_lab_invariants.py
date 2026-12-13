"""Core unit tests for AstroLab internal utilities and repository invariants."""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

import pytest

from astrolab._io import add_output_argument, output_directory

ROOT = pathlib.Path(__file__).resolve().parents[1]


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


def test_check_lab_passes() -> None:
    """Structural and metadata validator passes on the current repository state."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_lab.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
