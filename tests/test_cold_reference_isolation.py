"""Regression tests for strict `cold_run_reference_files` path containment."""

from __future__ import annotations

import pathlib

import pytest

from astrolab._io import resolve_cold_reference_file


def test_resolve_cold_reference_file_accepts_valid_and_rejects_escapes(
    tmp_path: pathlib.Path,
) -> None:
    repro = tmp_path / "2026_demo"
    ref_dir = repro / "reference"
    sub_dir = ref_dir / "nested"
    out_dir = repro / "outputs"
    sub_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    valid_file = ref_dir / "catalog.csv"
    valid_file.write_text("x\n1\n", encoding="utf-8")
    nested_file = sub_dir / "data.npz"
    nested_file.write_bytes(b"abc")
    secret_out = out_dir / "summary.json"
    secret_out.write_text("{}\n", encoding="utf-8")

    # Valid paths inside reference/ resolve cleanly
    src, rel = resolve_cold_reference_file(repro, "reference/catalog.csv")
    assert src == valid_file.resolve()
    assert rel == pathlib.Path("catalog.csv")

    src_n, rel_n = resolve_cold_reference_file(repro, "reference/nested/data.npz")
    assert src_n == nested_file.resolve()
    assert rel_n == pathlib.Path("nested/data.npz")

    # Path traversal out of reference/ into outputs/ must be rejected
    for bad in (
        "reference/../outputs/summary.json",
        "../outputs/summary.json",
        "outputs/summary.json",
        str(valid_file),
        "reference/./catalog.csv",
        "reference/",
        "reference/nonexistent.csv",
        "",
    ):
        with pytest.raises(ValueError):
            resolve_cold_reference_file(repro, bad)

    # Symlink inside reference/ pointing to outputs/ OR internal alias must be rejected
    escape_link = ref_dir / "sneaky.json"
    escape_link.symlink_to(secret_out)
    with pytest.raises(ValueError):
        resolve_cold_reference_file(repro, "reference/sneaky.json")

    internal_alias = ref_dir / "alias.csv"
    internal_alias.symlink_to(valid_file)
    with pytest.raises(ValueError):
        resolve_cold_reference_file(repro, "reference/alias.csv")

    # Root reference/ directory itself being a symlink to outputs/ must be rejected
    repro_sym = tmp_path / "2026_sym_root"
    sym_out = repro_sym / "outputs"
    sym_out.mkdir(parents=True)
    (sym_out / "summary.json").write_text("{}\n", encoding="utf-8")
    (repro_sym / "reference").symlink_to(sym_out)
    with pytest.raises(ValueError):
        resolve_cold_reference_file(repro_sym, "reference/summary.json")

    # End-to-end check that scripts/run_reproductions.py:run_cold rejects traversal BEFORE main.py
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_reproductions_mod",
        pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_reproductions.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    (repro / "main.py").write_text("raise AssertionError('main.py must never run')\n")
    (repro / "meta.yaml").write_text(
        'cold_run_reference: "attempt traversal"\n'
        "cold_run_reference_files:\n"
        '  - "reference/../outputs/summary.json"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        mod.run_cold(repro)
