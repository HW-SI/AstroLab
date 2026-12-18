"""Cold --scale test runner for AstroLab reproductions."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPRO_DIR = ROOT / "reproductions"
COPY_FILES = ("main.py", "figures.py", "verify.py", "meta.yaml", "plan.md", "README.md")


def run_cold(repro_folder: pathlib.Path) -> None:
    """Copy allowed files (excluding outputs/) to a temp dir and run test + verify."""
    meta = yaml.safe_load((repro_folder / "meta.yaml").read_text(encoding="utf-8"))
    need_ref = bool(meta.get("cold_run_reference"))

    with tempfile.TemporaryDirectory(prefix=f"astrolab_cold_{repro_folder.name}_") as tmp:
        tmp_path = pathlib.Path(tmp)
        work = tmp_path / repro_folder.name
        work.mkdir()
        out_dir = tmp_path / "cold_out"

        for name in COPY_FILES:
            src = repro_folder / name
            if src.exists():
                shutil.copy2(src, work / name)

        if need_ref and (repro_folder / "reference").exists():
            shutil.copytree(repro_folder / "reference", work / "reference")

        print(f"[cold] {repro_folder.name}: main.py --scale test")
        subprocess.run(
            [sys.executable, str(work / "main.py"), "--scale", "test", "--out", str(out_dir)],
            check=True,
            cwd=work,
        )
        # Copy reference/ only after main.py completes so main.py cannot secretly read it,
        # while verify.py can run all external-benchmark comparisons cleanly.
        if (repro_folder / "reference").exists() and not (work / "reference").exists():
            shutil.copytree(repro_folder / "reference", work / "reference")
        print(f"[cold] {repro_folder.name}: verify.py")
        verify_cmd = [sys.executable, str(work / "verify.py"), "--out", str(out_dir)]
        if "--skip-cold-test" in (work / "verify.py").read_text(encoding="utf-8"):
            # run_cold already executed an isolated --scale test run above.
            verify_cmd.append("--skip-cold-test")
        subprocess.run(
            verify_cmd,
            check=True,
            cwd=work,
        )


def main() -> int:
    """Run all (or selected) reproductions cold at --scale test."""
    parser = argparse.ArgumentParser(description="Cold test runner for AstroLab reproductions.")
    parser.add_argument(
        "names",
        nargs="*",
        help="Optional reproduction folder names to run; defaults to all reproductions.",
    )
    args = parser.parse_args()

    folders = sorted(p for p in REPRO_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))
    if args.names:
        wanted = set(args.names)
        folders = [f for f in folders if f.name in wanted]
        missing = wanted - {f.name for f in folders}
        if missing:
            parser.error(f"Unknown reproduction folder(s): {sorted(missing)}")

    if not folders:
        print("No reproductions to run yet.")
        return 0

    for folder in folders:
        run_cold(folder)

    print(f"All {len(folders)} reproduction cold test(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
