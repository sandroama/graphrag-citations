"""Package CLI regression tests."""

from __future__ import annotations

import subprocess
import sys


def test_packaged_smoke_module_runs_successfully():
    """The ``graphrag-smoke`` target must exist inside the installed package."""
    process = subprocess.run(
        [sys.executable, "-m", "graphrag.cli.smoke"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert "Smoke OK" in process.stderr


def test_phase7_runner_extractor_selection_rejects_unknown_name():
    process = subprocess.run(
        [
            sys.executable,
            "scripts/run_phase7_hotpotqa.py",
            "--extractors",
            "not_an_extractor",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 2
    assert "choose from regex, title_link" in process.stderr
