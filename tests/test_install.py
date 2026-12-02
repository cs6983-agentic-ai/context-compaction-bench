"""The harness runs against τ² imported from the pinned clone in ./tau2bench."""

import pathlib
import subprocess

import pytest

tau2 = pytest.importorskip("tau2")

from harness.config import TAU2_SHA  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_tau2_imported_from_pinned_clone():
    clone = (ROOT / "tau2bench").resolve()
    assert pathlib.Path(tau2.__file__).resolve().is_relative_to(clone)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == TAU2_SHA
