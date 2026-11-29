"""Guard against drift between the environment checker and declared metadata.

The standalone checker hardcodes the supported version ranges so it can run
before AuK (and its dependencies) are installed. These tests make sure those
hardcoded ranges stay in sync with ``pyproject.toml`` and ``.python-version``.
Everything is read from disk as plain text, so no packages are installed or
imported and the tests are fully hermetic.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import ModuleType


def _dependency_range(pyproject_text: str, name: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the ``>=min,<max`` bounds of a core dependency as 3-tuples."""
    # Anchor on the opening quote and the package name so e.g. "torch" does not
    # accidentally match "torchaudio". The checker's parser pads short versions.
    pattern = r'^\s*"' + re.escape(name) + r'>=(?P<min>[0-9][0-9.]*),\s*<(?P<max>[0-9][0-9.]*)"'
    match = re.search(pattern, pyproject_text, re.MULTILINE)
    assert match is not None, f"no >=min,<max pin for {name!r} in pyproject.toml"

    def as_triplet(text: str) -> tuple[int, ...]:
        parts = tuple(int(part) for part in text.split("."))
        return parts + (0,) * (3 - len(parts))

    return as_triplet(match.group("min")), as_triplet(match.group("max"))


def test_checker_dependency_ranges_match_pyproject(checker: ModuleType, repo_root: Path) -> None:
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    for name, (minimum, maximum, _supported) in checker.VERSION_CHECKS.items():
        declared_min, declared_max = _dependency_range(pyproject_text, name)
        assert (minimum, maximum) == (declared_min, declared_max), (
            f"{name}: checker range {(minimum, maximum)} != pyproject range {(declared_min, declared_max)}"
        )


def test_checker_python_minimum_matches_python_version_file(checker: ModuleType, repo_root: Path) -> None:
    pinned = (repo_root / ".python-version").read_text(encoding="utf-8").strip()
    major, minor = (int(part) for part in pinned.split(".")[:2])
    assert checker.PYTHON_MIN[:2] == (major, minor)
    assert checker.PYTHON_MAX > checker.PYTHON_MIN
