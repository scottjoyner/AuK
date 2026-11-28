"""Guardrails for the Python 3.10 quality-gate workflow."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


CONFLICT_MARKER = re.compile(r"^\s*(?:<<<<<<<|=======|>>>>>>>)", re.MULTILINE)


@pytest.fixture(scope="module")
def workflow_text(repo_root: Path) -> str:
    return (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_workflow_has_no_merge_conflict_markers(workflow_text: str) -> None:
    assert CONFLICT_MARKER.search(workflow_text) is None


def test_workflow_references_checker_script(workflow_text: str, repo_root: Path) -> None:
    assert "scripts/check_environment.py" in workflow_text
    assert (repo_root / "scripts" / "check_environment.py").is_file()


def test_workflow_defines_python_310_quality_gate(workflow_text: str) -> None:
    assert "quality-gate:" in workflow_text
    assert 'python-version: "3.10"' in workflow_text
