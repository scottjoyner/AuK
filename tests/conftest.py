"""Hermetic fixtures for the environment-checker and CI workflow tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_checker() -> ModuleType:
    """Load the standalone checker without installing or importing AuK."""
    path = REPO_ROOT / "scripts" / "check_environment.py"
    spec = importlib.util.spec_from_file_location("check_environment_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def checker() -> ModuleType:
    return _load_checker()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT
