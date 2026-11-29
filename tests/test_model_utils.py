"""Hermetic import-time check for the pure helper module ``auk.model.utils``.

The module imports ``torch`` at the top level but otherwise exposes only pure
helpers. Loading it from source with a stub ``torch`` proves the helpers are
usable without the real PyTorch stack and that importing the module pulls in no
heavy or optional dependencies. No package is installed, imported for real, or
mutated on disk.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest


UTILS_PATH = Path(__file__).resolve().parents[1] / "src" / "auk" / "model" / "utils.py"
# Dependencies that must not become import-time side effects of this pure module.
HEAVY_MODULES = ("torchaudio", "transformers", "gradio", "openai")


def test_pure_helpers_import_without_real_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Import binds the stub ``torch``, adds no heavy deps, and helpers stay pure."""
    stub_torch = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", stub_torch)
    modules_before = set(sys.modules)

    spec = importlib.util.spec_from_file_location("auk_model_utils_under_test", UTILS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # The stub (not a real PyTorch install) satisfied the top-level import, and
    # importing the module did not eagerly pull in any heavy/optional package.
    assert module.torch is stub_torch
    assert not {name for name in HEAVY_MODULES if name in set(sys.modules) - modules_before}

    # Pure helpers behave correctly with nothing but the stub in place.
    assert module.exists(None) is False
    assert module.exists(0) is True
    assert module.exists("") is True
    assert module.is_package_available("sys") is True
    assert module.is_package_available("auk_missing_module_for_utils_test") is False
