"""Pure-behaviour tests for scripts/check_environment.py.

Every external input (interpreter version, installed packages, import machinery)
is faked, so these tests never inspect or mutate the real environment.
"""

from __future__ import annotations

import importlib.metadata
from types import SimpleNamespace

import pytest


GOOD_VERSIONS = {"torch": "2.7.1", "torchvision": "0.22.0", "transformers": "4.57.3"}
DEFAULT_PRESENT = {"torchaudio": True, "torchdiffeq": True, "gradio": False}


def fake_environment(
    monkeypatch: pytest.MonkeyPatch,
    checker,
    *,
    version_info: tuple[int, int, int] = (3, 10, 0),
    versions: dict[str, str | None] | None = None,
    present: dict[str, bool] | None = None,
) -> None:
    """Replace all environment-dependent inputs of ``checker.main``."""
    resolved_versions = {**GOOD_VERSIONS, **(versions or {})}
    resolved_present = {**DEFAULT_PRESENT, **(present or {})}
    monkeypatch.setattr(
        checker,
        "sys",
        SimpleNamespace(version_info=version_info, executable="/fake/bin/python"),
    )
    monkeypatch.setattr(checker, "module_version", lambda name: resolved_versions.get(name))
    monkeypatch.setattr(checker, "module_present", lambda name: resolved_present.get(name, False))


def row_for(output: str, component: str) -> str:
    """Return the table row whose first cell is ``component``."""
    for line in output.splitlines():
        if line.split(maxsplit=1) and line.split(maxsplit=1)[0] == component:
            return line
    raise AssertionError(f"no row for {component!r} in output:\n{output}")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2.14.1+cu130", (2, 14, 1)),
        ("v2.7", (2, 7, 0)),
        ("  0.22.0rc1", (0, 22, 0)),
        ("4", (4, 0, 0)),
        ("2.7.1.9", (2, 7, 1)),
        ("3.12.0", (3, 12, 0)),
        ("", None),
        ("not-a-version", None),
        ("vX", None),
        (".7.1", None),
    ],
)
def test_parse_version(checker, text: str, expected: tuple[int, ...] | None) -> None:
    assert checker.parse_version(text) == expected


@pytest.mark.parametrize(
    ("version_info", "expected_status", "expected_rc"),
    [
        ((3, 9, 9), "FAIL", 1),
        ((3, 10, 0), "PASS", 0),
        ((3, 11, 9), "PASS", 0),
        ((3, 12, 0), "FAIL", 1),
        ((3, 14, 0), "FAIL", 1),
    ],
)
def test_python_version_range(
    monkeypatch,
    capsys,
    checker,
    version_info: tuple[int, int, int],
    expected_status: str,
    expected_rc: int,
) -> None:
    fake_environment(monkeypatch, checker, version_info=version_info)

    assert checker.main() == expected_rc
    output = capsys.readouterr().out
    assert row_for(output, "Python").endswith(expected_status)
    assert ".".join(str(part) for part in version_info) in row_for(output, "Python")


@pytest.mark.parametrize(
    ("package", "found", "expected_status"),
    [
        ("torch", "2.7.1+cu128", "PASS"),
        ("torch", "2.6.9", "FAIL"),
        ("torch", "2.8.0", "FAIL"),
        ("torchvision", "0.22.0", "PASS"),
        ("torchvision", "0.23.0", "FAIL"),
        ("transformers", "4.57.3", "PASS"),
        ("transformers", "4.51.0", "FAIL"),
        ("transformers", "5.0.0", "FAIL"),
        ("torch", "unparseable", "FAIL"),
        ("torch", None, "FAIL"),
    ],
)
def test_dependency_version_ranges(monkeypatch, capsys, checker, package: str, found: str | None, expected_status: str) -> None:
    fake_environment(monkeypatch, checker, versions={package: found})

    assert checker.main() == (0 if expected_status == "PASS" else 1)
    output = capsys.readouterr().out
    assert row_for(output, package).endswith(expected_status)
    if found is not None:
        assert found in row_for(output, package)
    else:
        assert "not installed" in row_for(output, package)


@pytest.mark.parametrize(
    ("package", "found"),
    [
        ("torch", "2.7.0"),
        ("transformers", "4.52.0"),
    ],
)
def test_minimum_version_boundary_is_inclusive(monkeypatch, capsys, checker, package: str, found: str) -> None:
    """An exact minimum, with no patch-level suffix, satisfies the range."""
    fake_environment(monkeypatch, checker, versions={package: found})

    assert checker.main() == 0
    row = row_for(capsys.readouterr().out, package)
    assert found in row
    assert row.endswith("PASS")


def test_module_version_prefers_distribution_metadata(monkeypatch, checker) -> None:
    def forbidden_import(name: str):
        raise AssertionError(f"__version__ fallback must not run for {name!r}")

    monkeypatch.setattr(
        checker,
        "importlib",
        SimpleNamespace(
            metadata=SimpleNamespace(
                version=lambda name: "2.7.1",
                PackageNotFoundError=importlib.metadata.PackageNotFoundError,
            ),
            import_module=forbidden_import,
            util=SimpleNamespace(find_spec=lambda name: None),
        ),
    )

    assert checker.module_version("torch") == "2.7.1"


def test_module_version_falls_back_to_dunder_version(monkeypatch, checker) -> None:
    def missing_metadata(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(
        checker,
        "importlib",
        SimpleNamespace(
            metadata=SimpleNamespace(
                version=missing_metadata,
                PackageNotFoundError=importlib.metadata.PackageNotFoundError,
            ),
            import_module=lambda name: SimpleNamespace(__version__="0.2.4"),
            util=SimpleNamespace(find_spec=lambda name: None),
        ),
    )

    assert checker.module_version("torchdiffeq") == "0.2.4"


@pytest.mark.parametrize("module", [SimpleNamespace(), SimpleNamespace(__version__="")])
def test_module_version_without_version_returns_none(monkeypatch, checker, module) -> None:
    def missing_metadata(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(
        checker,
        "importlib",
        SimpleNamespace(
            metadata=SimpleNamespace(
                version=missing_metadata,
                PackageNotFoundError=importlib.metadata.PackageNotFoundError,
            ),
            import_module=lambda name: module,
            util=SimpleNamespace(find_spec=lambda name: None),
        ),
    )

    assert checker.module_version("torchaudio") is None


def test_module_version_broken_install_returns_none(monkeypatch, checker) -> None:
    def missing_metadata(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    def broken_import(name: str):
        raise RuntimeError("broken install")

    monkeypatch.setattr(
        checker,
        "importlib",
        SimpleNamespace(
            metadata=SimpleNamespace(
                version=missing_metadata,
                PackageNotFoundError=importlib.metadata.PackageNotFoundError,
            ),
            import_module=broken_import,
            util=SimpleNamespace(find_spec=lambda name: None),
        ),
    )

    assert checker.module_version("torch") is None


@pytest.mark.parametrize(
    ("find_spec_result", "expected"),
    [
        (object(), True),
        (None, False),
        (ImportError("missing"), False),
        (ValueError("bad parent"), False),
    ],
)
def test_module_present(monkeypatch, checker, find_spec_result: object, expected: bool) -> None:
    def find_spec(name: str):
        if isinstance(find_spec_result, Exception):
            raise find_spec_result
        return find_spec_result

    monkeypatch.setattr(checker, "importlib", SimpleNamespace(util=SimpleNamespace(find_spec=find_spec)))

    assert checker.module_present("torchaudio") is expected


@pytest.mark.parametrize(
    ("gradio_present", "expected_status", "expected_rc"),
    [(False, "INFO", 0), (True, "PASS", 0)],
)
def test_missing_optional_module_is_non_blocking(
    monkeypatch, capsys, checker, gradio_present: bool, expected_status: str, expected_rc: int
) -> None:
    fake_environment(monkeypatch, checker, present={"gradio": gradio_present})

    assert checker.main() == expected_rc
    output = capsys.readouterr().out
    assert row_for(output, "gradio").endswith(expected_status)
    assert "Result: PASS" in output


def test_absent_optional_module_row_describes_absence(monkeypatch, capsys, checker) -> None:
    """The gradio row labels a missing optional package without treating it as an issue."""
    fake_environment(monkeypatch, checker, present={"gradio": False})

    assert checker.main() == 0
    output = capsys.readouterr().out
    row = row_for(output, "gradio")
    assert "not installed (optional)" in row
    assert "optional (gradio extra)" in row
    assert row.endswith("INFO")
    assert "Issues:" not in output


@pytest.mark.parametrize("missing", ["torchaudio", "torchdiffeq"])
def test_missing_required_module_fails(monkeypatch, capsys, checker, missing: str) -> None:
    fake_environment(monkeypatch, checker, present={missing: False})

    assert checker.main() == 1
    output = capsys.readouterr().out
    assert row_for(output, missing).endswith("FAIL")
    assert f"{missing} is required at import time" in output
    assert "pip install -e" in output


def test_multiple_failures_are_counted(monkeypatch, capsys, checker) -> None:
    fake_environment(
        monkeypatch,
        checker,
        version_info=(3, 12, 0),
        versions={"torch": "2.6.0"},
        present={"torchaudio": False},
    )

    assert checker.main() == 1
    output = capsys.readouterr().out
    assert "Result: FAIL (3 issue(s))" in output
    assert output.count("\n  - ") == 3
