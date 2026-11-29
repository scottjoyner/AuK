#!/usr/bin/env python3
"""Check whether the active Python environment matches AuK's supported stack.

The script uses only the standard library, so it can be run before installing
AuK's dependencies. It exits with status 1 if any required check fails.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import re
import sys


# Supported ranges from the "Supported environment" section of README.md.
PYTHON_MIN = (3, 10, 0)
PYTHON_MAX = (3, 12, 0)  # Python 3.12+ is explicitly unsupported.
VERSION_CHECKS: dict[str, tuple[tuple[int, ...], tuple[int, ...], str]] = {
    # package: (minimum, exclusive maximum, human-readable range)
    "torch": ((2, 7, 0), (2, 8, 0), ">=2.7,<2.8"),
    "torchvision": ((0, 22, 0), (0, 23, 0), ">=0.22,<0.23"),
    "transformers": ((4, 52, 0), (5, 0, 0), ">=4.52,<5 (4.57 validated)"),
}
REQUIRED_MODULES = ("torchaudio", "torchdiffeq")
OPTIONAL_MODULES = ("gradio",)


def parse_version(text: str) -> tuple[int, ...] | None:
    """Extract a leading numeric version, e.g. '2.14.1+cu130' -> (2, 14, 1).

    Missing values are reported as unparseable instead of raising, so callers can
    treat an absent version like any other unsupported/missing dependency.
    """
    if not text:
        return None
    match = re.match(r"\s*v?(\d+(?:\.\d+){0,2})", text)
    if match is None:
        return None
    parts = tuple(int(part) for part in match.group(1).split("."))
    return parts + (0,) * (3 - len(parts))


def module_version(name: str) -> str | None:
    """Prefer package metadata; fall back to __version__ without requiring metadata."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        module = importlib.import_module(name)
    except Exception:  # a broken install is reported as a failed check, not a traceback
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version else None


def module_present(name: str) -> bool:
    """Check importability without importing the (potentially heavy) module."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def main() -> int:
    rows: list[tuple[str, str, str, str]] = []
    failures: list[str] = []

    python_version = sys.version_info[:3]
    python_ok = PYTHON_MIN <= python_version < PYTHON_MAX
    rows.append(
        (
            "Python",
            ".".join(str(part) for part in python_version),
            ">=3.10,<3.12 (3.10 validated)",
            "PASS" if python_ok else "FAIL",
        )
    )
    if not python_ok:
        failures.append("Python 3.10 is the validated version; 3.12+ is not supported.")

    for name, (minimum, maximum, supported) in VERSION_CHECKS.items():
        found = module_version(name)
        if found is None:
            rows.append((name, "not installed", supported, "FAIL"))
            failures.append(f"{name} is not installed; install it from pyproject.toml.")
            continue
        parsed = parse_version(found)
        ok = parsed is not None and minimum <= parsed < maximum
        rows.append((name, found, supported, "PASS" if ok else "FAIL"))
        if not ok:
            failures.append(f"{name} {found} is outside the supported range {supported}.")

    for name in REQUIRED_MODULES + OPTIONAL_MODULES:
        optional = name in OPTIONAL_MODULES
        present = module_present(name)
        rows.append(
            (
                name,
                "installed" if present else ("not installed (optional)" if optional else "not installed"),
                "optional (gradio extra)" if optional else "required",
                "PASS" if present else ("INFO" if optional else "FAIL"),
            )
        )
        if not present and not optional:
            failures.append(f"{name} is required at import time; install with 'pip install -e \".[infer]\"'.")

    widths = [max(len(row[index]) for row in [("Component", "Found", "Supported", "Status"), *rows]) for index in range(4)]
    header = ("Component", "Found", "Supported", "Status")

    def print_row(row: tuple[str, str, str, str]) -> None:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)).rstrip())

    print(f"AuK environment check (interpreter: {sys.executable})")
    print()
    print_row(header)
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print_row(row)

    if failures:
        print("\nIssues:")
        for failure in failures:
            print(f"  - {failure}")
        print("\nCreate a fresh Python 3.10 environment and follow the installation steps in README.md.")
        print("A missing optional 'gradio' only affects the Gradio demo, not core inference.")
        print(f"\nResult: FAIL ({len(failures)} issue(s))")
        return 1

    print("\nResult: PASS (all required checks succeeded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
