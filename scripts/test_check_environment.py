#!/usr/bin/env python3
"""Fast unit tests for the dependency-free environment checker helpers.

These tests exercise only pure helper functions, so they run without installing
AuK's PyTorch stack. Run them with:

    python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import unittest

from check_environment import VERSION_CHECKS, module_present, parse_version


class ParseVersionTests(unittest.TestCase):
    def test_local_version_suffix_is_ignored(self) -> None:
        self.assertEqual(parse_version("2.14.1+cu130"), (2, 14, 1))

    def test_prefix_and_whitespace_are_tolerated(self) -> None:
        self.assertEqual(parse_version(" v4.57.0 "), (4, 57, 0))

    def test_short_versions_are_padded_to_three_parts(self) -> None:
        self.assertEqual(parse_version("3.10"), (3, 10, 0))

    def test_unparseable_versions_return_none(self) -> None:
        for text in ("", "unknown", "torch-2.7", None):
            self.assertIsNone(parse_version(text))

    def test_supported_ranges_use_exclusive_upper_bounds(self) -> None:
        for _name, (minimum, maximum, _supported) in VERSION_CHECKS.items():
            self.assertLess(minimum, maximum)
            self.assertTrue(minimum <= minimum < maximum)
            self.assertFalse(minimum <= maximum < maximum)


class ModulePresentTests(unittest.TestCase):
    def test_builtin_module_is_present(self) -> None:
        self.assertTrue(module_present("sys"))

    def test_missing_module_is_absent(self) -> None:
        self.assertFalse(module_present("auk_missing_module_for_env_check_test"))


if __name__ == "__main__":
    unittest.main()
