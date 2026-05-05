# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression guard for stale Python module-path references in source code.

PR #22 fixed two docstring cross-references that pointed at module paths
deleted by the ``nemo_switchyard`` → ``switchyard`` rename and the V1 →
V2 cleanup. The bug shipped because the original PR (#12) was 100 files
and reviewers couldn't catch every stray ``:class:`` / ``:mod:`` /
``:func:`` reference.

Runtime tests don't catch this class of bug — broken docstring paths
don't fail at import or at request time, only when someone follows the
reference (Sphinx build, IDE go-to-definition, copying the path into an
import). Hence this dedicated source-scan test.

Patterns checked:

* ``switchyard.core.`` — intermediate V2 path that was flattened into
  ``switchyard.lib.`` / ``switchyard.cli.`` during the open-source
  cleanup. No file in the current tree should reference it.
* ``switchyard.foundation`` — pre-rename V2 sub-package. Renamed to
  ``switchyard.lib`` in the same cleanup.
* ``nemo_switchyard.`` — original Python package name. Renamed to
  ``switchyard``. ``test_cli_stale_names.py`` covers user-facing CLI
  strings (``nemo-switchyard`` with a dash); this guards Python-import
  paths (``nemo_switchyard`` with an underscore).
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Substrings that must not appear in any source file under switchyard/.
_STALE_PATH_PATTERNS = (
    "switchyard.core.",
    "switchyard.foundation",
    "nemo_switchyard.",
)

# Repo root: tests/<this file> → tests/ → repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE_ROOT = _REPO_ROOT / "switchyard"


def _all_source_files() -> list[Path]:
    """Every ``.py`` file under the ``switchyard/`` package."""
    return sorted(_PACKAGE_ROOT.rglob("*.py"))


@pytest.mark.parametrize("pattern", _STALE_PATH_PATTERNS)
def test_no_stale_module_paths_in_package(pattern: str) -> None:
    """No source file under ``switchyard/`` may contain *pattern*.

    Failure message lists every offending ``file:line`` so the fix is a
    one-shot edit pass, not a repeated test-fail / fix / test-fail cycle.
    """
    offenders: list[str] = []
    for path in _all_source_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern in line:
                rel = path.relative_to(_REPO_ROOT)
                offenders.append(f"{rel}:{lineno}: {line.strip()}")

    assert not offenders, (
        f"Found {len(offenders)} stale reference(s) to {pattern!r}:\n  "
        + "\n  ".join(offenders)
    )
