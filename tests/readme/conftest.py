# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Markdown-docs fixture: alias ``passthrough_recipe`` → ``noop_recipe``.

Mirrors ``tests/getting_started/conftest.py``: the README's "Use as a Python
library" snippet calls ``passthrough_recipe`` and ``switchyard.call``, which
would otherwise hit a real backend. Gated on the ``--markdown-docs`` flag so
regular runs are untouched.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator

import pytest


def _markdown_docs_active(config: pytest.Config) -> bool:
    try:
        return bool(config.getoption("markdowndocs", default=False))
    except (KeyError, ValueError):
        return False


@pytest.fixture(autouse=True, scope="session")
def _markdown_docs_passthrough_to_noop(
    request: pytest.FixtureRequest,
) -> Iterator[None]:
    if not _markdown_docs_active(request.config):
        yield
        return

    from switchyard import SwitchyardRecipes

    # Guard against silent drift: the README passes `api_key=` + `base_url=` and
    # the stub below must keep accepting those even if the real signature grows.
    sig = inspect.signature(SwitchyardRecipes.passthrough_recipe)
    for kwarg in ("api_key", "base_url"):
        assert kwarg in sig.parameters, (
            f"passthrough_recipe lost the `{kwarg}` kwarg — update the snippet "
            f"in README.md and this fixture."
        )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        SwitchyardRecipes,
        "passthrough_recipe",
        staticmethod(lambda **_kwargs: SwitchyardRecipes.noop_recipe()),
    )
    try:
        yield
    finally:
        monkeypatch.undo()
