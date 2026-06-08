# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Markdown-docs fixtures for executing the guide's Python snippets safely.

Aliases ``passthrough_recipe`` → ``noop_recipe`` (no live backend) and stubs
``uvicorn.run`` to a no-op — the "host as HTTP server" snippet would otherwise
block the test session forever. Both are gated on the ``--markdown-docs`` flag
so regular runs are untouched.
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

    # Guard against silent drift: the guide passes `api_key=` + `base_url=` and
    # the stub below must keep accepting those even if the real signature grows.
    sig = inspect.signature(SwitchyardRecipes.passthrough_recipe)
    for kwarg in ("api_key", "base_url"):
        assert kwarg in sig.parameters, (
            f"passthrough_recipe lost the `{kwarg}` kwarg — update the snippet "
            f"in docs/GETTING_STARTED.md and this fixture."
        )

    import uvicorn

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        SwitchyardRecipes,
        "passthrough_recipe",
        staticmethod(lambda **_kwargs: SwitchyardRecipes.noop_recipe()),
    )
    # The "host as HTTP server" snippet ends in a blocking uvicorn.run(); stub it
    # so the snippet still exercises build_switchyard_app() without serving.
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_kwargs: None)
    try:
        yield
    finally:
        monkeypatch.undo()
