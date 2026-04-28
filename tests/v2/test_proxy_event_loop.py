"""Tests for launch_claude proxy event-loop safety and the sync probe.

Background
----------
The original bug: ``launch_claude`` called ``asyncio.run()`` to run the
startup probe, which created and then *closed* event loop L1.  The
``AsyncAnthropic`` / ``OpenAILLMClient`` async clients were constructed
during that same ``asyncio.run()`` call, so their internal httpx connection
pools could bind to L1.

When uvicorn later created event loop L2 in a background thread and a
request arrived, ``await client.send(...)`` attempted to use connection-pool
primitives that were (silently) associated with the closed L1.  The coroutine
never resolved — no exception, no timeout, just an indefinite hang.

Fix: the probe became a synchronous ``httpx.Client`` call (no event loop
created), and ``_select_and_build_switchyard`` became a plain ``def``.
Async clients are now constructed with *no* running loop; they bind their
connection pools to uvicorn's L2 on first use.

What these tests verify
-----------------------
1. Sync probe returns the correct True/False for each HTTP status class.
2. ``_select_and_build_switchyard`` is a plain function (not ``async def``).
3. No ``asyncio.run()`` is called during switchyard construction.
4. A proxy built and started the correct way handles requests end-to-end
   without hanging (backend mocked at the call() level, no real HTTP).
5. The "old" pattern — asyncio.run() before client construction — is
   documented as a regression scenario and checked for cross-loop hang.
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import patch

import httpx
import pytest
import respx

from nemo_switchyard.foundation.infra.backends.anthropic_messages_probe import (
    probe_anthropic_messages_support_sync,
)
from nemo_switchyard.foundation.infra.live_stats_collector import LiveStatsCollector
from nemo_switchyard.foundation.launchers.claude_code_launcher import (
    _build_switchyard_translated,
    _find_free_port,
    _select_and_build_switchyard,
    _spawn_proxy_thread,
    _wait_ready,
)

_BASE_URL = "https://fake-inference.example.com/v1"
_MESSAGES_URL = "https://fake-inference.example.com/v1/messages"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _minimal_openai_completion(model: str = "test-model") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "pong"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }


# ---------------------------------------------------------------------------
# Sync probe — unit tests for every status code branch
# ---------------------------------------------------------------------------


@respx.mock
def test_sync_probe_true_on_400():
    """400 means 'route exists, body invalid' — native path should be used."""
    respx.post(_MESSAGES_URL).mock(return_value=httpx.Response(400))
    assert probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


@respx.mock
def test_sync_probe_true_on_422():
    respx.post(_MESSAGES_URL).mock(return_value=httpx.Response(422))
    assert probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


@respx.mock
def test_sync_probe_true_on_200():
    respx.post(_MESSAGES_URL).mock(return_value=httpx.Response(200, json={}))
    assert probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


@respx.mock
def test_sync_probe_false_on_404():
    """404 means the route doesn't exist — fall back to translation."""
    respx.post(_MESSAGES_URL).mock(return_value=httpx.Response(404))
    assert not probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


@respx.mock
def test_sync_probe_false_on_401():
    """401 = bad credentials — warn and fall back."""
    respx.post(_MESSAGES_URL).mock(return_value=httpx.Response(401))
    assert not probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


@respx.mock
def test_sync_probe_false_on_500():
    """5xx = backend error — safer to fall back than commit to a broken native path."""
    respx.post(_MESSAGES_URL).mock(return_value=httpx.Response(500))
    assert not probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


@respx.mock
def test_sync_probe_false_on_timeout():
    respx.post(_MESSAGES_URL).mock(side_effect=httpx.TimeoutException("timeout"))
    assert not probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


@respx.mock
def test_sync_probe_false_on_network_error():
    respx.post(_MESSAGES_URL).mock(side_effect=httpx.ConnectError("refused"))
    assert not probe_anthropic_messages_support_sync(base_url=_BASE_URL, api_key="k")


# ---------------------------------------------------------------------------
# Event-loop safety — structural assertions
# ---------------------------------------------------------------------------


def test_select_and_build_is_not_async():
    """_select_and_build_switchyard must be a plain def, not async def.

    An async def (or a wrapper over asyncio.run()) creates and closes event
    loop L1.  Async clients built afterward may bind httpx connection pools to
    L1; when uvicorn's L2 awaits them the coroutine never resolves.
    """
    assert not asyncio.iscoroutinefunction(_select_and_build_switchyard), (
        "_select_and_build_switchyard must be a plain def. "
        "Using async def or asyncio.run() here creates a loop that closes "
        "before uvicorn starts. Connection-pool primitives bound to the dead "
        "loop cause indefinite hangs on first use in uvicorn's loop."
    )


def test_no_asyncio_run_during_switchyard_construction():
    """asyncio.run() must not be called during switchyard construction.

    This is the direct structural assertion for the regression: if
    asyncio.run() is called, a loop is created and closed before uvicorn
    starts, leading to the cross-loop hang described in the module docstring.
    """
    run_calls: list = []
    original_run = asyncio.run

    def spy_run(coro, **kwargs):
        run_calls.append(coro)
        return original_run(coro, **kwargs)

    # Mock the probe so no real HTTP call is made.
    with (
        patch(
            "nemo_switchyard.foundation.launchers.claude_code_launcher.probe_anthropic_messages_support_sync",
            return_value=False,
        ),
        patch("asyncio.run", spy_run),
    ):
        _select_and_build_switchyard(
            model="test-model",
            api_key="test-key",
            base_url=_BASE_URL,
            timeout=1.0,
            reasoning_effort=None,
            collector=LiveStatsCollector(),
        )

    assert not run_calls, (
        f"asyncio.run() was called {len(run_calls)} time(s) inside "
        "_select_and_build_switchyard. This creates and closes event loop L1 "
        "before uvicorn's L2 starts. Async clients built here may bind their "
        "connection-pool primitives to L1; awaiting them in L2 hangs forever."
    )


# ---------------------------------------------------------------------------
# Integration test — proxy built correctly handles requests without hanging
# ---------------------------------------------------------------------------


def test_proxy_request_completes_not_hanging():
    """A proxy built without prior asyncio.run() must return a response, not hang.

    Regression test for event-loop contention.  We:
    1. Build the switchyard via the fixed code path (no asyncio.run).
    2. Start uvicorn in a background thread.
    3. Patch ``OpenAILLMBackend.call`` to return a canned response so no real
       upstream HTTP call is needed (the test is about proxy infrastructure,
       not the backend itself).
    4. POST to /v1/messages with a 5-second client timeout.
    5. Assert a response arrives.  A hang would surface as httpx.ReadTimeout.

    If the event-loop contention bug were present (clients built inside
    asyncio.run()), step 4 would time out because the async call in uvicorn's
    loop would await primitives bound to the now-closed startup loop.
    """
    from openai.types.chat import ChatCompletion

    from nemo_switchyard.foundation.chat_response.openai_chat import CompletionChatResponse
    from nemo_switchyard.foundation.infra.backends.openai_llm_backend import OpenAILLMBackend

    port = _find_free_port()
    collector = LiveStatsCollector()

    # Build the switchyard with no running event loop — the correct pattern.
    switchyard = _build_switchyard_translated(
        model="test-model",
        api_key="test-key",
        base_url=_BASE_URL,
        timeout=2.0,
        reasoning_effort=None,
        collector=collector,
    )

    canned = ChatCompletion.model_validate(_minimal_openai_completion())

    async def _fake_backend_call(self, ctx, request):  # noqa: ANN001
        return CompletionChatResponse(canned)

    server, thread = _spawn_proxy_thread(switchyard, port)
    try:
        assert _wait_ready(port, timeout_s=5.0), "proxy did not start within 5 s"

        # Apply the patch after startup so the server is alive, then immediately
        # fire the request.  patch.object replaces the class attribute globally,
        # so it is visible to uvicorn's thread when it dispatches the call.
        with patch.object(OpenAILLMBackend, "call", new=_fake_backend_call):
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(
                    f"http://127.0.0.1:{port}/v1/messages",
                    json={
                        "model": "test-model",
                        "max_tokens": 10,
                        "messages": [{"role": "user", "content": "ping"}],
                    },
                )

        # Any HTTP response (200 or 4xx) proves no hang occurred.
        assert resp.status_code < 600, f"unexpected status {resp.status_code}"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# Regression scenario — old pattern with asyncio.run() before construction
# ---------------------------------------------------------------------------


def test_proxy_built_after_closed_loop_documents_hang_risk():
    """Document the failure mode: build after asyncio.run() → hang risk.

    Reproduces the old code pattern:
      asyncio.run(noop)  →  L1 created then closed
      _build_switchyard_translated()  →  async clients constructed
      uvicorn in background thread  →  uses L2
      POST /v1/messages  →  client awaits in L2, but pools may reference L1

    Because an actual hang would block the test suite forever, we use a
    2-second deadline for the request thread and observe the outcome:

    - If the request times out (does NOT complete): the cross-loop hang is
      reproducible on this platform.  We mark the test as ``xfail`` with a
      meaningful message so CI reports it rather than blocking.
    - If it completes: the Python/httpx/anyio stack on this platform handles
      the cross-loop case gracefully — the test passes (xpass).

    Either way the test never actually hangs the suite.
    """
    from openai.types.chat import ChatCompletion

    from nemo_switchyard.foundation.chat_response.openai_chat import CompletionChatResponse
    from nemo_switchyard.foundation.infra.backends.openai_llm_backend import OpenAILLMBackend

    # Step 1 — close loop L1, exactly as the old launch_claude did.
    async def _noop() -> None:
        pass

    asyncio.run(_noop())

    # Step 2 — build async clients (now with no running loop, but L1 is gone).
    port = _find_free_port()
    collector = LiveStatsCollector()
    switchyard = _build_switchyard_translated(
        model="test-model",
        api_key="test-key",
        base_url=_BASE_URL,
        timeout=1.0,
        reasoning_effort=None,
        collector=collector,
    )

    canned = ChatCompletion.model_validate(_minimal_openai_completion())

    async def _fake_backend_call(self, ctx, request):  # noqa: ANN001
        return CompletionChatResponse(canned)

    server, thread = _spawn_proxy_thread(switchyard, port)
    completed = threading.Event()
    status_holder: list[int] = []

    def _make_request() -> None:
        try:
            with httpx.Client(timeout=2.0) as c:
                r = c.post(
                    f"http://127.0.0.1:{port}/v1/messages",
                    json={
                        "model": "test-model",
                        "max_tokens": 10,
                        "messages": [{"role": "user", "content": "ping"}],
                    },
                )
            status_holder.append(r.status_code)
        except Exception:
            pass
        finally:
            completed.set()

    try:
        assert _wait_ready(port, timeout_s=5.0), "proxy did not start"

        with patch.object(OpenAILLMBackend, "call", new=_fake_backend_call):
            t = threading.Thread(target=_make_request, daemon=True)
            t.start()
            finished_in_time = completed.wait(timeout=2.5)

        if not finished_in_time:
            # Cross-loop hang reproduced on this platform — mark xfail so CI
            # reports it as a known failure rather than a blocking hang.
            pytest.xfail(
                "Request did not complete within 2.5 s after asyncio.run() was "
                "called before client construction. This confirms the cross-loop "
                "hang bug is reproducible on this Python/httpx/anyio version. "
                "The fix (sync probe, no asyncio.run before build) prevents this."
            )
        # If it finished — the platform doesn't exhibit the bug.  Pass.
        assert status_holder, "request thread exited without recording a status"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
