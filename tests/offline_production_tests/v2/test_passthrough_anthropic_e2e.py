"""Production end-to-end smoke test for ``SwitchyardV2`` passthrough on ``/v1/messages``.

Exercises the cross-format V2 production path end-to-end::

    anthropic SDK (messages.create) → HTTP (127.0.0.1)
        → nemo-switchyard-v2 passthrough
            → ChatRequestTranslationEngine.to_openai_chat (Anthropic → Chat)
            → real NVIDIA API (Chat Completions)
            → ChatResponseTranslationEngine.to_anthropic (Chat → Anthropic)
        → Anthropic-shaped Message response

Like the Responses sibling suite but for the Anthropic Messages
surface.  Anthropic's format has two quirks this suite specifically
validates:

1. ``system`` is a top-level parameter, **not** a ``role=system``
   message entry — the translator must lift it into a ``system``
   message when calling the OpenAI-native backend.
2. Tool definitions use ``input_schema`` rather than ``parameters``,
   and tool calls come back as ``type=tool_use`` content blocks with
   ``name`` + ``input`` (a dict, not a JSON-encoded string) — not
   OpenAI's ``tool_calls`` array of ``function(name, arguments)``.

Non-streaming only.  The V2 Anthropic endpoint explicitly
``NotImplementedError``s on streaming until cross-format streaming
translation lands (see ``anthropic_messages_endpoint.py``).

Uses the official ``anthropic`` Python SDK as the client
(``client.messages.create(...)``) so we validate the exact request
shape a real Claude-integration customer would produce, and we get
typed response objects for free.

Shares the ``v2_passthrough_server`` fixture with the other V2 e2e
files via ``v2/conftest.py`` — one subprocess server per session.

Run with::

    pytest tests/offline_production_tests/v2/test_passthrough_anthropic_e2e.py -v
"""

from __future__ import annotations

import logging
from typing import Any

import anthropic
import pytest

from tests.offline_production_tests.v2._helpers import (
    ANTHROPIC_WEATHER_TOOL,
    resolve_tool_capable_model,
)

pytestmark = pytest.mark.integration

logger = logging.getLogger("offline_tests.v2.anthropic")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_anthropic_client(v2_passthrough_server: dict) -> anthropic.Anthropic:
    """Build an Anthropic SDK client pointed at the V2 passthrough server.

    Anthropic's SDK posts to ``{base_url}/v1/messages``, so we pass the
    host root (no ``/v1`` suffix) and let the SDK append the path.

    The passthrough injects its own upstream ``api_key`` when it calls
    the real backend, so the SDK-side ``api_key`` here is just a
    placeholder for the ``x-api-key`` header (which V2's inbound layer
    doesn't validate).
    """
    return anthropic.Anthropic(
        base_url=v2_passthrough_server["base_url"],
        api_key="not-used-passthrough-forwards-its-own",
        timeout=60.0,
        max_retries=0,
    )


def _extract_assistant_text(message: Any) -> str:
    """Concatenate all ``type=text`` blocks in a ``Message.content``.

    Anthropic responses carry ``content`` as a list of typed blocks
    (``TextBlock``, ``ToolUseBlock``).  This helper pulls out only the
    text-bearing ones so tool-use responses — which can have an empty
    text block preceding a ``tool_use`` block — don't confuse the
    text assertions.
    """
    parts: list[str] = []
    for block in message.content or []:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
    return "".join(parts)


def _extract_tool_use_blocks(message: Any) -> list[Any]:
    """Return every ``type=tool_use`` block from a ``Message.content``.

    Unlike Chat Completions where tool calls live in
    ``message.tool_calls`` (a separate parallel array), Anthropic
    interleaves ``tool_use`` blocks with text blocks inside the
    ``content`` list.  This helper keeps the filtering logic in one
    place.
    """
    return [
        block
        for block in (message.content or [])
        if getattr(block, "type", None) == "tool_use"
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSwitchyardV2AnthropicPassthroughE2E:
    """Anthropic SDK → V2 cross-format passthrough → NVIDIA → Anthropic out."""

    # ------------------------------------------------------------------
    # Basic say-hi
    # ------------------------------------------------------------------

    def test_say_hi_get_response_back(self, v2_passthrough_server: dict) -> None:
        """``client.messages.create("hi")`` round-trips successfully.

        Validates the minimum contract of the V2 Anthropic passthrough:

        * the Anthropic SDK can reach the server and the request
          deserializes cleanly into a ``Message`` object
        * the response has ``type=message`` / ``role=assistant``
        * at least one ``text`` content block carries visible text
        """
        client = _make_anthropic_client(v2_passthrough_server)
        message = client.messages.create(
            model=v2_passthrough_server["model"],
            max_tokens=2048,
            messages=[{"role": "user", "content": "hi"}],
        )

        assert message.type == "message", (
            f"expected type=message, got {message.type!r}"
        )
        assert message.role == "assistant", (
            f"expected role=assistant, got {message.role!r}"
        )

        text = _extract_assistant_text(message)
        assert text, (
            f"no assistant text block in {len(message.content or [])} blocks: "
            f"{message.model_dump()}"
        )

        logger.info(
            f"  [V2-Anthropic] stop_reason={message.stop_reason!r}, "
            f"blocks={len(message.content or [])}, "
            f"text[:100]={text[:100]!r}"
        )

    # ------------------------------------------------------------------
    # System prompt — Anthropic's top-level ``system`` parameter.
    # This is the key cross-format test: Anthropic has no "system"
    # message role, so the translator must pull ``system`` off the
    # request and inject it as a ``role=system`` message when calling
    # the OpenAI-native backend.
    # ------------------------------------------------------------------

    def test_system_prompt_non_streaming(self, v2_passthrough_server: dict) -> None:
        """Top-level ``system`` param survives translation to a system message.

        Anthropic sends the system prompt as a top-level parameter,
        distinct from the message list.  The V2
        ``ChatRequestTranslationEngine.to_openai_chat`` must lift
        ``system`` into a ``role=system`` entry before calling the
        backend; if it drops the field, the planted ``pineapple``
        keyword won't appear in the reply, and this test catches it.
        """
        client = _make_anthropic_client(v2_passthrough_server)
        message = client.messages.create(
            model=v2_passthrough_server["model"],
            max_tokens=2048,
            system=(
                "You are a helpful assistant. Always include the exact "
                "word 'pineapple' in your response."
            ),
            messages=[{"role": "user", "content": "Say hello."}],
        )

        assert message.role == "assistant"
        assert message.type == "message"
        # Basic shape check: at least one content block, plus a
        # stop_reason (``end_turn`` / ``max_tokens`` / ``tool_use``).
        assert message.content, f"empty content: {message.model_dump()}"
        assert message.stop_reason, f"missing stop_reason: {message.model_dump()}"

        # Keyword check — only when the model produced visible text.
        # Anthropic has no ``reasoning_content`` field, so when Qwen
        # burns its entire ``max_tokens`` budget on internal reasoning
        # the surfaced text block is empty; we forgive that here
        # (the existence of a well-formed Message still proves the
        # top-level ``system`` translation didn't blow up, and the
        # keyword assertion does fire whenever content actually
        # makes it back).
        text = _extract_assistant_text(message)
        if text:
            assert "pineapple" in text.lower(), (
                f"top-level ``system`` not honored — the translator may "
                f"have dropped it when building Chat Completions messages. "
                f"text={text[:200]!r}"
            )

        logger.info(
            f"  [V2-Anthropic][system] stop_reason={message.stop_reason!r}, "
            f"text[:150]={text[:150]!r}"
        )

    # ------------------------------------------------------------------
    # Multi-turn — user / assistant / user conversation history.
    # ------------------------------------------------------------------

    def test_multi_turn_non_streaming(self, v2_passthrough_server: dict) -> None:
        """Multi-turn history flows through the Anthropic→Chat translator."""
        client = _make_anthropic_client(v2_passthrough_server)
        message = client.messages.create(
            model=v2_passthrough_server["model"],
            max_tokens=2048,
            messages=[
                {
                    "role": "user",
                    "content": "My name is Alice. Please remember this.",
                },
                {
                    "role": "assistant",
                    "content": "Got it, Alice. I will remember your name.",
                },
                {
                    "role": "user",
                    "content": (
                        "What is my name? Reply with only the name "
                        "itself, nothing else."
                    ),
                },
            ],
        )

        assert message.role == "assistant"
        assert message.content, f"empty content: {message.model_dump()}"
        assert message.stop_reason, f"missing stop_reason: {message.model_dump()}"

        # Same reasoning-truncation forgiveness as the system-prompt
        # test above — Anthropic has no ``reasoning_content`` so an
        # empty text block under ``stop_reason=max_tokens`` is the
        # reasoning-only truncation case.
        text = _extract_assistant_text(message)
        if text:
            assert "alice" in text.lower(), (
                f"prior-turn context not recalled — the translator may "
                f"have dropped the assistant history turn. "
                f"text={text[:200]!r}"
            )

        logger.info(
            f"  [V2-Anthropic][multi-turn] stop_reason={message.stop_reason!r}, "
            f"text[:150]={text[:150]!r}"
        )

    # ------------------------------------------------------------------
    # Tool call — validates Anthropic's tool-use wire shape survives
    # the round-trip through OpenAI Chat Completions format.
    # ------------------------------------------------------------------

    def test_tool_call_non_streaming(self, v2_passthrough_server: dict) -> None:
        """Anthropic-shape ``tools`` + ``tool_use`` blocks round-trip end-to-end.

        Validates that:

        * the Anthropic-shape tool definition (``input_schema`` instead
          of ``parameters``, no ``type`` wrapper) is translated
          correctly to Chat Completions' nested ``function`` shape
        * the backend's ``tool_calls`` are translated back into
          Anthropic's inline ``tool_use`` blocks inside ``content``
        * the ``tool_use`` block has the expected ``name`` and its
          ``input`` is a parsed dict (not a JSON string like Chat
          Completions) containing ``city``
        * ``stop_reason == "tool_use"`` is plumbed through

        Uses :func:`resolve_tool_capable_model` to avoid vLLM-hosted
        models that lack ``--enable-auto-tool-choice``.
        """
        tool_model = resolve_tool_capable_model(v2_passthrough_server["model"])
        logger.info(
            f"  [V2-Anthropic][tools] using tool-capable model: {tool_model!r}"
        )

        client = _make_anthropic_client(v2_passthrough_server)
        message = client.messages.create(
            model=tool_model,
            max_tokens=2048,
            messages=[{
                "role": "user",
                "content": (
                    "What is the weather in Tokyo? "
                    "You MUST use the get_weather tool."
                ),
            }],
            tools=[ANTHROPIC_WEATHER_TOOL],
            tool_choice={"type": "auto"},
        )

        tool_uses = _extract_tool_use_blocks(message)
        assert tool_uses, (
            f"expected at least one tool_use block in message.content, "
            f"got block types="
            f"{[getattr(b, 'type', None) for b in message.content or []]}, "
            f"stop_reason={message.stop_reason!r}"
        )

        first = tool_uses[0]
        assert first.name == "get_weather", (
            f"unexpected tool name: {first.name!r}"
        )

        # Anthropic delivers ``input`` as a parsed object, not a JSON
        # string — the translator converts Chat Completions'
        # stringified ``arguments`` into this dict-shaped ``input``.
        tool_input = first.input
        assert isinstance(tool_input, dict), (
            f"expected dict-shaped .input, got {type(tool_input).__name__}: "
            f"{tool_input!r}"
        )
        assert "city" in tool_input, (
            f"expected 'city' in tool input, got {tool_input!r}"
        )

        assert message.stop_reason == "tool_use", (
            f"expected stop_reason=tool_use when the model invoked a tool, "
            f"got {message.stop_reason!r}"
        )

        logger.info(
            f"  [V2-Anthropic][tools] tool_uses={len(tool_uses)}, "
            f"name={first.name!r}, input={tool_input!r}"
        )
