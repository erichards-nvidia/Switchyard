"""Integration tests for NemoSwitchyardOrchestratorStrategy.

These tests make real LLM calls through the OpenAI Agents SDK.  They
validate that the orchestrator strategy works end-to-end with a live
backend — something unit tests with mocks cannot prove.

Tests are organised by phase so new test classes are added as each
implementation phase lands.

Prerequisites:
    - NVIDIA_API_KEY environment variable (or secrets/secrets.json)

Run with:
    # All orchestrator integration tests:
    pytest tests/offline_production_tests/test_orchestrator_strategy.py -v

    # A single class (to stay within rate limits):
    pytest tests/offline_production_tests/test_orchestrator_strategy.py -v -k TestOrchestratorDirectResponse
    pytest tests/offline_production_tests/test_orchestrator_strategy.py -v -k TestOrchestratorDelegation
"""

import pytest

from nemo_switchyard.config.nemo_switchyard_orchestrator_strategy_config import (
    ModelDescriptor,
    NemoSwitchyardOrchestratorStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    ModelConfig,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
    NemoSwitchyardOrchestratorStrategy,
)
from tests.offline_production_tests.conftest import get_nvidia_config

pytestmark = pytest.mark.integration

_nvidia = get_nvidia_config()
_skip_reason = "NVIDIA_API_KEY not set (required for orchestrator integration tests)"


def _nvidia_model_descriptor(
    model_id: str | None = None,
    description: str | None = None,
) -> ModelDescriptor:
    """Build a ModelDescriptor pointing at the NVIDIA backend."""
    return ModelDescriptor(
        model_id=model_id or _nvidia["model"],
        description=description,
        config=ModelConfig(
            backend=ModelBackendConfig(
                api_base=_nvidia["base_url"],
                api_key=_nvidia["api_key"],
            ),
        ),
    )


def _make_strategy(
    available_models: list[ModelDescriptor] | None = None,
) -> NemoSwitchyardOrchestratorStrategy:
    """Create an orchestrator strategy pointed at the NVIDIA backend."""
    return NemoSwitchyardOrchestratorStrategy(
        NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=_nvidia["model"],
            orchestrator_api_key=_nvidia["api_key"],
            orchestrator_base_url=_nvidia["base_url"],
            available_models=available_models or [],
        )
    )


def _chat_request(
    messages: list[dict],
    model: str | None = None,
) -> dict:
    """Build a minimal Chat Completions request dict."""
    return {
        "model": model or _nvidia["model"],
        "messages": messages,
    }


# ================================================================== #
# Phase 1 — Direct response, response format, system message,
#            multi-turn conversation
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorDirectResponse:
    """Real LLM calls through the orchestrator — no delegation."""

    async def test_simple_greeting(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "Say hello in one word."},
        ]))

        assert response.choices[0].message.content
        assert response.choices[0].message.role == "assistant"

    async def test_math_correctness(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "What is 15 * 3? Reply with just the number."},
        ]))

        assert "45" in response.choices[0].message.content


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorResponseFormat:
    """Validate the Chat Completions response structure from real calls."""

    async def test_response_has_required_fields(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "Say OK."},
        ]))

        assert response.id, "Response should have an id"
        assert response.object == "chat.completion"
        assert response.model
        assert response.created > 0
        assert len(response.choices) == 1
        assert response.choices[0].finish_reason == "stop"

    async def test_response_has_usage(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "What is 2+2?"},
        ]))

        assert response.usage is not None
        assert response.usage.prompt_tokens > 0
        assert response.usage.completion_tokens > 0
        assert response.usage.total_tokens == (
            response.usage.prompt_tokens + response.usage.completion_tokens
        )

    async def test_model_stored_in_context(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "Hi."},
        ]))

        assert ctx.metadata["_proxy_actual_model"] == _nvidia["model"]


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorSystemMessage:
    """Verify system messages influence orchestrator behavior."""

    async def test_system_message_changes_response_language(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "system", "content": "Always respond in French, no matter what."},
            {"role": "user", "content": "What color is the sky?"},
        ]))

        content = response.choices[0].message.content.lower()
        french_indicators = ["bleu", "ciel", "le ", "la ", "est ", "du "]
        assert any(w in content for w in french_indicators), (
            f"Expected French response, got: {content[:200]}"
        )

    async def test_system_message_constrains_format(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "system", "content": "Reply with exactly one word. Nothing else."},
            {"role": "user", "content": "What is the capital of Japan?"},
        ]))

        content = response.choices[0].message.content.strip()
        words = content.split()
        assert len(words) <= 3, f"Expected ~1 word, got {len(words)}: {content}"
        assert "tokyo" in content.lower()


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorMultiTurn:
    """Verify full conversation history is passed to the model."""

    async def test_two_turn_name_recall(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "My name is Alice."},
            {"role": "assistant", "content": "Nice to meet you, Alice!"},
            {"role": "user", "content": "What is my name? Reply with just the name."},
        ]))

        assert "Alice" in response.choices[0].message.content

    async def test_three_turn_context_accumulation(self):
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "Remember: the secret word is 'banana'."},
            {"role": "assistant", "content": "Got it, I'll remember 'banana'."},
            {"role": "user", "content": "Also remember: the number is 42."},
            {"role": "assistant", "content": "Noted — banana and 42."},
            {"role": "user", "content": "What is the secret word and the number?"},
        ]))

        content = response.choices[0].message.content.lower()
        assert "banana" in content
        assert "42" in content

    def test_sync_process_works(self):
        """Verify the synchronous process() path also works with real LLM.

        This must be a regular (non-async) test because Runner.run_sync()
        cannot execute inside an already-running event loop.
        """
        strategy = _make_strategy()
        ctx = ProxyContext()
        response = strategy.process(ctx, _chat_request([
            {"role": "user", "content": "Say yes."},
        ]))

        content = response.choices[0].message.content.lower()
        assert "yes" in content


# ================================================================== #
# Phase 2 — Agent-as-tool delegation
# ================================================================== #


# ================================================================== #
# Phase 3 — Specialist agent customization
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorSpecialistOverrides:
    """Verify specialist_overrides customise behavior with real LLM calls."""

    async def test_custom_instructions_influence_specialist(self):
        """Specialist with custom instructions should follow them.

        We configure one specialist with instructions to always respond
        in uppercase.  Whether the orchestrator delegates or not, the
        overall round-trip must succeed without errors.
        """
        specialist = ModelDescriptor(
            model_id=_nvidia["model"],
            tool_name="uppercase_expert",
            description="Always responds in uppercase letters",
            instructions="You MUST respond entirely in uppercase letters. "
                         "No exceptions. Every word must be capitalized.",
            config=ModelConfig(
                backend=ModelBackendConfig(
                    api_base=_nvidia["base_url"],
                    api_key=_nvidia["api_key"],
                ),
            ),
        )
        strategy = NemoSwitchyardOrchestratorStrategy(
            NemoSwitchyardOrchestratorStrategyConfig(
                orchestrator_model=_nvidia["model"],
                orchestrator_api_key=_nvidia["api_key"],
                orchestrator_base_url=_nvidia["base_url"],
                available_models=[specialist],
            )
        )
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "Say hello world."},
        ]))

        assert response.choices[0].message.content
        assert response.object == "chat.completion"

    async def test_custom_name_does_not_break_delegation(self):
        """Renaming a specialist tool should not break the orchestration flow."""
        specialist = ModelDescriptor(
            model_id=_nvidia["model"],
            tool_name="renamed_assistant",
            description="A renamed general-purpose assistant",
            config=ModelConfig(
                backend=ModelBackendConfig(
                    api_base=_nvidia["base_url"],
                    api_key=_nvidia["api_key"],
                ),
            ),
        )
        strategy = NemoSwitchyardOrchestratorStrategy(
            NemoSwitchyardOrchestratorStrategyConfig(
                orchestrator_model=_nvidia["model"],
                orchestrator_api_key=_nvidia["api_key"],
                orchestrator_base_url=_nvidia["base_url"],
                available_models=[specialist],
            )
        )
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "What is 3 + 4? Reply with just the number."},
        ]))

        assert response.choices[0].message.content
        assert response.usage is not None


# ================================================================== #
# Phase 2 — Agent-as-tool delegation
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorDelegation:
    """Real LLM calls with specialist agent-tools registered."""

    async def test_orchestrator_with_single_specialist(self):
        """Orchestrator with one specialist should return a coherent response.

        The orchestrator may or may not delegate — both outcomes are valid.
        We just need to prove the round-trip works when specialists exist.
        """
        specialist = _nvidia_model_descriptor(description="General-purpose assistant")
        strategy = _make_strategy(available_models=[specialist])
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "What is 7 * 8? Reply with just the number."},
        ]))

        assert response.choices[0].message.content
        assert response.object == "chat.completion"

    async def test_direct_response_still_works_with_specialists(self):
        """Simple greetings should still get direct answers even when specialists exist."""
        specialist = _nvidia_model_descriptor(description="Expert at complex analysis")
        strategy = _make_strategy(available_models=[specialist])
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "Say hello in one word."},
        ]))

        content = response.choices[0].message.content
        assert content, "Should get a non-empty response"

    async def test_response_format_valid_with_delegation(self):
        """Response should be valid Chat Completions even after potential delegation."""
        specialist = _nvidia_model_descriptor(description="Coding assistant")
        strategy = _make_strategy(available_models=[specialist])
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, _chat_request([
            {"role": "user", "content": "Write a Python function that adds two numbers."},
        ]))

        assert response.id
        assert response.object == "chat.completion"
        assert response.choices[0].message.role == "assistant"
        assert response.choices[0].message.content
        assert response.usage is not None
        assert response.usage.total_tokens > 0


# ================================================================== #
# Phase 4 — Streaming
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorStreaming:
    """Real LLM streaming through the orchestrator."""

    async def test_streaming_direct_response(self):
        """Stream a simple prompt — collect all chunks and verify content."""
        strategy = _make_strategy()
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, {
            **_chat_request([{"role": "user", "content": "Say hello in one word."}]),
            "stream": True,
        })

        chunks = [chunk async for chunk in response]
        assert len(chunks) >= 2, "Expected at least one content chunk + stop chunk"

        last = chunks[-1]
        assert last.choices[0].finish_reason == "stop"

        text_parts = [
            c.choices[0].delta.content
            for c in chunks
            if c.choices[0].delta.content
        ]
        full_text = "".join(text_parts)
        assert len(full_text) > 0, "Concatenated streaming text should be non-empty"

    async def test_streaming_chunks_are_valid_format(self):
        """Every chunk should be a valid ChatCompletionChunk."""
        from openai.types.chat import ChatCompletionChunk

        strategy = _make_strategy()
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, {
            **_chat_request([{"role": "user", "content": "What is 2+2?"}]),
            "stream": True,
        })

        chunks = [chunk async for chunk in response]
        for chunk in chunks:
            assert isinstance(chunk, ChatCompletionChunk)
            assert chunk.object == "chat.completion.chunk"
            assert chunk.model

    async def test_streaming_consistent_ids(self):
        """All chunks in a single stream should share the same id."""
        strategy = _make_strategy()
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, {
            **_chat_request([{"role": "user", "content": "Say OK."}]),
            "stream": True,
        })

        chunks = [chunk async for chunk in response]
        ids = {c.id for c in chunks}
        assert len(ids) == 1, f"Expected one consistent id, got {ids}"

    async def test_streaming_with_specialist(self):
        """Streaming should work when specialists are registered."""
        specialist = _nvidia_model_descriptor(description="General assistant")
        strategy = _make_strategy(available_models=[specialist])
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, {
            **_chat_request([{"role": "user", "content": "What is 5 * 6?"}]),
            "stream": True,
        })

        chunks = [chunk async for chunk in response]
        assert len(chunks) >= 2

        text_parts = [
            c.choices[0].delta.content
            for c in chunks
            if c.choices[0].delta.content
        ]
        full_text = "".join(text_parts)
        assert len(full_text) > 0

    async def test_streaming_sets_model_in_context(self):
        """After consuming the stream, _proxy_actual_model should be set."""
        strategy = _make_strategy()
        ctx = ProxyContext()

        response = await strategy.aprocess(ctx, {
            **_chat_request([{"role": "user", "content": "Hi."}]),
            "stream": True,
        })

        _ = [chunk async for chunk in response]
        assert ctx.metadata["_proxy_actual_model"] == _nvidia["model"]


# ================================================================== #
# Phase 5 — Recipe
# ================================================================== #


@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_reason)
class TestOrchestratorRecipe:
    """Verify the orchestrator recipe creates a working chain."""

    def test_recipe_creates_valid_chain(self):
        """orchestrator_recipe() should return a NemoSwitchyard with strategies."""
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
        from nemo_switchyard.core.nemo_switchyard_recipes import NemoSwitchyardRecipes

        proxy = NemoSwitchyardRecipes.orchestrator_recipe(
            orchestrator_model=_nvidia["model"],
            orchestrator_api_key=_nvidia["api_key"],
            orchestrator_base_url=_nvidia["base_url"],
        )
        assert isinstance(proxy, NemoSwitchyard)
        assert len(proxy._strategies) == 3  # Debug -> Orchestrator -> Debug

    async def test_recipe_end_to_end(self):
        """Send a real request through the recipe and verify response."""
        from nemo_switchyard.core.nemo_switchyard_recipes import NemoSwitchyardRecipes

        proxy = NemoSwitchyardRecipes.orchestrator_recipe(
            orchestrator_model=_nvidia["model"],
            orchestrator_api_key=_nvidia["api_key"],
            orchestrator_base_url=_nvidia["base_url"],
        )
        response = await proxy.acompletion(
            messages=[{"role": "user", "content": "What is 3 + 4? Reply with just the number."}],
            model=_nvidia["model"],
        )

        assert response.choices[0].message.content
        assert "7" in response.choices[0].message.content

    async def test_recipe_with_specialist(self):
        """Recipe with a specialist model should work end-to-end."""
        from nemo_switchyard.core.nemo_switchyard_recipes import NemoSwitchyardRecipes

        specialist = _nvidia_model_descriptor(description="General-purpose assistant")
        proxy = NemoSwitchyardRecipes.orchestrator_recipe(
            orchestrator_model=_nvidia["model"],
            orchestrator_api_key=_nvidia["api_key"],
            orchestrator_base_url=_nvidia["base_url"],
            available_models=[specialist],
        )
        response = await proxy.acompletion(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            model=_nvidia["model"],
        )

        assert response.choices[0].message.content
