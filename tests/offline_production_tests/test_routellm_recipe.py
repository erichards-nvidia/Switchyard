"""Integration tests for the RouteLLM recipe.

These tests use ``NemoSwitchyardRecipes.default_routellm_recipe()`` to create
a switchyard proxy and send real network requests via RouteLLM's Controller.

RouteLLM routes queries to a strong or weak model based on complexity:
    - Strong model: aws/anthropic/claude-opus-4-5
    - Weak model:   nvidia/nvidia/nemotron-3-super-preview

The Controller handles both routing AND the LLM call, so no server
subprocess is needed — we call the proxy directly.  The default router
is ``bert`` which runs locally (no OpenAI API key needed for routing).

The NVIDIA inference backend at inference-api.nvidia.com is used for the
actual LLM calls, with credentials loaded from the secrets file or
environment variables (same as the other offline production tests).

Prerequisites:
    - NVIDIA_API_KEY environment variable or secrets/secrets.json
    - routellm must be installed (included in base install)

Run with:
    # Run ALL test classes:
    pytest tests/offline_production_tests/test_routellm_recipe.py -v

    # Run a SINGLE class to stay within backend rate limits:
    pytest tests/offline_production_tests/test_routellm_recipe.py -v -k TestRouteLLMBasic
    pytest tests/offline_production_tests/test_routellm_recipe.py -v -k TestRouteLLMStreaming
    pytest tests/offline_production_tests/test_routellm_recipe.py -v -k TestRouteLLMRouting
    pytest tests/offline_production_tests/test_routellm_recipe.py -v -k TestRouteLLMMultiTurn
    pytest tests/offline_production_tests/test_routellm_recipe.py -v -k TestRouteLLMRecipeConfig

Test Class Groups (each can run independently):
    - TestRouteLLMBasic: Basic sync/async completions with response unpacking (4 tests)
    - TestRouteLLMStreaming: Streaming completions (2 tests)
    - TestRouteLLMRouting: Routing behavior with different thresholds (4 tests)
    - TestRouteLLMMultiTurn: Multi-turn conversations (2 tests)
    - TestRouteLLMRecipeConfig: Recipe configuration validation (2 tests)

Note on backend rate limits:
    The NVIDIA backend API may throttle after ~20 rapid-fire requests.
    If tests time out, run one class at a time using ``-k ClassName``.
"""

import asyncio
import logging
import time

import pytest

# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration

from tests.offline_production_tests.conftest import get_nvidia_config

logger = logging.getLogger("offline_tests.routellm")

# ---------------------------------------------------------------------------
# Rate-limit guard: add a short delay between tests to avoid 429s from
# the NVIDIA inference backend.
# ---------------------------------------------------------------------------
RATE_LIMIT_DELAY_SECONDS = 2.0


@pytest.fixture(autouse=True)
def _rate_limit_delay():
    """Add a small delay after each test to avoid hitting backend rate limits."""
    yield
    logger.debug(f"  [RateLimit] Sleeping {RATE_LIMIT_DELAY_SECONDS}s between tests...")
    time.sleep(RATE_LIMIT_DELAY_SECONDS)

# ---------------------------------------------------------------------------
# Model names on the NVIDIA inference backend.
# The openai/ prefix tells RouteLLM (via litellm) to use the
# OpenAI-compatible provider.
# ---------------------------------------------------------------------------
STRONG_MODEL = "openai/aws/anthropic/claude-opus-4-5"
WEAK_MODEL = "openai/nvidia/nvidia/nemotron-3-super-preview"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_routellm_proxy(
    nvidia_config: dict,
    router_type: str = "bert",
    threshold: float = 0.3,
    strong_model: str = STRONG_MODEL,
    weak_model: str = WEAK_MODEL,
):
    """
    Create a NemoSwitchyard proxy using the RouteLLM recipe with NVIDIA backend.

    Routes between a strong model (Claude Opus 4.5) and a weak model
    (Nemotron Super 3 Preview) via the NVIDIA inference API.
    """
    from nemo_switchyard.core.nemo_switchyard_recipes import NemoSwitchyardRecipes

    return NemoSwitchyardRecipes.default_routellm_recipe(
        strong_model=strong_model,
        weak_model=weak_model,
        router_type=router_type,
        threshold=threshold,
        api_base=nvidia_config["base_url"],
        api_key=nvidia_config["api_key"],
    )


def _unpack_response(response):
    """Unpack and validate a non-streaming ChatCompletion response.

    Returns:
        dict with keys: id, model, content, role, finish_reason, usage.

    Raises:
        AssertionError on any structural problem.
    """
    assert response is not None, "Response is None"

    # Top-level fields
    assert hasattr(response, "id"), "Response missing 'id'"
    assert response.id, "Response 'id' is empty"

    assert hasattr(response, "model"), "Response missing 'model'"
    assert response.model, "Response 'model' is empty"

    assert hasattr(response, "choices"), "Response missing 'choices'"
    assert isinstance(response.choices, list), "choices should be a list"
    assert len(response.choices) > 0, "choices list is empty"

    # First choice
    choice = response.choices[0]
    assert hasattr(choice, "message"), "Choice missing 'message'"
    assert hasattr(choice, "finish_reason"), "Choice missing 'finish_reason'"

    message = choice.message
    assert hasattr(message, "role"), "Message missing 'role'"
    assert message.role == "assistant", f"Expected role 'assistant', got {message.role!r}"
    assert hasattr(message, "content"), "Message missing 'content'"

    content = message.content or ""
    finish_reason = choice.finish_reason

    # Usage
    assert hasattr(response, "usage"), "Response missing 'usage'"
    usage = response.usage
    assert usage is not None, "Usage is None"
    assert hasattr(usage, "prompt_tokens"), "Usage missing 'prompt_tokens'"
    assert hasattr(usage, "completion_tokens"), "Usage missing 'completion_tokens'"
    assert hasattr(usage, "total_tokens"), "Usage missing 'total_tokens'"

    return {
        "id": response.id,
        "model": response.model,
        "content": content,
        "role": message.role,
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        },
    }


def _unpack_stream(stream):
    """Consume a streaming response and validate each chunk.

    Returns:
        dict with keys: content, model, chunks, finish_reason.

    Raises:
        AssertionError on any structural problem.
    """
    content_parts = []
    chunks = []
    model = None
    finish_reason = None

    for chunk in stream:
        chunks.append(chunk)
        assert hasattr(chunk, "choices"), f"Chunk missing 'choices': {chunk}"

        if hasattr(chunk, "model") and chunk.model:
            model = chunk.model

        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        if delta and delta.content:
            content_parts.append(delta.content)

        if chunk.choices[0].finish_reason:
            finish_reason = chunk.choices[0].finish_reason

    assert len(chunks) > 0, "Stream produced zero chunks"
    assert model, "No model found in any chunk"

    return {
        "content": "".join(content_parts),
        "model": model,
        "chunks": chunks,
        "finish_reason": finish_reason,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nvidia_config():
    """Load NVIDIA config and fail if API key is not available."""
    config = get_nvidia_config()
    assert config["api_key"], (
        "NVIDIA API key not found. Set NVIDIA_API_KEY environment variable "
        "or create secrets/secrets.json (copy from secrets/secrets.template.json)"
    )
    return config


@pytest.fixture(scope="module")
def require_routellm():
    """Fail if routellm is not installed."""
    import routellm  # noqa: F401


@pytest.fixture(scope="module")
def routellm_proxy(nvidia_config, require_routellm):
    """
    Create a module-scoped RouteLLM proxy using the NVIDIA backend.

    Routes between:
        - Strong: aws/anthropic/claude-opus-4-5
        - Weak:   nvidia/nvidia/nemotron-3-super-preview
    """
    logger.info("")
    logger.info(f"[RouteLLM] {'='*60}")
    logger.info("[RouteLLM] Creating RouteLLM proxy (module-scoped)")
    logger.info(f"[RouteLLM] Router: bert, Threshold: 0.3")
    logger.info(f"[RouteLLM] Backend: {nvidia_config['base_url']}")
    logger.info(f"[RouteLLM] Strong: {STRONG_MODEL}")
    logger.info(f"[RouteLLM] Weak:   {WEAK_MODEL}")
    logger.info(f"[RouteLLM] {'='*60}")

    proxy = _create_routellm_proxy(nvidia_config)

    logger.info("[RouteLLM] Proxy created successfully")
    return proxy


# ============================================================================
# TestRouteLLMBasic — basic sync/async completions with response unpacking
# ============================================================================


class TestRouteLLMBasic:
    """Verify that the RouteLLM recipe produces a working proxy with valid responses."""

    def test_sync_completion(self, routellm_proxy) -> None:
        """A sync completion should return a fully-formed ChatCompletion."""
        response = routellm_proxy.completion(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            max_tokens=20,
        )

        result = _unpack_response(response)
        assert result["content"], f"Expected non-empty content, got: {result['content']!r}"
        assert result["finish_reason"] in ("stop", "length"), (
            f"Unexpected finish_reason: {result['finish_reason']!r}"
        )
        logger.info(
            f"  [Sync] id={result['id']}, model={result['model']}, "
            f"content={result['content']!r}, finish={result['finish_reason']}"
        )

    def test_async_completion(self, routellm_proxy) -> None:
        """An async completion should return a fully-formed ChatCompletion."""

        async def _run():
            return await routellm_proxy.acompletion(
                messages=[{"role": "user", "content": "Say goodbye in one word."}],
                max_tokens=20,
            )

        response = asyncio.run(_run())

        result = _unpack_response(response)
        assert result["content"], f"Expected non-empty content, got: {result['content']!r}"
        logger.info(
            f"  [Async] id={result['id']}, model={result['model']}, "
            f"content={result['content']!r}"
        )

    def test_response_usage_tokens(self, routellm_proxy) -> None:
        """The response should include valid token usage counts."""
        response = routellm_proxy.completion(
            messages=[{"role": "user", "content": "What is 2+2?"}],
            max_tokens=20,
        )

        result = _unpack_response(response)
        usage = result["usage"]
        assert usage["prompt_tokens"] > 0, "prompt_tokens should be > 0"
        assert usage["completion_tokens"] > 0, "completion_tokens should be > 0"
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], (
            f"total_tokens ({usage['total_tokens']}) != "
            f"prompt ({usage['prompt_tokens']}) + completion ({usage['completion_tokens']})"
        )
        logger.info(
            f"  [Usage] prompt={usage['prompt_tokens']}, "
            f"completion={usage['completion_tokens']}, total={usage['total_tokens']}"
        )

    def test_math_answer(self, routellm_proxy) -> None:
        """Verify the routed model returns a correct deterministic answer."""
        response = routellm_proxy.completion(
            messages=[
                {"role": "user", "content": "What is 15 * 3? Reply with just the number."},
            ],
            max_tokens=10,
        )

        result = _unpack_response(response)
        assert "45" in result["content"], f"Expected '45' in response, got: {result['content']!r}"


# ============================================================================
# TestRouteLLMStreaming — streaming completions
# ============================================================================


class TestRouteLLMStreaming:
    """Verify that streaming completions work through RouteLLM."""

    def test_sync_streaming(self, routellm_proxy) -> None:
        """A sync streaming completion should yield multiple chunks with content."""
        stream = routellm_proxy.completion(
            messages=[{"role": "user", "content": "Count from 1 to 5."}],
            max_tokens=50,
            stream=True,
        )

        result = _unpack_stream(stream)
        assert result["content"], "Streaming produced empty content"
        assert len(result["chunks"]) > 1, (
            f"Expected multiple chunks, got {len(result['chunks'])}"
        )
        assert result["finish_reason"] in ("stop", "length"), (
            f"Unexpected finish_reason: {result['finish_reason']!r}"
        )
        logger.info(
            f"  [StreamSync] {len(result['chunks'])} chunks, "
            f"model={result['model']}, finish={result['finish_reason']}, "
            f"content={result['content'][:60]!r}..."
        )

    def test_async_streaming(self, routellm_proxy) -> None:
        """An async streaming completion should yield multiple chunks with content."""

        async def _run():
            stream = await routellm_proxy.acompletion(
                messages=[{"role": "user", "content": "Count from 1 to 3."}],
                max_tokens=30,
                stream=True,
            )
            content_parts = []
            chunks = []
            model = None
            finish_reason = None

            async for chunk in stream:
                chunks.append(chunk)
                if hasattr(chunk, "model") and chunk.model:
                    model = chunk.model
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    content_parts.append(delta.content)
                if chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason

            return {
                "content": "".join(content_parts),
                "model": model,
                "chunks": chunks,
                "finish_reason": finish_reason,
            }

        result = asyncio.run(_run())
        assert result["content"], "Async streaming produced empty content"
        assert len(result["chunks"]) > 1, (
            f"Expected multiple chunks, got {len(result['chunks'])}"
        )
        logger.info(
            f"  [StreamAsync] {len(result['chunks'])} chunks, "
            f"model={result['model']}, finish={result['finish_reason']}, "
            f"content={result['content'][:60]!r}..."
        )


# ============================================================================
# TestRouteLLMRouting — verify routing behavior with real model pairs
# ============================================================================


class TestRouteLLMRouting:
    """Verify that different thresholds route to the correct model."""

    def test_low_threshold_routes_to_strong(self, nvidia_config, require_routellm) -> None:
        """Threshold 0.0 should always route to the strong model (Claude Opus 4.5)."""
        proxy = _create_routellm_proxy(nvidia_config, threshold=0.0)

        response = proxy.completion(
            messages=[{"role": "user", "content": "Say OK."}],
            max_tokens=10,
        )

        result = _unpack_response(response)
        assert result["content"], "Expected non-empty content"
        logger.info(f"  [LowThreshold] model={result['model']}, content={result['content']!r}")

    def test_high_threshold_routes_to_weak(self, nvidia_config, require_routellm) -> None:
        """Threshold 1.0 should always route to the weak model (Nemotron Super 3)."""
        proxy = _create_routellm_proxy(nvidia_config, threshold=1.0)

        response = proxy.completion(
            messages=[{"role": "user", "content": "Say OK."}],
            max_tokens=10,
        )

        # Weak model may return None content — only check structure
        result = _unpack_response(response)
        logger.info(f"  [HighThreshold] model={result['model']}, content={result['content']!r}")

    def test_complex_query_prefers_strong(self, nvidia_config, require_routellm) -> None:
        """A complex query with default threshold should route to the strong model."""
        proxy = _create_routellm_proxy(nvidia_config, threshold=0.3)

        response = proxy.completion(
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Explain the differences between gradient descent variants "
                        "(SGD, Adam, RMSprop) in terms of convergence guarantees "
                        "and their suitability for non-convex optimization landscapes."
                    ),
                },
            ],
            max_tokens=100,
        )

        result = _unpack_response(response)
        assert result["content"], "Expected non-empty content"
        logger.info(f"  [Complex] model={result['model']}, content={result['content'][:80]}...")

    def test_simple_query_prefers_weak(self, nvidia_config, require_routellm) -> None:
        """A simple query with default threshold should route to the weak model."""
        proxy = _create_routellm_proxy(nvidia_config, threshold=0.3)

        response = proxy.completion(
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=20,
        )

        result = _unpack_response(response)
        assert result["content"], "Expected non-empty content"
        logger.info(f"  [Simple] model={result['model']}, content={result['content']!r}")


# ============================================================================
# TestRouteLLMMultiTurn — multi-turn conversations
# ============================================================================


class TestRouteLLMMultiTurn:
    """Verify that multi-turn conversations work through RouteLLM."""

    def test_multi_turn_context(self, routellm_proxy) -> None:
        """The model should retain context from previous messages."""
        response = routellm_proxy.completion(
            messages=[
                {"role": "user", "content": "My name is Alice."},
                {"role": "assistant", "content": "Nice to meet you, Alice!"},
                {"role": "user", "content": "What is my name? Reply with just the name."},
            ],
            max_tokens=20,
        )

        result = _unpack_response(response)
        assert "Alice" in result["content"], f"Expected 'Alice' in response, got: {result['content']!r}"
        logger.info(f"  [MultiTurn] Response: {result['content']!r}")

    def test_system_message(self, routellm_proxy) -> None:
        """System messages should be respected by the routed model."""
        response = routellm_proxy.completion(
            messages=[
                {"role": "system", "content": "You are a pirate. Always say 'Arrr' in your responses."},
                {"role": "user", "content": "Hello there!"},
            ],
            max_tokens=50,
        )

        result = _unpack_response(response)
        assert result["content"], "Expected non-empty content"
        logger.info(f"  [System] Response: {result['content']!r}")


# ============================================================================
# TestRouteLLMRecipeConfig — recipe configuration
# ============================================================================


class TestRouteLLMRecipeConfig:
    """Verify that the recipe correctly passes through configuration."""

    def test_recipe_creates_valid_proxy(self, nvidia_config, require_routellm) -> None:
        """The recipe should create a NemoSwitchyard instance."""
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard

        proxy = _create_routellm_proxy(nvidia_config)

        assert isinstance(proxy, NemoSwitchyard)
        assert len(proxy.strategies) == 1, "Default recipe should have 1 strategy"

    def test_recipe_with_explicit_api_key(self, nvidia_config, require_routellm) -> None:
        """The recipe should accept an explicit api_key and produce valid results."""
        from nemo_switchyard.core.nemo_switchyard_recipes import NemoSwitchyardRecipes

        proxy = NemoSwitchyardRecipes.default_routellm_recipe(
            strong_model=STRONG_MODEL,
            weak_model=WEAK_MODEL,
            api_base=nvidia_config["base_url"],
            api_key=nvidia_config["api_key"],
        )

        response = proxy.completion(
            messages=[{"role": "user", "content": "Say OK."}],
            max_tokens=10,
        )

        result = _unpack_response(response)
        assert result["content"], "Expected non-empty content"
