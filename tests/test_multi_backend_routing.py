"""Tests for multi-backend routing (per-model backend config)."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

from nemo_switchyard.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    ModelConfig,
    NemoSwitchyardRouteLLMStrategyConfig,
    ReasoningEffortPolicy,
)

# RouteLLM Controller eagerly creates an OpenAI client at init time.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake-key")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_RESOLVE_PATCH = (
    "nemo_switchyard.strategy.nemo_switchyard_routellm_strategy"
    ".NemoSwitchyardRouteLLMStrategy._resolve_model_info"
)


def _make_strategy(
    strong_backend: ModelBackendConfig | None = None,
    weak_backend: ModelBackendConfig | None = None,
    **overrides,
):
    """Build a strategy with the random router (no model downloads)."""
    from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
        NemoSwitchyardRouteLLMStrategy,
    )

    defaults = dict(
        router_type="random",
        strong_model="strong-model",
        weak_model="weak-model",
        threshold=0.5,
        enable_stats=False,
    )
    defaults.update(overrides)

    if strong_backend is not None:
        defaults["strong_model_config"] = ModelConfig(
            reasoning_effort_policy=ReasoningEffortPolicy.STRIP,
            backend=strong_backend,
        )
    if weak_backend is not None:
        defaults["weak_model_config"] = ModelConfig(
            reasoning_effort_policy=ReasoningEffortPolicy.STRIP,
            backend=weak_backend,
        )

    config = NemoSwitchyardRouteLLMStrategyConfig(**defaults)

    with patch(_RESOLVE_PATCH, return_value=("test", None)):
        return NemoSwitchyardRouteLLMStrategy(config)


def _mock_openai_response(model: str = "test-model"):
    """Return a mock that looks like an OpenAI ChatCompletion response."""
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 20
    usage.total_tokens = 30
    usage.completion_tokens_details = None
    usage.prompt_tokens_details = None

    message = MagicMock()
    message.role = "assistant"
    message.content = "Hello from backend"
    message.tool_calls = None
    message.model_extra = {}

    choice = MagicMock()
    choice.index = 0
    choice.message = message
    choice.finish_reason = "stop"

    response = MagicMock()
    response.id = "chatcmpl-test"
    response.model = model
    response.choices = [choice]
    response.usage = usage
    return response


# ---------------------------------------------------------------------------
# ModelBackendConfig tests
# ---------------------------------------------------------------------------


class TestModelBackendConfig:
    def test_defaults(self):
        bc = ModelBackendConfig(api_base="http://localhost:8000/v1")
        assert bc.api_base == "http://localhost:8000/v1"
        assert bc.api_key is None
        assert bc.api_format == "openai"
        assert bc.model_name is None
        assert bc.timeout is None
        assert bc.anthropic_version == "2023-06-01"

    def test_anthropic_format(self):
        bc = ModelBackendConfig(
            api_base="https://api.anthropic.com",
            api_key="sk-ant-test",
            api_format="anthropic",
            model_name="claude-sonnet-4-20250514",
        )
        assert bc.api_format == "anthropic"
        assert bc.model_name == "claude-sonnet-4-20250514"

    def test_model_config_with_backend(self):
        bc = ModelBackendConfig(api_base="http://localhost:8000/v1")
        mc = ModelConfig(backend=bc)
        assert mc.backend is not None
        assert mc.backend.api_base == "http://localhost:8000/v1"

    def test_model_config_without_backend(self):
        mc = ModelConfig()
        assert mc.backend is None


# ---------------------------------------------------------------------------
# Strategy initialization tests
# ---------------------------------------------------------------------------


class TestMultiBackendInit:
    def test_openai_backend_creates_clients(self):
        """When an OpenAI backend is configured, direct SDK clients are created."""
        strategy = _make_strategy(
            strong_backend=ModelBackendConfig(
                api_base="http://strong:8000/v1",
                api_key="sk-strong",
            ),
        )
        assert "strong-model" in strategy._openai_clients
        assert "strong-model" in strategy._async_openai_clients
        assert strategy._has_direct_backends is True

    def test_anthropic_backend_stored(self):
        """When an Anthropic backend is configured, it's stored for httpx dispatch."""
        strategy = _make_strategy(
            strong_backend=ModelBackendConfig(
                api_base="https://api.anthropic.com",
                api_key="sk-ant-test",
                api_format="anthropic",
                model_name="claude-sonnet-4-20250514",
            ),
        )
        assert "strong-model" in strategy._anthropic_backends
        assert strategy._anthropic_backends["strong-model"].api_format == "anthropic"
        assert strategy._has_direct_backends is True

    def test_no_backend_falls_back_to_litellm(self):
        """When no backend config, the strategy has no direct clients."""
        strategy = _make_strategy()
        assert len(strategy._openai_clients) == 0
        assert len(strategy._async_openai_clients) == 0
        assert len(strategy._anthropic_backends) == 0
        assert strategy._has_direct_backends is False

    def test_mixed_backends(self):
        """Strong on Anthropic, weak on OpenAI direct — both stored correctly."""
        strategy = _make_strategy(
            strong_backend=ModelBackendConfig(
                api_base="https://api.anthropic.com",
                api_key="sk-ant-test",
                api_format="anthropic",
            ),
            weak_backend=ModelBackendConfig(
                api_base="http://localhost:8000/v1",
                api_key="sk-local",
                api_format="openai",
            ),
        )
        assert "strong-model" in strategy._anthropic_backends
        assert "weak-model" in strategy._openai_clients
        assert "weak-model" in strategy._async_openai_clients
        assert strategy._has_direct_backends is True


# ---------------------------------------------------------------------------
# Backend dispatch tests
# ---------------------------------------------------------------------------


class TestBackendDispatch:
    def test_openai_direct_sync(self):
        """Sync dispatch to OpenAI direct backend."""
        strategy = _make_strategy(
            weak_backend=ModelBackendConfig(
                api_base="http://weak:8000/v1",
                api_key="sk-weak",
            ),
        )

        mock_response = _mock_openai_response("weak-model")
        mock_client = MagicMock()
        mock_client.chat.completions.create = MagicMock(return_value=mock_response)
        strategy._openai_clients["weak-model"] = mock_client

        request_data = {
            "model": "weak-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        }
        response = strategy._call_backend_sync("weak-model", request_data)

        mock_client.chat.completions.create.assert_called_once()
        assert response == mock_response

    async def test_openai_direct_async(self):
        """Async dispatch to OpenAI direct backend."""
        strategy = _make_strategy(
            weak_backend=ModelBackendConfig(
                api_base="http://weak:8000/v1",
                api_key="sk-weak",
            ),
        )

        mock_response = _mock_openai_response("weak-model")
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        strategy._async_openai_clients["weak-model"] = mock_client

        request_data = {
            "model": "weak-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        }
        response = await strategy._call_backend_async("weak-model", request_data)

        mock_client.chat.completions.create.assert_called_once()
        assert response == mock_response

    async def test_litellm_fallback_async(self):
        """When no direct backend, falls back to LiteLLM."""
        strategy = _make_strategy()

        mock_response = _mock_openai_response("weak-model")
        request_data = {
            "model": "weak-model",
            "messages": [{"role": "user", "content": "hi"}],
        }

        with patch(
            "litellm.acompletion",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_acompletion:
            response = await strategy._call_backend_async("weak-model", request_data)

        mock_acompletion.assert_called_once()
        assert response == mock_response

    def test_model_name_override(self):
        """Backend model_name override is applied to the request."""
        strategy = _make_strategy(
            strong_backend=ModelBackendConfig(
                api_base="http://strong:8000/v1",
                api_key="sk-strong",
                model_name="actual-model-on-backend",
            ),
        )

        assert strategy._get_backend_model_name("strong-model") == "actual-model-on-backend"
        assert strategy._get_backend_model_name("weak-model") == "weak-model"

    def test_stream_options_injected(self):
        """Stream options are injected for direct OpenAI streaming requests."""
        strategy = _make_strategy(
            weak_backend=ModelBackendConfig(
                api_base="http://weak:8000/v1",
            ),
        )

        data = strategy._prepare_openai_direct_request(
            "weak-model", {"model": "weak-model", "stream": True},
        )
        assert data["stream_options"]["include_usage"] is True

    def test_stream_options_not_injected_when_not_streaming(self):
        """Stream options are NOT injected for non-streaming requests."""
        strategy = _make_strategy(
            weak_backend=ModelBackendConfig(
                api_base="http://weak:8000/v1",
            ),
        )

        data = strategy._prepare_openai_direct_request(
            "weak-model", {"model": "weak-model", "stream": False},
        )
        assert "stream_options" not in data


# ---------------------------------------------------------------------------
# Anthropic backend tests
# ---------------------------------------------------------------------------


class TestAnthropicBackendDispatch:
    async def test_anthropic_backend_async(self):
        """Async dispatch to Anthropic backend translates request and response."""
        strategy = _make_strategy(
            strong_backend=ModelBackendConfig(
                api_base="https://api.anthropic.com",
                api_key="sk-ant-test",
                api_format="anthropic",
                model_name="claude-sonnet-4-20250514",
            ),
        )

        anthropic_response = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-20250514",
            "content": [{"type": "text", "text": "Hello from Claude"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 20},
        }

        mock_httpx_resp = MagicMock()
        mock_httpx_resp.status_code = 200
        mock_httpx_resp.json.return_value = anthropic_response
        mock_httpx_resp.raise_for_status = MagicMock()

        request_data = {
            "model": "strong-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4096,
        }

        with patch("httpx.AsyncClient") as MockAsyncClient:
            mock_client_instance = AsyncMock()
            mock_client_instance.post = AsyncMock(return_value=mock_httpx_resp)
            mock_client_instance.__aenter__ = AsyncMock(
                return_value=mock_client_instance,
            )
            mock_client_instance.__aexit__ = AsyncMock(return_value=False)
            MockAsyncClient.return_value = mock_client_instance

            response = await strategy._call_backend_async(
                "strong-model", request_data,
            )

        # Should be a _DictAsObj wrapping an OpenAI-format response
        assert hasattr(response, "choices")
        assert hasattr(response, "usage")
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 20


# ---------------------------------------------------------------------------
# _DictAsObj tests
# ---------------------------------------------------------------------------


class TestDictAsObj:
    def test_basic_access(self):
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            _DictAsObj,
        )

        obj = _DictAsObj({"foo": 1, "bar": "hello"})
        assert obj.foo == 1
        assert obj.bar == "hello"

    def test_nested_dict(self):
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            _DictAsObj,
        )

        obj = _DictAsObj({"usage": {"prompt_tokens": 10, "completion_tokens": 20}})
        assert obj.usage.prompt_tokens == 10
        assert obj.usage.completion_tokens == 20

    def test_nested_list(self):
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            _DictAsObj,
        )

        obj = _DictAsObj({"choices": [{"index": 0, "message": {"content": "hi"}}]})
        assert obj.choices[0].index == 0
        assert obj.choices[0].message.content == "hi"

    def test_getattr_none_for_missing(self):
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            _DictAsObj,
        )

        obj = _DictAsObj({"foo": 1})
        assert getattr(obj, "bar", None) is None
