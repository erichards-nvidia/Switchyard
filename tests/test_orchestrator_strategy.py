"""Unit tests for NemoSwitchyardOrchestratorStrategy (Phase 1)."""

from unittest.mock import AsyncMock, MagicMock, patch

from agents import OpenAIChatCompletionsModel

from nemo_switchyard.nemo_switchyard_orchestrator_strategy_config import (
    ModelDescriptor,
    NemoSwitchyardOrchestratorStrategyConfig,
    SpecialistAgentSpec,
)
from nemo_switchyard.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    ModelConfig,
    ReasoningEffortPolicy,
)
from nemo_switchyard.proxy_context import ProxyContext
from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
    NemoSwitchyardOrchestratorStrategy,
)

_RUNNER = "nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy.Runner"


def _make_config(**overrides) -> NemoSwitchyardOrchestratorStrategyConfig:
    defaults: dict = {
        "orchestrator_model": "gpt-4o",
        "orchestrator_api_key": "test-key",
        "orchestrator_base_url": "http://localhost:9999/v1",
    }
    defaults.update(overrides)
    return NemoSwitchyardOrchestratorStrategyConfig(**defaults)


def _mock_run_result(final_output: str = "Hello!", usage: dict | None = None) -> MagicMock:
    result = MagicMock()
    result.final_output = final_output
    if usage:
        resp = MagicMock()
        resp.usage.input_tokens = usage["input_tokens"]
        resp.usage.output_tokens = usage["output_tokens"]
        result.raw_responses = [resp]
    else:
        result.raw_responses = []
    return result


# ------------------------------------------------------------------ #
# Config and construction
# ------------------------------------------------------------------ #


class TestConfig:
    def test_config_minimal(self):
        config = NemoSwitchyardOrchestratorStrategyConfig(orchestrator_model="gpt-4o")
        assert config.orchestrator_model == "gpt-4o"
        assert config.available_models == []
        assert config.allowed_model_ids is None
        assert config.max_delegation_depth == 3
        assert config.max_tool_calls is None

    def test_config_with_models(self):
        models = [
            ModelDescriptor(model_id="gpt-4o"),
            ModelDescriptor(model_id="qwen-72b", description="Fast coding model"),
        ]
        config = NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model="gpt-4o",
            available_models=models,
        )
        assert len(config.available_models) == 2
        assert config.available_models[1].description == "Fast coding model"

    def test_specialist_override_fields(self):
        spec = SpecialistAgentSpec(
            model_id="gpt-4o",
            name="coding_expert",
            description="Expert at code generation",
            instructions="Focus on clean, tested code.",
        )
        assert spec.model_id == "gpt-4o"
        assert spec.name == "coding_expert"


class TestModelDescriptor:
    def test_to_sdk_model(self):
        descriptor = ModelDescriptor(
            model_id="gpt-4o",
            config=ModelConfig(
                backend=ModelBackendConfig(
                    api_base="http://localhost:8000/v1",
                    api_key="test-key",
                ),
            ),
        )
        sdk_model = descriptor.to_sdk_model()
        assert isinstance(sdk_model, OpenAIChatCompletionsModel)

    def test_to_sdk_model_with_model_name_override(self):
        descriptor = ModelDescriptor(
            model_id="my-alias",
            config=ModelConfig(
                backend=ModelBackendConfig(
                    api_base="http://localhost:8000/v1",
                    api_key="test-key",
                    model_name="actual-provider-name",
                ),
            ),
        )
        sdk_model = descriptor.to_sdk_model()
        assert isinstance(sdk_model, OpenAIChatCompletionsModel)

    def test_to_model_settings_with_max_tokens(self):
        from agents import ModelSettings

        descriptor = ModelDescriptor(
            model_id="gpt-4o",
            config=ModelConfig(max_output_tokens=4096),
        )
        settings = descriptor.to_model_settings()
        assert isinstance(settings, ModelSettings)
        assert settings.max_tokens == 4096

    def test_to_model_settings_no_max_tokens(self):
        descriptor = ModelDescriptor(model_id="gpt-4o")
        settings = descriptor.to_model_settings()
        assert settings.max_tokens is None

    def test_reuses_routellm_model_config(self):
        model_config = ModelConfig(
            reasoning_effort_policy=ReasoningEffortPolicy.FORCE_HIGH,
            max_output_tokens=8192,
            backend=ModelBackendConfig(
                api_base="http://localhost:8000/v1",
                api_key="test-key",
            ),
        )
        descriptor = ModelDescriptor(model_id="test-model", config=model_config)
        assert descriptor.config.reasoning_effort_policy == ReasoningEffortPolicy.FORCE_HIGH
        assert descriptor.config.max_output_tokens == 8192
        assert descriptor.config.backend is not None
        assert descriptor.config.backend.api_base == "http://localhost:8000/v1"


class TestStrategyConstruction:
    def test_constructs_with_minimal_config(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        assert strategy._agent is not None
        assert strategy._agent.name == "orchestrator"

    def test_constructs_with_empty_available_models(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(available_models=[]))
        assert strategy._agent is not None


# ------------------------------------------------------------------ #
# Direct response (Level 0)
# ------------------------------------------------------------------ #


class TestDirectResponse:
    async def test_simple_prompt_direct_response(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Hello! How can I help you?")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
            })

        assert response.choices[0].message.content == "Hello! How can I help you?"

    async def test_response_format_is_chat_completions(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Test response")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert response.id.startswith("chatcmpl-orch-")
        assert response.object == "chat.completion"
        assert response.model == "gpt-4o"
        assert len(response.choices) == 1
        assert response.choices[0].index == 0
        assert response.choices[0].message.role == "assistant"
        assert response.choices[0].finish_reason == "stop"
        assert response.created > 0

    async def test_response_includes_usage(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result(
            "Response",
            usage={"input_tokens": 10, "output_tokens": 20},
        )

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert response.usage is not None
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 20
        assert response.usage.total_tokens == 30

    async def test_no_usage_when_raw_responses_empty(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Response")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert response.usage is None

    async def test_sets_actual_model_in_context(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Response")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o"


# ------------------------------------------------------------------ #
# User message extraction
# ------------------------------------------------------------------ #


class TestMessageExtraction:
    async def test_extracts_last_user_message(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Response")
        mock_run = AsyncMock(return_value=mock_result)

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Second question"},
                ],
            })

        assert mock_run.call_args.kwargs["input"] == "Second question"

    async def test_handles_empty_messages(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Fallback")
        mock_run = AsyncMock(return_value=mock_result)

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [],
            })

        assert mock_run.call_args.kwargs["input"] == ""
        assert response.choices[0].message.content == "Fallback"

    async def test_handles_multimodal_content(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Image description")
        mock_run = AsyncMock(return_value=mock_result)

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is this?"},
                            {"type": "image_url", "image_url": {"url": "http://example.com/i.png"}},
                        ],
                    }
                ],
            })

        assert mock_run.call_args.kwargs["input"] == "What is this?"


# ------------------------------------------------------------------ #
# Sync path
# ------------------------------------------------------------------ #


class TestSyncProcess:
    def test_sync_returns_valid_response(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Sync response")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_sync = MagicMock(return_value=mock_result)
            response = strategy.process(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
            })

        assert response.choices[0].message.content == "Sync response"
        assert response.object == "chat.completion"
        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o"


# ------------------------------------------------------------------ #
# Edge cases
# ------------------------------------------------------------------ #


class TestEdgeCases:
    def test_empty_available_models_constructs(self):
        config = _make_config(available_models=[])
        strategy = NemoSwitchyardOrchestratorStrategy(config)
        assert strategy._agent is not None

    async def test_none_final_output_returns_empty_string(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("placeholder")
        mock_result.final_output = None

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert response.choices[0].message.content == ""
