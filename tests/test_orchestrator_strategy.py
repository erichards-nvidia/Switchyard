"""Unit tests for NemoSwitchyardAgentsSdkOrchestratorStrategy."""

from unittest.mock import AsyncMock, MagicMock, patch

from agents import OpenAIChatCompletionsModel

from nemo_switchyard.config.orchestrator import (
    ModelDescriptor,
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
    SpecialistAgentSpec,
)
from nemo_switchyard.config.routellm import (
    ModelBackendConfig,
    ModelConfig,
    ReasoningEffortPolicy,
)
from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.strategy.orchestrator import (
    NemoSwitchyardAgentsSdkOrchestratorStrategy,
)

_RUNNER = "nemo_switchyard.strategy.orchestrator.agents_sdk.Runner"


def _make_config(**overrides) -> NemoSwitchyardAgentsSdkOrchestratorStrategyConfig:
    defaults: dict = {
        "orchestrator_model": "gpt-4o",
        "orchestrator_api_key": "test-key",
        "orchestrator_base_url": "http://localhost:9999/v1",
    }
    defaults.update(overrides)
    return NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(**defaults)


def _mock_run_result(
    final_output: str = "Hello!",
    usage: dict | None = None,
    response_id: str | None = None,
) -> MagicMock:
    result = MagicMock()
    result.final_output = final_output
    result.last_response_id = response_id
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
        config = NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(orchestrator_model="gpt-4o")
        assert config.orchestrator_model == "gpt-4o"
        assert config.available_models == []
        assert config.max_delegation_depth == 3

    def test_config_with_models(self):
        models = [
            ModelDescriptor(model_id="gpt-4o"),
            ModelDescriptor(model_id="qwen-72b", description="Fast coding model"),
        ]
        config = NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
            orchestrator_model="gpt-4o",
            available_models=models,
        )
        assert len(config.available_models) == 2
        assert config.available_models[1].description == "Fast coding model"

    def test_specialist_agent_spec_customization_fields(self):
        spec = SpecialistAgentSpec(
            model_id="gpt-4o",
            name="coding_expert",
            description="Expert at code generation",
            instructions="Focus on clean, tested code.",
        )
        assert spec.model_id == "gpt-4o"
        assert spec.name == "coding_expert"
        assert spec.instructions == "Focus on clean, tested code."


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
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        assert strategy._agent is not None
        assert strategy._agent.name == "orchestrator"

    def test_constructs_with_empty_available_models(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(available_models=[]))
        assert strategy._agent is not None

    def test_agent_uses_dynamic_instructions(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        assert callable(strategy._agent.instructions)


# ------------------------------------------------------------------ #
# Input preparation (_prepare_input)
# ------------------------------------------------------------------ #


class TestPrepareInput:
    def test_simple_messages_pass_through(self):
        _, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "How are you?"},
            ],
        })
        assert isinstance(items, list)
        assert len(items) == 3
        assert items[0] == {"role": "user", "content": "Hello"}
        assert items[1] == {"role": "assistant", "content": "Hi"}
        assert items[2] == {"role": "user", "content": "How are you?"}

    def test_system_message_extracted(self):
        sys_msg, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ],
        })
        assert sys_msg == "Be concise."
        assert len(items) == 1
        assert items[0] == {"role": "user", "content": "Hello"}

    def test_developer_message_extracted(self):
        sys_msg, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "developer", "content": "Respond in JSON."},
                {"role": "user", "content": "List colors"},
            ],
        })
        assert sys_msg == "Respond in JSON."
        assert len(items) == 1

    def test_multiple_system_messages_merged(self):
        sys_msg, _ = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "developer", "content": "Respond in JSON."},
                {"role": "user", "content": "Hello"},
            ],
        })
        assert sys_msg == "Be concise.\n\nRespond in JSON."

    def test_no_system_message_returns_none(self):
        sys_msg, _ = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert sys_msg is None

    def test_tool_calls_converted_to_function_call(self):
        _, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
                    }],
                },
                {"role": "tool", "tool_call_id": "call_abc", "content": "Sunny 72F"},
                {"role": "assistant", "content": "It's sunny and 72F."},
            ],
        })
        assert len(items) == 4
        assert items[0] == {"role": "user", "content": "Weather?"}
        assert items[1] == {
            "type": "function_call",
            "call_id": "call_abc",
            "name": "get_weather",
            "arguments": '{"city":"SF"}',
        }
        assert items[2] == {
            "type": "function_call_output",
            "call_id": "call_abc",
            "output": "Sunny 72F",
        }
        assert items[3] == {"role": "assistant", "content": "It's sunny and 72F."}

    def test_assistant_tool_calls_with_text_preserves_both(self):
        _, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [{
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }],
            }],
        })
        assert len(items) == 2
        assert items[0]["type"] == "function_call"
        assert items[1] == {"role": "assistant", "content": "Let me check."}

    def test_empty_messages_returns_empty_string(self):
        sys_msg, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [],
        })
        assert sys_msg is None
        assert items == ""

    def test_only_system_message_returns_empty_string(self):
        sys_msg, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [{"role": "system", "content": "Be helpful."}],
        })
        assert sys_msg == "Be helpful."
        assert items == ""

    def test_multimodal_content_passes_through(self):
        _, items = NemoSwitchyardAgentsSdkOrchestratorStrategy._prepare_input({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this."},
                    {"type": "image_url", "image_url": {"url": "http://example.com/i.png"}},
                ],
            }],
        })
        assert len(items) == 1
        assert items[0]["role"] == "user"
        assert isinstance(items[0]["content"], list)


# ------------------------------------------------------------------ #
# Direct response (Level 0)
# ------------------------------------------------------------------ #


class TestDirectResponse:
    async def test_simple_prompt_direct_response(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Test response")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert response.object == "chat.completion"
        assert response.model == "gpt-4o"
        assert len(response.choices) == 1
        assert response.choices[0].index == 0
        assert response.choices[0].message.role == "assistant"
        assert response.choices[0].finish_reason == "stop"
        assert response.created > 0

    async def test_response_uses_sdk_response_id(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Hi", response_id="resp_abc123")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
            })

        assert response.id == "resp_abc123"

    async def test_response_fallback_id_when_sdk_returns_none(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_result = _mock_run_result("Hi", response_id=None)

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
            })

        assert response.id.startswith("chatcmpl-orch-")

    async def test_response_includes_usage(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=_mock_run_result("Response"))
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert response.usage is None

    async def test_sets_actual_model_in_context(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=_mock_run_result("Response"))
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o"


# ------------------------------------------------------------------ #
# Full message passthrough
# ------------------------------------------------------------------ #


class TestMessagePassthrough:
    async def test_full_conversation_passed_to_runner(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_run = AsyncMock(return_value=_mock_run_result("Answer"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Second question"},
                ],
            })

        input_items = mock_run.call_args.kwargs["input"]
        assert isinstance(input_items, list)
        assert len(input_items) == 3
        assert input_items[0] == {"role": "user", "content": "First question"}
        assert input_items[1] == {"role": "assistant", "content": "First answer"}
        assert input_items[2] == {"role": "user", "content": "Second question"}

    async def test_system_message_passed_via_context(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_run = AsyncMock(return_value=_mock_run_result("Answer"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hello"},
                ],
            })

        run_context = mock_run.call_args.kwargs["context"]
        assert run_context == {"system_message": "Be concise."}
        input_items = mock_run.call_args.kwargs["input"]
        assert len(input_items) == 1
        assert input_items[0] == {"role": "user", "content": "Hello"}

    async def test_no_system_message_passes_none_context(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_run = AsyncMock(return_value=_mock_run_result("Answer"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
            })

        assert mock_run.call_args.kwargs["context"] is None

    async def test_tool_call_history_converted_and_passed(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_run = AsyncMock(return_value=_mock_run_result("Result"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "Weather?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": "{}"},
                        }],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
                ],
            })

        input_items = mock_run.call_args.kwargs["input"]
        assert len(input_items) == 3
        assert input_items[1]["type"] == "function_call"
        assert input_items[1]["call_id"] == "call_1"
        assert input_items[2]["type"] == "function_call_output"
        assert input_items[2]["output"] == "Sunny"

    async def test_empty_messages_passes_empty_string(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_run = AsyncMock(return_value=_mock_run_result("Fallback"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {"model": "gpt-4o", "messages": []})

        assert mock_run.call_args.kwargs["input"] == ""


# ------------------------------------------------------------------ #
# Dynamic instructions
# ------------------------------------------------------------------ #


class TestDynamicInstructions:
    def test_base_instructions_without_system_message(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert result.startswith(
            "You are an expert software engineer and systems administrator."
        )

    def test_system_message_appended(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = MagicMock()
        ctx.context = {"system_message": "Be concise."}
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert "Be concise." in result
        assert result.startswith("You are an expert software engineer")

    def test_delegation_guidance_when_specialists_present(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("spec-1")],
        ))
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert "specialist" in result.lower()
        assert "delegate" in result.lower()

    def test_no_delegation_guidance_when_no_specialists(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert "specialist" not in result.lower()
        assert "delegate" not in result.lower()


# ------------------------------------------------------------------ #
# Sync path
# ------------------------------------------------------------------ #


class TestSyncProcess:
    def test_sync_returns_valid_response(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_sync = MagicMock(return_value=_mock_run_result("Sync response"))
            response = strategy.process(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
            })

        assert response.choices[0].message.content == "Sync response"
        assert response.object == "chat.completion"
        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o"

    def test_sync_passes_full_messages_and_context(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        mock_run_sync = MagicMock(return_value=_mock_run_result("OK"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_sync = mock_run_sync
            strategy.process(ctx, {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hello"},
                ],
            })

        assert mock_run_sync.call_args.kwargs["context"] == {"system_message": "Be brief."}
        input_items = mock_run_sync.call_args.kwargs["input"]
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"


# ------------------------------------------------------------------ #
# Edge cases
# ------------------------------------------------------------------ #


class TestEdgeCases:
    def test_empty_available_models_constructs(self):
        config = _make_config(available_models=[])
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(config)
        assert strategy._agent is not None

    async def test_none_final_output_returns_empty_string(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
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


# ------------------------------------------------------------------ #
# Phase 2 — Agent-as-tool delegation
# ------------------------------------------------------------------ #


def _make_model_descriptor(
    model_id: str = "test-model",
    description: str | None = None,
    tool_name: str | None = None,
    instructions: str | None = None,
    api_base: str = "http://localhost:9999/v1",
    api_key: str = "test-key",
) -> ModelDescriptor:
    return ModelDescriptor(
        model_id=model_id,
        description=description,
        tool_name=tool_name,
        instructions=instructions,
        config=ModelConfig(
            backend=ModelBackendConfig(api_base=api_base, api_key=api_key),
        ),
    )


class TestAgentToolConstruction:
    """Verify specialist agents are registered as tools on the orchestrator."""

    def test_specialists_registered_as_tools(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("model-a", description="Specialist A"),
                _make_model_descriptor("model-b", description="Specialist B"),
            ],
        ))
        assert len(strategy._agent.tools) == 2

    def test_no_specialists_means_no_tools(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(available_models=[]))
        assert len(strategy._agent.tools) == 0

    def test_tool_names_sanitized(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("openai/gpt-4o"),
                _make_model_descriptor("nvidia/nemotron-3"),
            ],
        ))
        tool_names = [t.name for t in strategy._agent.tools]
        assert "openai_gpt_4o" in tool_names
        assert "nvidia_nemotron_3" in tool_names

    def test_tool_descriptions_from_descriptor(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("model-a", description="Expert coder"),
                _make_model_descriptor("model-b"),
            ],
        ))
        descriptions = {t.name: t.description for t in strategy._agent.tools}
        assert descriptions["model_a"] == "Expert coder"
        assert "model-b" in descriptions["model_b"]

    def test_tool_is_function_tool(self):
        from agents import FunctionTool

        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("test-model")],
        ))
        assert isinstance(strategy._agent.tools[0], FunctionTool)


class TestAgentToolDelegation:
    """Verify that delegation through agent-tools produces valid output."""

    async def test_delegation_produces_final_output(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("specialist-1", "Code expert")],
        ))
        ctx = ProxyContext()
        mock_result = _mock_run_result("Delegated answer from specialist")

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Write a function"}],
            })

        assert response.choices[0].message.content == "Delegated answer from specialist"
        assert response.object == "chat.completion"

    def test_instructions_include_delegation_when_specialists_configured(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("specialist-1")],
        ))
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, strategy._agent)
        assert "specialist" in result.lower()

    def test_instructions_no_delegation_without_specialists(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(available_models=[]))
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, strategy._agent)
        assert "specialist" not in result.lower()

    async def test_max_turns_passed_to_runner(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            max_delegation_depth=5,
        ))
        ctx = ProxyContext()
        mock_run = AsyncMock(return_value=_mock_run_result("OK"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = mock_run
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert mock_run.call_args.kwargs["max_turns"] == 5

    def test_max_turns_passed_to_runner_sync(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            max_delegation_depth=7,
        ))
        ctx = ProxyContext()
        mock_run_sync = MagicMock(return_value=_mock_run_result("OK"))

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_sync = mock_run_sync
            strategy.process(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert mock_run_sync.call_args.kwargs["max_turns"] == 7


# ------------------------------------------------------------------ #
# Phase 3 — Specialist agent customization (via ModelDescriptor)
# ------------------------------------------------------------------ #


class TestSpecialistCustomization:
    """Verify tool_name, description, and instructions on ModelDescriptor."""

    def test_custom_tool_name(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("gpt-4o", description="General", tool_name="coding_expert"),
            ],
        ))
        assert len(strategy._agent.tools) == 1
        assert strategy._agent.tools[0].name == "coding_expert"

    def test_custom_description(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor(
                    "gpt-4o",
                    description="Expert at writing production-quality code",
                ),
            ],
        ))
        assert strategy._agent.tools[0].description == "Expert at writing production-quality code"

    def test_custom_name_and_description_together(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor(
                    "gpt-4o",
                    description="Writes flawless code",
                    tool_name="code_wizard",
                ),
            ],
        ))
        tool = strategy._agent.tools[0]
        assert tool.name == "code_wizard"
        assert tool.description == "Writes flawless code"

    def test_custom_instructions(self):
        """Custom instructions should propagate to the underlying specialist Agent."""
        from agents import Agent as SDKAgent

        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor(
                    "gpt-4o",
                    instructions="Focus on clean, tested, idiomatic Python code.",
                ),
            ],
        ))
        tool = strategy._agent.tools[0]
        inner_agent = tool._agent_instance
        assert isinstance(inner_agent, SDKAgent)
        # instructions is now a dynamic callable; verify base text without context
        assert callable(inner_agent.instructions)
        result = inner_agent.instructions(None, inner_agent)
        assert result == "Focus on clean, tested, idiomatic Python code."

    def test_no_instructions_uses_default(self):
        from nemo_switchyard.strategy.orchestrator.agents_sdk import (
            _DEFAULT_SPECIALIST_INSTRUCTIONS,
        )

        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("gpt-4o")],
        ))
        inner_agent = strategy._agent.tools[0]._agent_instance
        # instructions is now a dynamic callable; verify base text without context
        assert callable(inner_agent.instructions)
        result = inner_agent.instructions(None, inner_agent)
        assert result == _DEFAULT_SPECIALIST_INSTRUCTIONS

    def test_no_tool_name_uses_sanitized_model_id(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("openai/gpt-4o")],
        ))
        assert strategy._agent.tools[0].name == "openai_gpt_4o"

    def test_no_description_uses_default(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("gpt-4o")],
        ))
        assert "gpt-4o" in strategy._agent.tools[0].description

    def test_mixed_customization_across_specialists(self):
        """One specialist customized, the other uses defaults."""
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("model-a", description="Model A"),
                _make_model_descriptor(
                    "model-b",
                    description="Custom B",
                    tool_name="b_expert",
                    instructions="Be brief.",
                ),
            ],
        ))
        tools_by_name = {t.name: t for t in strategy._agent.tools}
        assert "model_a" in tools_by_name
        assert tools_by_name["model_a"].description == "Model A"

        assert "b_expert" in tools_by_name
        assert tools_by_name["b_expert"].description == "Custom B"
        b_instructions = tools_by_name["b_expert"]._agent_instance.instructions
        assert callable(b_instructions)
        assert b_instructions(None, None) == "Be brief."


class TestSanitizeToolName:
    """Verify _sanitize_tool_name handles various model ID patterns."""

    def test_slashes_replaced(self):
        from nemo_switchyard.strategy.orchestrator.agents_sdk import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("openai/gpt-4o") == "openai_gpt_4o"

    def test_hyphens_replaced(self):
        from nemo_switchyard.strategy.orchestrator.agents_sdk import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("nemotron-3-super") == "nemotron_3_super"

    def test_dots_replaced(self):
        from nemo_switchyard.strategy.orchestrator.agents_sdk import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("gpt-5.2") == "gpt_5_2"

    def test_already_clean(self):
        from nemo_switchyard.strategy.orchestrator.agents_sdk import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("my_model_123") == "my_model_123"


# ------------------------------------------------------------------ #
# Phase 4 — Streaming
# ------------------------------------------------------------------ #


def _mock_stream_event(delta_text: str) -> MagicMock:
    """Create a mock RawResponsesStreamEvent with a text delta."""
    data = MagicMock()
    data.type = "response.output_text.delta"
    data.delta = delta_text
    event = MagicMock()
    event.type = "raw_response_event"
    event.data = data
    return event


def _mock_non_text_event() -> MagicMock:
    """Create a mock event that is not a text delta (should be skipped)."""
    data = MagicMock()
    data.type = "response.created"
    event = MagicMock()
    event.type = "raw_response_event"
    event.data = data
    return event


def _mock_agent_updated_event() -> MagicMock:
    """Create a mock AgentUpdatedStreamEvent (should be skipped)."""
    event = MagicMock()
    event.type = "agent_updated_stream_event"
    return event


def _mock_streamed_result(
    events: list | None = None,
    usage: dict | None = None,
) -> MagicMock:
    """Build a mock RunResultStreaming.

    *events* defaults to two text-delta events yielding "Hello" and " world".
    """
    if events is None:
        events = [_mock_stream_event("Hello"), _mock_stream_event(" world")]

    async def stream_events():
        for e in events:
            yield e

    result = MagicMock()
    result.stream_events = stream_events
    if usage:
        resp = MagicMock()
        resp.usage.input_tokens = usage["input_tokens"]
        resp.usage.output_tokens = usage["output_tokens"]
        result.raw_responses = [resp]
    else:
        result.raw_responses = []
    return result


class TestStreaming:
    """Verify streaming path: aprocess returns async iterable of ChatCompletionChunks."""

    async def test_streaming_returns_async_iterable(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(return_value=_mock_streamed_result())
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            })

        chunks = [chunk async for chunk in response]
        assert len(chunks) > 0

    async def test_streaming_uses_run_streamed(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(return_value=_mock_streamed_result())
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            })

        MockRunner.run_streamed.assert_called_once()
        MockRunner.run.assert_not_called()

    async def test_non_streaming_uses_run(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=_mock_run_result("OK"))
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": False,
            })

        MockRunner.run.assert_called_once()

    async def test_streaming_chunks_are_chat_completion_chunks(self):
        from openai.types.chat import ChatCompletionChunk

        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(return_value=_mock_streamed_result())
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            })

        chunks = [chunk async for chunk in response]
        for chunk in chunks:
            assert isinstance(chunk, ChatCompletionChunk)
            assert chunk.object == "chat.completion.chunk"
            assert chunk.model == "gpt-4o"

    async def test_streaming_text_deltas_in_order(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        events = [
            _mock_stream_event("Hello"),
            _mock_stream_event(", "),
            _mock_stream_event("world!"),
        ]

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(
                return_value=_mock_streamed_result(events=events),
            )
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            })

        chunks = [chunk async for chunk in response]
        text_chunks = [c for c in chunks if c.choices[0].delta.content is not None]
        assert len(text_chunks) == 3
        full_text = "".join(c.choices[0].delta.content for c in text_chunks)
        assert full_text == "Hello, world!"

    async def test_streaming_final_chunk_has_stop(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(return_value=_mock_streamed_result())
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            })

        chunks = [chunk async for chunk in response]
        last = chunks[-1]
        assert last.choices[0].finish_reason == "stop"

    async def test_streaming_non_text_events_skipped(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        events = [
            _mock_non_text_event(),
            _mock_stream_event("Hello"),
            _mock_agent_updated_event(),
            _mock_non_text_event(),
        ]

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(
                return_value=_mock_streamed_result(events=events),
            )
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            })

        chunks = [chunk async for chunk in response]
        text_chunks = [c for c in chunks if c.choices[0].delta.content is not None]
        assert len(text_chunks) == 1
        assert text_chunks[0].choices[0].delta.content == "Hello"

    async def test_streaming_consistent_id_across_chunks(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()
        events = [_mock_stream_event("A"), _mock_stream_event("B")]

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(
                return_value=_mock_streamed_result(events=events),
            )
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            })

        chunks = [chunk async for chunk in response]
        ids = {c.id for c in chunks}
        assert len(ids) == 1, f"All chunks should share one ID, got {ids}"

    async def test_streaming_includes_usage_in_final_chunk(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(
                return_value=_mock_streamed_result(
                    usage={"input_tokens": 15, "output_tokens": 25},
                ),
            )
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            })

        chunks = [chunk async for chunk in response]
        last = chunks[-1]
        assert last.usage is not None
        assert last.usage.prompt_tokens == 15
        assert last.usage.completion_tokens == 25
        assert last.usage.total_tokens == 40

    async def test_streaming_sets_model_in_context(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(return_value=_mock_streamed_result())
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            })

        # Context is set after consuming the stream
        _ = [chunk async for chunk in response]
        assert ctx.metadata["_proxy_actual_model"] == "gpt-4o"

    async def test_streaming_passes_input_and_context_to_runner(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(return_value=_mock_streamed_result())
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hello"},
                ],
                "stream": True,
            })

        call_kwargs = MockRunner.run_streamed.call_args.kwargs
        assert call_kwargs["context"] == {"system_message": "Be concise."}
        assert len(call_kwargs["input"]) == 1
        assert call_kwargs["input"][0] == {"role": "user", "content": "Hello"}

    async def test_streaming_max_turns_passed(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config(max_delegation_depth=4))
        ctx = ProxyContext()

        with patch(_RUNNER) as MockRunner:
            MockRunner.run_streamed = MagicMock(return_value=_mock_streamed_result())
            await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            })

        assert MockRunner.run_streamed.call_args.kwargs["max_turns"] == 4


# ------------------------------------------------------------------ #
# Stats tracking
# ------------------------------------------------------------------ #


from nemo_switchyard.strategy.orchestrator.agents_sdk import (  # noqa: E402
    OrchestratorStats as _OrchestratorStats,
)


class TestOrchestratorStats:
    """Verify per-model stats tracking."""

    def test_stats_initialized_on_strategy(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        stats = strategy.get_routing_stats()
        assert stats["total_requests"] == 0
        assert stats["models"] == {}

    def test_stats_recorded_after_request(self):
        """Stats are recorded by the _StatsTrackingModel wrapper at model
        call time, so we simulate that by recording directly into the
        strategy's shared stats and verifying that _record_stats increments
        the request counter."""
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        ctx = ProxyContext()

        # Simulate what _StatsTrackingModel does when the model is called.
        strategy._stats.record_usage("gpt-4o", 100, 50)

        mock_result = _mock_run_result("Hello!")
        mock_result.raw_responses = []

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=mock_result)
            import asyncio
            asyncio.get_event_loop().run_until_complete(
                strategy.aprocess(ctx, {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Hello"}],
                })
            )

        stats = strategy.get_routing_stats()
        assert stats["total_requests"] == 1
        assert "gpt-4o" in stats["models"]
        assert stats["models"]["gpt-4o"]["prompt_tokens"] == 100
        assert stats["models"]["gpt-4o"]["completion_tokens"] == 50
        assert stats["models"]["gpt-4o"]["total_tokens"] == 150

    def test_stats_reset(self):
        stats = _OrchestratorStats()
        stats.record_request()
        stats.record_usage("model-a", 100, 50)
        assert stats.total_requests == 1

        stats.reset()
        assert stats.total_requests == 0
        assert stats.models == {}

    def test_stats_multiple_models(self):
        stats = _OrchestratorStats()
        stats.record_request()
        stats.record_usage("orchestrator", 100, 50)
        stats.record_usage("specialist", 30, 20)

        result = stats.to_dict()
        assert result["total_requests"] == 1
        assert result["total_tokens"]["total"] == 200
        assert "orchestrator" in result["models"]
        assert "specialist" in result["models"]
        assert result["models"]["orchestrator"]["total_tokens"] == 150
        assert result["models"]["specialist"]["total_tokens"] == 50

    def test_stats_token_pct(self):
        stats = _OrchestratorStats()
        stats.record_usage("model-a", 75, 25)
        stats.record_usage("model-b", 0, 0)

        result = stats.to_dict()
        assert result["models"]["model-a"]["token_pct"] == 100.0
        assert result["models"]["model-b"]["token_pct"] == 0.0

    def test_get_endpoint_returns_routing_stats_endpoint(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        endpoint = strategy.get_endpoint()
        assert endpoint is not None
        assert hasattr(endpoint, "register")

    def test_reset_routing_stats(self):
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(_make_config())
        strategy._stats.record_request()
        strategy._stats.record_usage("gpt-4o", 100, 50)
        assert strategy.get_routing_stats()["total_requests"] == 1

        strategy.reset_routing_stats()
        assert strategy.get_routing_stats()["total_requests"] == 0


# ------------------------------------------------------------------ #
# OrchestratorRecipeFactory
# ------------------------------------------------------------------ #


from nemo_switchyard.config.orchestrator.recipes import (  # noqa: E402
    OrchestratorRecipeFactory,
)


class TestRecipeFactory:
    """Verify OrchestratorRecipeFactory produces valid configs."""

    def test_tb2_returns_config(self):
        config = OrchestratorRecipeFactory.tb2()
        assert config.orchestrator_model == "openai/openai/gpt-5.2"
        assert config.orchestrator_instructions is not None
        assert config.delegation_guidance is not None
        assert config.default_specialist_instructions is not None

    def test_tb2_has_one_specialist(self):
        config = OrchestratorRecipeFactory.tb2()
        assert len(config.available_models) == 1
        assert config.available_models[0].tool_name == "quick_tasks"

    def test_tb2_specialist_has_description_and_instructions(self):
        config = OrchestratorRecipeFactory.tb2()
        specialist = config.available_models[0]
        assert specialist.description is not None
        assert specialist.instructions is not None
        assert "terminal" in specialist.description.lower()

    def test_tb2_passes_api_credentials(self):
        config = OrchestratorRecipeFactory.tb2(
            api_key="test-key", api_base="http://test:8000/v1",
        )
        assert config.orchestrator_api_key == "test-key"
        assert config.orchestrator_base_url == "http://test:8000/v1"
        backend = config.available_models[0].config.backend
        assert backend is not None
        assert backend.api_key == "test-key"
        assert backend.api_base == "http://test:8000/v1"

    def test_tb2_custom_specialists_override_defaults(self):
        custom = [_make_model_descriptor("custom-model", description="Custom")]
        config = OrchestratorRecipeFactory.tb2(specialists=custom)
        assert len(config.available_models) == 1
        assert config.available_models[0].model_id == "custom-model"

    def test_swe_bench_returns_config(self):
        config = OrchestratorRecipeFactory.swe_bench()
        assert config.orchestrator_model == "openai/openai/gpt-5.2"
        assert len(config.available_models) == 1
        assert config.available_models[0].tool_name == "quick_edits"

    def test_swe_bench_instructions_mention_code(self):
        config = OrchestratorRecipeFactory.swe_bench()
        assert "code" in (config.orchestrator_instructions or "").lower()
        assert "debug" in (config.orchestrator_instructions or "").lower()

    def test_plan_execution_returns_config_with_executor(self):
        config = OrchestratorRecipeFactory.plan_execution()
        assert len(config.available_models) == 1
        assert config.available_models[0].tool_name == "executor"

    def test_plan_execution_custom_specialists_override_defaults(self):
        custom = [_make_model_descriptor("only-one")]
        config = OrchestratorRecipeFactory.plan_execution(specialists=custom)
        assert len(config.available_models) == 1

    def test_all_presets_set_max_delegation_depth(self):
        for factory in [
            OrchestratorRecipeFactory.tb2,
            OrchestratorRecipeFactory.swe_bench,
            OrchestratorRecipeFactory.plan_execution,
        ]:
            config = factory(max_delegation_depth=7)
            assert config.max_delegation_depth == 7


class TestConfigPromptOverride:
    """Verify strategy reads prompts from config, falling back to defaults."""

    def test_config_instructions_override_default(self):
        config = _make_config(orchestrator_instructions="Custom instructions.")
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(config)
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert result.startswith("Custom instructions.")

    def test_config_delegation_guidance_override(self):
        config = _make_config(
            available_models=[_make_model_descriptor("spec-1")],
            delegation_guidance="\n\nCustom delegation.",
        )
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(config)
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert "Custom delegation." in result

    def test_config_specialist_instructions_fallback(self):
        config = _make_config(
            available_models=[_make_model_descriptor("spec-1")],
            default_specialist_instructions="Config-level specialist prompt.",
        )
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(config)
        inner_agent = strategy._agent.tools[0]._agent_instance
        assert callable(inner_agent.instructions)
        assert inner_agent.instructions(None, None) == "Config-level specialist prompt."

    def test_per_specialist_instructions_override_config_default(self):
        config = _make_config(
            available_models=[
                _make_model_descriptor("spec-1", instructions="Per-specialist."),
            ],
            default_specialist_instructions="Config-level default.",
        )
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(config)
        inner_agent = strategy._agent.tools[0]._agent_instance
        assert callable(inner_agent.instructions)
        assert inner_agent.instructions(None, None) == "Per-specialist."

    def test_none_config_fields_use_module_defaults(self):
        config = _make_config()
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(config)
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert result.startswith("You are an expert software engineer")

    def test_specialist_dynamic_instructions_appends_system_message(self):
        """Specialist instructions include system_message from run context."""
        config = _make_config(
            available_models=[_make_model_descriptor("spec-1")],
            default_specialist_instructions="You are a specialist.",
        )
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(config)
        instructions_fn = strategy._agent.tools[0]._agent_instance.instructions
        assert callable(instructions_fn)

        # Without context — returns base instructions only
        assert instructions_fn(None, None) == "You are a specialist."

        # With system_message context — appends it
        ctx = MagicMock()
        ctx.context = {"system_message": "Format: JSON with {commands: [...]}"}
        result = instructions_fn(ctx, None)
        assert "You are a specialist." in result
        assert "Format: JSON with {commands: [...]}" in result
        assert "Task context" in result


class TestRecipePresetIntegration:
    """Verify orchestrator_recipe() accepts preset and config."""

    def test_preset_tb2_creates_valid_chain(self):
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        proxy = NemoSwitchyardRecipes.orchestrator_recipe(
            preset="tb2",
            orchestrator_api_key="test-key",
            orchestrator_base_url="http://localhost:9999/v1",
        )
        assert isinstance(proxy, NemoSwitchyard)
        assert len(proxy.strategies) == 3

    def test_preset_config_creates_valid_chain(self):
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        config = OrchestratorRecipeFactory.swe_bench(
            api_key="test-key", api_base="http://localhost:9999/v1",
        )
        proxy = NemoSwitchyardRecipes.orchestrator_recipe(config=config)
        assert isinstance(proxy, NemoSwitchyard)

    def test_invalid_preset_raises(self):
        import pytest as _pytest  # noqa: PT013

        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        with _pytest.raises(ValueError, match="Unknown orchestrator recipe"):
            NemoSwitchyardRecipes.orchestrator_recipe(
                preset="nonexistent",
                orchestrator_api_key="key",
            )

    def test_no_preset_no_model_raises(self):
        import pytest as _pytest  # noqa: PT013

        from nemo_switchyard.core.recipes import NemoSwitchyardRecipes

        with _pytest.raises(ValueError, match="orchestrator_model is required"):
            NemoSwitchyardRecipes.orchestrator_recipe(
                orchestrator_api_key="key",
            )


# ================================================================== #
# Live-LLM tests (require NVIDIA_API_KEY)
#
# These call strategy.aprocess() and the orchestrator recipe directly
# against a real backend — they validate library-level behavior, not
# the HTTP server layer.
# ================================================================== #


import pytest  # noqa: E402

from nemo_switchyard.core.recipes import (  # noqa: E402
    NemoSwitchyardRecipes as _Recipes,
)


def _get_nvidia() -> dict:
    """Resolve NVIDIA credentials from env or secrets.json."""
    from tests.offline_production_tests.conftest import get_nvidia_config
    return get_nvidia_config()


_nvidia = _get_nvidia()
_skip_no_key = "NVIDIA_API_KEY not set (required for live-LLM tests)"


def _nvidia_descriptor(
    model_id: str | None = None,
    description: str | None = None,
) -> ModelDescriptor:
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


def _live_strategy(
    available_models: list[ModelDescriptor] | None = None,
) -> NemoSwitchyardAgentsSdkOrchestratorStrategy:
    return NemoSwitchyardAgentsSdkOrchestratorStrategy(
        NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
            orchestrator_model=_nvidia["model"],
            orchestrator_api_key=_nvidia["api_key"],
            orchestrator_base_url=_nvidia["base_url"],
            available_models=available_models or [],
        )
    )


def _live_request(
    messages: list[dict],
    model: str | None = None,
) -> dict:
    return {
        "model": model or _nvidia["model"],
        "messages": messages,
    }


# Phase 1 — Direct response

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveDirectResponse:
    async def test_simple_greeting(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "Say hello in one word."},
        ]))
        assert response.choices[0].message.content
        assert response.choices[0].message.role == "assistant"

    async def test_math_correctness(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "What is 15 * 3? Reply with just the number."},
        ]))
        assert "45" in response.choices[0].message.content


# Phase 1 — Response format

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveResponseFormat:
    async def test_response_has_required_fields(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "Say OK."},
        ]))
        assert response.id
        assert response.object == "chat.completion"
        assert response.model
        assert response.created > 0
        assert len(response.choices) == 1
        assert response.choices[0].finish_reason == "stop"

    async def test_response_has_usage(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "What is 2+2?"},
        ]))
        assert response.usage is not None
        assert response.usage.prompt_tokens > 0
        assert response.usage.completion_tokens > 0
        assert response.usage.total_tokens == (
            response.usage.prompt_tokens + response.usage.completion_tokens
        )

    async def test_model_stored_in_context(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "Hi."},
        ]))
        assert ctx.metadata["_proxy_actual_model"] == _nvidia["model"]


# Phase 1 — System message

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveSystemMessage:
    async def test_system_message_changes_response_language(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "system", "content": "Always respond in French, no matter what."},
            {"role": "user", "content": "What color is the sky?"},
        ]))
        content = response.choices[0].message.content.lower()
        french_indicators = ["bleu", "ciel", "le ", "la ", "est ", "du "]
        assert any(w in content for w in french_indicators), (
            f"Expected French response, got: {content[:200]}"
        )

    async def test_system_message_constrains_format(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "system", "content": "Reply with exactly one word. Nothing else."},
            {"role": "user", "content": "What is the capital of Japan?"},
        ]))
        content = response.choices[0].message.content.strip()
        words = content.split()
        assert len(words) <= 3, f"Expected ~1 word, got {len(words)}: {content}"
        assert "tokyo" in content.lower()


# Phase 1 — Multi-turn

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveMultiTurn:
    async def test_two_turn_name_recall(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "My name is Alice."},
            {"role": "assistant", "content": "Nice to meet you, Alice!"},
            {"role": "user", "content": "What is my name? Reply with just the name."},
        ]))
        assert "Alice" in response.choices[0].message.content

    async def test_three_turn_context_accumulation(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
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
        if not _nvidia["api_key"]:
            pytest.skip(_skip_no_key)
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = strategy.process(ctx, _live_request([
            {"role": "user", "content": "Say yes."},
        ]))
        content = response.choices[0].message.content.lower()
        assert "yes" in content


# Phase 3 — Specialist overrides

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveSpecialistOverrides:
    async def test_custom_instructions_influence_specialist(self):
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
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(
            NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
                orchestrator_model=_nvidia["model"],
                orchestrator_api_key=_nvidia["api_key"],
                orchestrator_base_url=_nvidia["base_url"],
                available_models=[specialist],
            )
        )
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "Say hello world."},
        ]))
        assert response.choices[0].message.content
        assert response.object == "chat.completion"

    async def test_custom_name_does_not_break_delegation(self):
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
        strategy = NemoSwitchyardAgentsSdkOrchestratorStrategy(
            NemoSwitchyardAgentsSdkOrchestratorStrategyConfig(
                orchestrator_model=_nvidia["model"],
                orchestrator_api_key=_nvidia["api_key"],
                orchestrator_base_url=_nvidia["base_url"],
                available_models=[specialist],
            )
        )
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "What is 3 + 4? Reply with just the number."},
        ]))
        assert response.choices[0].message.content
        assert response.usage is not None


# Phase 2 — Agent-as-tool delegation

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveDelegation:
    async def test_orchestrator_with_single_specialist(self):
        specialist = _nvidia_descriptor(description="General-purpose assistant")
        strategy = _live_strategy(available_models=[specialist])
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "What is 7 * 8? Reply with just the number."},
        ]))
        assert response.choices[0].message.content
        assert response.object == "chat.completion"

    async def test_direct_response_still_works_with_specialists(self):
        specialist = _nvidia_descriptor(description="Expert at complex analysis")
        strategy = _live_strategy(available_models=[specialist])
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "Say hello in one word."},
        ]))
        assert response.choices[0].message.content

    async def test_response_format_valid_with_delegation(self):
        specialist = _nvidia_descriptor(description="Coding assistant")
        strategy = _live_strategy(available_models=[specialist])
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, _live_request([
            {"role": "user", "content": "Write a Python function that adds two numbers."},
        ]))
        assert response.id
        assert response.object == "chat.completion"
        assert response.choices[0].message.role == "assistant"
        assert response.choices[0].message.content
        assert response.usage is not None
        assert response.usage.total_tokens > 0


# Phase 4 — Streaming

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveStreaming:
    async def test_streaming_direct_response(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            **_live_request([{"role": "user", "content": "Say hello in one word."}]),
            "stream": True,
        })
        chunks = [chunk async for chunk in response]
        assert len(chunks) >= 2
        last = chunks[-1]
        assert last.choices[0].finish_reason == "stop"
        text_parts = [
            c.choices[0].delta.content for c in chunks if c.choices[0].delta.content
        ]
        assert len("".join(text_parts)) > 0

    async def test_streaming_chunks_are_valid_format(self):
        from openai.types.chat import ChatCompletionChunk
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            **_live_request([{"role": "user", "content": "What is 2+2?"}]),
            "stream": True,
        })
        chunks = [chunk async for chunk in response]
        for chunk in chunks:
            assert isinstance(chunk, ChatCompletionChunk)
            assert chunk.object == "chat.completion.chunk"
            assert chunk.model

    async def test_streaming_consistent_ids(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            **_live_request([{"role": "user", "content": "Say OK."}]),
            "stream": True,
        })
        chunks = [chunk async for chunk in response]
        ids = {c.id for c in chunks}
        assert len(ids) == 1, f"Expected one consistent id, got {ids}"

    async def test_streaming_with_specialist(self):
        specialist = _nvidia_descriptor(description="General assistant")
        strategy = _live_strategy(available_models=[specialist])
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            **_live_request([{"role": "user", "content": "What is 5 * 6?"}]),
            "stream": True,
        })
        chunks = [chunk async for chunk in response]
        assert len(chunks) >= 2
        text_parts = [
            c.choices[0].delta.content for c in chunks if c.choices[0].delta.content
        ]
        assert len("".join(text_parts)) > 0

    async def test_streaming_sets_model_in_context(self):
        strategy = _live_strategy()
        ctx = ProxyContext()
        response = await strategy.aprocess(ctx, {
            **_live_request([{"role": "user", "content": "Hi."}]),
            "stream": True,
        })
        _ = [chunk async for chunk in response]
        assert ctx.metadata["_proxy_actual_model"] == _nvidia["model"]


# Phase 5 — Recipe

@pytest.mark.skipif(not _nvidia["api_key"], reason=_skip_no_key)
class TestLiveRecipe:
    def test_recipe_creates_valid_chain(self):
        from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard
        proxy = _Recipes.orchestrator_recipe(
            orchestrator_model=_nvidia["model"],
            orchestrator_api_key=_nvidia["api_key"],
            orchestrator_base_url=_nvidia["base_url"],
        )
        assert isinstance(proxy, NemoSwitchyard)
        assert len(proxy.strategies) == 3

    async def test_recipe_end_to_end(self):
        proxy = _Recipes.orchestrator_recipe(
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
        specialist = _nvidia_descriptor(description="General-purpose assistant")
        proxy = _Recipes.orchestrator_recipe(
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
