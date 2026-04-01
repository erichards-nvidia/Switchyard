"""Unit tests for NemoSwitchyardOrchestratorStrategy."""

from unittest.mock import AsyncMock, MagicMock, patch

from agents import OpenAIChatCompletionsModel

from nemo_switchyard.config.nemo_switchyard_orchestrator_strategy_config import (
    ModelDescriptor,
    NemoSwitchyardOrchestratorStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    ModelConfig,
    ReasoningEffortPolicy,
)
from nemo_switchyard.core.proxy_context import ProxyContext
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

    def test_model_descriptor_tool_customization_fields(self):
        descriptor = ModelDescriptor(
            model_id="gpt-4o",
            tool_name="coding_expert",
            description="Expert at code generation",
            instructions="Focus on clean, tested code.",
        )
        assert descriptor.model_id == "gpt-4o"
        assert descriptor.tool_name == "coding_expert"
        assert descriptor.instructions == "Focus on clean, tested code."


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

    def test_agent_uses_dynamic_instructions(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        assert callable(strategy._agent.instructions)


# ------------------------------------------------------------------ #
# Input preparation (_prepare_input)
# ------------------------------------------------------------------ #


class TestPrepareInput:
    def test_simple_messages_pass_through(self):
        _, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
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
        sys_msg, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ],
        })
        assert sys_msg == "Be concise."
        assert len(items) == 1
        assert items[0] == {"role": "user", "content": "Hello"}

    def test_developer_message_extracted(self):
        sys_msg, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "developer", "content": "Respond in JSON."},
                {"role": "user", "content": "List colors"},
            ],
        })
        assert sys_msg == "Respond in JSON."
        assert len(items) == 1

    def test_multiple_system_messages_merged(self):
        sys_msg, _ = NemoSwitchyardOrchestratorStrategy._prepare_input({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "developer", "content": "Respond in JSON."},
                {"role": "user", "content": "Hello"},
            ],
        })
        assert sys_msg == "Be concise.\n\nRespond in JSON."

    def test_no_system_message_returns_none(self):
        sys_msg, _ = NemoSwitchyardOrchestratorStrategy._prepare_input({
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert sys_msg is None

    def test_tool_calls_converted_to_function_call(self):
        _, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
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
        _, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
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
        sys_msg, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
            "messages": [],
        })
        assert sys_msg is None
        assert items == ""

    def test_only_system_message_returns_empty_string(self):
        sys_msg, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
            "messages": [{"role": "system", "content": "Be helpful."}],
        })
        assert sys_msg == "Be helpful."
        assert items == ""

    def test_multimodal_content_passes_through(self):
        _, items = NemoSwitchyardOrchestratorStrategy._prepare_input({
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

        assert response.object == "chat.completion"
        assert response.model == "gpt-4o"
        assert len(response.choices) == 1
        assert response.choices[0].index == 0
        assert response.choices[0].message.role == "assistant"
        assert response.choices[0].finish_reason == "stop"
        assert response.created > 0

    async def test_response_uses_sdk_response_id(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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

        with patch(_RUNNER) as MockRunner:
            MockRunner.run = AsyncMock(return_value=_mock_run_result("Response"))
            response = await strategy.aprocess(ctx, {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Test"}],
            })

        assert response.usage is None

    async def test_sets_actual_model_in_context(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert result == (
            "You are a general-purpose assistant. "
            "Answer the user's question directly and helpfully."
        )

    def test_system_message_appended(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
        ctx = MagicMock()
        ctx.context = {"system_message": "Be concise."}
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert "Be concise." in result
        assert result.startswith("You are a general-purpose assistant.")

    def test_delegation_guidance_when_specialists_present(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("spec-1")],
        ))
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, MagicMock())
        assert "specialist" in result.lower()
        assert "delegate" in result.lower()

    def test_no_delegation_guidance_when_no_specialists(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config())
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("model-a", description="Specialist A"),
                _make_model_descriptor("model-b", description="Specialist B"),
            ],
        ))
        assert len(strategy._agent.tools) == 2

    def test_no_specialists_means_no_tools(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(available_models=[]))
        assert len(strategy._agent.tools) == 0

    def test_tool_names_sanitized(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("openai/gpt-4o"),
                _make_model_descriptor("nvidia/nemotron-3"),
            ],
        ))
        tool_names = [t.name for t in strategy._agent.tools]
        assert "openai_gpt_4o" in tool_names
        assert "nvidia_nemotron_3" in tool_names

    def test_tool_descriptions_from_descriptor(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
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

        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("test-model")],
        ))
        assert isinstance(strategy._agent.tools[0], FunctionTool)


class TestAgentToolDelegation:
    """Verify that delegation through agent-tools produces valid output."""

    async def test_delegation_produces_final_output(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("specialist-1")],
        ))
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, strategy._agent)
        assert "specialist" in result.lower()

    def test_instructions_no_delegation_without_specialists(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(available_models=[]))
        ctx = MagicMock()
        ctx.context = None
        result = strategy._dynamic_instructions(ctx, strategy._agent)
        assert "specialist" not in result.lower()

    async def test_max_turns_passed_to_runner(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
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
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor("gpt-4o", description="General", tool_name="coding_expert"),
            ],
        ))
        assert len(strategy._agent.tools) == 1
        assert strategy._agent.tools[0].name == "coding_expert"

    def test_custom_description(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[
                _make_model_descriptor(
                    "gpt-4o",
                    description="Expert at writing production-quality code",
                ),
            ],
        ))
        assert strategy._agent.tools[0].description == "Expert at writing production-quality code"

    def test_custom_name_and_description_together(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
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

        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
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
        assert inner_agent.instructions == "Focus on clean, tested, idiomatic Python code."

    def test_no_instructions_uses_default(self):
        from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
            _DEFAULT_SPECIALIST_INSTRUCTIONS,
        )

        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("gpt-4o")],
        ))
        inner_agent = strategy._agent.tools[0]._agent_instance
        assert inner_agent.instructions == _DEFAULT_SPECIALIST_INSTRUCTIONS

    def test_no_tool_name_uses_sanitized_model_id(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("openai/gpt-4o")],
        ))
        assert strategy._agent.tools[0].name == "openai_gpt_4o"

    def test_no_description_uses_default(self):
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
            available_models=[_make_model_descriptor("gpt-4o")],
        ))
        assert "gpt-4o" in strategy._agent.tools[0].description

    def test_mixed_customization_across_specialists(self):
        """One specialist customized, the other uses defaults."""
        strategy = NemoSwitchyardOrchestratorStrategy(_make_config(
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
        assert tools_by_name["b_expert"]._agent_instance.instructions == "Be brief."


class TestSanitizeToolName:
    """Verify _sanitize_tool_name handles various model ID patterns."""

    def test_slashes_replaced(self):
        from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("openai/gpt-4o") == "openai_gpt_4o"

    def test_hyphens_replaced(self):
        from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("nemotron-3-super") == "nemotron_3_super"

    def test_dots_replaced(self):
        from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("gpt-5.2") == "gpt_5_2"

    def test_already_clean(self):
        from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
            _sanitize_tool_name,
        )

        assert _sanitize_tool_name("my_model_123") == "my_model_123"
