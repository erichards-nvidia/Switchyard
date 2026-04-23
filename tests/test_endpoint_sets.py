"""Tests for nemo_switchyard.server.endpoint_sets."""

from unittest.mock import MagicMock

from nemo_switchyard.foundation.infra import (
    DefaultResponseTranslator,
    OpenAILLMBackend,
    SwitchyardV2,
    SwitchyardV2AnthropicMessagesEndpoint,
    SwitchyardV2OpenAIChatEndpoint,
    SwitchyardV2ResponsesEndpoint,
)
from nemo_switchyard.server.endpoint_sets import InboundFormat, build_endpoints
from nemo_switchyard.server.endpoints.anthropic_endpoint import AnthropicMessagesEndpoint
from nemo_switchyard.server.endpoints.health_endpoint import HealthEndpoint
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.server.endpoints.openai_endpoint import OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.openai_responses_endpoint import OpenAIResponsesEndpoint


class TestBuildEndpoints:
    def test_openai_format(self):
        eps = build_endpoints(InboundFormat.OPENAI)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint, ModelsEndpoint,
            OpenAIChatEndpoint, OpenAIResponsesEndpoint,
        ]

    def test_anthropic_format(self):
        eps = build_endpoints(InboundFormat.ANTHROPIC)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint, ModelsEndpoint,
            AnthropicMessagesEndpoint,
        ]

    def test_both_format(self):
        eps = build_endpoints(InboundFormat.BOTH)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint,
            ModelsEndpoint,
            OpenAIChatEndpoint,
            OpenAIResponsesEndpoint,
            AnthropicMessagesEndpoint,
        ]

    def test_models_always_present(self):
        for fmt in InboundFormat:
            eps = build_endpoints(fmt)
            types = [type(e) for e in eps]
            assert ModelsEndpoint in types

    def test_disable_backend_streaming_passed_through(self):
        eps = build_endpoints(InboundFormat.OPENAI, disable_backend_streaming=True)
        responses_ep = [e for e in eps if isinstance(e, OpenAIResponsesEndpoint)][0]
        assert responses_ep._disable_backend_streaming is True

    def test_disable_backend_streaming_default_false(self):
        eps = build_endpoints(InboundFormat.OPENAI)
        responses_ep = [e for e in eps if isinstance(e, OpenAIResponsesEndpoint)][0]
        assert responses_ep._disable_backend_streaming is False

    def test_health_always_first(self):
        for fmt in InboundFormat:
            eps = build_endpoints(fmt)
            assert isinstance(eps[0], HealthEndpoint)

    def test_anthropic_no_openai_endpoints(self):
        eps = build_endpoints(InboundFormat.ANTHROPIC)
        types = [type(e) for e in eps]
        assert OpenAIChatEndpoint not in types
        assert OpenAIResponsesEndpoint not in types

    def test_openai_no_anthropic_endpoints(self):
        eps = build_endpoints(InboundFormat.OPENAI)
        types = [type(e) for e in eps]
        assert AnthropicMessagesEndpoint not in types


class TestInboundFormat:
    def test_enum_values(self):
        assert InboundFormat.OPENAI.value == "openai"
        assert InboundFormat.ANTHROPIC.value == "anthropic"
        assert InboundFormat.BOTH.value == "both"

    def test_string_construction(self):
        assert InboundFormat("openai") is InboundFormat.OPENAI
        assert InboundFormat("anthropic") is InboundFormat.ANTHROPIC
        assert InboundFormat("both") is InboundFormat.BOTH


def _make_v2_switchyard() -> SwitchyardV2:
    """Build a minimal ``SwitchyardV2`` for dispatch tests — no network calls."""
    return SwitchyardV2(
        backend=OpenAILLMBackend(MagicMock()),
        translator=DefaultResponseTranslator(),
    )


class TestBuildEndpointsV2Dispatch:
    """``build_endpoints`` dispatches on ``switchyard.state_key``."""

    def test_v2_openai_returns_v2_endpoint_classes(self):
        eps = build_endpoints(
            InboundFormat.OPENAI, switchyard=_make_v2_switchyard(),
        )
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint,
            SwitchyardV2OpenAIChatEndpoint,
            SwitchyardV2ResponsesEndpoint,
        ]

    def test_v2_anthropic_returns_v2_endpoint_class(self):
        eps = build_endpoints(
            InboundFormat.ANTHROPIC, switchyard=_make_v2_switchyard(),
        )
        types = [type(e) for e in eps]
        assert types == [HealthEndpoint, SwitchyardV2AnthropicMessagesEndpoint]

    def test_v2_both_returns_all_three_v2_endpoints(self):
        eps = build_endpoints(
            InboundFormat.BOTH, switchyard=_make_v2_switchyard(),
        )
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint,
            SwitchyardV2OpenAIChatEndpoint,
            SwitchyardV2ResponsesEndpoint,
            SwitchyardV2AnthropicMessagesEndpoint,
        ]

    def test_v2_includes_health_but_skips_models(self):
        """V2 endpoints include Health (always first) but omit Models for now.

        ``HealthEndpoint`` was promoted to the V2 endpoint set in commit
        bd4bc39; ``ModelsEndpoint`` still reaches into V1-only attrs so
        it remains V1-only until it becomes version-agnostic.
        """
        eps = build_endpoints(
            InboundFormat.BOTH, switchyard=_make_v2_switchyard(),
        )
        types = [type(e) for e in eps]
        assert types[0] is HealthEndpoint
        assert ModelsEndpoint not in types

    def test_v2_does_not_return_v1_classes(self):
        eps = build_endpoints(
            InboundFormat.BOTH, switchyard=_make_v2_switchyard(),
        )
        types = [type(e) for e in eps]
        assert OpenAIChatEndpoint not in types
        assert OpenAIResponsesEndpoint not in types
        assert AnthropicMessagesEndpoint not in types

    def test_unknown_state_key_defaults_to_v1(self):
        """Dispatch is state-key driven; anything other than ``switchyard_v2`` is V1."""
        fake = MagicMock()
        fake.state_key = "something_else"
        eps = build_endpoints(InboundFormat.OPENAI, switchyard=fake)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint, ModelsEndpoint,
            OpenAIChatEndpoint, OpenAIResponsesEndpoint,
        ]

    def test_none_switchyard_defaults_to_v1(self):
        """Backward compat — omitting ``switchyard`` still returns V1 endpoints."""
        eps = build_endpoints(InboundFormat.OPENAI)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint, ModelsEndpoint,
            OpenAIChatEndpoint, OpenAIResponsesEndpoint,
        ]


class TestSwitchyardV2RecipesDispatchIntegration:
    """End-to-end: a ``SwitchyardV2Recipes`` output routes through V2 endpoints."""

    def test_passthrough_recipe_dispatches_to_v2_endpoints(self):
        from nemo_switchyard.foundation.infra import SwitchyardV2Recipes

        switchyard = SwitchyardV2Recipes.passthrough_recipe(
            api_key="sk-test", base_url="https://example.invalid/v1",
        )
        assert switchyard.state_key == "switchyard_v2"

        eps = build_endpoints(InboundFormat.BOTH, switchyard=switchyard)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint,
            SwitchyardV2OpenAIChatEndpoint,
            SwitchyardV2ResponsesEndpoint,
            SwitchyardV2AnthropicMessagesEndpoint,
        ]
