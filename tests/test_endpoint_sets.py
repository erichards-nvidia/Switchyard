"""Tests for nemo_switchyard.server.endpoint_sets."""

from nemo_switchyard.server.endpoint_sets import InboundFormat, build_endpoints
from nemo_switchyard.server.endpoints.anthropic_endpoint import AnthropicMessagesEndpoint
from nemo_switchyard.server.endpoints.health_endpoint import HealthEndpoint
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.server.endpoints.openai_endpoint import OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.openai_responses_endpoint import OpenAIResponsesEndpoint
from nemo_switchyard.server.endpoints.route_endpoint import RouteEndpoint


class TestBuildEndpoints:
    def test_openai_format(self):
        eps = build_endpoints(InboundFormat.OPENAI)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint, ModelsEndpoint, RouteEndpoint,
            OpenAIChatEndpoint, OpenAIResponsesEndpoint,
        ]

    def test_anthropic_format(self):
        eps = build_endpoints(InboundFormat.ANTHROPIC)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint, ModelsEndpoint, RouteEndpoint,
            AnthropicMessagesEndpoint,
        ]

    def test_both_format(self):
        eps = build_endpoints(InboundFormat.BOTH)
        types = [type(e) for e in eps]
        assert types == [
            HealthEndpoint,
            ModelsEndpoint,
            RouteEndpoint,
            OpenAIChatEndpoint,
            OpenAIResponsesEndpoint,
            AnthropicMessagesEndpoint,
        ]

    def test_models_and_route_always_present(self):
        for fmt in InboundFormat:
            eps = build_endpoints(fmt)
            types = [type(e) for e in eps]
            assert ModelsEndpoint in types
            assert RouteEndpoint in types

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
