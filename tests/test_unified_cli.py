"""Tests for the unified nemo-switchyard CLI (run_server.py).

Tests argument parsing and server construction for each subcommand
without actually starting uvicorn.
"""

from unittest.mock import MagicMock, patch

from nemo_switchyard.server.endpoints.anthropic_endpoint import AnthropicMessagesEndpoint
from nemo_switchyard.server.endpoints.health_endpoint import HealthEndpoint
from nemo_switchyard.server.endpoints.models_endpoint import ModelsEndpoint
from nemo_switchyard.server.endpoints.openai_endpoint import OpenAIChatEndpoint
from nemo_switchyard.server.endpoints.openai_responses_endpoint import OpenAIResponsesEndpoint
from nemo_switchyard.server.run_server import _build_parser


class TestParserStructure:
    """The unified parser exposes the expected subcommands."""

    def test_passthrough_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["passthrough"])
        assert hasattr(args, "func")

    def test_opencode_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["opencode"])
        assert hasattr(args, "func")

    def test_routellm_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["routellm"])
        assert hasattr(args, "func")

    def test_vllm_router_subcommand_exists(self):
        parser = _build_parser()
        args = parser.parse_args(["vllm-router"])
        assert hasattr(args, "func")

    def test_no_subcommand_has_no_func(self):
        parser = _build_parser()
        args = parser.parse_args([])
        assert not hasattr(args, "func")


class TestPassthroughArgs:
    """Passthrough subcommand parses all expected arguments."""

    def test_defaults(self):
        parser = _build_parser()
        args = parser.parse_args(["passthrough"])
        assert args.host == "0.0.0.0"
        assert args.port is None
        assert args.inbound is None
        assert args.api_key is None
        assert args.base_url is None
        assert args.model is None
        assert args.reload is False
        assert args.enable_rl_logging is False
        assert args.rl_log_dir == "./rl_data"
        assert args.disable_backend_streaming is False

    def test_inbound_anthropic(self):
        parser = _build_parser()
        args = parser.parse_args(["passthrough", "--inbound", "anthropic"])
        assert args.inbound == "anthropic"

    def test_rl_logging_flags(self):
        parser = _build_parser()
        args = parser.parse_args([
            "passthrough",
            "--enable-rl-logging",
            "--rl-log-dir", "/tmp/logs",
            "--processor-type", "message_history",
            "--provider-id", "test-provider",
            "--agent", "test-agent",
        ])
        assert args.enable_rl_logging is True
        assert args.rl_log_dir == "/tmp/logs"
        assert args.processor_type == "message_history"
        assert args.provider_id == "test-provider"
        assert args.agent == "test-agent"


class TestOpencodeArgs:
    def test_defaults(self):
        parser = _build_parser()
        args = parser.parse_args(["opencode"])
        assert args.debug is False
        assert args.debug_truncate == 0
        assert args.rl_log_dir == "./rl_data"

    def test_debug_flags(self):
        parser = _build_parser()
        args = parser.parse_args(["opencode", "--debug", "--debug-truncate", "500"])
        assert args.debug is True
        assert args.debug_truncate == 500


class TestRouteLLMArgs:
    def test_defaults(self):
        parser = _build_parser()
        args = parser.parse_args(["routellm"])
        assert args.host == "0.0.0.0"
        assert args.port is None
        assert args.api_key is None
        assert args.api_base is None
        assert args.enable_trace_logging is False

    def test_threshold(self):
        parser = _build_parser()
        args = parser.parse_args(["routellm", "--threshold", "0.5"])
        assert args.threshold == 0.5

    def test_per_model_backend(self):
        parser = _build_parser()
        args = parser.parse_args([
            "routellm",
            "--strong-api-base", "https://api.anthropic.com",
            "--strong-api-format", "anthropic",
            "--weak-api-base", "http://localhost:8000/v1",
        ])
        assert args.strong_api_base == "https://api.anthropic.com"
        assert args.strong_api_format == "anthropic"
        assert args.weak_api_base == "http://localhost:8000/v1"


class TestVllmRouterArgs:
    def test_defaults(self):
        parser = _build_parser()
        args = parser.parse_args(["vllm-router"])
        assert args.classification_timeout == 10.0
        assert args.max_output_tokens == 128000
        assert args.confidence_threshold == 0.0
        assert args.strong_model == ""


class TestPassthroughExecution:
    """Passthrough subcommand wires strategies + endpoints correctly."""

    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_openai_inbound_creates_correct_endpoints(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args([
            "passthrough", "--inbound", "openai", "--api-key", "test-key",
        ])
        args.func(args)

        call_kwargs = MockServer.call_args
        endpoints = call_kwargs.kwargs["endpoints"]
        types = [type(e) for e in endpoints]
        assert HealthEndpoint in types
        assert ModelsEndpoint in types
        assert OpenAIChatEndpoint in types
        assert OpenAIResponsesEndpoint in types
        assert AnthropicMessagesEndpoint not in types
        mock_instance.serve.assert_called_once()

    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_anthropic_inbound_creates_correct_endpoints(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args([
            "passthrough", "--inbound", "anthropic", "--api-key", "test-key",
        ])
        args.func(args)

        endpoints = MockServer.call_args.kwargs["endpoints"]
        types = [type(e) for e in endpoints]
        assert AnthropicMessagesEndpoint in types
        assert OpenAIChatEndpoint not in types

    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_both_inbound(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args([
            "passthrough", "--inbound", "both", "--api-key", "test-key",
        ])
        args.func(args)

        endpoints = MockServer.call_args.kwargs["endpoints"]
        types = [type(e) for e in endpoints]
        assert OpenAIChatEndpoint in types
        assert AnthropicMessagesEndpoint in types

    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_strategies_without_rl(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args(["passthrough", "--api-key", "k"])
        args.func(args)

        switchyard = MockServer.call_args.kwargs["switchyard"]
        from nemo_switchyard.strategy import NemoSwitchyardOpenAIClientStrategy
        assert len(switchyard.strategies) == 1
        assert isinstance(switchyard.strategies[0], NemoSwitchyardOpenAIClientStrategy)

    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_strategies_with_rl(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args([
            "passthrough", "--api-key", "k", "--enable-rl-logging",
        ])
        args.func(args)

        switchyard = MockServer.call_args.kwargs["switchyard"]
        from nemo_switchyard.strategy import (
            NemoSwitchyardOpenAIClientStrategy,
            NemoSwitchyardRequestBufferStrategy,
            NemoSwitchyardStreamingDataLoggingStrategy,
        )
        assert len(switchyard.strategies) == 3
        assert isinstance(switchyard.strategies[0], NemoSwitchyardRequestBufferStrategy)
        assert isinstance(switchyard.strategies[1], NemoSwitchyardOpenAIClientStrategy)
        assert isinstance(switchyard.strategies[2], NemoSwitchyardStreamingDataLoggingStrategy)

    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_strategy_uses_openai_backend(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args(["passthrough", "--api-key", "k"])
        args.func(args)

        switchyard = MockServer.call_args.kwargs["switchyard"]
        from nemo_switchyard.core.llm_client import OpenAILLMClient
        from nemo_switchyard.strategy import NemoSwitchyardOpenAIClientStrategy
        openai_strat = [
            s for s in switchyard.strategies
            if isinstance(s, NemoSwitchyardOpenAIClientStrategy)
        ][0]
        assert isinstance(openai_strat._backend, OpenAILLMClient)


class TestOpencodeExecution:
    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_strategy_chain(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args(["opencode", "--api-key", "k"])
        args.func(args)

        switchyard = MockServer.call_args.kwargs["switchyard"]
        from nemo_switchyard.strategy import (
            NemoSwitchyardDebugStrategy,
            NemoSwitchyardOpenAIClientStrategy,
            NemoSwitchyardRequestBufferStrategy,
            NemoSwitchyardStreamingDataLoggingStrategy,
        )
        assert len(switchyard.strategies) == 5
        assert isinstance(switchyard.strategies[0], NemoSwitchyardDebugStrategy)
        assert isinstance(switchyard.strategies[1], NemoSwitchyardRequestBufferStrategy)
        assert isinstance(switchyard.strategies[2], NemoSwitchyardOpenAIClientStrategy)
        assert isinstance(switchyard.strategies[3], NemoSwitchyardStreamingDataLoggingStrategy)
        assert isinstance(switchyard.strategies[4], NemoSwitchyardDebugStrategy)

    @patch("nemo_switchyard.foundation.server.server_util.NemoSwitchyardServer")
    def test_opencode_default_inbound_is_openai(self, MockServer):
        mock_instance = MagicMock()
        MockServer.return_value = mock_instance

        parser = _build_parser()
        args = parser.parse_args(["opencode", "--api-key", "k"])
        args.func(args)

        endpoints = MockServer.call_args.kwargs["endpoints"]
        types = [type(e) for e in endpoints]
        assert OpenAIChatEndpoint in types
        assert AnthropicMessagesEndpoint not in types


class TestBackwardCompatWrappers:
    """Old entry points correctly rewrite sys.argv for the unified CLI."""

    @patch("nemo_switchyard.server.run_server.main")
    def test_openai_wrapper(self, mock_main):
        import sys
        saved = sys.argv[:]
        try:
            sys.argv = ["nemo-switchyard-openai", "--port", "5000"]
            from nemo_switchyard.server.run_openai_server import main
            main()
            mock_main.assert_called_once()
        finally:
            sys.argv = saved

    @patch("nemo_switchyard.server.run_server.main")
    def test_anthropic_wrapper(self, mock_main):
        import sys
        saved = sys.argv[:]
        try:
            sys.argv = ["nemo-switchyard-anthropic", "--port", "5000"]
            from nemo_switchyard.server.run_anthropic_server import main
            main()
            mock_main.assert_called_once()
        finally:
            sys.argv = saved

    @patch("nemo_switchyard.server.run_server.main")
    def test_opencode_wrapper(self, mock_main):
        import sys
        saved = sys.argv[:]
        try:
            sys.argv = ["nemo-switchyard-opencode", "--port", "5000"]
            from nemo_switchyard.server.run_opencode_server import main
            main()
            mock_main.assert_called_once()
        finally:
            sys.argv = saved
