"""Pre-built NemoSwitchyard configurations for common use cases."""

from enum import Enum
from typing import Optional

from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard


class RecipeName(Enum):
    """Available recipe names for NemoSwitchyard configurations."""
    ROUTELLM = "routellm"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    VLLM_SEMANTIC_ROUTER = "vllm_semantic_router"
    ORCHESTRATOR = "orchestrator"
    CLAUDE_CODE = "claude_code"
from nemo_switchyard.config.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_streaming_data_logging_strategy_config import (
    NemoSwitchyardStreamingDataLoggingStrategyConfig,
)
from nemo_switchyard.config.nemo_switchyard_debug_strategy_config import (
    NemoSwitchyardDebugStrategyConfig,
)
from nemo_switchyard.strategy.nemo_switchyard_openai_client_strategy import (
    NemoSwitchyardOpenAIClientStrategy,
)
from nemo_switchyard.strategy.nemo_switchyard_request_buffer_strategy import (
    NemoSwitchyardRequestBufferStrategy,
)
from nemo_switchyard.strategy.nemo_switchyard_streaming_data_logging_strategy import (
    NemoSwitchyardStreamingDataLoggingStrategy,
)
from nemo_switchyard.strategy.nemo_switchyard_debug_strategy import (
    NemoSwitchyardDebugStrategy,
)


class NemoSwitchyardRecipes:
    """
    Factory methods that create pre-configured NemoSwitchyard instances.

    Each static method returns a ready-to-use ``NemoSwitchyard`` with a
    sensible strategy chain for a specific use case.

    Example::

        proxy = NemoSwitchyardRecipes.default_routellm_recipe()
        response = await proxy.acompletion(
            messages=[{"role": "user", "content": "Hello"}],
        )
    """

    # ------------------------------------------------------------------
    # RouteLLM
    # ------------------------------------------------------------------

    @staticmethod
    def default_routellm_recipe(
        *,
        strong_model: str = "openai/openai/openai/gpt-5.2",
        weak_model: str = "openai/nvidia/nvidia/nemotron-3-super-preview",
        router_type: str = "bert",
        threshold: float = 0.7,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        max_routing_tokens: int = 96,
        router_checkpoint: Optional[str] = None,
        no_cache_for_benchmark: bool = False,
        max_context_tokens: int = 0,
        strong_model_config: Optional["ModelConfig"] = None,
        weak_model_config: Optional["ModelConfig"] = None,
        routellm_config: Optional[dict] = None,
    ) -> NemoSwitchyard:
        """
        RouteLLM routing with default settings.

        Chain: RouteLLM (routes + calls LLM via RouteLLM Controller)
        """
        from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
            ModelConfig,
            NemoSwitchyardRouteLLMStrategyConfig,
        )
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            NemoSwitchyardRouteLLMStrategy,
        )

        config_kwargs = {
            "router_type": router_type,
            "strong_model": strong_model,
            "weak_model": weak_model,
            "threshold": threshold,
            "api_base": api_base,
            "api_key": api_key,
            "max_routing_tokens": max_routing_tokens,
            "no_cache_for_benchmark": no_cache_for_benchmark,
            "max_context_tokens": max_context_tokens,
            "strong_model_config": strong_model_config or ModelConfig(),
            "weak_model_config": weak_model_config or ModelConfig(),
        }
        config_kwargs["router_checkpoint"] = router_checkpoint
        if router_checkpoint is not None:
            config_kwargs["router_checkpoint"] = router_checkpoint
        if routellm_config is not None:
            config_kwargs["routellm_config"] = routellm_config
        config = NemoSwitchyardRouteLLMStrategyConfig(**config_kwargs)
        return NemoSwitchyard([NemoSwitchyardRouteLLMStrategy(config)])

    # ------------------------------------------------------------------
    # OpenAI Client with trace collection
    # ------------------------------------------------------------------

    @staticmethod
    def openai_client_with_trace_collection_recipe(
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        log_dir: str = "./rl_data",
        debug: bool = False,
        debug_truncate: Optional[int] = None,
    ) -> NemoSwitchyard:
        """
        OpenAI SDK calls with streaming trace collection and optional debug.

        Chain: Debug -> RequestBuffer -> OpenAIClient -> StreamingDataLogging -> Debug

        This mirrors the strategy chain from ``run_switchyard_opencode.py``.
        Debug strategies are included but disabled by default; pass
        ``debug=True`` to enable request/response printing.

        Args:
            api_key: API key for the backend LLM provider.
            base_url: Base URL for the backend LLM API (include /v1).
            model: Model name override (replaces model from incoming requests).
            log_dir: Directory for trace log files.
            debug: Enable debug printing of request/response.
            debug_truncate: Max characters in debug output (None = no truncation).
        """
        openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
            log_dir=log_dir,
        )
        debug_config = NemoSwitchyardDebugStrategyConfig(
            enabled=debug,
            truncate_content=debug_truncate,
        )

        return NemoSwitchyard([
            NemoSwitchyardDebugStrategy(debug_config),
            NemoSwitchyardRequestBufferStrategy(),
            NemoSwitchyardOpenAIClientStrategy(openai_config),
            NemoSwitchyardStreamingDataLoggingStrategy(streaming_config),
            NemoSwitchyardDebugStrategy(debug_config),
        ])

    # ------------------------------------------------------------------
    # Anthropic Client with trace collection
    # ------------------------------------------------------------------

    @staticmethod
    def anthropic_client_with_trace_collection_recipe(
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        enable_trace_logging: bool = False,
        log_dir: str = "./rl_data",
        processor_type: str = "pair",
        provider_id: str = "openai",
        agent: str = "assistant",
    ) -> NemoSwitchyard:
        """
        OpenAI SDK calls with optional streaming trace collection.

        Chain (logging disabled): OpenAIClient
        Chain (logging enabled):  RequestBuffer -> OpenAIClient -> StreamingDataLogging

        This mirrors the strategy chain from ``run_anthropic_server.py``
        and ``run_switchyard_anthropic.sh``.  Anthropic-to-OpenAI translation
        is handled at the server endpoint level (``AnthropicMessagesEndpoint``),
        so the strategy chain itself uses the OpenAI client.

        When ``enable_trace_logging`` is True, the logging defaults to the
        pair processor format used by OpenCode trace collection.

        Args:
            api_key: API key for the backend LLM provider.
            base_url: Base URL for the backend LLM API.
            model: Model name override (replaces model from incoming requests).
            enable_trace_logging: Enable streaming trace collection.
            log_dir: Directory for trace log files.
            processor_type: Log processor type ("pair" or "message_history").
            provider_id: Provider ID for the pair processor.
            agent: Agent name for the pair processor.
        """
        openai_config = NemoSwitchyardOpenAIClientStrategyConfig(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )

        strategies = []

        if enable_trace_logging:
            strategies.append(NemoSwitchyardRequestBufferStrategy())

        strategies.append(NemoSwitchyardOpenAIClientStrategy(openai_config))

        if enable_trace_logging:
            streaming_config = NemoSwitchyardStreamingDataLoggingStrategyConfig(
                log_dir=log_dir,
                processor_type=processor_type,
                provider_id=provider_id,
                agent=agent,
            )
            strategies.append(NemoSwitchyardStreamingDataLoggingStrategy(streaming_config))

        return NemoSwitchyard(strategies)

    # ------------------------------------------------------------------
    # vLLM Semantic Router (plugin-based)
    # ------------------------------------------------------------------

    @staticmethod
    def vllm_semantic_router_recipe(
        *,
        classification_url: str = "http://localhost:8081/v1/classify",
        default_model: str = "nvidia/openai/gpt-oss-120b",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model_mapping: Optional[dict[str, str]] = None,
        timeout: float = 10.0,
        max_context_tokens: int = 0,
        default_max_tokens: int = 32_000,
        max_classification_chars: int = 1500,
        confidence_threshold: float = 0.0,
        strong_model: str = "",
    ) -> NemoSwitchyard:
        """
        vLLM Semantic Router with plugin architecture.

        Routes requests through a running vLLM-SR instance for
        signal-based classification, then calls the selected model
        via LiteLLM.

        Chain: PluginRouterStrategy(VLLMSemanticRouterPlugin)

        Args:
            classification_url: URL of the vLLM-SR Classification API.
            default_model: Fallback model when classification fails.
            api_base: API base URL for the LLM backend.
            api_key: API key for the LLM backend.
            model_mapping: Map vLLM-SR model names to LiteLLM names.
            timeout: HTTP timeout for classification requests.
            max_context_tokens: Max input token budget (0 = disabled).
        """
        from nemo_switchyard.plugins.vllm_semantic_router import (
            VLLMSemanticRouterPlugin,
            VLLMSemanticRouterConfig,
        )
        from nemo_switchyard.strategy.nemo_switchyard_plugin_router_strategy import (
            NemoSwitchyardPluginRouterStrategy,
        )
        from nemo_switchyard.config.nemo_switchyard_plugin_router_strategy_config import (
            PluginRouterStrategyConfig,
        )

        router = VLLMSemanticRouterPlugin(
            VLLMSemanticRouterConfig(
                classification_url=classification_url,
                default_model=default_model,
                model_mapping=model_mapping or {},
                timeout=timeout,
                max_classification_chars=max_classification_chars,
                confidence_threshold=confidence_threshold,
                strong_model=strong_model,
            )
        )

        strategy_config = PluginRouterStrategyConfig(
            default_model=default_model,
            api_base=api_base,
            api_key=api_key,
            max_context_tokens=max_context_tokens,
            default_max_tokens=default_max_tokens,
        )

        return NemoSwitchyard([
            NemoSwitchyardPluginRouterStrategy(
                config=strategy_config,
                router=router,
            ),
        ])

    # ------------------------------------------------------------------
    # Orchestrator (OpenAI Agents SDK)
    # ------------------------------------------------------------------

    @staticmethod
    def orchestrator_recipe(
        *,
        orchestrator_model: str,
        available_models: Optional[list["ModelDescriptor"]] = None,
        orchestrator_api_key: Optional[str] = None,
        orchestrator_base_url: Optional[str] = None,
        max_delegation_depth: int = 3,
        debug: bool = False,
        debug_truncate: Optional[int] = None,
    ) -> NemoSwitchyard:
        """
        Central orchestrator with specialist LLMs as tools.

        Chain: Debug -> Orchestrator -> Debug

        The orchestrator uses the OpenAI Agents SDK to run a central agent
        that can answer directly or delegate to specialist models via
        ``Agent.as_tool()``.  Each entry in *available_models* is wrapped
        as a specialist agent-tool at construction time.

        Args:
            orchestrator_model: Model name for the main orchestrator agent.
            available_models: Specialist LLMs to expose as agent-tools.
            orchestrator_api_key: API key for the orchestrator model.
            orchestrator_base_url: Base URL for the orchestrator model.
            max_delegation_depth: Max agent delegation depth (SDK max_turns).
            debug: Enable debug printing of request/response.
            debug_truncate: Max characters in debug output (None = no truncation).
        """
        from nemo_switchyard.config.nemo_switchyard_orchestrator_strategy_config import (
            NemoSwitchyardOrchestratorStrategyConfig,
        )
        from nemo_switchyard.strategy.nemo_switchyard_orchestrator_strategy import (
            NemoSwitchyardOrchestratorStrategy,
        )

        orchestrator_config = NemoSwitchyardOrchestratorStrategyConfig(
            orchestrator_model=orchestrator_model,
            available_models=available_models or [],
            orchestrator_api_key=orchestrator_api_key,
            orchestrator_base_url=orchestrator_base_url,
            max_delegation_depth=max_delegation_depth,
        )

        debug_config = NemoSwitchyardDebugStrategyConfig(
            enabled=debug,
            truncate_content=debug_truncate,
        )

        return NemoSwitchyard([
            NemoSwitchyardDebugStrategy(debug_config),
            NemoSwitchyardOrchestratorStrategy(orchestrator_config),
            NemoSwitchyardDebugStrategy(debug_config),
        ])

    # ------------------------------------------------------------------
    # Claude Code (random 50/50 routing via RouteLLM)
    # ------------------------------------------------------------------

    @staticmethod
    def claude_code_recipe(
        *,
        strong_model: str = "openai/aws/anthropic/bedrock-claude-opus-4-6",
        weak_model: str = "openai/nvidia/nvidia/nemotron-3-super-v3",
        router_type: str = "random",
        threshold: float = 0.5,
        api_base: str | None = "https://inference-api.nvidia.com/v1",
        api_key: str | None = None,
        max_context_tokens: int = 0,
    ) -> NemoSwitchyard:
        """
        Claude Code routing recipe: random 50/50 between strong and weak models.

        Chain: RouteLLM (routes + calls LLM via RouteLLM Controller)

        Designed for Claude Code traffic. The server should use
        ``inbound="anthropic"`` so the AnthropicMessagesEndpoint handles
        Anthropic-to-OpenAI translation at the endpoint level.

        PinchBench shows 50/50 random routing achieves 90.0% top accuracy
        vs 88.7% all-strong — quality indistinguishable from direct Opus.

        Args:
            strong_model: Strong (expensive) model for complex queries.
            weak_model: Weak (cheap) model for simple queries.
            router_type: Router algorithm (default: random).
            threshold: Routing threshold 0.0-1.0 (0.5 = 50/50 split).
            api_base: Base URL for the LLM backend (e.g. NVIDIA Inference Hub).
            api_key: API key for the backend (NVIDIA_API_KEY).
            max_context_tokens: Max input token budget (0 = disabled).
        """
        from nemo_switchyard.config.nemo_switchyard_routellm_strategy_config import (
            ModelConfig,
            NemoSwitchyardRouteLLMStrategyConfig,
        )
        from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (
            NemoSwitchyardRouteLLMStrategy,
        )

        config = NemoSwitchyardRouteLLMStrategyConfig(
            router_type=router_type,
            strong_model=strong_model,
            weak_model=weak_model,
            threshold=threshold,
            api_base=api_base,
            api_key=api_key,
            max_context_tokens=max_context_tokens,
            strong_model_config=ModelConfig(),
            weak_model_config=ModelConfig(),
        )
        return NemoSwitchyard([NemoSwitchyardRouteLLMStrategy(config)])
