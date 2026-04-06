"""Configuration for the RouteLLM strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RouteLLMConfigPreset(str, Enum):
    """Named configuration presets for RouteLLM routing strategies.

    Each preset captures a well-tested combination of models, thresholds,
    and capability flags.  Users can select a preset by name via the
    ``--router-config`` CLI flag and optionally override individual fields.
    """

    TERMINAL_BENCH_OPTIMUM = "terminal_bench_optimum"
    TERMINAL_BENCH_ALL_STRONG = "terminal_bench_all_strong"
    TERMINAL_BENCH_ALL_WEAK = "terminal_bench_all_weak"
    TERMINAL_BENCH_EXPERIMENT = "terminal_bench_experiment"


class ReasoningEffortPolicy(str, Enum):
    """Policy for handling the ``reasoning_effort`` parameter per model.

    Controls how the strategy processes the client-supplied
    ``reasoning_effort`` value before forwarding to the LLM backend.
    """

    PASSTHROUGH = "passthrough"
    """Forward the client's ``reasoning_effort`` value unchanged."""

    STRIP = "strip"
    """Remove ``reasoning_effort`` entirely (for models that don't support it)."""

    FORCE_HIGH = "force_high"
    """Always set ``reasoning_effort="high"`` regardless of the client value."""

    FORCE_MEDIUM = "force_medium"
    """Always set ``reasoning_effort="medium"`` regardless of the client value."""

    FORCE_LOW = "force_low"
    """Always set ``reasoning_effort="low"`` regardless of the client value."""


@dataclass
class ModelBackendConfig:
    """Per-model backend connection configuration.

    When attached to a :class:`ModelConfig`, the routing strategy uses
    a direct SDK client (OpenAI or Anthropic) instead of LiteLLM for
    this model's LLM calls.  This enables routing between models on
    completely different API formats — e.g. strong model on Anthropic's
    ``/v1/messages`` and weak model on an OpenAI-compatible
    ``/v1/chat/completions`` endpoint.

    Attributes:
        api_base: Base URL for the model's API endpoint
            (e.g. ``"https://api.anthropic.com"`` or
            ``"http://localhost:8000/v1"``).
        api_key: API key for the backend.  When ``None``, resolved
            from environment variables (``OPENAI_API_KEY`` for openai
            format, ``ANTHROPIC_API_KEY`` for anthropic format).
        api_format: Wire format: ``"openai"`` for Chat Completions
            (``/v1/chat/completions``) or ``"anthropic"`` for
            Anthropic Messages (``/v1/messages``).
        model_name: Model name to send to the backend.  When set,
            overrides the model name from the routing config (useful
            when the backend expects a different model identifier).
        timeout: Request timeout in seconds.  ``None`` uses the
            SDK default.
        anthropic_version: Anthropic API version header.  Only used
            when ``api_format="anthropic"``.
    """

    api_base: str
    api_key: str | None = None
    api_format: str = "openai"
    model_name: str | None = None
    timeout: float | None = None
    anthropic_version: str = "2023-06-01"


@dataclass
class ModelConfig:
    """Per-model capability configuration.

    Allows explicit declaration of model capabilities so the strategy
    can adjust unsupported parameters before forwarding requests.
    This avoids relying on litellm's registry which may not cover
    all models (e.g. NVIDIA NIM endpoints).

    Attributes:
        reasoning_effort_policy: How to handle the ``reasoning_effort``
            parameter for this model.  ``STRIP`` removes it (for models
            that don't support it), ``PASSTHROUGH`` forwards the client
            value as-is, and ``FORCE_HIGH``/``FORCE_MEDIUM``/``FORCE_LOW``
            override the client value with a fixed level.
        max_output_tokens: Explicit max output token limit for this
            model.  When set, the strategy uses this value instead of
            the litellm registry lookup or the global
            ``default_max_tokens`` fallback.  Useful for models not in
            litellm's registry (e.g. NVIDIA NIM) where the global
            fallback (100K) may be too generous and cause timeouts.
            Set to ``None`` (default) to use the automatic resolution.
        backend: Optional per-model backend connection config.  When
            set, the strategy bypasses LiteLLM and uses a direct SDK
            client for this model.  When ``None`` (default), the
            existing LiteLLM path is used.
    """

    reasoning_effort_policy: ReasoningEffortPolicy = ReasoningEffortPolicy.STRIP
    max_output_tokens: int | None = None
    backend: ModelBackendConfig | None = None


@dataclass
class NemoSwitchyardRouteLLMStrategyConfig:
    """
    Configuration for NemoSwitchyardRouteLLMStrategy.

    All parameters (except ``threshold``) map directly to RouteLLM's
    ``Controller.__init__`` signature.  ``threshold`` is used at request
    time to build the ``router-<type>-<threshold>`` model string.

    Attributes:
        router_type: Router name to load. Local routers: "bert", "causal_llm".
            Remote (requires OPENAI_API_KEY for embeddings): "mf", "sw_ranking".
        strong_model: The strong/expensive model for complex queries.
        weak_model: The weak/cheap model for simple queries.
        threshold: Routing threshold (0.0–1.0). Higher values route more traffic
            to the weak model.  Recommended starting points:
            * 0.3 – conservative, routes most traffic to strong.
            * 0.5 – balanced, good for general workloads.
            * 0.6 – optimum (default), best operating point from benchmark sweep.
            * 0.7 – aggressive, routes simple tasks to weak.
        api_base: Custom API base URL for the LLM backend.
        api_key: API key for the backend.
            If None, the key is resolved from environment variables.
        progress_bar: Show a progress bar while loading routers.
        max_routing_tokens: Maximum number of **tokens** from the *end*
            of the user prompt to send to the routing classifier.
            Many agent frameworks prepend large system-style instructions
            to the user message; the actual task/query usually appears at
            the tail.  By keeping only the tail we let the classifier
            focus on the task complexity rather than boilerplate.
            Truncation is done in token-space using the router's own
            tokenizer, so it never cuts words mid-way and handles all
            languages correctly.
            Set to 0 or None to disable truncation (send the full prompt).
            Default 96 — captures a typical task description while
            excluding scaffolding instructions.  Fits easily within
            BERT's 512-token window.
        enable_stats: When True (default), track routing statistics
            (request counts, token usage, strong/weak percentages) and
            expose a ``/v1/routing/stats`` HTTP endpoint.  Set to False
            to disable stats tracking and the endpoint entirely.
        no_cache_for_benchmark: When True, inject
            ``extra_body={"cache": {"no-cache": True}}`` into every
            request so that the provider does not serve cached responses.
            Useful during benchmarking to get accurate, uncached latency
            and token-usage numbers.  Default False.
        default_max_tokens: Fallback ``max_tokens`` for models **not**
            in litellm's registry.  For registered models (GPT-5.2,
            gpt-4o, etc.) the strategy automatically uses the model's
            ``max_output_tokens`` from the registry.  This fallback
            exists for providers like NVIDIA NIM that default to very
            small values (32 tokens) when ``max_tokens`` is omitted.
            Set to 0 to disable the fallback entirely.  Default 128000.
        max_context_tokens: Maximum input token budget for context-window
            trimming.  When set to a positive value, messages are trimmed
            to fit within this limit (with a 5 % safety margin).  Uses
            litellm's ``trim_messages`` to drop earlier messages first,
            then truncates the tail of the longest remaining message if
            still over budget.  Useful as a workaround for production
            endpoints with strict token limits.  Set to 0 (default) to
            disable trimming entirely.  Can also be set via the
            ``MAX_CONTEXT_TOKENS`` environment variable or the
            ``--max-context-tokens`` CLI flag.
        strong_model_config: Per-model capability config for the strong
            model.  Defaults to ``PASSTHROUGH`` reasoning effort policy.
        weak_model_config: Per-model capability config for the weak
            model.  Defaults to ``STRIP`` reasoning effort policy.
    """

    router_type: str = "bert"
    router_checkpoint: str | None = "routellm/bert_mmlu_augmented"
    strong_model: str = "openai/openai/openai/gpt-5.2"
    weak_model: str = "openai/nvidia/nvidia/nemotron-3-super-preview"
    threshold: float = 0.6
    api_base: str | None = None
    api_key: str | None = None
    progress_bar: bool = False
    max_routing_tokens: int = 96
    enable_stats: bool = True
    no_cache_for_benchmark: bool = False
    default_max_tokens: int = 128_000
    max_context_tokens: int = 0
    strong_model_config: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            reasoning_effort_policy=ReasoningEffortPolicy.PASSTHROUGH,
            max_output_tokens=128_000,
        )
    )
    weak_model_config: ModelConfig = field(
        default_factory=lambda: ModelConfig(max_output_tokens=128_000)
    )
    routellm_config: dict[str, Any] | None = None
    """Optional RouteLLM router config dict passed directly to the Controller.
    Overrides ``router_checkpoint`` when set.  Example:
    ``{"causal_llm": {"checkpoint_path": "routellm/causal_llm_mmlu_augmented",
    "model_id": "meta-llama/Meta-Llama-3-8B"}}``."""

    @classmethod
    def from_preset(
        cls, preset: RouteLLMConfigPreset, **overrides: Any
    ) -> "NemoSwitchyardRouteLLMStrategyConfig":
        """Create a config from a named preset, with optional field overrides.

        Args:
            preset: The preset to start from.
            **overrides: Field values that override the preset defaults.

        Returns:
            A fully-constructed config instance.

        Raises:
            ValueError: If *preset* is not a recognised ``RouteLLMConfigPreset``.
        """
        preset = RouteLLMConfigPreset(preset)  # validate / coerce strings

        _PRESET_KWARGS: dict[RouteLLMConfigPreset, dict[str, Any]] = {
            RouteLLMConfigPreset.TERMINAL_BENCH_OPTIMUM: {
                "threshold": 0.6,
                "strong_model": "openai/openai/openai/gpt-5.2",
                "weak_model": "openai/nvidia/nvidia/nemotron-3-super-preview",
                "router_checkpoint": "routellm/bert_mmlu_augmented",
                "strong_model_config": ModelConfig(
                    reasoning_effort_policy=ReasoningEffortPolicy.PASSTHROUGH,
                    max_output_tokens=128_000,
                ),
                "weak_model_config": ModelConfig(max_output_tokens=128_000),
            },
            RouteLLMConfigPreset.TERMINAL_BENCH_ALL_STRONG: {
                "threshold": 0.0,
                "strong_model": "openai/openai/openai/gpt-5.2",
                "weak_model": "openai/nvidia/nvidia/nemotron-3-super-preview",
                "router_checkpoint": "routellm/bert_mmlu_augmented",
                "strong_model_config": ModelConfig(
                    reasoning_effort_policy=ReasoningEffortPolicy.PASSTHROUGH,
                    max_output_tokens=128_000,
                ),
                "weak_model_config": ModelConfig(max_output_tokens=128_000),
            },
            RouteLLMConfigPreset.TERMINAL_BENCH_ALL_WEAK: {
                "threshold": 1.0,
                "strong_model": "openai/openai/openai/gpt-5.2",
                "weak_model": "openai/nvidia/nvidia/nemotron-3-super-preview",
                "router_checkpoint": "routellm/bert_mmlu_augmented",
                "strong_model_config": ModelConfig(
                    reasoning_effort_policy=ReasoningEffortPolicy.PASSTHROUGH,
                    max_output_tokens=128_000,
                ),
                "weak_model_config": ModelConfig(max_output_tokens=128_000),
            },
            RouteLLMConfigPreset.TERMINAL_BENCH_EXPERIMENT: {
                "threshold": 0.6,
                "strong_model": "openai/openai/openai/gpt-5.2",
                "weak_model": "openai/nvidia/nvidia/nemotron-3-super-preview",
                "router_checkpoint": "routellm/bert_mmlu_augmented",
                "strong_model_config": ModelConfig(
                    reasoning_effort_policy=ReasoningEffortPolicy.PASSTHROUGH,
                    max_output_tokens=128_000,
                ),
                "weak_model_config": ModelConfig(max_output_tokens=128_000),
            },
        }

        kwargs = {**_PRESET_KWARGS[preset], **overrides}
        return cls(**kwargs)
