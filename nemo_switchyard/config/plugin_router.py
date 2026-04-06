"""Configuration for the plugin-based router strategy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PluginRouterStrategyConfig:
    """Configuration for :class:`NemoSwitchyardPluginRouterStrategy`.

    This config covers the common LLM-call plumbing that applies to
    *any* router plugin.  Router-specific settings live on the plugin
    itself.

    Attributes:
        default_model: Fallback model when the plugin returns no
            decision (or when the user prompt cannot be extracted).
        api_base: Custom API base URL for the LLM backend.
        api_key: API key for the backend.  If ``None``, resolved
            from environment variables by LiteLLM.
        default_max_tokens: Fallback ``max_tokens`` for models not
            in litellm's registry.  Set to 0 to disable.
        max_context_tokens: Maximum input token budget for
            context-window trimming.  0 = disabled.
        enable_stats: Track routing statistics and expose the
            ``/v1/routing/stats`` HTTP endpoint.
        no_cache_for_benchmark: Inject ``cache={no-cache: true}``
            into every request to disable provider-side caching.
    """

    default_model: str = "gpt-4o"
    api_base: str | None = None
    api_key: str | None = None
    default_max_tokens: int = 128_000
    max_context_tokens: int = 0
    enable_stats: bool = True
    no_cache_for_benchmark: bool = False
