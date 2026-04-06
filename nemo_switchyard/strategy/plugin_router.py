"""Strategy that wraps any router plugin for intelligent model routing.

This strategy extracts the reusable LLM-call plumbing from the RouteLLM
strategy (context trimming, max tokens, stats, sanitization) and delegates
the actual routing decision to a :class:`NemoSwitchyardRouterPlugin`.

Any router plugin — RouteLLM, vLLM Semantic Router, custom rules — can
be plugged in without reimplementing the call machinery.
"""

import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nemo_switchyard.config.plugin_router import (
    PluginRouterStrategyConfig,
)
from nemo_switchyard.core.llm_client import LiteLLMClient
from nemo_switchyard.core.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision
from nemo_switchyard.strategy.base import NemoSwitchyardStrategy
from nemo_switchyard.strategy.request_preparation_mixin import RequestPreparationMixin

if TYPE_CHECKING:
    from nemo_switchyard.core.proxy_context import ProxyContext
    from nemo_switchyard.server.endpoints.endpoint_base import NemoSwitchyardEndpoint

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stats tracking (reused from RouteLLM strategy pattern)
# ---------------------------------------------------------------------------


@dataclass
class PluginRoutingStats:
    """Per-model routing statistics."""

    requests_by_model: dict[str, int] = field(default_factory=dict)
    tokens_by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    total_requests: int = 0

    def record(self, model: str, response: Any) -> None:
        self.total_requests += 1
        self.requests_by_model[model] = self.requests_by_model.get(model, 0) + 1

        usage = getattr(response, "usage", None)
        if usage is None:
            return

        if model not in self.tokens_by_model:
            self.tokens_by_model[model] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        bucket = self.tokens_by_model[model]
        bucket["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        bucket["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        bucket["total_tokens"] += getattr(usage, "total_tokens", 0) or 0

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "total_requests": self.total_requests,
            "models": {},
        }
        for model, count in self.requests_by_model.items():
            pct = (count / self.total_requests * 100) if self.total_requests else 0.0
            result["models"][model] = {
                "request_count": count,
                "request_pct": round(pct, 2),
                **(self.tokens_by_model.get(model, {})),
            }
        return result


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class NemoSwitchyardPluginRouterStrategy(RequestPreparationMixin, NemoSwitchyardStrategy):
    """Strategy that delegates routing to a pluggable router.

    Handles all the common plumbing:

    * Extracting the user prompt from messages
    * Calling the router plugin for a routing decision
    * Sanitizing request parameters
    * Context-window trimming
    * Setting default max_tokens
    * Making the LiteLLM call
    * Tracking routing statistics
    * Exposing stats via ``/v1/routing/stats``

    The router plugin only needs to implement ``route()`` (or
    ``aroute()`` for async).

    Example::

        from nemo_switchyard.core.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision

        class MyRouter(NemoSwitchyardRouterPlugin):
            def route(self, prompt, messages, **kwargs):
                return RoutingDecision(model="gpt-4o")

        strategy = NemoSwitchyardPluginRouterStrategy(
            config=PluginRouterStrategyConfig(),
            router=MyRouter(),
        )
    """

    def __init__(
        self,
        config: PluginRouterStrategyConfig,
        router: NemoSwitchyardRouterPlugin,
        client: LiteLLMClient | None = None,
    ) -> None:
        self.config = config
        self.router = router

        router.initialize()

        self._backend = client or LiteLLMClient(
            api_base=config.api_base,
            api_key=config.api_key,
        )

        self._stats_enabled = config.enable_stats
        self._stats: PluginRoutingStats | None = None
        self._stats_lock: threading.Lock | None = None
        if self._stats_enabled:
            self._stats = PluginRoutingStats()
            self._stats_lock = threading.Lock()

        logger.info(
            "Plugin router strategy initialized: router=%s, default_model=%s",
            router.name,
            config.default_model,
        )

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _do_route(
        self,
        prompt: str | None,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RoutingDecision:
        if prompt is None:
            logger.info("No user prompt — using default model: %s", self.config.default_model)
            return RoutingDecision(
                model=self.config.default_model,
                metadata={"reason": "no_user_prompt"},
            )

        decision = self.router.route(prompt, messages, **kwargs)
        logger.info(
            "[%s] Routed to %s | metadata=%s",
            self.router.name,
            decision.model,
            decision.metadata,
        )
        return decision

    async def _ado_route(
        self,
        prompt: str | None,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RoutingDecision:
        if prompt is None:
            logger.info("No user prompt — using default model: %s", self.config.default_model)
            return RoutingDecision(
                model=self.config.default_model,
                metadata={"reason": "no_user_prompt"},
            )

        decision = await self.router.aroute(prompt, messages, **kwargs)
        logger.info(
            "[%s] Routed to %s | metadata=%s",
            self.router.name,
            decision.model,
            decision.metadata,
        )
        return decision

    def _record_stats(self, model: str, response: Any, decision: RoutingDecision) -> None:
        if not self._stats_enabled or self._stats is None:
            return
        with self._stats_lock:  # type: ignore[union-attr]
            self._stats.record(model, response)

    # ------------------------------------------------------------------
    # Strategy interface
    # ------------------------------------------------------------------

    async def aroute_only(self, ctx: "ProxyContext", data: Any) -> dict[str, Any] | None:
        """Return the routing decision without calling the LLM backend."""
        request_data = self.strip_proxy_keys(dict(data))
        messages = request_data.get("messages", [])
        input_data = request_data.get("input")

        if input_data is not None:
            prompt = self.extract_user_prompt_from_input(input_data)
        else:
            prompt = self.extract_user_prompt(messages)

        decision = await self._ado_route(prompt, messages)

        return {
            "routed_model": decision.model,
            "router": self.router.name,
            "metadata": decision.metadata,
        }

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        request_data = self.strip_proxy_keys(dict(data))
        messages = request_data.get("messages", [])
        prompt = self.extract_user_prompt(messages)

        decision = self._do_route(prompt, messages)
        request_data["model"] = decision.model

        ctx.metadata["routing_decision"] = {
            "router": self.router.name,
            "model": decision.model,
            "metadata": decision.metadata,
        }

        self.sanitize_params(request_data)
        self.trim_context(request_data, self.config.max_context_tokens)
        self.ensure_max_tokens(request_data, self.config.default_max_tokens)
        if self.config.no_cache_for_benchmark:
            self.inject_no_cache(request_data)

        response = self._backend.completion(**request_data)
        self._record_stats(decision.model, response, decision)
        return response

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        request_data = self.strip_proxy_keys(dict(data))
        messages = request_data.get("messages", [])
        prompt = self.extract_user_prompt(messages)

        decision = await self._ado_route(prompt, messages)
        request_data["model"] = decision.model

        ctx.metadata["routing_decision"] = {
            "router": self.router.name,
            "model": decision.model,
            "metadata": decision.metadata,
        }

        self.sanitize_params(request_data)
        self.trim_context(request_data, self.config.max_context_tokens)
        self.ensure_max_tokens(request_data, self.config.default_max_tokens)
        if self.config.no_cache_for_benchmark:
            self.inject_no_cache(request_data)

        response = await self._backend.acompletion(**request_data)
        self._record_stats(decision.model, response, decision)
        return response

    async def aprocess_responses(self, ctx: "ProxyContext", data: Any) -> Any:
        request_data = self.strip_proxy_keys(dict(data))
        input_data = request_data.get("input", "")
        prompt = self.extract_user_prompt_from_input(input_data)

        decision = await self._ado_route(prompt, [])
        request_data["model"] = decision.model

        ctx.metadata["routing_decision"] = {
            "router": self.router.name,
            "model": decision.model,
            "metadata": decision.metadata,
        }

        self.sanitize_params(request_data)
        self.trim_context(request_data, self.config.max_context_tokens)
        if self.config.no_cache_for_benchmark:
            self.inject_no_cache(request_data)

        if "max_output_tokens" not in request_data:
            default = self.config.default_max_tokens
            if default:
                request_data["max_output_tokens"] = default

        response = await self._backend.aresponses(**request_data)
        if hasattr(response, "usage"):
            self._record_stats(decision.model, response, decision)
        return response

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_routing_stats(self) -> dict[str, Any]:
        """Return a snapshot of routing statistics."""
        result: dict[str, Any] = {}
        if self._stats_enabled and self._stats is not None:
            with self._stats_lock:  # type: ignore[union-attr]
                result = self._stats.to_dict()

        router_stats = self.router.get_stats()
        if router_stats is not None:
            result["router"] = router_stats

        result["router_name"] = self.router.name
        return result

    def reset_routing_stats(self) -> None:
        """Reset all routing statistics."""
        if self._stats_enabled and self._stats_lock is not None:
            with self._stats_lock:
                self._stats = PluginRoutingStats()
        self.router.reset_stats()
        logger.info("Routing statistics reset")

    def get_client_info(self) -> list[dict[str, Any]]:
        """Return info about the LiteLLM backend."""
        return [{
            "type": "litellm",
            "base_url": self._backend.api_base or "<default>",
            "model": "<routed>",
            "router": self.router.name,
        }]

    def get_endpoint(self) -> "NemoSwitchyardEndpoint | None":
        if not self._stats_enabled:
            return None

        from nemo_switchyard.server.endpoints.routing_stats_endpoint import RoutingStatsEndpoint

        return RoutingStatsEndpoint(self)
