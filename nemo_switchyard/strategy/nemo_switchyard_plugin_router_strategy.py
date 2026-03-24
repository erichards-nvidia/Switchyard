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

from nemo_switchyard.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision
from nemo_switchyard.nemo_switchyard_plugin_router_strategy_config import PluginRouterStrategyConfig
from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from nemo_switchyard.proxy_context import ProxyContext
    from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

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


class NemoSwitchyardPluginRouterStrategy(NemoSwitchyardStrategy):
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

        from nemo_switchyard.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision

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
    ) -> None:
        self.config = config
        self.router = router

        router.initialize()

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
    # Prompt extraction (shared with RouteLLM strategy)
    # ------------------------------------------------------------------

    _TEXT_BLOCK_TYPES = {"text", "input_text", "output_text"}

    @classmethod
    def _content_to_text(cls, content: Any) -> str | None:
        if isinstance(content, str):
            return content if content.strip() else None
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") in cls._TEXT_BLOCK_TYPES:
                    text = block.get("text", "")
                    if text:
                        parts.append(text)
            return "\n".join(parts) if parts else None
        return None

    @classmethod
    def _extract_user_prompt(cls, messages: list[dict]) -> str | None:
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            text = cls._content_to_text(msg.get("content"))
            if text is not None:
                return text
        return None

    @classmethod
    def _extract_user_prompt_from_input(
        cls, input_data: str | list[dict],
    ) -> str | None:
        if isinstance(input_data, str):
            return input_data if input_data.strip() else None
        if isinstance(input_data, list):
            for item in reversed(input_data):
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "message" and item.get("role") == "user":
                    text = cls._content_to_text(item.get("content"))
                    if text is not None:
                        return text
        return None

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_proxy_keys(data: dict) -> dict:
        return {k: v for k, v in data.items() if not k.startswith("_proxy_")}

    @staticmethod
    def _sanitize_params(data: dict) -> dict:
        if "temperature" in data and "top_p" in data:
            data.pop("top_p")
        return data

    def _ensure_max_tokens(self, request_data: dict[str, Any]) -> None:
        if "max_tokens" not in request_data and "max_completion_tokens" not in request_data:
            default = self.config.default_max_tokens
            if default:
                request_data["max_tokens"] = default
                logger.info("Applied default max_tokens=%d", default)

    @staticmethod
    def _inject_no_cache(request_data: dict[str, Any]) -> None:
        extra = request_data.get("extra_body") or {}
        extra["cache"] = {"no-cache": True}
        request_data["extra_body"] = extra

    def _trim_context(self, request_data: dict) -> None:
        max_tokens = self.config.max_context_tokens
        if max_tokens <= 0:
            return

        from litellm import token_counter
        from litellm.utils import trim_messages

        try:
            model = request_data.get("model", "")
            safe_limit = int(max_tokens * 0.95)

            request_data["messages"] = trim_messages(
                messages=request_data["messages"],
                model=model,
                max_tokens=safe_limit,
                trim_ratio=1.0,
            )

            tok_count = token_counter(
                model=model, messages=request_data["messages"],
            )
            if tok_count > safe_limit:
                logger.warning(
                    "After trim_messages still %d tokens (limit %d)",
                    tok_count, safe_limit,
                )
        except Exception:
            logger.warning(
                "Context trimming failed for model=%s, proceeding untrimmed",
                request_data.get("model"),
                exc_info=True,
            )

    def _build_litellm_extra(self) -> dict[str, Any]:
        extra: dict[str, Any] = {"drop_params": True}
        if self.config.api_base is not None:
            extra["api_base"] = self.config.api_base
        if self.config.api_key is not None:
            extra["api_key"] = self.config.api_key
        return extra

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _do_route(
        self,
        prompt: str | None,
        messages: list[dict],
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
        messages: list[dict],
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

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        from litellm import completion

        request_data = self._strip_proxy_keys(dict(data))
        messages = request_data.get("messages", [])
        prompt = self._extract_user_prompt(messages)

        decision = self._do_route(prompt, messages)
        request_data["model"] = decision.model

        ctx.metadata["routing_decision"] = {
            "router": self.router.name,
            "model": decision.model,
            "metadata": decision.metadata,
        }

        self._sanitize_params(request_data)
        self._trim_context(request_data)
        self._ensure_max_tokens(request_data)
        if self.config.no_cache_for_benchmark:
            self._inject_no_cache(request_data)

        response = completion(**self._build_litellm_extra(), **request_data)
        self._record_stats(decision.model, response, decision)
        return response

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        from litellm import acompletion

        request_data = self._strip_proxy_keys(dict(data))
        messages = request_data.get("messages", [])
        prompt = self._extract_user_prompt(messages)

        decision = await self._ado_route(prompt, messages)
        request_data["model"] = decision.model

        ctx.metadata["routing_decision"] = {
            "router": self.router.name,
            "model": decision.model,
            "metadata": decision.metadata,
        }

        self._sanitize_params(request_data)
        self._trim_context(request_data)
        self._ensure_max_tokens(request_data)
        if self.config.no_cache_for_benchmark:
            self._inject_no_cache(request_data)

        response = await acompletion(**self._build_litellm_extra(), **request_data)
        self._record_stats(decision.model, response, decision)
        return response

    async def aprocess_responses(self, ctx: "ProxyContext", data: Any) -> Any:
        from litellm import aresponses

        request_data = self._strip_proxy_keys(dict(data))
        input_data = request_data.get("input", "")
        prompt = self._extract_user_prompt_from_input(input_data)

        decision = await self._ado_route(prompt, [])
        request_data["model"] = decision.model

        ctx.metadata["routing_decision"] = {
            "router": self.router.name,
            "model": decision.model,
            "metadata": decision.metadata,
        }

        self._sanitize_params(request_data)
        self._trim_context(request_data)
        if self.config.no_cache_for_benchmark:
            self._inject_no_cache(request_data)

        if "max_output_tokens" not in request_data:
            default = self.config.default_max_tokens
            if default:
                request_data["max_output_tokens"] = default

        response = await aresponses(**self._build_litellm_extra(), **request_data)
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

    def get_endpoint(self) -> "NemoSwitchyardEndpoint | None":
        if not self._stats_enabled:
            return None

        from nemo_switchyard.server.endpoints.routing_stats_endpoint import RoutingStatsEndpoint

        return RoutingStatsEndpoint(self)
