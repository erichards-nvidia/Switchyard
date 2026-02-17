"""RouteLLM strategy for intelligent model routing."""

import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy
from nemo_switchyard.nemo_switchyard_routellm_strategy_config import NemoSwitchyardRouteLLMStrategyConfig

if TYPE_CHECKING:
    from nemo_switchyard.proxy_context import ProxyContext
    from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Routing statistics dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ModelTierStats:
    """Accumulated stats for a single model tier (strong or weak).

    Token accounting follows the OpenAI/LiteLLM convention:

    * ``prompt_tokens`` -- **all** input tokens (user/system messages,
      tool definitions, tool results, cached tokens).
    * ``completion_tokens`` -- **all** output tokens (text content,
      tool-call arguments, reasoning/thinking tokens).
    * ``total_tokens`` -- ``prompt_tokens + completion_tokens``.

    The detail fields below are **subsets** of the totals above (not
    additive).  They are populated only when the upstream provider
    returns them; otherwise they stay at 0.

    * ``reasoning_tokens`` -- subset of ``completion_tokens`` spent on
      chain-of-thought / thinking (e.g. Claude extended thinking,
      OpenAI o-series reasoning).
    * ``cached_tokens`` -- subset of ``prompt_tokens`` served from the
      provider's prompt cache.
    """

    request_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # Detail breakdowns (subsets, not additive)
    reasoning_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class RoutingStats:
    """Aggregated routing statistics for strong vs weak models.

    Tracks request counts and token usage (prompt, completion, total)
    broken down by model tier.  All percentage helpers return 0.0 when
    no requests have been recorded yet.
    """

    strong: ModelTierStats = field(default_factory=ModelTierStats)
    weak: ModelTierStats = field(default_factory=ModelTierStats)

    # -- Aggregate totals --------------------------------------------------

    @property
    def total_requests(self) -> int:
        return self.strong.request_count + self.weak.request_count

    @property
    def total_prompt_tokens(self) -> int:
        return self.strong.prompt_tokens + self.weak.prompt_tokens

    @property
    def total_completion_tokens(self) -> int:
        return self.strong.completion_tokens + self.weak.completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.strong.total_tokens + self.weak.total_tokens

    @property
    def total_reasoning_tokens(self) -> int:
        return self.strong.reasoning_tokens + self.weak.reasoning_tokens

    @property
    def total_cached_tokens(self) -> int:
        return self.strong.cached_tokens + self.weak.cached_tokens

    # -- Percentage helpers ------------------------------------------------

    def _pct(self, part: int | float, whole: int | float) -> float:
        return (part / whole * 100) if whole else 0.0

    def strong_request_pct(self) -> float:
        """Percentage of requests routed to the strong model."""
        return self._pct(self.strong.request_count, self.total_requests)

    def weak_request_pct(self) -> float:
        """Percentage of requests routed to the weak model."""
        return self._pct(self.weak.request_count, self.total_requests)

    def strong_token_pct(self) -> float:
        """Percentage of total tokens consumed by the strong model."""
        return self._pct(self.strong.total_tokens, self.total_tokens)

    def weak_token_pct(self) -> float:
        """Percentage of total tokens consumed by the weak model."""
        return self._pct(self.weak.total_tokens, self.total_tokens)

    # -- Serialization -----------------------------------------------------

    @staticmethod
    def _tier_dict(tier: ModelTierStats, request_pct: float, token_pct: float) -> dict[str, Any]:
        """Serialize a single tier's stats."""
        return {
            "request_count": tier.request_count,
            "request_pct": round(request_pct, 2),
            "prompt_tokens": tier.prompt_tokens,
            "completion_tokens": tier.completion_tokens,
            "total_tokens": tier.total_tokens,
            "token_pct": round(token_pct, 2),
            # Detail breakdowns (subsets of the totals above, 0 when
            # the provider does not report them).
            "reasoning_tokens": tier.reasoning_tokens,
            "cached_tokens": tier.cached_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all stats."""
        return {
            "total_requests": self.total_requests,
            "total_tokens": {
                "prompt": self.total_prompt_tokens,
                "completion": self.total_completion_tokens,
                "total": self.total_tokens,
                "reasoning": self.total_reasoning_tokens,
                "cached": self.total_cached_tokens,
            },
            "strong": self._tier_dict(
                self.strong, self.strong_request_pct(), self.strong_token_pct(),
            ),
            "weak": self._tier_dict(
                self.weak, self.weak_request_pct(), self.weak_token_pct(),
            ),
        }


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class NemoSwitchyardRouteLLMStrategy(NemoSwitchyardStrategy):
    """
    Thin wrapper over RouteLLM's Controller for intelligent model routing.

    The Controller analyses incoming queries and routes them to either a
    strong (expensive) or weak (cheap) model.  It also handles the actual
    LLM call, so this strategy is typically the **final** strategy in the
    chain.

    The default router is ``bert`` which runs entirely locally (no external
    API calls for routing).  Other local options include ``causal_llm``.
    The ``mf`` and ``sw_ranking`` routers require an ``OPENAI_API_KEY``
    for embeddings.

    Routing statistics (request counts, token usage, and strong/weak
    percentages) are tracked automatically and can be queried via
    :meth:`get_routing_stats`.

    Example::

        config = NemoSwitchyardRouteLLMStrategyConfig(
            router_type="bert",
            strong_model="gpt-4",
            weak_model="gpt-3.5-turbo",
            threshold=0.3,
        )
        strategy = NemoSwitchyardRouteLLMStrategy(config)

        # After some requests …
        stats = strategy.get_routing_stats()
        print(f"Strong traffic: {stats['strong']['request_pct']}%")
    """

    def __init__(
        self,
        config: NemoSwitchyardRouteLLMStrategyConfig,
    ) -> None:
        """
        Initialize the RouteLLM strategy.

        Args:
            config: Strategy configuration.  Fields map directly to
                RouteLLM's ``Controller`` constructor arguments.
        """
        # Lazy import to avoid import-time side effects
        from routellm.controller import Controller

        self.config = config

        # Build Controller kwargs — mirrors Controller.__init__ signature
        controller_kwargs: dict[str, Any] = {
            "routers": [config.router_type],
            "strong_model": config.strong_model,
            "weak_model": config.weak_model,
        }
        if config.api_base is not None:
            controller_kwargs["api_base"] = config.api_base
        if config.api_key is not None:
            controller_kwargs["api_key"] = config.api_key
        if config.progress_bar:
            controller_kwargs["progress_bar"] = config.progress_bar

        self.controller = Controller(**controller_kwargs)

        # Load the router's tokenizer for tail-truncation when configured.
        # The tokenizer lets us truncate in token-space (no partial words,
        # correct for all languages).  It reuses the HuggingFace cache
        # already populated by the Controller above.
        self._tokenizer = None
        if config.max_routing_tokens:
            try:
                from routellm.controller import GPT_4_AUGMENTED_CONFIG
                from transformers import AutoTokenizer

                router_cfg = GPT_4_AUGMENTED_CONFIG.get(
                    config.router_type, {}
                )
                checkpoint = router_cfg.get("checkpoint_path")
                if checkpoint:
                    self._tokenizer = AutoTokenizer.from_pretrained(
                        checkpoint
                    )
                    logger.info(
                        "Loaded tokenizer for tail-truncation: %s",
                        checkpoint,
                    )
            except Exception:
                logger.warning(
                    "Could not load tokenizer for tail-truncation; "
                    "truncation disabled for this session.",
                    exc_info=True,
                )

        # Routing statistics (thread-safe, optional)
        self._stats_enabled = config.enable_stats
        if self._stats_enabled:
            self._routing_stats = RoutingStats()
            self._stats_lock = threading.Lock()

        logger.info(
            "RouteLLM strategy initialized: router=%s, strong=%s, weak=%s, threshold=%s",
            config.router_type,
            config.strong_model,
            config.weak_model,
            config.threshold,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _content_to_text(content: Any) -> str | None:
        """Collapse a ``content`` field to plain text.

        Handles the two formats used across OpenAI-compatible APIs:

        * **String** -- returned as-is.
        * **List of content blocks** (multi-modal / cache_control) --
          the ``text`` fields from all blocks with ``type: "text"`` are
          concatenated.  This covers the format used by TerminalBench
          (Terminus-2), Anthropic prompt caching, and vision messages.

        Returns ``None`` when no text can be extracted.
        """
        if isinstance(content, str):
            return content if content.strip() else None

        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text:
                        parts.append(text)
            return "\n".join(parts) if parts else None

        return None

    @classmethod
    def _extract_user_prompt(cls, messages: list[dict]) -> str | None:
        """Extract the last user message content for routing classification.

        RouteLLM routers are trained on **user query complexity** to
        decide strong-vs-weak model.  In multi-turn conversations with
        tool calls, the last message may be an assistant tool-call or a
        tool result — neither is meaningful for routing.

        We look for the last ``role: "user"`` message with extractable
        text content (plain string or list-of-content-blocks), which
        represents the actual user query the router was designed to
        classify.  Returns ``None`` when no suitable user message is
        found (e.g. a conversation consisting entirely of tool-call
        rounds).
        """
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            text = cls._content_to_text(msg.get("content"))
            if text is not None:
                return text
        return None

    def _route_model(self, messages: list[dict]) -> str:
        """Determine the routed model for the given messages.

        If a user prompt is available, the RouteLLM classifier decides
        between strong and weak models.  Otherwise (e.g. tool-result
        follow-ups with no user message) we default to the strong model
        because tool-calling conversations are typically complex.

        When ``config.max_routing_tokens`` is set, only the **tail** of
        the prompt (in token-space) is sent to the classifier.  Agent
        frameworks often prepend large instruction preambles; the actual
        task/query lives at the end.  Tail-truncation lets the
        classifier focus on task complexity instead of boilerplate.
        """
        prompt = self._extract_user_prompt(messages)
        if prompt is None:
            logger.info(
                "No user prompt extracted – defaulting to strong model"
            )
            return self.config.strong_model

        max_tokens = self.config.max_routing_tokens
        if max_tokens and self._tokenizer is not None:
            token_ids = self._tokenizer.encode(
                prompt, add_special_tokens=False
            )
            if len(token_ids) > max_tokens:
                original_count = len(token_ids)
                token_ids = token_ids[-max_tokens:]
                prompt = self._tokenizer.decode(
                    token_ids, skip_special_tokens=True
                )
                logger.info(
                    "Truncated prompt for classification: %d -> %d tokens (tail)",
                    original_count,
                    max_tokens,
                )

        logger.info(
            "Routing query (%.80s%s) with threshold=%.2f",
            prompt,
            "..." if len(prompt) > 80 else "",
            self.config.threshold,
        )
        routed = self.controller.route(
            prompt, self.config.router_type, self.config.threshold
        )
        logger.info("Classifier decision: %s", routed)
        return routed

    def _is_strong(self, model: str) -> bool:
        """Return True if *model* is the configured strong model."""
        return model == self.config.strong_model

    def _record_routing(self, routed_model: str, response: Any) -> None:
        """Record the routing decision and token usage from *response*.

        Extracts token counts from the LiteLLM ``usage`` object:

        * ``prompt_tokens`` / ``completion_tokens`` / ``total_tokens`` --
          the **grand totals**.  ``prompt_tokens`` already includes tool
          definitions, tool results, and cached tokens.
          ``completion_tokens`` already includes tool-call arguments and
          reasoning/thinking tokens.
        * ``completion_tokens_details.reasoning_tokens`` -- the subset
          of ``completion_tokens`` used for thinking (Claude extended
          thinking, OpenAI o-series reasoning, etc.).  Reported only
          when the provider returns it; 0 otherwise.
        * ``prompt_tokens_details.cached_tokens`` -- the subset of
          ``prompt_tokens`` served from the provider's prompt cache.
        """
        tier = (
            self._routing_stats.strong
            if self._is_strong(routed_model)
            else self._routing_stats.weak
        )
        tier_label = "strong" if self._is_strong(routed_model) else "weak"

        prompt_tok = 0
        completion_tok = 0
        total_tok = 0
        reasoning_tok = 0
        cached_tok = 0

        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_tok = getattr(usage, "prompt_tokens", 0) or 0
            completion_tok = getattr(usage, "completion_tokens", 0) or 0
            total_tok = getattr(usage, "total_tokens", 0) or 0

            # Detail breakdown: reasoning tokens (subset of completion_tokens)
            completion_details = getattr(usage, "completion_tokens_details", None)
            if completion_details is not None:
                reasoning_tok = getattr(completion_details, "reasoning_tokens", 0) or 0

            # Detail breakdown: cached tokens (subset of prompt_tokens)
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            if prompt_details is not None:
                cached_tok = getattr(prompt_details, "cached_tokens", 0) or 0

        with self._stats_lock:
            tier.request_count += 1
            tier.prompt_tokens += prompt_tok
            tier.completion_tokens += completion_tok
            tier.total_tokens += total_tok
            tier.reasoning_tokens += reasoning_tok
            tier.cached_tokens += cached_tok

            total_reqs = self._routing_stats.total_requests
            strong_pct = self._routing_stats.strong_request_pct()
            weak_pct = self._routing_stats.weak_request_pct()

        # Build detail suffix only when there are non-zero detail tokens
        detail_parts = []
        if reasoning_tok:
            detail_parts.append(f"reasoning={reasoning_tok}")
        if cached_tok:
            detail_parts.append(f"cached={cached_tok}")
        detail_suffix = f" ({', '.join(detail_parts)})" if detail_parts else ""

        logger.info(
            "Routed to %s (%s) | tokens: prompt=%d, completion=%d, total=%d%s | "
            "cumulative: %d reqs (strong %.1f%% / weak %.1f%%)",
            tier_label,
            routed_model,
            prompt_tok,
            completion_tok,
            total_tok,
            detail_suffix,
            total_reqs,
            strong_pct,
            weak_pct,
        )

    # ------------------------------------------------------------------
    # Strategy interface
    # ------------------------------------------------------------------

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Route and complete the request using RouteLLM (sync).

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI chat completion format.

        Returns:
            The completion response from the routed model.
        """
        from litellm import completion

        request_data = dict(data)
        routed_model = self._route_model(request_data.get("messages", []))
        request_data["model"] = routed_model

        response = completion(
            api_base=self.controller.api_base,
            api_key=self.controller.api_key,
            **request_data,
        )
        if self._stats_enabled:
            self._record_routing(routed_model, response)
        return response

    async def aprocess(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Route and complete the request using RouteLLM (async).

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI chat completion format.

        Returns:
            The completion response from the routed model.
        """
        from litellm import acompletion

        request_data = dict(data)
        routed_model = self._route_model(request_data.get("messages", []))
        request_data["model"] = routed_model

        response = await acompletion(
            api_base=self.controller.api_base,
            api_key=self.controller.api_key,
            **request_data,
        )
        if self._stats_enabled:
            self._record_routing(routed_model, response)
        return response

    # ------------------------------------------------------------------
    # Endpoint contribution
    # ------------------------------------------------------------------

    def get_endpoint(self) -> "NemoSwitchyardEndpoint | None":
        """Return a :class:`RoutingStatsEndpoint` that exposes stats over HTTP.

        The server calls this automatically during startup, registering
        ``GET /v1/routing/stats`` and ``POST /v1/routing/stats/reset``.

        Returns ``None`` when ``config.enable_stats`` is ``False``.
        """
        if not self._stats_enabled:
            return None

        from nemo_switchyard.server.endpoints.routing_stats_endpoint import RoutingStatsEndpoint

        return RoutingStatsEndpoint(self)

    # ------------------------------------------------------------------
    # Public stats API
    # ------------------------------------------------------------------

    def get_routing_stats(self) -> dict[str, Any]:
        """Return a snapshot of accumulated routing statistics.

        The returned dictionary contains::

            {
                "total_requests": int,
                "total_tokens": {
                    "prompt": int, "completion": int, "total": int,
                    "reasoning": int,   # subset of completion
                    "cached": int,      # subset of prompt
                },
                "strong": {
                    "request_count": int,
                    "request_pct": float,   # e.g. 62.5
                    "prompt_tokens": int,
                    "completion_tokens": int,
                    "total_tokens": int,
                    "token_pct": float,
                    "reasoning_tokens": int,
                    "cached_tokens": int,
                },
                "weak": { … same shape … },
            }

        Token accounting:

        * ``prompt_tokens`` includes user/system messages, tool
          definitions, tool results, and cached tokens.
        * ``completion_tokens`` includes text output, tool-call
          arguments, and reasoning/thinking tokens.
        * ``reasoning_tokens`` and ``cached_tokens`` are **subsets**
          (not additive) — they break down what's already in the
          totals.  They will be 0 when the provider does not report
          them.

        Returns an empty ``RoutingStats`` snapshot when
        ``config.enable_stats`` is ``False``.
        """
        if not self._stats_enabled:
            return RoutingStats().to_dict()
        with self._stats_lock:
            return self._routing_stats.to_dict()

    def reset_routing_stats(self) -> None:
        """Reset all accumulated routing statistics to zero.

        No-op when ``config.enable_stats`` is ``False``.
        """
        if not self._stats_enabled:
            return
        with self._stats_lock:
            self._routing_stats = RoutingStats()
        logger.info("Routing statistics reset")
