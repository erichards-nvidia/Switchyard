"""RouteLLM strategy for intelligent model routing."""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nemo_switchyard.nemo_switchyard_routellm_strategy_config import (
    ModelBackendConfig,
    ModelConfig,
    NemoSwitchyardRouteLLMStrategyConfig,
    ReasoningEffortPolicy,
)
from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy

if TYPE_CHECKING:
    from openai import AsyncOpenAI, OpenAI

    from nemo_switchyard.proxy_context import ProxyContext
    from nemo_switchyard.server.endpoints.nemo_switchyard_endpoint import NemoSwitchyardEndpoint

logger = logging.getLogger(__name__)


class _DictAsObj:
    """Thin wrapper that gives attribute access to a nested dict.

    Used to wrap translated Anthropic responses so that code expecting
    SDK response objects (e.g. ``response.usage.prompt_tokens``) works
    without changes.  Also supports ``model_dump()`` and ``to_dict()``
    so that the endpoint serialisation layer (which checks for these
    methods) can convert the object back to a plain dict.
    """

    def __init__(self, d: dict) -> None:
        self._raw = d
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, _DictAsObj(v))
            elif isinstance(v, list):
                setattr(self, k, [
                    _DictAsObj(i) if isinstance(i, dict) else i for i in v
                ])
            else:
                setattr(self, k, v)

    def model_dump(self) -> dict:
        """Return the original dict (matches OpenAI SDK convention)."""
        return self._raw

    def to_dict(self) -> dict:
        """Return the original dict."""
        return self._raw

    def __repr__(self) -> str:
        return f"_DictAsObj({self._raw})"


# text-embedding-3-small has an 8 192-token context window.
# 1 token ≈ 4 chars on average; use 7 000 tokens (~28 000 chars) to
# leave headroom for tokenizer variance.
_ROUTING_MAX_CHARS = 28_000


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


@dataclass
class RoutingOverheadStats:
    """Aggregated routing overhead latency (ms)."""

    count: int = 0
    total_ms: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0
    max_ms_request_number: int = 0

    @property
    def avg_ms(self) -> float:
        return (self.total_ms / self.count) if self.count else 0.0

    def record(self, ms: float) -> None:
        self.count += 1
        self.total_ms += ms
        if ms < self.min_ms:
            self.min_ms = ms
        if ms > self.max_ms:
            self.max_ms = ms
            self.max_ms_request_number = self.count

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total_ms": round(self.total_ms, 2),
            "avg_ms": round(self.avg_ms, 2),
            "min_ms": round(self.min_ms, 2) if self.count else 0.0,
            "max_ms": round(self.max_ms, 2),
            "max_ms_request_number": self.max_ms_request_number,
        }


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class NemoSwitchyardRouteLLMStrategy(NemoSwitchyardStrategy):
    """
    Thin wrapper over RouteLLM's Controller for intelligent model routing.

    The Controller analyses incoming queries and routes them to either a
    strong (expensive) or weak (cheap) model.  This strategy uses the
    Controller only for routing decisions; the actual LLM call goes
    through LiteLLM directly so that per-provider env-var resolution
    works (e.g. different api_base for strong vs weak model).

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
        if config.routellm_config is not None:
            controller_kwargs["config"] = config.routellm_config
        elif config.router_checkpoint and config.router_type != "random":
            controller_kwargs["config"] = {
                config.router_type: {"checkpoint_path": config.router_checkpoint}
            }

        self.controller = Controller(**controller_kwargs)

        # Load the router's tokenizer for tail-truncation when configured.
        # The tokenizer lets us truncate in token-space (no partial words,
        # correct for all languages).  It reuses the HuggingFace cache
        # already populated by the Controller above.
        self._tokenizer = None
        if config.max_routing_tokens:
            try:
                from transformers import AutoTokenizer

                # When routellm_config is set, prefer model_id (base model
                # whose tokenizer works) over checkpoint_path (which may
                # lack tokenizer vocab files for fine-tuned checkpoints).
                tokenizer_source = config.router_checkpoint
                if config.routellm_config is not None:
                    router_cfg = config.routellm_config.get(config.router_type, {})
                    tokenizer_source = (
                        router_cfg.get("model_id")
                        or router_cfg.get("checkpoint_path")
                        or tokenizer_source
                    )

                if tokenizer_source:
                    self._tokenizer = AutoTokenizer.from_pretrained(
                        tokenizer_source
                    )
                    logger.info(
                        "Loaded tokenizer for tail-truncation: %s",
                        tokenizer_source,
                    )
            except Exception:
                logger.warning(
                    "Could not load tokenizer for tail-truncation; "
                    "truncation disabled for this session.",
                    exc_info=True,
                )

        # Resolve max_output_tokens for both models once at init time.
        # Used by _ensure_max_tokens to set a sensible default per model
        # without querying litellm on every request.
        #
        # Priority:
        #   1. ModelConfig.max_output_tokens (explicit per-model override),
        #      clamped to the model's registry limit when available
        #   2. litellm registry (get_model_info)
        #   3. config.default_max_tokens (global fallback, 100K)
        self._max_output_tokens: dict[str, int] = {}
        model_configs = {
            config.strong_model: config.strong_model_config,
            config.weak_model: config.weak_model_config,
        }
        for model in (config.strong_model, config.weak_model):
            mcfg = model_configs[model]

            # Look up the model's actual limit from the litellm registry.
            registry_max: int | None = None
            resolved, _ = self._resolve_model_info(model)
            try:
                from litellm import get_model_info
                info = get_model_info(resolved)
                registry_max = info.get("max_output_tokens") or info.get("max_tokens")
            except Exception:
                pass

            # Priority 1: explicit per-model override from ModelConfig,
            # clamped to the registry limit so we never exceed what the
            # model actually accepts.
            if mcfg.max_output_tokens is not None:
                effective = mcfg.max_output_tokens
                if registry_max is not None and effective > registry_max:
                    logger.warning(
                        "Clamping max_output_tokens for %s: %d -> %d "
                        "(model registry limit)",
                        model, effective, registry_max,
                    )
                    effective = registry_max
                self._max_output_tokens[model] = effective
                logger.info(
                    "Using explicit max_output_tokens=%d for %s (from ModelConfig)",
                    effective, model,
                )
                continue

            # Priority 2: litellm registry lookup
            if registry_max:
                self._max_output_tokens[model] = registry_max
                logger.info(
                    "Resolved max_output_tokens=%d for %s (as %s)",
                    registry_max, model, resolved,
                )
            else:
                logger.info(
                    "Could not resolve max_output_tokens for %s; "
                    "will use fallback default_max_tokens=%d",
                    model, config.default_max_tokens,
                )

        # Per-model capability config, keyed by model name.
        self._model_configs: dict[str, ModelConfig] = {
            config.strong_model: config.strong_model_config,
            config.weak_model: config.weak_model_config,
        }

        # Per-model direct SDK clients for multi-backend routing.
        # When a model has a ModelBackendConfig, we bypass LiteLLM and
        # use a direct client instead.
        self._openai_clients: dict[str, "OpenAI"] = {}
        self._async_openai_clients: dict[str, "AsyncOpenAI"] = {}
        self._anthropic_backends: dict[str, ModelBackendConfig] = {}
        self._has_direct_backends = False

        for model_name, mcfg in self._model_configs.items():
            if mcfg.backend is None:
                continue
            bc = mcfg.backend
            self._has_direct_backends = True
            if bc.api_format == "openai":
                from openai import AsyncOpenAI as _AsyncOpenAI
                from openai import OpenAI as _OpenAI

                client_kwargs: dict[str, Any] = {}
                if bc.api_key:
                    client_kwargs["api_key"] = bc.api_key
                if bc.api_base:
                    client_kwargs["base_url"] = bc.api_base
                if bc.timeout is not None:
                    client_kwargs["timeout"] = bc.timeout
                self._openai_clients[model_name] = _OpenAI(**client_kwargs)
                self._async_openai_clients[model_name] = _AsyncOpenAI(**client_kwargs)
                logger.info(
                    "Direct OpenAI client for %s: base_url=%s",
                    model_name, bc.api_base,
                )
            elif bc.api_format == "anthropic":
                self._anthropic_backends[model_name] = bc
                logger.info(
                    "Anthropic backend for %s: base_url=%s",
                    model_name, bc.api_base,
                )
            else:
                logger.warning(
                    "Unknown api_format=%r for %s; will fall back to LiteLLM",
                    bc.api_format, model_name,
                )

        # Routing statistics (thread-safe, optional)
        self._stats_enabled = config.enable_stats
        if self._stats_enabled:
            self._routing_stats = RoutingStats()
            self._routing_overhead = RoutingOverheadStats()
            self._stats_lock = threading.Lock()

        logger.info(
            "RouteLLM strategy initialized: router=%s, strong=%s, weak=%s, threshold=%s",
            config.router_type,
            config.strong_model,
            config.weak_model,
            config.threshold,
        )
        logger.info(
            "Model configs: strong(reasoning_policy=%s), weak(reasoning_policy=%s)",
            config.strong_model_config.reasoning_effort_policy.value,
            config.weak_model_config.reasoning_effort_policy.value,
        )

    # ------------------------------------------------------------------
    # Request data helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_proxy_keys(data: dict) -> dict:
        """Return a copy of data without keys starting with '_proxy_'.

        The OpenAI endpoint may inject keys like ``_proxy_session_id`` that
        LiteLLM would reject as unknown kwargs.
        """
        return {k: v for k, v in data.items() if not k.startswith("_proxy_")}

    @staticmethod
    def _sanitize_params(data: dict) -> dict:
        """Remove conflicting params that certain providers reject.

        AWS Bedrock does not allow ``temperature`` and ``top_p`` in the
        same request.  When both are present, keep ``temperature`` and
        drop ``top_p``.
        """
        if "temperature" in data and "top_p" in data:
            data.pop("top_p")
        return data

    # @staticmethod
    # def _truncate_tool_call_ids(data: dict, max_len: int = 40) -> None:
    #     """Truncate tool_call IDs that exceed provider limits.
    #
    #     Some models (e.g. NVIDIA nemotron) generate IDs longer than
    #     OpenAI's 40-char limit.  When routing switches models mid-conversation,
    #     the accumulated history may contain oversized IDs that get rejected.
    #     Truncates both tool_calls[].id and tool-role messages' tool_call_id.
    #     """
    #     id_map: dict[str, str] = {}
    #     for msg in data.get("messages", []):
    #         for tc in msg.get("tool_calls", []) or []:
    #             old_id = tc.get("id", "")
    #             if len(old_id) > max_len:
    #                 new_id = old_id[:max_len]
    #                 id_map[old_id] = new_id
    #                 tc["id"] = new_id
    #         if msg.get("role") == "tool":
    #             old_id = msg.get("tool_call_id", "")
    #             if old_id in id_map:
    #                 msg["tool_call_id"] = id_map[old_id]
    #             elif len(old_id) > max_len:
    #                 msg["tool_call_id"] = old_id[:max_len]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    _TEXT_BLOCK_TYPES = {"text", "input_text", "output_text"}

    @classmethod
    def _content_to_text(cls, content: Any) -> str | None:
        """Collapse a ``content`` field to plain text.

        Handles the formats used across OpenAI-compatible APIs:

        * **String** -- returned as-is.
        * **List of content blocks** -- the ``text`` fields from blocks
          whose ``type`` is ``"text"``, ``"input_text"``, or
          ``"output_text"`` are concatenated.  This covers Chat
          Completions (``text``), the Responses API
          (``input_text`` / ``output_text``), Anthropic prompt caching,
          and vision messages.

        Returns ``None`` when no text can be extracted.
        """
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

    # ------------------------------------------------------------------
    # Routing helpers
    # ------------------------------------------------------------------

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

    @classmethod
    def _extract_user_prompt_from_input(
        cls, input_data: str | list[dict],
    ) -> str | None:
        """Extract user text from a Responses API ``input`` field.

        Works like ``_extract_user_prompt`` but for the Responses API
        input format (string or array of input items).
        """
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

    def _classify_and_route(
        self, prompt: str | None, threshold_override: float | None = None,
    ) -> tuple[str, float | None]:
        """Run the routing classifier on *prompt* and return (model, score).

        Shared core for both Chat Completions and Responses API paths.
        Handles tail-truncation, logging, and the classifier call.
        Returns the strong model (with score ``None``) when *prompt* is
        ``None``.

        Args:
            prompt: The user query text to classify.
            threshold_override: Optional per-request threshold that
                supersedes ``self.config.threshold`` for this call.

        Returns:
            Tuple of (routed_model, classifier_score).  *classifier_score*
            is the raw strong-win-rate from the router (higher = more
            likely to need the strong model), or ``None`` when no prompt
            was available.
        """
        if prompt is None:
            logger.info("No user prompt extracted – defaulting to strong model")
            return self.config.strong_model, None

        max_tokens = self.config.max_routing_tokens
        if max_tokens and self._tokenizer is not None:
            token_ids = self._tokenizer.encode(prompt, add_special_tokens=False)
            if len(token_ids) > max_tokens:
                original_count = len(token_ids)
                token_ids = token_ids[-max_tokens:]
                prompt = self._tokenizer.decode(token_ids, skip_special_tokens=True)
                logger.info(
                    "Truncated prompt for classification: %d -> %d tokens (tail)",
                    original_count,
                    max_tokens,
                )

        threshold = threshold_override if threshold_override is not None else self.config.threshold
        logger.info(
            "Routing query (%.80s%s) with threshold=%.2f",
            prompt,
            "..." if len(prompt) > 80 else "",
            threshold,
        )

        router_obj = self.controller.routers[self.config.router_type]
        score = float(router_obj.calculate_strong_win_rate(prompt))
        routed = self.config.strong_model if score >= threshold else self.config.weak_model
        logger.info("Classifier score=%.4f, threshold=%.4f -> %s", score, threshold, routed)
        return routed, score

    def _route_model(
        self, messages: list[dict], threshold_override: float | None = None,
    ) -> tuple[str, float | None]:
        """Determine the routed model for Chat Completions ``messages``."""
        return self._classify_and_route(
            self._extract_user_prompt(messages), threshold_override,
        )

    def _route_model_for_responses(
        self, input_data: str | list[dict], threshold_override: float | None = None,
    ) -> tuple[str, float | None]:
        """Determine the routed model for Responses API ``input``."""
        return self._classify_and_route(
            self._extract_user_prompt_from_input(input_data), threshold_override,
        )

    @staticmethod
    def _pop_threshold_override(request_data: dict[str, Any]) -> float | None:
        """Extract and remove ``switchyard_router_threshold`` from ``extra_body``.

        Returns the threshold as a float in [0, 1] or ``None`` when absent
        or invalid.  Removes ``extra_body`` entirely if it becomes empty.
        """
        extra = request_data.get("extra_body")
        if not isinstance(extra, dict):
            return None
        raw = extra.pop("switchyard_router_threshold", None)
        if raw is None:
            return None
        # Clean up empty extra_body so it doesn't get forwarded
        if not extra:
            request_data.pop("extra_body", None)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            logger.warning("Ignoring invalid switchyard_router_threshold: %r", raw)
            return None
        if not 0.0 <= value <= 1.0:
            logger.warning(
                "Ignoring out-of-range switchyard_router_threshold: %r", value,
            )
            return None
        logger.info("Per-request routing threshold override: %.4f", value)
        return value

    @staticmethod
    def _inject_no_cache(request_data: dict[str, Any]) -> None:
        """Add ``{"cache": {"no-cache": True}}`` to the request's extra_body.

        Merges with any existing ``extra_body`` the client may have sent
        so we don't overwrite their fields.
        """
        extra = request_data.get("extra_body") or {}
        extra["cache"] = {"no-cache": True}
        request_data["extra_body"] = extra

    def _is_strong(self, model: str) -> bool:
        """Return True if *model* is the configured strong model."""
        return model == self.config.strong_model

    def _record_routing_decision(self, routed_model: str) -> None:
        """Record the routing decision (request count) before the LLM call.

        This must be called **before** the LLM call so that request counts
        reflect actual routing decisions, not just successful completions.
        Token usage is recorded separately by ``_record_routing_usage``
        after a successful response.
        """
        tier = (
            self._routing_stats.strong
            if self._is_strong(routed_model)
            else self._routing_stats.weak
        )
        with self._stats_lock:
            tier.request_count += 1
            total_reqs = self._routing_stats.total_requests
            strong_pct = self._routing_stats.strong_request_pct()
            weak_pct = self._routing_stats.weak_request_pct()

        tier_label = "strong" if self._is_strong(routed_model) else "weak"
        logger.info(
            "Routing decision: %s (%s) | cumulative: %d reqs (strong %.1f%% / weak %.1f%%)",
            tier_label,
            routed_model,
            total_reqs,
            strong_pct,
            weak_pct,
        )

    def _record_routing_usage(self, routed_model: str, response: Any) -> None:
        """Record token usage from a successful *response*.

        Called **after** a successful LLM call to update token counters.
        The routing decision (request count) is already recorded by
        ``_record_routing_decision``.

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
            # Chat Completions uses prompt_tokens/completion_tokens;
            # Responses API uses input_tokens/output_tokens.
            prompt_tok = (
                getattr(usage, "prompt_tokens", 0)
                or getattr(usage, "input_tokens", 0)
                or 0
            )
            completion_tok = (
                getattr(usage, "completion_tokens", 0)
                or getattr(usage, "output_tokens", 0)
                or 0
            )
            total_tok = getattr(usage, "total_tokens", 0) or (prompt_tok + completion_tok)

            # Detail breakdown: reasoning tokens (subset of completion_tokens)
            completion_details = getattr(usage, "completion_tokens_details", None)
            if completion_details is not None:
                reasoning_tok = getattr(completion_details, "reasoning_tokens", 0) or 0

            # Fallback: vLLM with --reasoning-parser populates the
            # message's reasoning_content/reasoning field but does NOT
            # fill completion_tokens_details.  When a reasoning field
            # is present and non-empty but reasoning_tok is still 0,
            # estimate reasoning tokens as (completion - content tokens).
            #
            # Important: only count when BOTH reasoning and content are
            # non-empty.  If content is empty, the "reasoning" field
            # likely contains the actual answer due to a parser
            # mismatch (model doesn't emit <think> tags).
            if reasoning_tok == 0 and completion_tok > 0:
                choices = getattr(response, "choices", None)
                if choices:
                    msg = getattr(choices[0], "message", None)
                    if msg is not None:
                        reasoning_text = (
                            getattr(msg, "reasoning_content", None)
                            or getattr(msg, "reasoning", None)
                            # LiteLLM may also store it in model_extra
                            or (getattr(msg, "model_extra", None) or {}).get(
                                "reasoning_content"
                            )
                            or (getattr(msg, "model_extra", None) or {}).get(
                                "reasoning"
                            )
                        )
                        content_text = getattr(msg, "content", None) or ""
                        if reasoning_text and content_text:
                            # Both present → genuine thinking model.
                            # Estimate reasoning share by character ratio.
                            total_chars = len(reasoning_text) + len(content_text)
                            reasoning_tok = int(
                                completion_tok * len(reasoning_text) / total_chars
                            )

            # Detail breakdown: cached tokens (subset of prompt_tokens)
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            if prompt_details is not None:
                cached_tok = getattr(prompt_details, "cached_tokens", 0) or 0

        with self._stats_lock:
            tier.prompt_tokens += prompt_tok
            tier.completion_tokens += completion_tok
            tier.total_tokens += total_tok
            tier.reasoning_tokens += reasoning_tok
            tier.cached_tokens += cached_tok

        # Build detail suffix only when there are non-zero detail tokens
        detail_parts = []
        if reasoning_tok:
            detail_parts.append(f"reasoning={reasoning_tok}")
        if cached_tok:
            detail_parts.append(f"cached={cached_tok}")
        detail_suffix = f" ({', '.join(detail_parts)})" if detail_parts else ""

        logger.info(
            "Usage for %s (%s) | tokens: prompt=%d, completion=%d, total=%d%s",
            tier_label,
            routed_model,
            prompt_tok,
            completion_tok,
            total_tok,
            detail_suffix,
        )

    def _record_overhead(self, overhead_ms: float) -> None:
        """Record routing overhead latency under the stats lock."""
        if not self._stats_enabled:
            return
        with self._stats_lock:
            self._routing_overhead.record(overhead_ms)

    # ------------------------------------------------------------------
    # Strategy interface
    # ------------------------------------------------------------------

    def _ensure_max_tokens(self, request_data: dict[str, Any]) -> None:
        """Set a default ``max_tokens`` when the client omits it.

        Uses ``max_output_tokens`` resolved at init time from litellm's
        model registry, so reasoning models (e.g. GPT-5.2 with 128K
        output) get their full budget while smaller models stay bounded.
        Falls back to ``config.default_max_tokens`` for models not in
        the registry (e.g. NVIDIA NIM which defaults to 32 tokens).

        The value is then clamped so that input_tokens + max_tokens does
        not exceed the model's context window (avoids 400 errors).
        """
        if "max_tokens" in request_data or "max_completion_tokens" in request_data:
            return

        model = request_data.get("model", "")
        model_max = self._max_output_tokens.get(model)
        if model_max:
            request_data["max_tokens"] = model_max
            logger.info("Applied max_tokens=%d for %s", model_max, model)
        else:
            default = self.config.default_max_tokens
            if default:
                request_data["max_tokens"] = default
                logger.info(
                    "Applied fallback max_tokens=%d for %s", default, model,
                )

        self._clamp_max_tokens_to_context(request_data)

    def _clamp_max_tokens_to_context(self, request_data: dict[str, Any]) -> None:
        """Clamp max_tokens so input + output fits the model's context window."""
        max_tokens = request_data.get("max_tokens") or request_data.get("max_completion_tokens")
        if not max_tokens:
            return

        model = request_data.get("model", "")
        resolved, _ = self._resolve_model_info(model)
        try:
            from litellm import get_model_info
            info = get_model_info(resolved)
            context_window = info.get("max_input_tokens") or info.get("max_tokens")
        except Exception:
            context_window = None

        if not context_window:
            return

        input_tokens = self._estimate_input_tokens(request_data)
        if input_tokens <= 0:
            return

        headroom = context_window - input_tokens
        if headroom < max_tokens:
            clamped = max(headroom, 1)
            key = "max_tokens" if "max_tokens" in request_data else "max_completion_tokens"
            request_data[key] = clamped
            logger.info(
                "Clamped %s %d -> %d for %s (input=%d, context=%d)",
                key, max_tokens, clamped, model, input_tokens, context_window,
            )

    def _estimate_input_tokens(self, request_data: dict[str, Any]) -> int:
        """Quick token estimate for the messages in a request."""
        try:
            import json
            messages = request_data.get("messages", [])
            text = json.dumps(messages, ensure_ascii=False)
            if self._tokenizer is not None:
                return len(self._tokenizer.encode(text))
            return len(text) // 4
        except Exception:
            return 0

    def _apply_reasoning_effort_policy(self, request_data: dict[str, Any]) -> None:
        """Apply the configured reasoning effort policy to the request.

        Uses the per-model ``ModelConfig.reasoning_effort_policy`` to
        strip, pass through, or override the ``reasoning_effort`` param.
        """
        model = request_data.get("model", "")
        model_cfg = self._model_configs.get(model)
        if model_cfg is None:
            # Unknown model (shouldn't happen) — be safe, strip reasoning
            model_cfg = ModelConfig()

        policy = model_cfg.reasoning_effort_policy

        if policy == ReasoningEffortPolicy.PASSTHROUGH:
            return

        if policy == ReasoningEffortPolicy.STRIP:
            removed = request_data.pop("reasoning_effort", None)
            if removed is not None:
                logger.info(
                    "Stripped reasoning_effort=%r for %s (policy=STRIP)",
                    removed, model,
                )
            return

        # FORCE_HIGH / FORCE_MEDIUM / FORCE_LOW
        level = policy.value.removeprefix("force_")
        old = request_data.get("reasoning_effort")
        request_data["reasoning_effort"] = level
        if old != level:
            logger.info(
                "Set reasoning_effort=%r for %s (was %r, policy=%s)",
                level, model, old, policy.value,
            )

    # ------------------------------------------------------------------
    # Multi-backend dispatch helpers
    # ------------------------------------------------------------------

    def _get_backend_model_name(self, model: str) -> str:
        """Return the model name to send to the backend.

        When a ``ModelBackendConfig.model_name`` override is set, use
        that instead of the routing-level model name.  This is useful
        when the backend expects a different identifier (e.g. a local
        vLLM instance expects the HuggingFace path, while the routing
        config uses a short alias).
        """
        mcfg = self._model_configs.get(model)
        if mcfg and mcfg.backend and mcfg.backend.model_name:
            return mcfg.backend.model_name
        return model

    def _prepare_openai_direct_request(
        self, model: str, request_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Prepare request data for a direct OpenAI SDK call.

        Injects ``stream_options.include_usage`` for streaming requests
        and applies the backend model name override.
        """
        data = request_data.copy()
        data["model"] = self._get_backend_model_name(model)

        if data.get("stream"):
            stream_options = data.get("stream_options", {})
            if isinstance(stream_options, dict):
                stream_options["include_usage"] = True
                data["stream_options"] = stream_options
        return data

    async def _call_anthropic_backend(
        self, model: str, request_data: dict[str, Any],
    ) -> Any:
        """Call an Anthropic-format backend via httpx and translate the response.

        Converts the OpenAI-format request to Anthropic format, POSTs
        to the backend, and converts the response back to OpenAI format.

        Note: streaming is not supported for Anthropic backends in this
        initial implementation.  When ``stream=True`` is requested, the
        call is made non-streaming and the response is returned as a
        non-streaming completion (the endpoint layer can synthesize SSE
        if needed, similar to ``--disable-backend-streaming``).
        """
        import httpx

        from nemo_switchyard.translation.anthropic_openai import (
            convert_anthropic_response_to_openai,
            convert_openai_request_to_anthropic,
        )

        bc = self._anthropic_backends[model]
        backend_model = self._get_backend_model_name(model)

        # Build the Anthropic request from the OpenAI-format data.
        # Force non-streaming for Anthropic backends.
        anthropic_request = convert_openai_request_to_anthropic(
            messages=request_data.get("messages", []),
            model=backend_model,
            max_tokens=request_data.get("max_tokens", 4096),
            temperature=request_data.get("temperature"),
            top_p=request_data.get("top_p"),
            stop=request_data.get("stop"),
            stream=False,
            tools=request_data.get("tools"),
            tool_choice=request_data.get("tool_choice"),
        )

        headers = {
            "x-api-key": bc.api_key or "",
            "anthropic-version": bc.anthropic_version,
            "content-type": "application/json",
        }
        timeout = bc.timeout or 600.0
        base_url = bc.api_base.rstrip("/")

        logger.info(
            "Calling Anthropic backend: %s/v1/messages model=%s",
            base_url, backend_model,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base_url}/v1/messages",
                json=anthropic_request,
                headers=headers,
            )
            resp.raise_for_status()
            anthropic_resp = resp.json()

        # Convert back to OpenAI format.
        openai_resp_dict = convert_anthropic_response_to_openai(
            anthropic_resp, model=backend_model,
        )

        # Wrap in an object with attribute access so that
        # _record_routing_usage (which uses getattr) works.
        return _DictAsObj(openai_resp_dict)

    def _call_backend_sync(
        self, model: str, request_data: dict[str, Any],
    ) -> Any:
        """Dispatch a sync LLM call to the correct backend.

        Priority:
        1. Direct OpenAI SDK client (when ModelBackendConfig with openai format)
        2. LiteLLM (default, when no backend config)

        Note: Anthropic backends are not supported in sync mode — use
        the async path (``_call_backend_async``) instead.
        """
        if model in self._openai_clients:
            data = self._prepare_openai_direct_request(model, request_data)
            logger.debug("Direct OpenAI sync call: model=%s", data["model"])
            return self._openai_clients[model].chat.completions.create(**data)

        # Fallback: LiteLLM
        from litellm import completion

        return completion(**self._build_litellm_extra(model), **request_data)

    async def _call_backend_async(
        self, model: str, request_data: dict[str, Any],
    ) -> Any:
        """Dispatch an async LLM call to the correct backend.

        Priority:
        1. Direct OpenAI SDK client (when ModelBackendConfig with openai format)
        2. Anthropic backend via httpx (when ModelBackendConfig with anthropic format)
        3. LiteLLM (default, when no backend config)
        """
        if model in self._async_openai_clients:
            data = self._prepare_openai_direct_request(model, request_data)
            logger.debug("Direct OpenAI async call: model=%s", data["model"])
            return await self._async_openai_clients[model].chat.completions.create(
                **data,
            )

        if model in self._anthropic_backends:
            return await self._call_anthropic_backend(model, request_data)

        # Fallback: LiteLLM
        from litellm import acompletion

        return await acompletion(**self._build_litellm_extra(model), **request_data)

    # ------------------------------------------------------------------
    # LiteLLM call helpers
    # ------------------------------------------------------------------

    # Providers that resolve credentials from their own env vars
    # (e.g. HOSTED_VLLM_API_BASE, HOSTED_VLLM_API_KEY) and must NOT
    # receive the global api_base/api_key which would override them.
    _SELF_CONFIGURED_PROVIDERS = frozenset({"hosted_vllm", "ollama", "ollama_chat"})

    def _build_litellm_extra(self, model: str | None = None) -> dict[str, Any]:
        """Build extra kwargs for litellm calls.

        Only include api_base/api_key when explicitly set on the
        Controller.  When they are None, omitting them lets LiteLLM
        resolve per-provider env vars (e.g. OPENAI_API_BASE,
        HOSTED_VLLM_API_BASE) which is required for dual-endpoint
        routing scenarios.

        When *model* uses a provider that manages its own credentials
        via env vars (e.g. ``hosted_vllm/...``), the global api_base
        and api_key are omitted so LiteLLM resolves the correct
        per-provider values.
        """
        import litellm
        litellm.drop_params = True

        # Check if the model's provider resolves its own credentials.
        skip_global = False
        if model:
            provider = model.split("/")[0] if "/" in model else ""
            if provider in self._SELF_CONFIGURED_PROVIDERS:
                skip_global = True

        extra: dict[str, Any] = {}
        if not skip_global:
            if self.controller.api_base is not None:
                extra["api_base"] = self.controller.api_base
            if self.controller.api_key is not None:
                extra["api_key"] = self.controller.api_key
        return extra

    @staticmethod
    def _resolve_model_info(model: str) -> tuple[str, int | None]:
        """Resolve a possibly-custom model string to a litellm-known name.

        Returns ``(resolved_name, max_input_tokens)`` where
        *resolved_name* is the shortest suffix of *model* that litellm
        recognises, and *max_input_tokens* comes from litellm's registry.
        If nothing is recognised, returns ``(model, None)``.
        """
        from litellm import get_model_info

        # Try the full name first, then progressively shorter suffixes.
        parts = model.split("/")
        for i in range(len(parts)):
            candidate = "/".join(parts[i:])
            try:
                info = get_model_info(candidate)
                return candidate, info.get("max_input_tokens")
            except Exception:
                pass
        return model, None

    def _prepare_request(self, data: Any) -> dict:
        """Prepare request data: strip proxy keys, route model, sanitize, trim."""
        from litellm import token_counter
        from litellm.utils import trim_messages

        request_data = self._strip_proxy_keys(dict(data))
        request_data["model"] = self._route_model(
            request_data.get("messages", [])
        )
        self._sanitize_params(request_data)
        # self._truncate_tool_call_ids(request_data)

        # ----- context-window trimming --------------------------------
        # Custom model strings (e.g. "aws/anthropic/claude-opus-4-5")
        # are often not in litellm's registry.  We resolve to a known
        # name so that both token counting and trim_messages work, and
        # we apply a 5 % safety margin to absorb tokeniser differences
        # between litellm and the upstream provider.
        try:
            model = request_data["model"]
            resolved, max_input = self._resolve_model_info(model)
            if max_input is None:
                max_input = 200_000  # conservative default
            # 5 % headroom for tokeniser drift
            safe_limit = int(max_input * 0.95)

            # 1) Let litellm drop whole messages that exceed the budget.
            request_data["messages"] = trim_messages(
                messages=request_data["messages"],
                model=resolved,
                max_tokens=safe_limit,
                trim_ratio=1.0,  # trim as close to the limit as possible
            )

            # 2) If still over (e.g. a single huge message that can't be
            #    dropped), truncate the *content* of the longest message.
            tok_count = token_counter(
                model=resolved, messages=request_data["messages"],
            )
            if tok_count > safe_limit:
                logger.warning(
                    "After trim_messages still %d tokens (limit %d); "
                    "truncating longest message content",
                    tok_count, safe_limit,
                )
                self._truncate_longest_message(
                    request_data["messages"], resolved, safe_limit,
                )
        except Exception:
            logger.warning(
                "Message trimming failed for model=%s, proceeding untrimmed",
                request_data.get("model"),
                exc_info=True,
            )

        return request_data

    # ------------------------------------------------------------------

    @staticmethod
    def _truncate_longest_message(
        messages: list[dict], resolved_model: str, safe_limit: int,
    ) -> None:
        """Truncate the content of the longest message in-place until the
        total token count is within *safe_limit*.

        Keeps the **tail** (most recent part) of the content, which is
        more relevant for agentic workloads.
        """
        from litellm import token_counter

        # Find the message with the longest content.
        longest_idx = max(
            range(len(messages)),
            key=lambda i: len(messages[i].get("content", "") or ""),
        )
        msg = messages[longest_idx]
        content = msg.get("content", "") or ""
        if not content:
            return

        # Binary-search for a content length (from the tail) that brings
        # us under budget.
        lo, hi = 0, len(content)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            msg["content"] = content[-mid:]
            if token_counter(model=resolved_model, messages=messages) <= safe_limit:
                lo = mid
            else:
                hi = mid - 1
        msg["content"] = content[-lo:] if lo > 0 else ""

    def _trim_context(self, request_data: dict) -> None:
        """Trim messages to fit within ``config.max_context_tokens``.

        No-op when ``max_context_tokens`` is 0 (disabled).  When enabled,
        applies a two-stage approach:

        1. ``litellm.trim_messages`` drops earlier messages to fit the
           budget (keeps the most recent conversation turns).
        2. If a single message is still too large, truncate the longest
           message's content from the front, keeping the tail.
        """
        max_tokens = self.config.max_context_tokens
        if max_tokens <= 0:
            return

        from litellm import token_counter
        from litellm.utils import trim_messages

        try:
            model = request_data.get("model", "")
            resolved, _ = self._resolve_model_info(model)

            # 5% headroom for tokeniser drift
            safe_limit = int(max_tokens * 0.95)

            # Stage 1: drop earlier whole messages.
            request_data["messages"] = trim_messages(
                messages=request_data["messages"],
                model=resolved,
                max_tokens=safe_limit,
                trim_ratio=1.0,
            )

            # Stage 2: truncate longest message content if still over.
            tok_count = token_counter(
                model=resolved, messages=request_data["messages"],
            )
            if tok_count > safe_limit:
                logger.warning(
                    "After trim_messages still %d tokens (limit %d); "
                    "truncating longest message content",
                    tok_count, safe_limit,
                )
                self._truncate_longest_message(
                    request_data["messages"], resolved, safe_limit,
                )
        except Exception:
            logger.warning(
                "Context trimming failed for model=%s, proceeding untrimmed",
                request_data.get("model"),
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Strategy interface (process methods)
    # ------------------------------------------------------------------

    def _store_routing_metadata(
        self,
        ctx: "ProxyContext",
        routed_model: str,
        classifier_score: float | None,
        threshold_override: float | None,
        overhead_ms: float,
    ) -> None:
        """Store routing decision metadata in the proxy context."""
        ctx.metadata["_routing"] = {
            "routed_model": routed_model,
            "tier": "strong" if self._is_strong(routed_model) else "weak",
            "classifier_score": round(classifier_score, 4) if classifier_score is not None else None,
            "threshold": threshold_override if threshold_override is not None else self.config.threshold,
            "overhead_ms": round(overhead_ms, 2),
            "router_type": self.config.router_type,
            "strong_model": self.config.strong_model,
            "weak_model": self.config.weak_model,
        }
        ctx.metadata["_proxy_actual_model"] = routed_model

    def process(self, ctx: "ProxyContext", data: Any) -> Any:
        """
        Route and complete the request using RouteLLM (sync).

        Args:
            ctx: The shared proxy context.
            data: Request parameters dict in OpenAI chat completion format.

        Returns:
            The completion response from the routed model.
        """
        t0 = time.perf_counter()
        request_data = self._strip_proxy_keys(dict(data))
        threshold_override = self._pop_threshold_override(request_data)
        routed_model, classifier_score = self._route_model(
            request_data.get("messages", []), threshold_override,
        )
        request_data["model"] = routed_model
        self._sanitize_params(request_data)
        self._apply_reasoning_effort_policy(request_data)
        self._trim_context(request_data)
        self._ensure_max_tokens(request_data)
        if self.config.no_cache_for_benchmark:
            self._inject_no_cache(request_data)

        routing_overhead_ms = (time.perf_counter() - t0) * 1000
        self._record_overhead(routing_overhead_ms)
        self._store_routing_metadata(ctx, routed_model, classifier_score, threshold_override, routing_overhead_ms)
        if self._stats_enabled:
            self._record_routing_decision(routed_model)
        response = self._call_backend_sync(routed_model, request_data)
        if self._stats_enabled:
            self._record_routing_usage(routed_model, response)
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
        t0 = time.perf_counter()
        request_data = self._strip_proxy_keys(dict(data))
        threshold_override = self._pop_threshold_override(request_data)
        routed_model, classifier_score = self._route_model(
            request_data.get("messages", []), threshold_override,
        )
        request_data["model"] = routed_model
        self._sanitize_params(request_data)
        self._apply_reasoning_effort_policy(request_data)
        self._trim_context(request_data)
        self._ensure_max_tokens(request_data)
        if self.config.no_cache_for_benchmark:
            self._inject_no_cache(request_data)

        routing_overhead_ms = (time.perf_counter() - t0) * 1000
        self._record_overhead(routing_overhead_ms)
        self._store_routing_metadata(ctx, routed_model, classifier_score, threshold_override, routing_overhead_ms)
        if self._stats_enabled:
            self._record_routing_decision(routed_model)
        response = await self._call_backend_async(routed_model, request_data)
        if self._stats_enabled:
            self._record_routing_usage(routed_model, response)
        return response

    async def aprocess_responses(self, ctx: "ProxyContext", data: Any) -> Any:
        """Route and complete a Responses API request using RouteLLM (async).

        Mirrors ``aprocess`` but uses ``litellm.aresponses()`` for
        native Responses API handling.  LiteLLM takes care of all
        format translation, streaming events, and provider bridging.
        """
        from litellm import aresponses

        t0 = time.perf_counter()
        request_data = self._strip_proxy_keys(dict(data))
        threshold_override = self._pop_threshold_override(request_data)
        input_data = request_data.get("input", "")
        routed_model, classifier_score = self._route_model_for_responses(
            input_data, threshold_override,
        )
        request_data["model"] = routed_model
        self._sanitize_params(request_data)
        self._apply_reasoning_effort_policy(request_data)
        self._trim_context(request_data)
        if self.config.no_cache_for_benchmark:
            self._inject_no_cache(request_data)

        if "max_output_tokens" not in request_data:
            default = self.config.default_max_tokens
            if default:
                request_data["max_output_tokens"] = default
                logger.info(
                    "Applied default max_output_tokens=%d (client did not specify)",
                    default,
                )

        routing_overhead_ms = (time.perf_counter() - t0) * 1000
        self._record_overhead(routing_overhead_ms)
        self._store_routing_metadata(ctx, routed_model, classifier_score, threshold_override, routing_overhead_ms)
        if self._stats_enabled:
            self._record_routing_decision(routed_model)
        response = await aresponses(
            **self._build_litellm_extra(routed_model),
            **request_data,
        )
        # Token usage recording for non-streaming responses.
        if self._stats_enabled and hasattr(response, "usage"):
            self._record_routing_usage(routed_model, response)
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
            snapshot = self._routing_stats.to_dict()
            snapshot["routing_overhead"] = self._routing_overhead.to_dict()
            return snapshot

    def reset_routing_stats(self) -> None:
        """Reset all accumulated routing statistics to zero.

        No-op when ``config.enable_stats`` is ``False``.
        """
        if not self._stats_enabled:
            return
        with self._stats_lock:
            self._routing_stats = RoutingStats()
            self._routing_overhead = RoutingOverheadStats()
        logger.info("Routing statistics reset")
