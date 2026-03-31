"""vLLM Semantic Router plugin for NemoSwitchyard.

Routes requests through a running vLLM Semantic Router instance,
which classifies queries using local BERT models and returns routing
decisions based on signals (keywords, embeddings, domain, complexity)
and priority-based decision rules.

The plugin calls the vLLM-SR Classification API to get the routing
decision, then returns the selected model for the wrapping strategy
to call via LiteLLM.

Prerequisites:
    - A running vLLM Semantic Router instance (``vllm-sr serve``)
    - The Classification API accessible at the configured URL

Example::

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
            classification_url="http://localhost:8081/api/v1/classify/intent",
            default_model="nvidia/openai/gpt-oss-120b",
        )
    )

    strategy = NemoSwitchyardPluginRouterStrategy(
        config=PluginRouterStrategyConfig(
            default_model="nvidia/openai/gpt-oss-120b",
            api_base="https://inference-api.nvidia.com/v1",
        ),
        router=router,
    )
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from nemo_switchyard.core.router_plugin import NemoSwitchyardRouterPlugin, RoutingDecision

logger = logging.getLogger(__name__)


@dataclass
class VLLMSemanticRouterConfig:
    """Configuration for the vLLM Semantic Router plugin.

    Attributes:
        classification_url: URL of the vLLM-SR Classification API
            endpoint (e.g. ``http://localhost:8081/v1/classify``).
        default_model: Fallback model when classification fails or
            returns no match.
        timeout: HTTP timeout in seconds for classification requests.
        model_mapping: Optional mapping from vLLM-SR decision/model
            names to LiteLLM model names.  Use this when the model
            names in your vLLM-SR config don't match what LiteLLM
            expects.  Example: ``{"openai/gpt-oss-120b": "nvidia/openai/gpt-oss-120b"}``
    """

    classification_url: str = "http://localhost:8081/api/v1/classify/intent"
    default_model: str = "gpt-4o"
    timeout: float = 10.0
    model_mapping: dict[str, str] = field(default_factory=dict)
    max_classification_chars: int = 0
    """Maximum characters to send to the classification endpoint.

    When set to a positive value, truncates the prompt from the right
    (same direction as the tokenizer) to this many characters.
    The mmBERT-32K model handles up to 32K tokens natively, so
    truncation is disabled by default.  Set to 0 to disable.
    """
    confidence_threshold: float = 0.0
    """Minimum classifier confidence to trust the routing decision.

    When the classifier's confidence falls below this threshold, the
    request is escalated to ``strong_model`` instead.  Lower confidence
    implies a harder or more ambiguous task.  Set to 0.0 to disable
    confidence-based escalation.
    """
    strong_model: str = ""
    """Model to escalate to when confidence is below threshold.

    Must be a mapped model name (after model_mapping).  If empty,
    falls back to ``default_model``.
    """


class VLLMSemanticRouterPlugin(NemoSwitchyardRouterPlugin):
    """Router plugin that delegates to a vLLM Semantic Router instance.

    Calls the vLLM-SR Classification API with the user prompt and
    uses the returned decision (matched model, signals, decision name)
    to build a :class:`RoutingDecision`.
    """

    def __init__(self, config: VLLMSemanticRouterConfig) -> None:
        self.config = config
        self._client: Optional[httpx.Client] = None
        self._async_client: Optional[httpx.AsyncClient] = None
        self._classify_count = 0
        self._classify_errors = 0
        self._total_latency_ms = 0.0

    @property
    def name(self) -> str:
        return "vllm-semantic-router"

    def initialize(self) -> None:
        self._client = httpx.Client(timeout=self.config.timeout)
        self._async_client = httpx.AsyncClient(timeout=self.config.timeout)
        logger.info(
            "vLLM Semantic Router plugin initialized: url=%s, default_model=%s",
            self.config.classification_url,
            self.config.default_model,
        )

    def _map_model(self, model: str) -> str:
        """Apply model name mapping if configured."""
        return self.config.model_mapping.get(model, model)

    def _truncate_for_classification(self, text: str) -> str:
        """Keep only the tail of the prompt to fit BERT's token window.

        Agent frameworks prepend large system instructions; the actual
        task usually appears at the end.  Truncating to the tail gives
        the classifier the most relevant text and keeps inference fast.
        """
        limit = self.config.max_classification_chars
        if limit <= 0 or len(text) <= limit:
            return text
        truncated = text[-limit:]
        logger.debug(
            "Truncated classification input from %d to %d chars (tail)",
            len(text), limit,
        )
        return truncated

    def _parse_classification_response(
        self, data: dict[str, Any],
    ) -> RoutingDecision:
        """Extract routing decision from vLLM-SR classification response.

        The vLLM-SR ``/api/v1/classify/intent`` response has the shape::

            {
                "classification": {"category": "math_route", "confidence": 1.0, ...},
                "recommended_model": "nvidia/openai/gpt-oss-120b",
                "routing_decision": "math_route",
                "matched_signals": {"keywords": [...], "domains": [...]},
                "decision_result": {"decision_name": "...", "confidence": ..., ...}
            }
        """
        model = (
            data.get("recommended_model")
            or data.get("model")
            or self.config.default_model
        )
        model = self._map_model(model)

        classification = data.get("classification", {})
        decision_result = data.get("decision_result", {})

        metadata: dict[str, Any] = {}
        if data.get("routing_decision"):
            metadata["decision"] = data["routing_decision"]
        if data.get("matched_signals"):
            metadata["signals"] = data["matched_signals"]
        if classification.get("category"):
            metadata["category"] = classification["category"]
        if decision_result.get("confidence") is not None:
            metadata["confidence"] = decision_result["confidence"]
        elif classification.get("confidence") is not None:
            metadata["confidence"] = classification["confidence"]
        if decision_result.get("matched_rules"):
            metadata["matched_rules"] = decision_result["matched_rules"]

        confidence = metadata.get("confidence")
        threshold = self.config.confidence_threshold
        if threshold > 0 and confidence is not None and confidence < threshold:
            strong = self._map_model(
                self.config.strong_model or self.config.default_model
            )
            metadata["escalation_reason"] = "low_confidence"
            metadata["original_model"] = model
            metadata["threshold"] = threshold
            logger.info(
                "Confidence %.4f < threshold %.4f — escalating to %s (was %s)",
                confidence, threshold, strong, model,
            )
            model = strong

        return RoutingDecision(model=model, metadata=metadata)

    def route(
        self,
        prompt: Optional[str],
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RoutingDecision:
        if prompt is None:
            return RoutingDecision(
                model=self.config.default_model,
                metadata={"reason": "no_prompt"},
            )

        prompt = self._truncate_for_classification(prompt)

        start = time.monotonic()
        try:
            response = self._client.post(  # type: ignore[union-attr]
                self.config.classification_url,
                json={"text": prompt},
            )
            response.raise_for_status()
            result = response.json()

            latency_ms = (time.monotonic() - start) * 1000
            self._classify_count += 1
            self._total_latency_ms += latency_ms

            logger.info(
                "vLLM-SR classification: %.1fms | response=%s",
                latency_ms,
                result,
            )
            return self._parse_classification_response(result)

        except Exception as exc:
            self._classify_errors += 1
            logger.warning(
                "vLLM-SR classification failed, using default model: %s",
                exc,
            )
            return RoutingDecision(
                model=self.config.default_model,
                metadata={"reason": "classification_error", "error": str(exc)},
            )

    async def aroute(
        self,
        prompt: Optional[str],
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> RoutingDecision:
        if prompt is None:
            return RoutingDecision(
                model=self.config.default_model,
                metadata={"reason": "no_prompt"},
            )

        prompt = self._truncate_for_classification(prompt)

        start = time.monotonic()
        try:
            response = await self._async_client.post(  # type: ignore[union-attr]
                self.config.classification_url,
                json={"text": prompt},
            )
            response.raise_for_status()
            result = response.json()

            latency_ms = (time.monotonic() - start) * 1000
            self._classify_count += 1
            self._total_latency_ms += latency_ms

            logger.info(
                "vLLM-SR classification: %.1fms | response=%s",
                latency_ms,
                result,
            )
            return self._parse_classification_response(result)

        except Exception as exc:
            self._classify_errors += 1
            logger.warning(
                "vLLM-SR classification failed, using default model: %s",
                exc,
            )
            return RoutingDecision(
                model=self.config.default_model,
                metadata={"reason": "classification_error", "error": str(exc)},
            )

    def get_stats(self) -> dict[str, Any]:
        avg_latency = (
            self._total_latency_ms / self._classify_count
            if self._classify_count > 0
            else 0.0
        )
        return {
            "classification_url": self.config.classification_url,
            "classify_count": self._classify_count,
            "classify_errors": self._classify_errors,
            "avg_latency_ms": round(avg_latency, 2),
        }

    def reset_stats(self) -> None:
        self._classify_count = 0
        self._classify_errors = 0
        self._total_latency_ms = 0.0

    def shutdown(self) -> None:
        if self._client:
            self._client.close()
        if self._async_client:
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self._async_client.aclose())
                else:
                    loop.run_until_complete(self._async_client.aclose())
            except Exception:
                pass
