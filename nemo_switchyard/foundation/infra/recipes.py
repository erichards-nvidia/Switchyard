"""Pre-built ``SwitchyardV2`` configurations for common use cases.

V2 counterpart to :class:`nemo_switchyard.core.recipes.NemoSwitchyardRecipes`.
Each static factory method returns a ready-to-use ``SwitchyardV2`` with a
sensible chain preset (request processors + backend + response processors
+ translator), so callers don't have to hand-assemble the four roles for
common setups.

Example::

    from nemo_switchyard import SwitchyardV2Recipes, build_switchyard_v2_app
    import uvicorn

    switchyard = SwitchyardV2Recipes.passthrough_recipe(
        api_key="sk-...",
        base_url="https://api.openai.com/v1",
    )
    uvicorn.run(build_switchyard_v2_app(switchyard), port=4000)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from nemo_switchyard.foundation.infra.default_response_translator import (
    DefaultResponseTranslator,
)
from nemo_switchyard.foundation.infra.openai_llm_backend import OpenAILLMBackend
from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2

if TYPE_CHECKING:
    from nemo_switchyard.foundation.usage_cases.latency_service import (
        LatencyServiceEndpoint,
    )


class SwitchyardV2Recipes:
    """Factory methods returning pre-configured ``SwitchyardV2`` instances.

    Each recipe encapsulates a full V2 chain for a specific use case.
    Power users who need bespoke processor chains should drop to the raw
    ``SwitchyardV2(...)`` constructor; recipes are the shortcut for the
    common paths.

    Example::

        switchyard = SwitchyardV2Recipes.passthrough_recipe(
            api_key="sk-...",
            base_url="https://api.openai.com/v1",
        )
        response = await switchyard.call(request)
    """

    # ------------------------------------------------------------------
    # Passthrough — single OpenAI-compatible backend, default translator
    # ------------------------------------------------------------------

    @staticmethod
    def passthrough_recipe(
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> SwitchyardV2:
        """Direct proxy to an OpenAI-compatible endpoint.

        Chain: ``OpenAILLMBackend`` → ``DefaultResponseTranslator``

        Serves OpenAI Chat Completions, OpenAI Responses, and Anthropic
        Messages inbound formats simultaneously — the backend translates
        non-OpenAI requests to Chat Completions via
        :class:`ChatRequestTranslationEngine`, and the translator converts
        the response back to the client's original format via
        :class:`ChatResponseTranslationEngine`.

        V2 counterpart to V1's ``nemo-switchyard passthrough`` subcommand
        (without the optional RL / trace logging — V2 doesn't yet have
        native logging processors).

        Args:
            api_key: API key for the backend LLM provider.
            base_url: Base URL for the backend LLM API (include ``/v1``).
            timeout: Request timeout in seconds, forwarded to the
                underlying ``OpenAILLMClient``.
        """
        # Local import to keep ``SwitchyardV2Recipes`` lightweight at
        # module load time — ``OpenAILLMClient`` pulls in the OpenAI SDK.
        from nemo_switchyard.core.llm_client import OpenAILLMClient

        client = OpenAILLMClient(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )
        return SwitchyardV2(
            backend=OpenAILLMBackend(client),
            translator=DefaultResponseTranslator(),
        )

    # ------------------------------------------------------------------
    # Latency Service — health-aware routing across many endpoints
    # ------------------------------------------------------------------

    @staticmethod
    def latency_service_recipe(
        *,
        latency_service_url: str,
        endpoints: list[LatencyServiceEndpoint],
        poll_interval_s: float = 10.0,
        poll_timeout_s: float = 5.0,
        max_retries: int = 2,
    ) -> SwitchyardV2:
        """Route across many endpoints by Latency Service health verdicts.

        Chain: ``LatencyServiceLLMBackend`` → ``DefaultResponseTranslator``

        The V2 counterpart to V1's ``latency_service_routing_recipe``.
        Designed for Inference Hub deployments where a central Latency
        Service owns heartbeat probing and statistical profiling; a
        background poller inside the backend caches health verdicts so
        the request hot path never blocks on a network call.

        Like ``passthrough_recipe`` this serves OpenAI Chat Completions,
        OpenAI Responses, and Anthropic Messages inbound formats
        simultaneously — the backend translates non-OpenAI requests to
        Chat Completions via :class:`ChatRequestTranslationEngine`, and
        the translator converts the response back via
        :class:`ChatResponseTranslationEngine`.

        Args:
            latency_service_url: Base URL of the Latency Service
                (e.g. ``"http://latency-service.inference-hub.svc:8080"``).
            endpoints: LLM backends to route across.  Each must have a
                unique ``model`` — it's the routing + health-lookup key.
            poll_interval_s: Health poll interval in seconds.
            poll_timeout_s: Timeout for each health API call.
            max_retries: Max retries on a different endpoint per request.
        """
        # Local import to avoid pulling the usage case (and its
        # ``httpx.Client``) into ``SwitchyardV2Recipes`` at module load
        # time.  Parallels ``passthrough_recipe``'s local ``OpenAILLMClient``
        # import for the same reason.
        from nemo_switchyard.foundation.usage_cases.latency_service import (
            LatencyServiceBackendConfig,
            LatencyServiceLLMBackend,
        )

        config = LatencyServiceBackendConfig(
            latency_service_url=latency_service_url,
            endpoints=endpoints,
            poll_interval_s=poll_interval_s,
            poll_timeout_s=poll_timeout_s,
            max_retries=max_retries,
        )
        return SwitchyardV2(
            backend=LatencyServiceLLMBackend(config),
            translator=DefaultResponseTranslator(),
        )
