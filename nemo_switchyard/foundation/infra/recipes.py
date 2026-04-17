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

from nemo_switchyard.foundation.infra.default_response_translator import (
    DefaultResponseTranslator,
)
from nemo_switchyard.foundation.infra.openai_llm_backend import OpenAILLMBackend
from nemo_switchyard.foundation.infra.switchyard_v2 import SwitchyardV2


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
