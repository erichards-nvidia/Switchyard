"""RouteLLM strategy for intelligent model routing."""

import logging
from typing import TYPE_CHECKING, Any

from nemo_switchyard.strategy.nemo_switchyard_strategy import NemoSwitchyardStrategy
from nemo_switchyard.nemo_switchyard_routellm_strategy_config import NemoSwitchyardRouteLLMStrategyConfig

if TYPE_CHECKING:
    from nemo_switchyard.proxy_context import ProxyContext

logger = logging.getLogger(__name__)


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

    Example::

        config = NemoSwitchyardRouteLLMStrategyConfig(
            router_type="bert",
            strong_model="gpt-4",
            weak_model="gpt-3.5-turbo",
            threshold=0.3,
        )
        strategy = NemoSwitchyardRouteLLMStrategy(config)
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

        logger.info(
            "RouteLLM strategy initialized: router=%s, strong=%s, weak=%s, threshold=%s",
            config.router_type,
            config.strong_model,
            config.weak_model,
            config.threshold,
        )

    @staticmethod
    def _extract_user_prompt(messages: list[dict]) -> str | None:
        """Extract the last user message content for routing classification.

        RouteLLM routers are trained on **user query complexity** to
        decide strong-vs-weak model.  In multi-turn conversations with
        tool calls, the last message may be an assistant tool-call or a
        tool result — neither is meaningful for routing.

        We look for the last ``role: "user"`` message with string
        content, which represents the actual user query the router was
        designed to classify.  Returns ``None`` when no suitable user
        message is found (e.g. a conversation consisting entirely of
        tool-call rounds).
        """
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content
        return None

    def _route_model(self, messages: list[dict]) -> str:
        """Determine the routed model for the given messages.

        If a user prompt is available, the RouteLLM classifier decides
        between strong and weak models.  Otherwise (e.g. tool-result
        follow-ups with no user message) we default to the strong model
        because tool-calling conversations are typically complex.
        """
        prompt = self._extract_user_prompt(messages)
        if prompt is None:
            return self.config.strong_model
        return self.controller.route(
            prompt, self.config.router_type, self.config.threshold
        )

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
        request_data["model"] = self._route_model(
            request_data.get("messages", [])
        )
        return completion(
            api_base=self.controller.api_base,
            api_key=self.controller.api_key,
            **request_data,
        )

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
        request_data["model"] = self._route_model(
            request_data.get("messages", [])
        )
        return await acompletion(
            api_base=self.controller.api_base,
            api_key=self.controller.api_key,
            **request_data,
        )
