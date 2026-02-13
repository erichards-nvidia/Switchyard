"""Configuration for the RouteLLM strategy."""

from dataclasses import dataclass
from typing import Optional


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
            to the weak model. For agentic/coding tasks, 0.3 is recommended
            (routes ~70-80% to strong model for quality preservation).
        api_base: Custom API base URL for the LLM backend.
        api_key: API key for the backend.
            If None, the key is resolved from environment variables.
        progress_bar: Show a progress bar while loading routers.
        enable_stats: When True (default), track routing statistics
            (request counts, token usage, strong/weak percentages) and
            expose a ``/v1/routing/stats`` HTTP endpoint.  Set to False
            to disable stats tracking and the endpoint entirely.
    """

    router_type: str = "bert"
    strong_model: str = "gpt-4"
    weak_model: str = "gpt-3.5-turbo"
    threshold: float = 0.3
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    progress_bar: bool = False
    enable_stats: bool = True
