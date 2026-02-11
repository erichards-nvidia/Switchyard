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
        router_type: Router name to load (e.g., "mf", "bert", "sw_ranking", "causal_llm").
        strong_model: The strong/expensive model for complex queries.
        weak_model: The weak/cheap model for simple queries.
        threshold: Routing threshold (0.0–1.0). Higher values route more traffic
            to the weak model.
        api_base: Custom API base URL for the LLM backend (passed through to litellm).
        api_key: API key for the backend (passed through to litellm).
            If None, litellm resolves the key from environment variables.
        progress_bar: Show a progress bar while loading routers.
    """

    router_type: str = "mf"
    strong_model: str = "gpt-4"
    weak_model: str = "gpt-3.5-turbo"
    threshold: float = 0.5
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    progress_bar: bool = False
