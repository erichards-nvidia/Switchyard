"""Configuration for the RouteLLM strategy."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class AdaptiveLLMProxyRouteLLMStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyRouteLLMStrategy.

    Attributes:
        router_type: The RouteLLM router type to use (e.g., "mf", "bert", "sw_ranking").
        strong_model: The strong/expensive model to route complex queries to.
        weak_model: The weak/cheap model to route simple queries to.
        threshold: The routing threshold (0.0-1.0). Higher values route more to weak model.
        api_base: Custom API base URL for the LLM backend (e.g., NVIDIA inference API).
        api_key: API key for the backend. If None, uses OPENAI_API_KEY env var.
    """

    router_type: str = "mf"
    strong_model: str = "gpt-4"
    weak_model: str = "gpt-3.5-turbo"
    threshold: float = 0.5
    api_base: Optional[str] = None
    api_key: Optional[str] = None
