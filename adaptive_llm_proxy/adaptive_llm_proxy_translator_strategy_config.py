"""Translator strategy configuration."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class AdaptiveLLMProxyTranslatorStrategyConfig:
    """
    Configuration for translator strategies (Anthropic↔OpenAI).

    Attributes:
        preserve_extra_fields: Whether to preserve unknown fields in translation.
        default_max_tokens: Default max_tokens when converting to Anthropic (required).
        strict_tool_ids: Enforce tool_call_id matching strictly.
    """

    preserve_extra_fields: bool = True
    default_max_tokens: int = 4096
    strict_tool_ids: bool = False
