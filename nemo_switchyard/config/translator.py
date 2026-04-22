"""Translator strategy configuration."""

from dataclasses import dataclass


@dataclass
class NemoSwitchyardTranslatorStrategyConfig:
    """
    Configuration for translator strategies (Anthropic↔OpenAI).

    Attributes:
        preserve_extra_fields: Whether to preserve unknown fields in translation.
        default_max_tokens: Default ``max_tokens`` injected when translating
            to Anthropic and the client omitted the field.  Anthropic
            requires it to be present on every request.  Default 128_000
            — generous on purpose because the proxy's primary workload is
            coding (long diffs, multi-file rewrites) and the backend
            clamps to the model's real output ceiling anyway; a small
            default would silently truncate long outputs.
        strict_tool_ids: Enforce tool_call_id matching strictly.
    """

    preserve_extra_fields: bool = True
    default_max_tokens: int = 128_000
    strict_tool_ids: bool = False
