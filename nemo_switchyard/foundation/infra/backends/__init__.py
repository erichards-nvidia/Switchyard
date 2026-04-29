"""Concrete :class:`LLMBackend` implementations + colocated backend config.

Each file defines one ``LLMBackend`` (or a backend-scoped config dataclass —
``LLMBackendTuning``). Re-exports live here for ergonomic imports like
``from nemo_switchyard.foundation.infra.backends import OpenAILLMBackend``.
"""

from nemo_switchyard.foundation.infra.backends.anthropic_native_llm_backend import (
    AnthropicNativeLLMBackend,
)
from nemo_switchyard.foundation.infra.backends.backend_format_resolver import (
    BackendFormatResolution,
    BackendFormatResolver,
)
from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import (
    LLMBackendTuning,
    ReasoningEffort,
)
from nemo_switchyard.foundation.infra.backends.openai_llm_backend import (
    OpenAILLMBackend,
)
from nemo_switchyard.foundation.infra.backends.stats_llm_backend import (
    STATS_BACKEND_LATENCY_MS_KEY,
    StatsLLMBackend,
)

__all__ = [
    "STATS_BACKEND_LATENCY_MS_KEY",
    "AnthropicNativeLLMBackend",
    "BackendFormatResolution",
    "BackendFormatResolver",
    "LLMBackendTuning",
    "OpenAILLMBackend",
    "ReasoningEffort",
    "StatsLLMBackend",
]
