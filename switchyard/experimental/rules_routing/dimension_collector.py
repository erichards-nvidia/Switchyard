# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dimension collection :class:`RequestProcessor` for rules-routing.

Extracts the user prompt from a typed :class:`ChatRequest`, runs the
15 dimension scorers from
:mod:`switchyard.experimental.rules_routing.scorers`, and stamps the
results into ``ctx.metadata`` for the downstream classifier +
selector to consume.

Hot path per request:

1. One ``str.lower()`` on the extracted user prompt.
2. 15 scorer calls (cheap arithmetic + ``in`` substring scans + 3
   pre-compiled regex searches).
3. One write to ``ctx.metadata`` with the resulting tuple.

Keyword lists are lowercased **once at construction** so per-request
work is just the prompt's lowercase plus ``len(keywords) × O(text)``
substring scans. See the GIL-exposure note on SWITCH-369 for the
mitigation ladder once we want to push past ~1k RPS per worker.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from switchyard.experimental.rules_routing.config import (
    DimensionScore,
    ScoringConfig,
)
from switchyard.experimental.rules_routing.scorers import (
    score_agentic_task,
    score_code_presence,
    score_constraint_count,
    score_creative_markers,
    score_domain_specificity,
    score_imperative_verbs,
    score_multi_step_patterns,
    score_negation_complexity,
    score_output_format,
    score_question_complexity,
    score_reasoning_markers,
    score_reference_complexity,
    score_simple_indicators,
    score_technical_terms,
    score_token_count,
)
from switchyard.lib.chat_request.anthropic import AnthropicChatRequest
from switchyard.lib.chat_request.openai_chat import OpenAIChatRequest
from switchyard.lib.chat_request.openai_responses import ResponsesChatRequest
from switchyard.lib.roles import RequestProcessor

if TYPE_CHECKING:
    from switchyard.lib.chat_request.base import ChatRequest
    from switchyard.lib.proxy_context import ProxyContext

log = logging.getLogger(__name__)


# ``ctx.metadata`` keys this processor writes. Downstream consumers
# (classifier, selector, observability) import these constants so the
# string literals only live in one place.
CTX_DIMENSIONS = "dimensions"
"""``ProxyContext.metadata`` key for the tuple of :class:`DimensionScore`."""

CTX_INPUT_TOKEN_ESTIMATE = "dimension_input_token_estimate"
"""``ProxyContext.metadata`` key for the rough input-token estimate.

Stamped alongside ``dimensions`` so the classifier doesn't need to
re-estimate to apply the ``max_tokens_force_complex`` override.
"""

CTX_AGENTIC_SCORE = "dimension_agentic_score"
"""``ProxyContext.metadata`` key for the separate agentic-task score.

``score_agentic_task`` returns both a dimension (fed into the
weighted-sum classifier) and a stand-alone ``[0.0, 1.0]`` value that
the strategy uses to flip between ``auto`` and ``agentic`` tier
configs. The dimension contributes to overall scoring; this scalar is
the explicit profile-switch signal.
"""


# Tokens-per-character heuristic from ClawRouter (``strategy.ts``):
# ``estimatedTokens = ceil(fullText.length / 4)``. Cheap and good
# enough; the perf MR will measure if a real tokenizer is needed.
_CHARS_PER_TOKEN = 4


class DimensionCollector(RequestProcessor):
    """Populate ``ctx.metadata["dimensions"]`` with the scored signals.

    Constructed with a :class:`ScoringConfig`. Pre-lowercases the
    keyword sets so per-request work touches no per-keyword strings —
    only the prompt is lowercased per request.
    """

    def __init__(self, config: ScoringConfig) -> None:
        self._config = config
        # Pre-lowercase every keyword set once at construction.  Tuples
        # (not sets) preserve the ordering ClawRouter relies on for the
        # "first 3 matched keywords" signal string.
        self._code_keywords = _lower_tuple(config.code_keywords)
        self._reasoning_keywords = _lower_tuple(config.reasoning_keywords)
        self._technical_keywords = _lower_tuple(config.technical_keywords)
        self._creative_keywords = _lower_tuple(config.creative_keywords)
        self._simple_keywords = _lower_tuple(config.simple_keywords)
        self._imperative_verbs = _lower_tuple(config.imperative_verbs)
        self._constraint_indicators = _lower_tuple(config.constraint_indicators)
        self._output_format_keywords = _lower_tuple(config.output_format_keywords)
        self._reference_keywords = _lower_tuple(config.reference_keywords)
        self._negation_keywords = _lower_tuple(config.negation_keywords)
        self._domain_specific_keywords = _lower_tuple(config.domain_specific_keywords)
        self._agentic_task_keywords = _lower_tuple(config.agentic_task_keywords)

    async def process(
        self,
        ctx: ProxyContext,
        request: ChatRequest,
    ) -> ChatRequest:
        user_text = _extract_user_prompt(request) or ""
        lower_text = user_text.lower()
        estimated_tokens = _estimate_tokens(user_text)

        agentic_dim, agentic_score = score_agentic_task(
            lower_text, self._agentic_task_keywords,
        )

        dimensions: tuple[DimensionScore, ...] = (
            score_token_count(
                estimated_tokens,
                short=self._config.token_count_short,
                long=self._config.token_count_long,
            ),
            score_code_presence(lower_text, self._code_keywords),
            score_reasoning_markers(lower_text, self._reasoning_keywords),
            score_technical_terms(lower_text, self._technical_keywords),
            score_creative_markers(lower_text, self._creative_keywords),
            score_simple_indicators(lower_text, self._simple_keywords),
            score_multi_step_patterns(lower_text),
            score_question_complexity(user_text),
            score_imperative_verbs(lower_text, self._imperative_verbs),
            score_constraint_count(lower_text, self._constraint_indicators),
            score_output_format(lower_text, self._output_format_keywords),
            score_reference_complexity(lower_text, self._reference_keywords),
            score_negation_complexity(lower_text, self._negation_keywords),
            score_domain_specificity(lower_text, self._domain_specific_keywords),
            agentic_dim,
        )

        ctx.metadata[CTX_DIMENSIONS] = dimensions
        ctx.metadata[CTX_INPUT_TOKEN_ESTIMATE] = estimated_tokens
        ctx.metadata[CTX_AGENTIC_SCORE] = agentic_score

        log.debug(
            "DimensionCollector: tokens=%d agentic=%.2f signals=%s",
            estimated_tokens,
            agentic_score,
            [d.signal for d in dimensions if d.signal],
        )
        return request


def _lower_tuple(keywords: Sequence[str]) -> tuple[str, ...]:
    """Lowercase every keyword exactly once at config-load time."""
    return tuple(k.lower() for k in keywords)


def _estimate_tokens(text: str) -> int:
    """Cheap ``ceil(len/4)`` heuristic for input tokens."""
    if not text:
        return 0
    return (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN


def _extract_user_prompt(request: ChatRequest) -> str | None:
    """Return the latest user-turn text from a typed ``ChatRequest``.

    Dispatches on the concrete subclass; mirrors the helper in
    ``routellm_request_processor`` so the lookup logic stays
    consistent across processors that need the same view. Kept private
    here intentionally — the routellm version is also private, and
    promoting it to a shared utility waits on the third caller per
    AGENTS.md (don't refactor before the third use).
    """
    if isinstance(request, OpenAIChatRequest | AnthropicChatRequest):
        return _last_user_text_from_messages(request.body.get("messages", []))  # type: ignore[arg-type]
    if isinstance(request, ResponsesChatRequest):
        raw_input = request.body.get("input")
        if isinstance(raw_input, str):
            return raw_input or None
        if isinstance(raw_input, list):
            return _last_user_text_from_messages(raw_input)
        return None
    return None


def _last_user_text_from_messages(messages: list[Any]) -> str | None:
    """Concatenate text from the last user-role message, or ``None``."""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content or None
        if isinstance(content, list):
            parts = [
                block["text"]
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            ]
            if parts:
                return "\n".join(parts)
    return None
