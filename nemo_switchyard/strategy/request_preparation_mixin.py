"""Shared request preparation helpers for routing strategies.

Both :class:`NemoSwitchyardRouteLLMStrategy` and
:class:`NemoSwitchyardPluginRouterStrategy` need the same set of
request-munging utilities (proxy-key stripping, parameter sanitisation,
context trimming, prompt extraction, etc.).  This mixin provides them
in one place.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class RequestPreparationMixin:
    """Mixin providing common request preparation helpers for routing strategies."""

    # Content-block types that count as extractable text across
    # Chat Completions, Responses API, and Anthropic formats.
    _TEXT_BLOCK_TYPES = {"text", "input_text", "output_text"}

    # ------------------------------------------------------------------
    # Proxy-key / parameter helpers
    # ------------------------------------------------------------------

    @staticmethod
    def strip_proxy_keys(data: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of *data* without keys starting with ``_proxy_``.

        The OpenAI endpoint may inject keys like ``_proxy_session_id``
        that downstream backends would reject as unknown kwargs.
        """
        return {k: v for k, v in data.items() if not k.startswith("_proxy_")}

    @staticmethod
    def sanitize_params(data: dict[str, Any]) -> dict[str, Any]:
        """Remove conflicting params that certain providers reject.

        AWS Bedrock does not allow ``temperature`` and ``top_p`` in the
        same request.  When both are present, keep ``temperature`` and
        drop ``top_p``.

        Returns a new dict; the original is never mutated.
        """
        if "temperature" in data and "top_p" in data:
            data = {k: v for k, v in data.items() if k != "top_p"}
        return data

    @staticmethod
    def inject_no_cache(request_data: dict[str, Any]) -> None:
        """Inject ``cache={no-cache: true}`` to disable provider caching."""
        extra = request_data.get("extra_body") or {}
        extra["cache"] = {"no-cache": True}
        request_data["extra_body"] = extra

    @staticmethod
    def ensure_max_tokens(
        request_data: dict[str, Any], default: int | None,
    ) -> None:
        """Set a fallback ``max_tokens`` when the client omits it."""
        if "max_tokens" not in request_data and "max_completion_tokens" not in request_data:
            if default:
                request_data["max_tokens"] = default
                logger.info("Applied default max_tokens=%d", default)

    # ------------------------------------------------------------------
    # Context-window trimming
    # ------------------------------------------------------------------

    @staticmethod
    def trim_context(request_data: dict[str, Any], max_tokens: int) -> None:
        """Trim messages to fit within *max_tokens* (with 5% safety margin).

        Uses LiteLLM's ``trim_messages`` to drop earlier messages first.
        No-op when *max_tokens* is <= 0.
        """
        if max_tokens <= 0:
            return

        from litellm import token_counter
        from litellm.utils import trim_messages

        try:
            model = request_data.get("model", "")
            safe_limit = int(max_tokens * 0.95)

            request_data["messages"] = trim_messages(
                messages=request_data["messages"],
                model=model,
                max_tokens=safe_limit,
                trim_ratio=1.0,
            )

            tok_count = token_counter(
                model=model, messages=request_data["messages"],
            )
            if tok_count > safe_limit:
                logger.warning(
                    "After trim_messages still %d tokens (limit %d)",
                    tok_count, safe_limit,
                )
        except Exception:
            logger.warning(
                "Context trimming failed for model=%s, proceeding untrimmed",
                request_data.get("model"),
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Prompt extraction (for routing classifiers)
    # ------------------------------------------------------------------

    @classmethod
    def content_to_text(cls, content: Any) -> str | None:
        """Collapse a ``content`` field to plain text.

        Handles string content and list-of-content-blocks (covering
        Chat Completions ``text`` blocks, Responses API ``input_text``
        / ``output_text``, and Anthropic formats).

        Returns ``None`` when no text can be extracted.
        """
        if isinstance(content, str):
            return content if content.strip() else None

        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") in cls._TEXT_BLOCK_TYPES:
                    text = block.get("text", "")
                    if text:
                        parts.append(text)
            return "\n".join(parts) if parts else None

        return None

    @classmethod
    def extract_user_prompt(cls, messages: list[dict[str, Any]]) -> str | None:
        """Extract the last user message content for routing classification.

        Walks the message list in reverse and returns the text content
        of the first ``role: "user"`` message found.  Returns ``None``
        when no suitable user message exists.
        """
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            text = cls.content_to_text(msg.get("content"))
            if text is not None:
                return text
        return None

    @classmethod
    def extract_user_prompt_from_input(
        cls, input_data: str | list[dict[str, Any]],
    ) -> str | None:
        """Extract user prompt from a Responses API ``input`` field.

        Handles both the string shorthand and the list-of-items format
        used by the Responses API.
        """
        if isinstance(input_data, str):
            return input_data if input_data.strip() else None
        if isinstance(input_data, list):
            for item in reversed(input_data):
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "message" and item.get("role") == "user":
                    text = cls.content_to_text(item.get("content"))
                    if text is not None:
                        return text
        return None
