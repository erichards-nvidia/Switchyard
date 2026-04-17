"""Shared SSE serialization helpers for V2 HTTP endpoints.

Pure async generators that turn typed response streams into the raw
``data: {...}\\n\\n`` frames FastAPI's ``StreamingResponse`` expects.

These live here (not inside any one endpoint) so future V2 endpoints —
Anthropic and Responses, once cross-format streaming translation is
wired in ``ChatResponseTranslationEngine`` — can reuse the same error
quarantine + ``[DONE]`` terminator pattern.

Error contract mirrors V1 (:mod:`nemo_switchyard.server.endpoints.openai_endpoint`):

- The endpoint awaits ``switchyard.call()`` *before* handing the stream
  to ``StreamingResponse``, so upstream auth / connection / rate-limit
  failures raise exceptions that the global handler turns into proper
  HTTP error responses.
- Only failures during chunk iteration land in ``except`` here.  At
  that point HTTP 200 has already been committed, so the best we can
  do is emit a final SSE ``data: {"error": ...}\\n\\n`` frame.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

log = logging.getLogger(__name__)


async def iter_chat_completion_sse(
    stream: AsyncIterator[Any],
) -> AsyncGenerator[str, None]:
    """Serialize a Chat Completions chunk stream to OpenAI-style SSE frames.

    Accepts any async iterator of objects with ``model_dump()`` (OpenAI
    SDK ``ChatCompletionChunk``) or ``to_dict()``; falls back to
    ``dict(chunk)`` for dict-likes.  This is deliberately duck-typed —
    the same helper serves the backend's raw ``ResponseStream`` and
    any future transformed stream that still yields chunk-like objects.

    Emits ``data: [DONE]\\n\\n`` after successful completion, matching
    the OpenAI streaming contract.

    Args:
        stream: Async iterator of ``ChatCompletionChunk`` (or compatible).

    Yields:
        SSE-framed strings suitable for ``StreamingResponse``.
    """
    try:
        async for chunk in stream:
            if hasattr(chunk, "model_dump"):
                chunk_dict = chunk.model_dump(exclude_none=True)
            elif hasattr(chunk, "to_dict"):
                chunk_dict = chunk.to_dict()
            else:
                chunk_dict = (
                    dict(chunk) if hasattr(chunk, "__iter__") else {"data": str(chunk)}
                )
            yield f"data: {json.dumps(chunk_dict)}\n\n"

        yield "data: [DONE]\n\n"

    except Exception as e:
        log.error("Error during V2 chat completions streaming: %s: %s", type(e).__name__, e)
        error_data = {
            "error": {
                "message": str(e),
                "type": type(e).__name__,
            }
        }
        yield f"data: {json.dumps(error_data)}\n\n"
