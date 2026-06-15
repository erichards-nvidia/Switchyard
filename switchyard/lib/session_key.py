# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable per-conversation key derived from a request body.

A streaming proxy holds no session ID: the client re-sends the full
conversation on every turn. To recognise turns of the *same* conversation we
hash the prefix an agent harness never rewrites — the system prompt plus the
first user message. Both are fixed for a task's lifetime (later turns only
*append*), so every turn of one conversation hashes to the same key while
distinct conversations differ.

Used by session-affinity routing to pin a conversation to one endpoint so its
upstream prompt/KV cache stays warm across turns.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any


def _text_of(content: Any) -> str:
    """Flatten a message ``content`` (str, or list of content blocks) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content) if content is not None else ""


def session_key_from_body(body: Mapping[str, Any]) -> str:
    """Return a stable hex key for the conversation ``body`` belongs to.

    Hashes only the prefix that stays constant across a conversation's turns:
    the system prompt + the first user message. The growing tail
    (assistant/tool turns, later user turns, timestamps) is deliberately
    excluded so the key does not drift mid-conversation.

    Handles both inbound shapes so the key is identical regardless of format:
    Anthropic carries the system prompt at the top level; OpenAI Chat keeps it
    as a ``system`` message inside ``messages``.
    """
    h = hashlib.sha256()
    h.update(_text_of(body.get("system")).encode("utf-8", "ignore"))
    for seq_key in ("messages", "input"):
        seq = body.get(seq_key)
        if not isinstance(seq, list):
            continue
        anchored = False
        for message in seq:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role in ("system", "developer"):
                h.update(_text_of(message.get("content")).encode("utf-8", "ignore"))
            elif role == "user":
                h.update(_text_of(message.get("content")).encode("utf-8", "ignore"))
                anchored = True
                break  # first user message anchors the session
        # Stop only once the user anchor is found; otherwise keep scanning the
        # next sequence key (e.g. a messages list with no user falls through to
        # ``input``) instead of stopping prematurely.
        if anchored:
            break
    return h.hexdigest()
