# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :func:`switchyard.lib.session_key.session_key_from_body`."""

from switchyard.lib.session_key import session_key_from_body


class TestSessionKey:
    def test_same_prefix_stable_across_turns(self):
        """Appending assistant/user turns must not change the key."""
        turn1 = {"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Do task X"},
        ]}
        turn2 = {"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Do task X"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next step"},
        ]}
        assert session_key_from_body(turn1) == session_key_from_body(turn2)

    def test_different_first_user_message_differs(self):
        a = {"messages": [{"role": "user", "content": "task A"}]}
        b = {"messages": [{"role": "user", "content": "task B"}]}
        assert session_key_from_body(a) != session_key_from_body(b)

    def test_different_system_prompt_differs(self):
        a = {"messages": [
            {"role": "system", "content": "S1"},
            {"role": "user", "content": "q"},
        ]}
        b = {"messages": [
            {"role": "system", "content": "S2"},
            {"role": "user", "content": "q"},
        ]}
        assert session_key_from_body(a) != session_key_from_body(b)

    def test_anthropic_top_level_system_included(self):
        """Anthropic carries the system prompt at the top level, not in messages."""
        a = {"system": "S1", "messages": [{"role": "user", "content": "q"}]}
        b = {"system": "S2", "messages": [{"role": "user", "content": "q"}]}
        assert session_key_from_body(a) != session_key_from_body(b)

    def test_block_list_content_flattened(self):
        """A list of content blocks hashes the same as the equivalent string."""
        blocks = {"messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ]}
        plain = {"messages": [{"role": "user", "content": "hello"}]}
        assert session_key_from_body(blocks) == session_key_from_body(plain)

    def test_only_first_user_message_anchors(self):
        """A later user message must not move the key (only the first anchors)."""
        a = {"messages": [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "x"},
        ]}
        b = {"messages": [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "y"},
        ]}
        assert session_key_from_body(a) == session_key_from_body(b)

    def test_returns_stable_hex_digest(self):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        key = session_key_from_body(body)
        assert len(key) == 64 and all(c in "0123456789abcdef" for c in key)
        assert session_key_from_body(body) == key

    def test_messages_without_user_falls_through_to_input(self):
        """A messages list with no user must not stop the scan — the user in
        `input` still anchors the key (regression for the premature break)."""
        a = {
            "messages": [{"role": "system", "content": "S"}],
            "input": [{"role": "user", "content": "alpha"}],
        }
        b = {
            "messages": [{"role": "system", "content": "S"}],
            "input": [{"role": "user", "content": "beta"}],
        }
        # If the scan stopped after `messages`, both would hash only "S" and
        # collide; falling through to `input` keeps the user anchor distinct.
        assert session_key_from_body(a) != session_key_from_body(b)
