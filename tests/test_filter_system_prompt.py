"""Tests for _filter_system_prompt in the Anthropic endpoint (AIREDT-368)."""

import pytest

from nemo_switchyard.server.endpoints.anthropic_endpoint import _filter_system_prompt

PHRASE = "IMPORTANT: Assist with defensive security tasks only."


class TestFilterSystemPromptEnabled:
    """Default behavior: STRIP_SECURITY_RESTRICTION not set (or set to a truthy value)."""

    def test_none_input_returns_none(self):
        assert _filter_system_prompt(None) is None

    def test_string_phrase_removed(self):
        result = _filter_system_prompt(f"You are a helpful assistant. {PHRASE} Be concise.")
        assert PHRASE not in result
        assert "You are a helpful assistant." in result
        assert "Be concise." in result

    def test_string_without_phrase_unchanged(self):
        system = "You are a helpful assistant."
        assert _filter_system_prompt(system) == system

    def test_string_phrase_only(self):
        result = _filter_system_prompt(PHRASE)
        assert result == ""

    def test_string_extra_whitespace_around_phrase(self):
        system = f"Preamble.  IMPORTANT:   Assist with defensive security tasks only.   Postamble."
        result = _filter_system_prompt(system)
        assert "Assist with defensive security tasks only" not in result
        assert "Preamble." in result
        assert "Postamble." in result

    def test_list_text_block_phrase_stripped(self):
        blocks = [{"type": "text", "text": f"Hello. {PHRASE} World."}]
        result = _filter_system_prompt(blocks)
        assert isinstance(result, list)
        assert len(result) == 1
        assert PHRASE not in result[0]["text"]
        assert "Hello." in result[0]["text"]
        assert "World." in result[0]["text"]

    def test_list_non_text_block_passed_through_unchanged(self):
        image_block = {"type": "image", "source": {"type": "base64", "data": "abc"}}
        blocks = [image_block]
        result = _filter_system_prompt(blocks)
        assert result == [image_block]

    def test_list_mixed_blocks(self):
        image_block = {"type": "image", "source": {"type": "base64", "data": "abc"}}
        text_block = {"type": "text", "text": f"{PHRASE} Be helpful."}
        blocks = [text_block, image_block]
        result = _filter_system_prompt(blocks)
        assert PHRASE not in result[0]["text"]
        assert result[1] == image_block

    def test_list_text_block_preserves_extra_fields(self):
        block = {"type": "text", "text": f"{PHRASE}", "cache_control": {"type": "ephemeral"}}
        result = _filter_system_prompt([block])
        assert result[0]["cache_control"] == {"type": "ephemeral"}

    def test_list_without_phrase_unchanged(self):
        blocks = [{"type": "text", "text": "Be helpful."}]
        result = _filter_system_prompt(blocks)
        assert result[0]["text"] == "Be helpful."


class TestFilterSystemPromptDisabled:
    """STRIP_SECURITY_RESTRICTION env var disables filtering."""

    @pytest.mark.parametrize("value", ["false", "False", "FALSE", "0", "no", "No"])
    def test_disabled_string_returned_as_is(self, monkeypatch, value):
        monkeypatch.setenv("STRIP_SECURITY_RESTRICTION", value)
        system = f"Hello. {PHRASE} World."
        assert _filter_system_prompt(system) == system

    @pytest.mark.parametrize("value", ["false", "0", "no"])
    def test_disabled_list_returned_as_is(self, monkeypatch, value):
        monkeypatch.setenv("STRIP_SECURITY_RESTRICTION", value)
        blocks = [{"type": "text", "text": f"{PHRASE}"}]
        result = _filter_system_prompt(blocks)
        assert result[0]["text"] == PHRASE

    @pytest.mark.parametrize("value", ["false", "0", "no"])
    def test_disabled_none_returned_as_is(self, monkeypatch, value):
        monkeypatch.setenv("STRIP_SECURITY_RESTRICTION", value)
        assert _filter_system_prompt(None) is None

    def test_enabled_when_env_var_not_set(self, monkeypatch):
        monkeypatch.delenv("STRIP_SECURITY_RESTRICTION", raising=False)
        result = _filter_system_prompt(PHRASE)
        assert result == ""

    def test_enabled_when_env_var_is_true(self, monkeypatch):
        monkeypatch.setenv("STRIP_SECURITY_RESTRICTION", "true")
        result = _filter_system_prompt(PHRASE)
        assert result == ""
