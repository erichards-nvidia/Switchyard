"""Tests for the Claude Code routing recipe and CLI subcommand."""

from __future__ import annotations

import argparse
import os

import pytest

# RouteLLM Controller eagerly creates an OpenAI client at init time.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake-key")

from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard  # noqa: E402
from nemo_switchyard.core.nemo_switchyard_recipes import (  # noqa: E402
    NemoSwitchyardRecipes,
    RecipeName,
)
from nemo_switchyard.strategy.nemo_switchyard_routellm_strategy import (  # noqa: E402
    NemoSwitchyardRouteLLMStrategy,
)

# ------------------------------------------------------------------
# RecipeName enum
# ------------------------------------------------------------------


class TestRecipeName:
    def test_claude_code_in_recipe_names(self):
        assert hasattr(RecipeName, "CLAUDE_CODE")

    def test_recipe_name_value(self):
        assert RecipeName.CLAUDE_CODE.value == "claude_code"

    def test_recipe_name_importable_from_top_level(self):
        from nemo_switchyard import RecipeName as TopLevelRecipeName

        assert TopLevelRecipeName.CLAUDE_CODE is RecipeName.CLAUDE_CODE


# ------------------------------------------------------------------
# claude_code_recipe() factory
# ------------------------------------------------------------------


class TestClaudeCodeRecipe:
    def test_recipe_returns_nemo_switchyard(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe()
        assert isinstance(proxy, NemoSwitchyard)

    def test_recipe_has_single_routellm_strategy(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe()
        assert len(proxy.strategies) == 1
        assert isinstance(proxy.strategies[0], NemoSwitchyardRouteLLMStrategy)

    def test_recipe_uses_random_router(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe()
        strategy = proxy.strategies[0]
        assert strategy.config.router_type == "random"

    def test_recipe_default_threshold(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe()
        strategy = proxy.strategies[0]
        assert strategy.config.threshold == 0.5

    def test_recipe_default_models(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe()
        strategy = proxy.strategies[0]
        assert strategy.config.strong_model == "openai/aws/anthropic/bedrock-claude-opus-4-6"
        assert strategy.config.weak_model == "openai/nvidia/nvidia/nemotron-3-super-v3"

    def test_recipe_custom_models(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(
            strong_model="my-strong",
            weak_model="my-weak",
        )
        strategy = proxy.strategies[0]
        assert strategy.config.strong_model == "my-strong"
        assert strategy.config.weak_model == "my-weak"

    def test_recipe_custom_threshold(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(threshold=0.7)
        strategy = proxy.strategies[0]
        assert strategy.config.threshold == 0.7

    def test_recipe_passes_api_key(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(api_key="test-key")
        strategy = proxy.strategies[0]
        assert strategy.config.api_key == "test-key"

    def test_recipe_passes_api_base(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(
            api_base="https://example.com/v1",
        )
        strategy = proxy.strategies[0]
        assert strategy.config.api_base == "https://example.com/v1"


# ------------------------------------------------------------------
# CLI parser: recipe claude-code
# ------------------------------------------------------------------


class TestRecipeCLI:
    @pytest.fixture
    def parser(self):
        from nemo_switchyard.server.run_server import _build_parser

        return _build_parser()

    def test_recipe_subcommand_exists(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code"])
        assert args.command == "recipe"
        assert args.recipe_name == "claude-code"

    def test_recipe_default_inbound_is_none(self, parser: argparse.ArgumentParser):
        """Inbound defaults to None so the handler can set 'anthropic'."""
        args = parser.parse_args(["recipe", "claude-code"])
        assert args.inbound is None

    def test_recipe_accepts_api_key_flag(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code", "--api-key", "my-key"])
        assert args.api_key == "my-key"

    def test_recipe_accepts_threshold_flag(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code", "--threshold", "0.3"])
        assert args.threshold == 0.3

    def test_recipe_default_strong_model(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code"])
        assert args.strong_model == "openai/aws/anthropic/bedrock-claude-opus-4-6"

    def test_recipe_default_weak_model(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code"])
        assert args.weak_model == "openai/nvidia/nvidia/nemotron-3-super-v3"

    def test_recipe_accepts_inbound_both(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code", "--inbound", "both"])
        assert args.inbound == "both"

    def test_recipe_has_func(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code"])
        assert hasattr(args, "func")
        assert callable(args.func)

    def test_bare_recipe_has_func(self, parser: argparse.ArgumentParser):
        """Bare 'recipe' (no sub-recipe) should still have a func that prints help."""
        args = parser.parse_args(["recipe"])
        assert hasattr(args, "func")
