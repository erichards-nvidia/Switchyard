"""Tests for the Claude Code routing recipe and CLI subcommand."""

from __future__ import annotations

import argparse
import inspect
import os

import pytest

# RouteLLM Controller eagerly creates an OpenAI client at init time.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake-key")

from nemo_switchyard.core.nemo_switchyard import NemoSwitchyard  # noqa: E402
from nemo_switchyard.core.recipes import (  # noqa: E402
    NemoSwitchyardRecipes,
    RecipeName,
)
from nemo_switchyard.strategy.routellm import (  # noqa: E402
    NemoSwitchyardRouteLLMStrategy,
)

# The default `router_type="bert"` triggers a HuggingFace model download at
# construction time.  Tests that don't exercise the router itself pass
# `router_type="random"` to stay offline; tests that assert the default value
# inspect the signature instead of constructing.
_OFFLINE_ROUTER = "random"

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
        proxy = NemoSwitchyardRecipes.claude_code_recipe(router_type=_OFFLINE_ROUTER)
        assert isinstance(proxy, NemoSwitchyard)

    def test_recipe_has_single_routellm_strategy(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(router_type=_OFFLINE_ROUTER)
        assert len(proxy.strategies) == 1
        assert isinstance(proxy.strategies[0], NemoSwitchyardRouteLLMStrategy)

    def test_recipe_signature_default_router_is_bert(self):
        """The factory's own default is 'bert' — inspected via signature so the test
        stays offline (constructing with bert triggers a HuggingFace download)."""
        sig = inspect.signature(NemoSwitchyardRecipes.claude_code_recipe)
        assert sig.parameters["router_type"].default == "bert"

    def test_recipe_signature_default_threshold(self):
        sig = inspect.signature(NemoSwitchyardRecipes.claude_code_recipe)
        assert sig.parameters["threshold"].default == 0.7

    def test_recipe_custom_router_type(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(router_type="random")
        strategy = proxy.strategies[0]
        assert strategy.config.router_type == "random"

    def test_recipe_default_models(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(router_type=_OFFLINE_ROUTER)
        strategy = proxy.strategies[0]
        assert strategy.config.strong_model == "openai/aws/anthropic/bedrock-claude-opus-4-6"
        assert strategy.config.weak_model == "openai/nvidia/nvidia/nemotron-3-super-v3"

    def test_recipe_custom_models(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(
            router_type=_OFFLINE_ROUTER,
            strong_model="my-strong",
            weak_model="my-weak",
        )
        strategy = proxy.strategies[0]
        assert strategy.config.strong_model == "my-strong"
        assert strategy.config.weak_model == "my-weak"

    def test_recipe_custom_threshold(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(
            router_type=_OFFLINE_ROUTER, threshold=0.3,
        )
        strategy = proxy.strategies[0]
        assert strategy.config.threshold == 0.3

    def test_recipe_passes_api_key(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(
            router_type=_OFFLINE_ROUTER, api_key="test-key",
        )
        strategy = proxy.strategies[0]
        assert strategy.config.api_key == "test-key"

    def test_recipe_passes_api_base(self):
        proxy = NemoSwitchyardRecipes.claude_code_recipe(
            router_type=_OFFLINE_ROUTER,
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

    def test_recipe_default_router_type(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code"])
        assert args.router_type == "bert"

    def test_recipe_accepts_router_type_flag(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code", "--router-type", "mf"])
        assert args.router_type == "mf"

    def test_recipe_rejects_unknown_router_type(self, parser: argparse.ArgumentParser):
        with pytest.raises(SystemExit):
            parser.parse_args(["recipe", "claude-code", "--router-type", "bogus"])

    def test_recipe_trace_logging_defaults(self, parser: argparse.ArgumentParser):
        args = parser.parse_args(["recipe", "claude-code"])
        assert args.enable_trace_logging is False
        assert args.trace_log_dir == "./logs/claude_code_traces"
        assert args.trace_processor_type == "pair"

    def test_recipe_accepts_trace_logging_flags(self, parser: argparse.ArgumentParser):
        args = parser.parse_args([
            "recipe", "claude-code",
            "--enable-trace-logging",
            "--trace-log-dir", "/tmp/cc-traces",
            "--trace-processor-type", "message_history",
        ])
        assert args.enable_trace_logging is True
        assert args.trace_log_dir == "/tmp/cc-traces"
        assert args.trace_processor_type == "message_history"

    def test_recipe_rejects_unknown_trace_processor(self, parser: argparse.ArgumentParser):
        with pytest.raises(SystemExit):
            parser.parse_args([
                "recipe", "claude-code", "--trace-processor-type", "xml",
            ])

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
