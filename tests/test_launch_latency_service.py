# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``switchyard latency-service`` CLI subcommand.

Exercises argparse wiring, env-var fallback precedence, per-endpoint
override parsing, and the recipe handoff.  ``uvicorn.run`` and the
recipe call are mocked — these tests don't start a server.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from switchyard.cli.switchyard_cli import (
    _build_parser,
    _cmd_latency_service,
    _parse_endpoint_spec,
)

# ---------------------------------------------------------------------------
# --endpoint spec parser
# ---------------------------------------------------------------------------


class TestParseEndpointSpec:
    def test_model_only(self):
        assert _parse_endpoint_spec("openai/gpt-5.5") == {"model": "openai/gpt-5.5"}

    def test_model_with_base_url_override(self):
        assert _parse_endpoint_spec(
            "openai/gpt-5.5,base_url=https://x.example/v1"
        ) == {"model": "openai/gpt-5.5", "base_url": "https://x.example/v1"}

    def test_model_with_all_overrides(self):
        parsed = _parse_endpoint_spec(
            "openai/gpt-5.5,base_url=https://x.example/v1,api_key=sk-test,timeout=30"
        )
        assert parsed == {
            "model": "openai/gpt-5.5",
            "base_url": "https://x.example/v1",
            "api_key": "sk-test",
            "timeout": "30",
        }

    def test_strips_whitespace(self):
        assert _parse_endpoint_spec("  openai/gpt-5.5 , api_key = sk-test  ") == {
            "model": "openai/gpt-5.5",
            "api_key": "sk-test",
        }

    def test_empty_model_rejected(self):
        with pytest.raises(SystemExit, match="model id is required"):
            _parse_endpoint_spec(",base_url=https://x")

    def test_unknown_key_rejected(self):
        with pytest.raises(SystemExit, match="unknown key 'provider'"):
            _parse_endpoint_spec("openai/gpt-5.5,provider=azure")

    def test_missing_value_rejected(self):
        with pytest.raises(SystemExit, match="invalid override 'orphan'"):
            _parse_endpoint_spec("openai/gpt-5.5,orphan")


# ---------------------------------------------------------------------------
# _cmd_latency_service — flag / env precedence and recipe handoff
# ---------------------------------------------------------------------------


def _parse(argv: list[str]):
    return _build_parser().parse_args(argv)


class TestCmdLatencyService:
    def test_happy_path_flags(self, monkeypatch):
        monkeypatch.delenv("LATENCY_SERVICE_URL", raising=False)
        monkeypatch.delenv("LATENCY_ENDPOINTS", raising=False)
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("NVIDIA_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

        fake_recipe = MagicMock(return_value=MagicMock(name="switchyard"))
        monkeypatch.setattr(
            "switchyard.cli.switchyard_cli.SwitchyardRecipes.latency_service_recipe",
            fake_recipe,
        )
        monkeypatch.setattr(
            "switchyard.server.switchyard_app.build_switchyard_app",
            lambda sw: MagicMock(name="app"),
        )
        fake_uvicorn = MagicMock()
        monkeypatch.setitem(__import__("sys").modules, "uvicorn", fake_uvicorn)

        args = _parse([
            "latency-service",
            "--latency-url", "https://latency.test",
            "--endpoint", "openai/gpt-5.5",
            "--endpoint", "azure/gpt-5.5",
            "--api-key", "sk-shared",
            "--base-url", "https://upstream.test/v1",
            "--port", "4123",
        ])
        _cmd_latency_service(args)

        kwargs = fake_recipe.call_args.kwargs
        assert kwargs["latency_service_url"] == "https://latency.test"
        assert [e.model for e in kwargs["endpoints"]] == [
            "openai/gpt-5.5", "azure/gpt-5.5",
        ]
        for ep in kwargs["endpoints"]:
            assert ep.api_key == "sk-shared"
            assert ep.base_url == "https://upstream.test/v1"
        assert kwargs["poll_interval_s"] == 10.0
        assert kwargs["max_retries"] == 2

        fake_uvicorn.run.assert_called_once()
        assert fake_uvicorn.run.call_args.kwargs["port"] == 4123

    def test_env_var_fallback(self, monkeypatch):
        """No flags set — values come entirely from env."""
        monkeypatch.setenv("LATENCY_SERVICE_URL", "https://from-env.test")
        monkeypatch.setenv("LATENCY_ENDPOINTS", "openai/gpt-5.5, azure/gpt-5.5")
        monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-from-env")
        monkeypatch.setenv("NVIDIA_BASE_URL", "https://nvidia-from-env.test/v1")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

        fake_recipe = MagicMock(return_value=MagicMock(name="switchyard"))
        monkeypatch.setattr(
            "switchyard.cli.switchyard_cli.SwitchyardRecipes.latency_service_recipe",
            fake_recipe,
        )
        monkeypatch.setattr(
            "switchyard.server.switchyard_app.build_switchyard_app",
            lambda sw: MagicMock(name="app"),
        )
        monkeypatch.setitem(__import__("sys").modules, "uvicorn", MagicMock())

        args = _parse(["latency-service", "--port", "4000"])
        _cmd_latency_service(args)

        kwargs = fake_recipe.call_args.kwargs
        assert kwargs["latency_service_url"] == "https://from-env.test"
        assert [e.model for e in kwargs["endpoints"]] == [
            "openai/gpt-5.5", "azure/gpt-5.5",
        ]
        for ep in kwargs["endpoints"]:
            assert ep.api_key == "nvapi-from-env"
            assert ep.base_url == "https://nvidia-from-env.test/v1"

    def test_flag_overrides_env(self, monkeypatch):
        """When both set, the flag wins."""
        monkeypatch.setenv("LATENCY_SERVICE_URL", "https://from-env.test")
        monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-from-env")

        fake_recipe = MagicMock(return_value=MagicMock(name="switchyard"))
        monkeypatch.setattr(
            "switchyard.cli.switchyard_cli.SwitchyardRecipes.latency_service_recipe",
            fake_recipe,
        )
        monkeypatch.setattr(
            "switchyard.server.switchyard_app.build_switchyard_app",
            lambda sw: MagicMock(name="app"),
        )
        monkeypatch.setitem(__import__("sys").modules, "uvicorn", MagicMock())

        args = _parse([
            "latency-service",
            "--latency-url", "https://from-flag.test",
            "--api-key", "sk-from-flag",
            "--endpoint", "openai/gpt-5.5",
            "--base-url", "https://upstream.test/v1",
            "--port", "4000",
        ])
        _cmd_latency_service(args)

        kwargs = fake_recipe.call_args.kwargs
        assert kwargs["latency_service_url"] == "https://from-flag.test"
        assert kwargs["endpoints"][0].api_key == "sk-from-flag"

    def test_per_endpoint_overrides_win_over_shared(self, monkeypatch):
        """``base_url=`` / ``api_key=`` on the endpoint beat the shared flags."""
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("NVIDIA_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

        fake_recipe = MagicMock(return_value=MagicMock(name="switchyard"))
        monkeypatch.setattr(
            "switchyard.cli.switchyard_cli.SwitchyardRecipes.latency_service_recipe",
            fake_recipe,
        )
        monkeypatch.setattr(
            "switchyard.server.switchyard_app.build_switchyard_app",
            lambda sw: MagicMock(name="app"),
        )
        monkeypatch.setitem(__import__("sys").modules, "uvicorn", MagicMock())

        args = _parse([
            "latency-service",
            "--latency-url", "https://latency.test",
            "--api-key", "sk-shared",
            "--base-url", "https://shared.test/v1",
            "--endpoint", "shared/model",
            "--endpoint", "custom/model,base_url=https://custom.test/v1,api_key=sk-custom,timeout=45",
            "--port", "4000",
        ])
        _cmd_latency_service(args)

        eps = fake_recipe.call_args.kwargs["endpoints"]
        shared = next(e for e in eps if e.model == "shared/model")
        custom = next(e for e in eps if e.model == "custom/model")
        assert shared.api_key == "sk-shared"
        assert shared.base_url == "https://shared.test/v1"
        assert custom.api_key == "sk-custom"
        assert custom.base_url == "https://custom.test/v1"
        assert custom.timeout == 45.0

    def test_missing_latency_url_errors(self, monkeypatch):
        monkeypatch.delenv("LATENCY_SERVICE_URL", raising=False)
        args = _parse([
            "latency-service",
            "--endpoint", "openai/gpt-5.5",
            "--base-url", "https://upstream.test/v1",
        ])
        with pytest.raises(SystemExit, match="Latency Service URL is required"):
            _cmd_latency_service(args)

    def test_missing_endpoints_errors(self, monkeypatch):
        monkeypatch.delenv("LATENCY_ENDPOINTS", raising=False)
        args = _parse([
            "latency-service",
            "--latency-url", "https://latency.test",
            "--base-url", "https://upstream.test/v1",
        ])
        with pytest.raises(SystemExit, match="At least one --endpoint is required"):
            _cmd_latency_service(args)

    def test_missing_base_url_errors(self, monkeypatch):
        monkeypatch.delenv("NVIDIA_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        args = _parse([
            "latency-service",
            "--latency-url", "https://latency.test",
            "--endpoint", "openai/gpt-5.5",
        ])
        with pytest.raises(SystemExit, match="base_url is required"):
            _cmd_latency_service(args)

    def test_invalid_timeout_errors(self, monkeypatch):
        args = _parse([
            "latency-service",
            "--latency-url", "https://latency.test",
            "--base-url", "https://upstream.test/v1",
            "--endpoint", "openai/gpt-5.5,timeout=notanumber",
        ])
        with pytest.raises(SystemExit, match="invalid timeout 'notanumber'"):
            _cmd_latency_service(args)
