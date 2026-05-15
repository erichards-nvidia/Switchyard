# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``switchyard launch codex --deterministic`` dispatch + overrides."""

from __future__ import annotations

import pytest


class TestArgparse:
    def test_deterministic_flag_parses(self) -> None:
        from switchyard.cli.switchyard_cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["launch", "codex", "--deterministic"])
        assert args.deterministic is True
        assert args.classifier_model is None
        assert args.profile is None
        assert args.classifier_min_confidence is None

    def test_deterministic_overrides_parse(self) -> None:
        from switchyard.cli.switchyard_cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--deterministic",
            "--classifier-model", "nvidia/nvidia/nemotron-3-super-v3",
            "--profile", "general",
            "--classifier-min-confidence", "0.55",
        ])
        assert args.deterministic is True
        assert args.classifier_model == "nvidia/nvidia/nemotron-3-super-v3"
        assert args.profile == "general"
        assert args.classifier_min_confidence == 0.55


class TestMutualExclusion:
    def test_deterministic_with_routing_profiles_errors(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        yaml_path = tmp_path / "routes.yaml"
        yaml_path.write_text("routes: []\n")
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--deterministic",
            "--routing-profiles", str(yaml_path),
        ])
        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        with pytest.raises(SystemExit, match="mutually exclusive"):
            _cmd_launch_codex(args)


class TestDispatch:
    def test_dispatch_calls_deterministic_launcher(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--deterministic", "--api-key", "sk-test",
        ])

        captured: dict = {}

        def fake_launch(**kwargs):
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "switchyard.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher."
            "launch_codex_deterministic_routing",
            fake_launch,
        )

        with pytest.raises(SystemExit):
            _cmd_launch_codex(args)

        config = captured["config"]
        assert config.strong.model == "azure/anthropic/claude-opus-4-6"
        assert config.weak.model == "nvidia/deepseek-ai/evals-deepseek-v4-pro"
        assert config.classifier.model == "nvidia/deepseek-ai/deepseek-v4-flash"
        assert config.profile_name == "coding_agent"
        assert config.preset == "coding_agent_default"

    def test_dispatch_honors_weak_model_override(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--deterministic", "--api-key", "sk-test",
            "--weak-model", "nvidia/moonshotai/kimi-k2.5",
        ])

        captured: dict = {}

        def fake_launch(**kwargs):
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "switchyard.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher."
            "launch_codex_deterministic_routing",
            fake_launch,
        )

        with pytest.raises(SystemExit):
            _cmd_launch_codex(args)

        config = captured["config"]
        assert config.weak.model == "nvidia/moonshotai/kimi-k2.5"
        assert config.preset is None

    def test_dry_run_does_not_invoke_launcher(self, monkeypatch, tmp_path) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--deterministic", "--api-key", "sk-test",
            "--dry-run",
        ])

        def fake_launch(**_kwargs):
            raise AssertionError("dry-run must not invoke the launcher")

        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(
            "switchyard.cli.launch_command.resolve_launch_connectivity",
            lambda args, **_kw: ("sk-test", "https://inference-api.nvidia.com/v1"),
        )
        monkeypatch.setattr(
            "switchyard.cli.launchers.codex_cli_launcher."
            "launch_codex_deterministic_routing",
            fake_launch,
        )

        _cmd_launch_codex(args)
