# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``switchyard launch openclaw --deterministic`` dispatch + overrides."""

from __future__ import annotations

import pytest


class TestArgparse:
    def test_deterministic_flag_parses(self) -> None:
        from switchyard.cli.switchyard_cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["launch", "openclaw", "--deterministic"])
        assert args.deterministic is True
        assert args.classifier_model is None
        assert args.profile is None
        assert args.classifier_min_confidence is None

    def test_deterministic_overrides_parse(self) -> None:
        from switchyard.cli.switchyard_cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "openclaw", "--deterministic",
            "--classifier-model", "nvidia/nvidia/nemotron-3-super-v3",
            "--profile", "openclaw",
            "--classifier-min-confidence", "0.55",
        ])
        assert args.deterministic is True
        assert args.classifier_model == "nvidia/nvidia/nemotron-3-super-v3"
        assert args.profile == "openclaw"
        assert args.classifier_min_confidence == 0.55


class TestMutualExclusion:
    def test_deterministic_with_routing_profiles_errors(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_openclaw

        yaml_path = tmp_path / "routes.yaml"
        yaml_path.write_text("routes: []\n")
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "openclaw", "--deterministic",
            "--routing-profiles", str(yaml_path),
        ])
        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        with pytest.raises(SystemExit, match="mutually exclusive"):
            _cmd_launch_openclaw(args)


class TestDispatch:
    def test_dispatch_calls_deterministic_launcher(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_openclaw

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "openclaw", "--deterministic", "--api-key", "sk-test",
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
            "switchyard.cli.launchers.openclaw_launcher."
            "launch_openclaw_deterministic_routing",
            fake_launch,
        )

        with pytest.raises(SystemExit):
            _cmd_launch_openclaw(args)

        config = captured["config"]
        # The launcher inherits the coding_agent_default trio by default
        # (same defaults as claude/codex implicit deterministic mode).
        assert config.strong.model == "aws/anthropic/bedrock-claude-opus-4-7"
        assert config.weak.model == "nvidia/nvidia/nemotron-3-super-v3"
        assert config.classifier.model == "nvidia/deepseek-ai/deepseek-v4-flash"
        assert config.profile_name == "coding_agent"
        assert config.preset == "coding_agent_default"

    def test_dispatch_honors_profile_override(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_openclaw

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "openclaw", "--deterministic", "--api-key", "sk-test",
            "--profile", "openclaw",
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
            "switchyard.cli.launchers.openclaw_launcher."
            "launch_openclaw_deterministic_routing",
            fake_launch,
        )

        with pytest.raises(SystemExit):
            _cmd_launch_openclaw(args)

        config = captured["config"]
        assert config.profile_name == "openclaw"

    def test_dry_run_does_not_invoke_launcher(self, monkeypatch, tmp_path) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_openclaw

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "openclaw", "--deterministic", "--api-key", "sk-test",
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
            "switchyard.cli.launchers.openclaw_launcher."
            "launch_openclaw_deterministic_routing",
            fake_launch,
        )

        _cmd_launch_openclaw(args)
