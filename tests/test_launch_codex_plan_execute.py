# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``switchyard launch codex --plan-execute`` dispatch + overrides."""

from __future__ import annotations

import pytest


class TestArgparse:
    def test_plan_execute_flag_parses(self) -> None:
        from switchyard.cli.switchyard_cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["launch", "codex", "--plan-execute"])
        assert args.plan_execute is True

    def test_plan_execute_with_model_override_parses(self) -> None:
        from switchyard.cli.switchyard_cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--plan-execute",
            "--model", "my/custom-executor",
        ])
        assert args.plan_execute is True
        assert args.model == "my/custom-executor"


class TestMutualExclusion:
    def test_plan_execute_with_routing_profiles_errors(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        yaml_path = tmp_path / "routes.yaml"
        yaml_path.write_text("routes: []\n")
        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--plan-execute",
            "--routing-profiles", str(yaml_path),
        ])
        monkeypatch.setenv("SWITCHYARD_CONFIG_DIR", str(tmp_path))
        with pytest.raises(SystemExit, match="mutually exclusive"):
            _cmd_launch_codex(args)

    def test_deterministic_flag_removed(self) -> None:
        """``launch codex`` dropped ``--deterministic``.

        Deterministic LLM-classifier routing is now the implicit default,
        so there is no ``--deterministic`` flag for ``--plan-execute`` to be
        mutually exclusive *with* — argparse rejects it as unrecognized.
        """
        from switchyard.cli.switchyard_cli import _build_parser

        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([
                "launch", "codex", "--plan-execute", "--deterministic",
            ])


class TestDispatch:
    def test_dispatch_calls_plan_execute_launcher(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--plan-execute", "--api-key", "sk-test",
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
            "launch_codex_plan_execute",
            fake_launch,
        )

        with pytest.raises(SystemExit):
            _cmd_launch_codex(args)

        config = captured["config"]
        assert config.planner.model == "azure/anthropic/claude-opus-4-6"
        assert config.executor.model == "nvidia/nvidia/nemotron-3-super-v3"
        assert config.cadence_n == 2
        assert config.preset == "coding_agent_default"

    def test_dispatch_honors_executor_override(
        self, monkeypatch, tmp_path,
    ) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--plan-execute", "--api-key", "sk-test",
            "--model", "my/custom-executor",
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
            "launch_codex_plan_execute",
            fake_launch,
        )

        with pytest.raises(SystemExit):
            _cmd_launch_codex(args)

        config = captured["config"]
        # Planner stays on the preset; executor swapped.
        assert config.planner.model == "azure/anthropic/claude-opus-4-6"
        assert config.executor.model == "my/custom-executor"
        # Preset label drops once the user pins a custom executor.
        assert config.preset is None

    def test_dry_run_does_not_invoke_launcher(self, monkeypatch, tmp_path) -> None:
        from switchyard.cli.switchyard_cli import _build_parser, _cmd_launch_codex

        parser = _build_parser()
        args = parser.parse_args([
            "launch", "codex", "--plan-execute", "--api-key", "sk-test",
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
            "launch_codex_plan_execute",
            fake_launch,
        )

        _cmd_launch_codex(args)
