"""Integration tests for Harbor-based benchmark runners.

Mocks at the subprocess boundary so no credentials, Docker, or harbor CLI
are needed.  A fixture job directory with a minimal ``result.json`` is
planted on disk to simulate Harbor's output.
"""

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmark.config import BenchmarkConfig, BenchmarkType
from benchmark.runners.bfcl_runner import DATASET as BFCL_DATASET
from benchmark.runners.bfcl_runner import run_bfcl
from benchmark.runners.gaia_runner import DATASET as GAIA_DATASET
from benchmark.runners.gaia_runner import run_gaia
from benchmark.runners.harbor_runner import (
    _find_latest_job_dir,
    _parse_harbor_progress,
    _parse_job_result,
)
from benchmark.runners.swebench_runner import DATASET as SWE_DATASET
from benchmark.runners.swebench_runner import run_swebench
from benchmark.runners.terminalbench_runner import (
    AGENT_V1 as TB_AGENT_V1,
)
from benchmark.runners.terminalbench_runner import (
    AGENT_V2 as TB_AGENT_V2,
)
from benchmark.runners.terminalbench_runner import (
    DATASET_V2 as TB_DATASET,
)
from benchmark.runners.terminalbench_runner import (
    run_terminalbench,
)

# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------

HARBOR_RESULT_FIXTURE = {
    "id": "test-job-id",
    "started_at": "2026-01-01T00:00:00",
    "finished_at": "2026-01-01T00:01:00",
    "n_total_trials": 10,
    "stats": {
        "n_trials": 10,
        "n_errors": 1,
        "evals": {
            "test-agent__test-model__test-dataset": {
                "n_trials": 10,
                "n_errors": 1,
                "metrics": [{"mean": 0.85}],
                "reward_stats": {
                    "reward": {
                        "0.0": ["trial-1", "trial-5"],
                        "1.0": ["trial-2", "trial-3", "trial-4"],
                    }
                },
            }
        },
    },
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def jobs_dir(tmp_path: Path) -> Path:
    """Create a temporary jobs directory with a fixture result.json."""
    job_dir = tmp_path / "2026-01-01__00-00-00"
    job_dir.mkdir()
    (job_dir / "result.json").write_text(json.dumps(HARBOR_RESULT_FIXTURE))
    return tmp_path


@pytest.fixture
def base_config(jobs_dir: Path, tmp_path: Path) -> BenchmarkConfig:
    """BenchmarkConfig with jobs_dir pointing to the fixture."""
    return BenchmarkConfig(
        endpoint_url="http://test-endpoint:8000/v1",
        model="test-model",
        api_key="test-key",
        jobs_dir=str(jobs_dir),
        results_dir=str(tmp_path / "results"),
    )


def _noop_subprocess(*args, **kwargs):
    """Stand-in for run_subprocess_with_progress that does nothing."""
    return subprocess.CompletedProcess(args=args[0], returncode=0, stdout="", stderr="")


# ---------------------------------------------------------------------------
# Unit tests: result parsing
# ---------------------------------------------------------------------------


class TestResultParsing:
    def test_parse_job_result_extracts_score(self, jobs_dir: Path):
        job_dir = jobs_dir / "2026-01-01__00-00-00"
        score, metrics = _parse_job_result(job_dir)

        assert score == pytest.approx(0.85)

    def test_parse_job_result_extracts_metrics(self, jobs_dir: Path):
        job_dir = jobs_dir / "2026-01-01__00-00-00"
        score, metrics = _parse_job_result(job_dir)

        assert metrics["n_trials"] == 10
        assert metrics["n_errors"] == 1
        assert metrics["n_total_trials"] == 10
        assert metrics["eval_key"] == "test-agent__test-model__test-dataset"
        assert metrics["eval_n_trials"] == 10
        assert metrics["eval_n_errors"] == 1

    def test_parse_job_result_extracts_reward_distribution(self, jobs_dir: Path):
        job_dir = jobs_dir / "2026-01-01__00-00-00"
        _, metrics = _parse_job_result(job_dir)

        assert "reward_distribution" in metrics
        assert metrics["reward_distribution"]["0.0"] == 2
        assert metrics["reward_distribution"]["1.0"] == 3

    def test_parse_job_result_missing_file(self, tmp_path: Path):
        score, metrics = _parse_job_result(tmp_path / "nonexistent")
        assert score is None
        assert metrics == {}

    def test_find_latest_job_dir(self, jobs_dir: Path):
        found = _find_latest_job_dir(str(jobs_dir))
        assert found is not None
        assert found.name == "2026-01-01__00-00-00"

    def test_find_latest_job_dir_missing(self, tmp_path: Path):
        assert _find_latest_job_dir(str(tmp_path / "no-such-dir")) is None

    def test_find_latest_job_dir_no_result_json(self, tmp_path: Path):
        (tmp_path / "some-dir").mkdir()
        assert _find_latest_job_dir(str(tmp_path)) is None


# ---------------------------------------------------------------------------
# Unit tests: progress parsing
# ---------------------------------------------------------------------------


class TestProgressParsing:
    def test_parse_mean_progress(self):
        result = _parse_harbor_progress("⠸   93/3641 Mean: 0.548 ━╺━━━ 0:14:12 2:56:19")
        assert result is not None
        assert result[0] == 93
        assert result[1] == 3641
        assert "0.548" in result[2]

    def test_parse_running_trials(self):
        result = _parse_harbor_progress("5/100 Running trials...")
        assert result is not None
        assert result[0] == 5
        assert result[1] == 100

    def test_parse_status_keyword(self):
        result = _parse_harbor_progress("Starting verifier for task-1")
        assert result is not None
        assert result[0] is None
        assert result[1] is None

    def test_parse_unrelated_line(self):
        result = _parse_harbor_progress("some random log line")
        assert result is None


# ---------------------------------------------------------------------------
# Integration tests: BFCL runner
# ---------------------------------------------------------------------------


class TestBfclRunner:
    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_builds_correct_command(self, mock_sp, mock_check, base_config):
        run_bfcl(base_config)

        mock_sp.assert_called_once()
        cmd = mock_sp.call_args[0][0]
        assert "harbor" in cmd[0]
        assert "--dataset" in cmd
        assert cmd[cmd.index("--dataset") + 1] == BFCL_DATASET
        assert "--agent-import-path" in cmd
        assert cmd[cmd.index("--agent-import-path") + 1] == base_config.agent_import_path
        assert "--n-concurrent" in cmd
        assert cmd[cmd.index("--n-concurrent") + 1] == "20"

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_smoke_test_adds_n_tasks(self, mock_sp, mock_check, base_config):
        run_bfcl(base_config, smoke_test=True)

        cmd = mock_sp.call_args[0][0]
        assert "--n-tasks" in cmd
        assert cmd[cmd.index("--n-tasks") + 1] == "3"

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_returns_parsed_result(self, mock_sp, mock_check, base_config):
        result = run_bfcl(base_config)

        assert result.benchmark == BenchmarkType.BFCL
        assert result.model == "test-model"
        assert result.score == pytest.approx(0.85)
        assert result.success is True
        assert result.metrics["n_trials"] == 10

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_no_agent_name_flag(self, mock_sp, mock_check, base_config):
        """BFCL uses --agent-import-path, NOT --agent."""
        run_bfcl(base_config)
        cmd = mock_sp.call_args[0][0]
        assert "--agent-import-path" in cmd
        agent_idx = cmd.index("--agent-import-path")
        remaining = cmd[agent_idx + 2:]
        assert "--agent" not in remaining or remaining[remaining.index("--agent") - 1] == "--agent-import-path"


# ---------------------------------------------------------------------------
# Integration tests: TerminalBench runner
# ---------------------------------------------------------------------------


class TestTerminalBenchRunner:
    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_builds_correct_command_v2(self, mock_sp, mock_check, base_config):
        run_terminalbench(base_config)

        cmd = mock_sp.call_args[0][0]
        assert cmd[cmd.index("--dataset") + 1] == TB_DATASET
        assert "--agent" in cmd
        assert cmd[cmd.index("--agent") + 1] == TB_AGENT_V2
        assert "--agent-import-path" not in cmd

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_v1_uses_terminus_agent(self, mock_sp, mock_check, base_config):
        run_terminalbench(base_config, benchmark_type=BenchmarkType.TERMINALBENCH)

        cmd = mock_sp.call_args[0][0]
        assert cmd[cmd.index("--agent") + 1] == TB_AGENT_V1

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_smoke_test_adds_n_tasks(self, mock_sp, mock_check, base_config):
        run_terminalbench(base_config, smoke_test=True)

        cmd = mock_sp.call_args[0][0]
        assert "--n-tasks" in cmd
        assert cmd[cmd.index("--n-tasks") + 1] == "1"

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_returns_parsed_result(self, mock_sp, mock_check, base_config):
        result = run_terminalbench(base_config)

        assert result.benchmark == BenchmarkType.TERMINALBENCH2
        assert result.score == pytest.approx(0.85)
        assert result.success is True


# ---------------------------------------------------------------------------
# Integration tests: GAIA runner
# ---------------------------------------------------------------------------


class TestGaiaRunner:
    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_builds_correct_command(self, mock_sp, mock_check, base_config):
        run_gaia(base_config)

        cmd = mock_sp.call_args[0][0]
        assert cmd[cmd.index("--dataset") + 1] == GAIA_DATASET
        assert "--agent-import-path" in cmd
        assert cmd[cmd.index("--agent-import-path") + 1] == base_config.agent_import_path

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_smoke_test_adds_n_tasks(self, mock_sp, mock_check, base_config):
        run_gaia(base_config, smoke_test=True)

        cmd = mock_sp.call_args[0][0]
        assert "--n-tasks" in cmd
        assert cmd[cmd.index("--n-tasks") + 1] == "5"

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_returns_parsed_result(self, mock_sp, mock_check, base_config):
        result = run_gaia(base_config)

        assert result.benchmark == BenchmarkType.GAIA
        assert result.score == pytest.approx(0.85)
        assert result.success is True


# ---------------------------------------------------------------------------
# Integration tests: SWE-bench runner
# ---------------------------------------------------------------------------


class TestSwebenchRunner:
    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_builds_correct_command(self, mock_sp, mock_check, base_config):
        run_swebench(base_config)

        cmd = mock_sp.call_args[0][0]
        assert cmd[cmd.index("--dataset") + 1] == SWE_DATASET
        assert "--agent-import-path" in cmd
        assert cmd[cmd.index("--agent-import-path") + 1] == base_config.agent_import_path

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_smoke_test_adds_n_tasks(self, mock_sp, mock_check, base_config):
        run_swebench(base_config, smoke_test=True)

        cmd = mock_sp.call_args[0][0]
        assert "--n-tasks" in cmd
        assert cmd[cmd.index("--n-tasks") + 1] == "3"

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_returns_parsed_result(self, mock_sp, mock_check, base_config):
        result = run_swebench(base_config)

        assert result.benchmark == BenchmarkType.SWEBENCH
        assert result.score == pytest.approx(0.85)
        assert result.success is True


# ---------------------------------------------------------------------------
# Integration tests: env vars and error paths
# ---------------------------------------------------------------------------


class TestEnvVarsAndErrors:
    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_env_vars_set_correctly(self, mock_sp, mock_check, base_config):
        run_bfcl(base_config)

        kwargs = mock_sp.call_args[1]
        env = kwargs["env"]
        assert env["OPENAI_BASE_URL"] == "http://test-endpoint:8000/v1"
        assert env["OPENAI_API_KEY"] == "test-key"

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_model_passed_correctly(self, mock_sp, mock_check, base_config):
        run_gaia(base_config)

        cmd = mock_sp.call_args[0][0]
        assert "--model" in cmd
        assert cmd[cmd.index("--model") + 1] == "test-model"

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_registry_path_passed(self, mock_sp, mock_check, base_config):
        run_bfcl(base_config)

        cmd = mock_sp.call_args[0][0]
        assert "--registry-path" in cmd
        assert cmd[cmd.index("--registry-path") + 1] == base_config.registry_path

    def test_missing_harbor_returns_error(self, base_config):
        with patch("benchmark.runners.harbor_runner._check_harbor_installed",
                   return_value=(False, "harbor CLI not found")):
            result = run_bfcl(base_config)

        assert result.success is False
        assert "harbor CLI not found" in result.error

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    def test_subprocess_failure_returns_error(self, mock_check, base_config):
        def _raise(*args, **kwargs):
            raise subprocess.CalledProcessError(1, "harbor run", stderr="boom")

        with patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_raise):
            result = run_bfcl(base_config)

        assert result.success is False
        assert result.error is not None

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_missing_job_dir_returns_error(self, mock_sp, mock_check, tmp_path):
        empty_jobs = tmp_path / "empty_jobs"
        empty_jobs.mkdir()
        config = BenchmarkConfig(
            endpoint_url="http://test:8000/v1",
            model="m",
            api_key="k",
            jobs_dir=str(empty_jobs),
            results_dir=str(tmp_path / "results"),
        )
        result = run_bfcl(config)

        assert result.success is False
        assert "No job result found" in result.error

    @patch("benchmark.runners.harbor_runner._check_harbor_installed", return_value=(True, ""))
    @patch("benchmark.runners.harbor_runner.run_subprocess_with_progress", side_effect=_noop_subprocess)
    def test_normal_mode_omits_n_tasks(self, mock_sp, mock_check, base_config):
        """Without smoke_test, --n-tasks should NOT be in the command."""
        run_bfcl(base_config)
        cmd = mock_sp.call_args[0][0]
        assert "--n-tasks" not in cmd
