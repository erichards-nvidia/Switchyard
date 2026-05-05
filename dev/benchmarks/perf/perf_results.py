# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Results storage and persistence for performance tests."""

import json
import subprocess
from datetime import datetime
from pathlib import Path

from dev.benchmarks.perf.perf_config import PerfResult


class ResultsStore:
    """Persist and load performance test results.

    Results are stored as JSON files with timestamp and git metadata.
    Format: YYYY-MM-DD_HH-MM-SS_perf.json
    """

    def __init__(self, results_dir: Path):
        """Initialize results store.

        Args:
            results_dir: Directory for storing result files
        """
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def save(self, results: list[PerfResult], filename: str | None = None) -> Path:
        """Save performance results to JSON file.

        Args:
            results: List of performance results to save
            filename: Optional custom filename (default: timestamp-based)

        Returns:
            Path to saved results file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"{timestamp}_perf.json"

        output_path = self.results_dir / filename

        # Get git metadata
        git_commit = self._get_git_commit()
        git_branch = self._get_git_branch()
        git_dirty = self._is_git_dirty()

        # Build result structure
        data = {
            "timestamp": datetime.now().isoformat(),
            "git_commit": git_commit,
            "git_branch": git_branch,
            "git_dirty": git_dirty,
            "results": [r.to_dict() for r in results],
        }

        # Write to file
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        # Also save as "latest.json" for convenience
        latest_path = self.results_dir / "latest.json"
        with open(latest_path, "w") as f:
            json.dump(data, f, indent=2)

        return output_path

    def load(self, filename: str) -> list[PerfResult]:
        """Load performance results from JSON file.

        Args:
            filename: Name of results file (in results_dir)

        Returns:
            List of performance results

        Raises:
            FileNotFoundError: If file doesn't exist
            json.JSONDecodeError: If file is not valid JSON
        """
        path = self.results_dir / filename
        with open(path) as f:
            data = json.load(f)

        return [PerfResult.from_dict(r) for r in data["results"]]

    def load_latest(self) -> list[PerfResult] | None:
        """Load most recent results.

        Returns:
            List of performance results, or None if no results exist
        """
        latest_path = self.results_dir / "latest.json"
        if not latest_path.exists():
            return None

        with open(latest_path) as f:
            data = json.load(f)

        return [PerfResult.from_dict(r) for r in data["results"]]

    def list_result_files(self) -> list[Path]:
        """List all result files in storage.

        Returns:
            List of result file paths, sorted by modification time (newest first)
        """
        result_files = list(self.results_dir.glob("*_perf.json"))
        return sorted(result_files, key=lambda p: p.stat().st_mtime, reverse=True)

    def _get_git_commit(self) -> str | None:
        """Get current git commit hash."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return result.stdout.strip()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            return None

    def _get_git_branch(self) -> str | None:
        """Get current git branch name."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return result.stdout.strip()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            return None

    def _is_git_dirty(self) -> bool:
        """Check if git working directory has uncommitted changes."""
        try:
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return bool(result.stdout.strip())
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            return False
