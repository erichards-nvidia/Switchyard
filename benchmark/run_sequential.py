# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sequential three-mode comparison runner for the LLM-classifier server.

Loops ``force-weak`` -> ``force-strong`` -> ``classifier`` against the
same dataset, restarting the Switchyard server with the right
``--mode`` between iterations, and prints a combined comparison table.

The ``force-*`` modes bypass the classifier entirely (no LLM
classifier call, no classifier token spend, sub-millisecond routing
overhead — see :class:`FixedTierRequestProcessor`) so the baselines
measure only the upstream backend behaviour. The ``classifier`` mode
is the actual deliverable; comparing it against ``force-strong``
gives the cost-savings / solve-rate-loss tradeoff, and against
``force-weak`` gives the solve-rate floor.

Usage::

    NVIDIA_API_KEY=nvapi-... \\
    uv run python benchmark/run_sequential.py \\
        --dataset openthoughts-tblite@2.0

Server start, ``harbor run``, ``/v1/routing/stats`` capture, and
tear-down are handled per iteration. A ``summary.md`` lands in
``benchmark/tb_runs/<root_job>/`` with the side-by-side table.

This orchestrator delegates server boot to
:mod:`benchmark.launch_llm_classifier`, which bakes the tested
config (backend formats, base URL, NVIDIA_API_KEY, timeouts,
classifier_min_confidence) so the sequential sweep and any one-off
colleague launch use exactly the same setup.  If you need to vary
one of those baked-in values across modes, fall back to invoking
:mod:`benchmark.run_llm_classifier_server` directly.

When the LLM-classifier chain graduates to a real
``SwitchyardRecipes`` recipe / CLI subcommand, this script collapses
into ``switchyard llm-classifier-routing run --modes ...``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
# Launcher with the tested TB-Lite config baked in.  Keeps this
# orchestrator and one-off colleague launches in lockstep — any
# change to the canonical testing config (timeouts, backend formats,
# base URL, classifier knobs) only needs to land in
# launch_llm_classifier.py for both code paths to pick it up.  Use
# run_llm_classifier_server.py directly if you need to override one
# of the baked-in defaults from the sequential run.
SERVER_SCRIPT = REPO_ROOT / "benchmark" / "launch_llm_classifier.py"

DEFAULT_MODES = ("force-weak", "force-strong", "classifier")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")


def _wait_healthy(port: int, timeout_s: float = 120.0) -> None:
    """Block until the server's ``/health`` returns 200, or raise."""
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server did not become healthy within {timeout_s:.0f}s")


def _fetch_stats(port: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/routing/stats"
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        data: dict[str, Any] = json.loads(resp.read())
    return data


def _kill_port(port: int) -> None:
    """Free the bind port if anything's squatting it."""
    try:
        out = subprocess.check_output(["lsof", "-ti", f":{port}"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return
    for pid in out.split():
        try:
            os.kill(int(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            continue
    time.sleep(0.5)


def _docker_hard_prune() -> None:
    """Aggressively prune Docker state between sweep iterations.

    Harbor creates one Docker network per task (its per-task compose
    project).  The host's default Docker daemon caps out around
    ~30 ``/24`` networks before new tasks fail with::

        Error response from daemon: all predefined address pools have been fully subnetted

    After a long sweep (or any prior ``-n 16`` attempt), leftover
    networks accumulate even when per-task cleanup happens; the
    safest move between iterations is to stop everything and
    aggressively prune.  Permanent fix on a shared host is
    ``default-address-pools`` in ``/etc/docker/daemon.json`` (needs
    sudo + daemon restart) — until then, every iteration of a
    multi-mode sweep runs through this prune.

    All commands tolerate missing Docker or empty state (no
    containers / no networks).  Stderr is discarded since the prune
    is best-effort; the next iteration's Harbor invocation will
    surface any remaining state through its own errors.
    """
    # ``docker stop $(docker ps -q)`` with empty list errors; check first.
    try:
        running = subprocess.check_output(
            ["docker", "ps", "-q"], text=True, stderr=subprocess.DEVNULL,
        ).split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return
    if running:
        subprocess.run(
            ["docker", "stop", *running],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    for prune_target in ("container", "network", "system"):
        subprocess.run(
            ["docker", prune_target, "prune", "-f"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    time.sleep(1.0)


def _start_server(*, mode: str, args: argparse.Namespace, log_path: Path) -> subprocess.Popen[bytes]:
    """Spawn the switchyard server in ``mode``; return the Popen handle.

    Invokes :mod:`benchmark.launch_llm_classifier` (not
    :mod:`run_llm_classifier_server` directly) so the sequential
    comparison uses exactly the same config a one-off colleague launch
    would: tested backend formats, timeouts, base URL, and classifier
    knobs are baked into the launcher.  Per-mode overrides (strong /
    weak / classifier model swaps, the mode itself, profile, port)
    stay flexible.
    """
    cmd = [
        "uv", "run", "python", str(SERVER_SCRIPT),
        "--mode", mode,
        "--profile", args.profile,
        "--strong-model", args.strong_model,
        "--weak-model", args.weak_model,
        "--classifier-model", args.classifier_model,
        "--port", str(args.port),
    ]
    log_fh = open(log_path, "w")
    return subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, cwd=REPO_ROOT)


def _run_harbor(*, args: argparse.Namespace, results_dir: Path, job_name: str) -> int:
    """Run ``harbor run`` against the local switchyard; return exit code."""
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = "switchyard-local"  # placeholder; switchyard authenticates upstream
    env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{args.port}/v1"
    harbor_flags = [
        "harbor", "run",
        "--agent", args.agent,
        "--model", args.harbor_model,
        "--dataset", args.dataset,
        "--jobs-dir", str(results_dir / "jobs"),
        "--job-name", job_name,
        "-n", str(args.n_concurrent),
        "--max-retries", str(args.max_retries),
        "--agent-timeout-multiplier", str(args.agent_timeout_multiplier),
        "--ak", f"reasoning_effort={args.reasoning_effort}",
    ]
    if args.n_tasks is not None:
        harbor_flags += ["--n-tasks", str(args.n_tasks)]
    if args.task_id:
        harbor_flags += ["--include-task-name", args.task_id]
    # Read task name list from file (one per line, # for comments) and emit one
    # ``--include-task-name`` flag per entry. Use for the curated 20-task
    # iteration subset documented in tb-lite-llm-classifier/SKILL.md.
    if args.task_list_file:
        path = Path(args.task_list_file)
        if not path.is_absolute():
            path = REPO_ROOT / path
        names = [
            line.split("#", 1)[0].strip()
            for line in path.read_text().splitlines()
        ]
        for name in [n for n in names if n]:
            harbor_flags += ["--include-task-name", name]
    log_path = results_dir / "harbor.log"
    with open(log_path, "w") as log_fh:
        proc = subprocess.run(harbor_flags, env=env, stdout=log_fh, stderr=subprocess.STDOUT, check=False)
    (results_dir / "harbor_exit").write_text(f"{proc.returncode}\n")
    return proc.returncode


def _solve_rate_from_result(results_dir: Path, job_name: str) -> tuple[float | None, int | None]:
    """Pull mean reward + n_trials from harbor's per-job result.json."""
    candidate = results_dir / "jobs" / job_name / "result.json"
    if not candidate.is_file():
        return None, None
    data = json.loads(candidate.read_text())
    evals = data.get("stats", {}).get("evals", {})
    if not evals:
        return None, None
    # One eval per job in this configuration.
    name = next(iter(evals))
    ev = evals[name]
    metrics = ev.get("metrics", [{}])
    mean = metrics[0].get("mean") if metrics else None
    n_trials = ev.get("n_trials")
    return mean, n_trials


def _per_mode_run(*, mode: str, args: argparse.Namespace, root_dir: Path) -> dict[str, Any]:
    """One server-up / harbor-run / stats-capture / tear-down cycle."""
    stamp = _utc_stamp()
    job_name = f"tb-{mode}-{stamp}"
    results_dir = root_dir / job_name
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "start_time").write_text(stamp + "\n")

    _kill_port(args.port)
    # Aggressively prune Docker state between sweep iterations so the
    # next mode doesn't inherit network-pool exhaustion from a prior
    # mode's leftover state.  See :func:`_docker_hard_prune` docstring.
    _docker_hard_prune()
    server_log = results_dir / "server.log"
    server = _start_server(mode=mode, args=args, log_path=server_log)

    record: dict[str, Any] = {
        "mode": mode,
        "job_name": job_name,
        "results_dir": str(results_dir.relative_to(REPO_ROOT)),
        "start_time": stamp,
    }

    try:
        _wait_healthy(args.port)
        harbor_exit = _run_harbor(args=args, results_dir=results_dir, job_name=job_name)
        record["harbor_exit"] = harbor_exit

        mean, n_trials = _solve_rate_from_result(results_dir, job_name)
        record["mean_reward"] = mean
        record["n_trials"] = n_trials

        stats = _fetch_stats(args.port)
        (results_dir / "routing_stats_final.json").write_text(json.dumps(stats, indent=2))
        cost_estimate = stats.get("cost_estimate", {})
        # ``total_cost`` is backend + classifier (StatsAccumulator rolls
        # both in). ``backend_cost`` / ``classifier_cost`` are the split;
        # surface them separately so the summary table can call out the
        # classifier-tax line that's only non-zero in mode=classifier.
        record["total_cost"] = cost_estimate.get("total_cost")
        record["backend_cost"] = cost_estimate.get("backend_cost")
        record["classifier_cost"] = cost_estimate.get("classifier_cost")
        record["total_requests"] = stats.get("total_requests")
        record["total_errors"] = stats.get("total_errors")
        record["routing_overhead_avg_ms"] = stats.get("routing_overhead", {}).get("avg_ms")
        record["classifier_requests"] = stats.get("classifier", {}).get("total_requests")
        record["model_breakdown"] = {
            m: {
                "calls": info.get("calls"),
                "cost": cost_estimate.get("models", {}).get(m, {}).get("total_cost"),
                "tokens": info.get("total_tokens"),
            }
            for m, info in stats.get("models", {}).items()
        }
    finally:
        end_stamp = _utc_stamp()
        record["end_time"] = end_stamp
        (results_dir / "end_time").write_text(end_stamp + "\n")
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
        _kill_port(args.port)

    return record


def _format_dollars(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"${value:,.2f}"
    return "—"


def _format_pct(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value * 100:.1f}%"
    return "—"


def _write_summary(*, records: list[dict[str, Any]], root_dir: Path, args: argparse.Namespace) -> Path:
    """Render a combined Markdown summary for the user."""
    summary = root_dir / "summary.md"

    lines: list[str] = []
    lines.append(f"# Sequential comparison — {args.dataset}\n")
    lines.append(f"Root dir: `{root_dir.relative_to(REPO_ROOT)}`\n")
    lines.append(
        f"Models: strong=`{args.strong_model}`, weak=`{args.weak_model}`, "
        f"classifier=`{args.classifier_model}`. Profile=`{args.profile}`. "
        f"Agent=`{args.agent}`. Concurrency=`{args.n_concurrent}`.\n",
    )

    by_mode = {r["mode"]: r for r in records}
    fs = by_mode.get("force-strong")

    lines.append("\n## Results\n")
    lines.append(
        "| Mode | Solve rate | Trials | Backend $ | Classifier $ | Total $ | "
        "Errors | routing_overhead avg | Δ vs force-strong |",
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    )
    for r in records:
        mode = r["mode"]
        solve = _format_pct(r.get("mean_reward"))
        n = r.get("n_trials") or "—"
        backend = _format_dollars(r.get("backend_cost"))
        classifier = _format_dollars(r.get("classifier_cost"))
        cost = _format_dollars(r.get("total_cost"))
        errs = r.get("total_errors")
        ro = r.get("routing_overhead_avg_ms")
        ro_str = f"{ro:.0f}ms" if isinstance(ro, (int, float)) else "—"
        if fs and isinstance(r.get("mean_reward"), float) and isinstance(fs.get("mean_reward"), float):
            d_solve = (r["mean_reward"] - fs["mean_reward"]) * 100
            d_cost = None
            if isinstance(r.get("total_cost"), (int, float)) and isinstance(fs.get("total_cost"), (int, float)) and fs["total_cost"]:
                d_cost = (r["total_cost"] - fs["total_cost"]) / fs["total_cost"] * 100
            delta_parts = [f"{d_solve:+.1f}pp solve"]
            if d_cost is not None:
                delta_parts.append(f"{d_cost:+.1f}% cost")
            delta = ", ".join(delta_parts)
        else:
            delta = "—"
        lines.append(
            f"| {mode} | {solve} | {n} | {backend} | {classifier} | {cost} | "
            f"{errs if errs is not None else '—'} | {ro_str} | {delta} |",
        )

    lines.append("\n## Per-mode artifacts\n")
    for r in records:
        lines.append(f"- **{r['mode']}** — `{r['results_dir']}/` (server.log, harbor.log, harbor_result, routing_stats_final.json)")

    lines.append("\n## Headline\n")
    if "classifier" in by_mode and fs:
        c = by_mode["classifier"]
        if isinstance(c.get("mean_reward"), float) and isinstance(fs.get("mean_reward"), float):
            d_solve = (c["mean_reward"] - fs["mean_reward"]) * 100
            cost_msg = "—"
            if isinstance(c.get("total_cost"), (int, float)) and isinstance(fs.get("total_cost"), (int, float)) and fs["total_cost"]:
                d_cost = (c["total_cost"] - fs["total_cost"]) / fs["total_cost"] * 100
                cost_msg = f"{d_cost:+.1f}% cost vs all-strong"
            lines.append(
                f"Classifier vs force-strong: **{d_solve:+.1f}pp solve rate**, {cost_msg}.\n",
            )
    if "force-weak" in by_mode:
        fw = by_mode["force-weak"]
        if isinstance(fw.get("mean_reward"), float):
            lines.append(
                f"Force-weak floor: **{_format_pct(fw['mean_reward'])}** solve rate "
                f"(if classifier dips below this, the router is broken).\n",
            )

    summary.write_text("\n".join(lines) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        choices=DEFAULT_MODES,
        help=(
            "Modes to run, in order. Default: force-weak -> force-strong -> "
            "classifier. Order matters only for incremental visibility — "
            "running force-weak first surfaces the cheapest result quickly."
        ),
    )

    # Server config — only the knobs that vary per run.  Backend
    # formats, base URL, API-key env, timeouts, host, log level, and
    # classifier_min_confidence are baked into launch_llm_classifier.py;
    # use run_llm_classifier_server.py directly if you need to override
    # one of those for a sequential sweep.
    parser.add_argument("--profile", default="coding_agent",
                        choices=["coding_agent", "general", "openclaw"])
    parser.add_argument("--strong-model", default="aws/anthropic/bedrock-claude-opus-4-7")
    parser.add_argument("--weak-model", default="nvidia/deepseek-ai/evals-deepseek-v4-pro")
    parser.add_argument("--classifier-model", default="nvidia/deepseek-ai/deepseek-v4-flash")
    parser.add_argument("--port", type=int, default=4000)

    # Harbor flags.
    parser.add_argument("--dataset", default="openthoughts-tblite@2.0",
                        help="Harbor dataset; default 'lite' = openthoughts-tblite@2.0 (100 tasks).")
    parser.add_argument("--agent", default="terminus-2")
    parser.add_argument("--harbor-model", default="openai/gpt-5.2")
    parser.add_argument("--reasoning-effort", default="disabled")
    parser.add_argument("--n-concurrent", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--agent-timeout-multiplier", type=float, default=1.0)
    parser.add_argument("--n-tasks", type=int, default=None,
                        help="Optional cap; empty = full dataset.")
    parser.add_argument("--task-id", default=None,
                        help="Optional single-task smoke (e.g. nginx-request-logging).")
    parser.add_argument(
        "--task-list-file",
        default=None,
        help=(
            "Path to a file with task names (one per line, # for comments). "
            "Each name is passed via --include-task-name to Harbor. Use for "
            "the curated 20-task iteration subset; see "
            ".agents/skills/tb-lite-llm-classifier/SKILL.md."
        ),
    )

    args = parser.parse_args(argv)

    # Matches the launcher's hardcoded TESTED_API_KEY_ENV; surfacing
    # the missing-env error here saves a per-mode server boot only to
    # crash on the same check.
    api_key_env = "NVIDIA_API_KEY"
    if not os.environ.get(api_key_env):
        print(f"ERROR: {api_key_env} is not set; export it before continuing.",
              file=sys.stderr)
        return 1
    if not shutil.which("harbor"):
        print("ERROR: harbor CLI not found on PATH. Install terminal-bench-harbor first.",
              file=sys.stderr)
        return 1

    root_stamp = _utc_stamp()
    root_name = f"tb-sequential-{root_stamp}"
    root_dir = REPO_ROOT / "benchmark" / "tb_runs" / root_name
    root_dir.mkdir(parents=True, exist_ok=True)
    print(f"Root results dir: {root_dir.relative_to(REPO_ROOT)}")
    print(f"Modes: {' -> '.join(args.modes)}")
    print(f"Dataset: {args.dataset}")
    print()

    records: list[dict[str, Any]] = []
    for mode in args.modes:
        print(f"=== {mode} ===")
        record = _per_mode_run(mode=mode, args=args, root_dir=root_dir)
        records.append(record)
        (root_dir / "records.json").write_text(json.dumps(records, indent=2))
        solve = record.get("mean_reward")
        cost = record.get("total_cost")
        classifier_cost = record.get("classifier_cost")
        solve_str = _format_pct(solve)
        cost_str = _format_dollars(cost)
        classifier_str = _format_dollars(classifier_cost)
        print(f"  {mode}: solve={solve_str}  n={record.get('n_trials')}  "
              f"cost={cost_str} (classifier {classifier_str})  "
              f"errors={record.get('total_errors')}")
        print()

    summary_path = _write_summary(records=records, root_dir=root_dir, args=args)
    print(f"\nSummary: {summary_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
