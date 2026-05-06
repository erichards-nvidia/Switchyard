# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dashboard server — live V2 routing stats + Harbor benchmark history.

Serves a single-page UI at ``/`` with two panels:

- **Live stats**: polls the switchyard ``/v1/stats`` endpoint every 2s for
  per-model request / token / latency counters.
- **Benchmark history**: lists completed Harbor jobs under
  ``benchmark/jobs/`` and renders per-trial aggregates (pass rate, token
  distribution, wall-time histogram) for the selected job.

Usage:
    python benchmark/dashboard/server.py --port 5001 \\
        --switchyard-url http://127.0.0.1:4000 \\
        --jobs-dir benchmark/jobs

Then open http://127.0.0.1:5001/ in a browser.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse


def _iso(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _duration_s(block: dict | None) -> float | None:
    if not block:
        return None
    a, b = _iso(block.get("started_at")), _iso(block.get("finished_at"))
    return (b - a).total_seconds() if a and b else None


def _summarize_job(job_dir: Path) -> dict[str, Any]:
    res_path = job_dir / "result.json"
    if not res_path.exists():
        return {"id": job_dir.name, "status": "incomplete"}
    res = json.loads(res_path.read_text())
    evals = res.get("stats", {}).get("evals", {})
    first_eval = next(iter(evals.values()), {})
    return {
        "id": job_dir.name,
        "started_at": res.get("started_at"),
        "finished_at": res.get("finished_at"),
        "n_total_trials": res.get("n_total_trials"),
        "n_completed": first_eval.get("n_trials", 0),
        "n_errors": first_eval.get("n_errors", 0),
        "mean": first_eval.get("metrics", [{}])[0].get("mean"),
        "eval_name": next(iter(evals.keys()), None),
    }


def _flatten_trials(job_dir: Path) -> list[dict[str, Any]]:
    out = []
    for trial in sorted(d for d in job_dir.iterdir() if d.is_dir()):
        res_path = trial / "result.json"
        reward_path = trial / "verifier" / "reward.txt"
        traj_path = trial / "agent" / "trajectory.json"
        if not res_path.exists():
            continue
        res = json.loads(res_path.read_text())
        traj = json.loads(traj_path.read_text()) if traj_path.exists() else {}
        fm = traj.get("final_metrics", {}) or {}
        reward = None
        if reward_path.exists() and reward_path.read_text().strip():
            try:
                reward = float(reward_path.read_text().strip())
            except ValueError:
                pass
        out.append({
            "task_name": res.get("task_name"),
            "trial_name": res.get("trial_name"),
            "reward": reward,
            "wall_time_s": _duration_s({
                "started_at": res.get("started_at"),
                "finished_at": res.get("finished_at"),
            }),
            "agent_exec_s": _duration_s(res.get("agent_execution")),
            "verifier_s": _duration_s(res.get("verifier")),
            "n_agent_turns": sum(
                1 for s in traj.get("steps", []) if s.get("source") == "agent"
            ),
            "total_prompt_tokens": fm.get("total_prompt_tokens"),
            "total_completion_tokens": fm.get("total_completion_tokens"),
            "total_cached_tokens": fm.get("total_cached_tokens"),
        })
    return out


def build_app(switchyard_url: str, jobs_dir: Path | None) -> FastAPI:
    app = FastAPI()
    # Advertise whether the Harbor panel should render. The UI hides it when
    # ``jobs_dir`` is None (stats-only mode).
    jobs_enabled = jobs_dir is not None
    # Relax timeout — live stats is always fast but we want to surface errors
    # cleanly rather than hanging the UI.
    http = httpx.AsyncClient(timeout=5.0, base_url=switchyard_url)

    @app.on_event("shutdown")
    async def _close() -> None:
        await http.aclose()

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        html = (Path(__file__).parent / "index.html").read_text()
        return HTMLResponse(html)

    @app.get("/api/live")
    async def live() -> JSONResponse:
        try:
            r = await http.get("/v1/stats")
            r.raise_for_status()
            return JSONResponse(r.json())
        except Exception as exc:
            return JSONResponse(
                {"error": f"{type(exc).__name__}: {exc}", "by_model": {}, "total_requests": 0, "total_tokens": {}},
                status_code=200,
            )

    @app.post("/api/live/reset")
    async def live_reset() -> JSONResponse:
        try:
            r = await http.post("/v1/stats/reset")
            r.raise_for_status()
            return JSONResponse(r.json())
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/config")
    async def config() -> JSONResponse:
        """Expose which panels the UI should render."""
        return JSONResponse({"jobs_enabled": jobs_enabled})

    @app.get("/api/jobs")
    async def jobs() -> JSONResponse:
        if not jobs_enabled:
            return JSONResponse([])
        entries = [
            _summarize_job(d)
            for d in sorted(jobs_dir.iterdir(), reverse=True)
            if d.is_dir()
        ]
        return JSONResponse(entries)

    @app.get("/api/jobs/{job_id}")
    async def job_detail(job_id: str) -> JSONResponse:
        if not jobs_enabled:
            raise HTTPException(status_code=404, detail="jobs panel disabled")
        job_dir = jobs_dir / job_id
        if not job_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        return JSONResponse({
            "summary": _summarize_job(job_dir),
            "trials": _flatten_trials(job_dir),
        })

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--switchyard-url", default="http://127.0.0.1:4000")
    ap.add_argument(
        "--jobs-dir",
        type=Path,
        default=Path("benchmark/jobs"),
        help="Harbor jobs directory; pass empty string to disable the panel",
    )
    args = ap.parse_args()
    jobs_dir = args.jobs_dir
    if str(jobs_dir) in ("", "-", "none", "None"):
        jobs_dir = None
    elif not jobs_dir.is_dir():
        print(f"Error: --jobs-dir {jobs_dir} does not exist", file=sys.stderr)
        sys.exit(1)
    else:
        jobs_dir = jobs_dir.resolve()
    app = build_app(args.switchyard_url, jobs_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
