# TerminalBench 2.0 Run Results

Committed snapshots of every TB 2.0 run driven by
[`benchmark/run_terminal_bench_harbor.sh`](../../benchmark/run_terminal_bench_harbor.sh).
Meant to give the team a shared, reviewable history — push your run here,
others pull and compare.

## Layout

```
reports/tb_runs/
├── README.md                       <- this file
└── YYYY-MM-DD_HH-MM-SS/            <- one directory per run
    ├── stats.json                  <- router stats + cost estimate + _meta
    └── harbor_result.json          <- Harbor per-task pass/fail (copied from jobs/<ts>/result.json)
```

The timestamp matches the `TIMESTAMP` the harness records in `stats.json._meta`
(and also the `timestamp` the helper prints at the end of the run).

## What's in each file

### `stats.json`

Produced by `benchmark/run_terminal_bench_harbor.sh` from the live
`GET /v1/routing/stats` payload at the end of a run, with a pre-computed
cost estimate appended. Top-level keys:

- `total_requests`, `total_tokens` — router totals
- `tiers.strong`, `tiers.weak` — per-tier `{model, calls, request_pct, total_tokens, token_pct}`
- `models.<name>` — per-model token breakdown (`prompt_tokens`, `completion_tokens`,
  `cached_tokens`, `cache_creation_tokens`, `token_pct`)
- `cost_estimate` — USD totals from `nemo_switchyard.core.cost_estimator.estimate_cost`
- `_meta` — `timestamp`, `strong_probability`, dataset / agent / model,
  `n_concurrent`, `client_reasoning_effort` (Harbor-side knob), `harbor_exit_code`,
  `git_branch`, `git_commit`, `git_dirty`, `hostname`, `user`, Python version
- `_server_config` — immutable launch config the server was running under:
  `preset` (or null), `strong_probability`, `enable_stats`, `switchyard_version`,
  and per-tier `strong.{model, backend_format, reasoning_effort, max_output_tokens,
  base_url, has_api_key}` / `weak.{...}`. Written by the server and surfaced
  through `GET /v1/routing/stats`; this is the answer to "what did each tier
  actually run as?" — the bug vector that routed Opus 4.7 through the OpenAI
  Chat Completions path would show as `strong.backend_format="openai"` on an
  `aws/anthropic/*` model

### `harbor_result.json`

A copy of `jobs/<harbor_timestamp>/result.json` — Harbor's own per-task
pass/fail output. Key fields to skim:

- `stats.evals.<agent__model__dataset>.n_trials`, `.n_errors`,
  `.metrics[0].mean` (the overall score)
- `n_total_trials` — total tasks attempted

The bulky per-task trial logs, terminal recordings, and shell dumps under
`jobs/<harbor_timestamp>/` are **not** committed (they're gitignored by
`jobs/**/*.*`). If you need them, they remain on the host that ran the bench.

## Contributing a run

After a TB 2.0 run finishes, the harness prints a one-liner reminder.
Manual flow:

```bash
TS=<the timestamp the script printed>
git add reports/tb_runs/${TS}
git commit -m "tb_runs: ${TS} — <short description, e.g. 'gpt-5.2 vs nemotron-3-super-v3 @ p=0.7'>"
git push
```

## Reviewing runs

```bash
# Show the config + score of the latest run
LATEST=$(ls -td reports/tb_runs/20*/ | head -1)
jq '{meta: ._meta, cost: .cost_estimate.total_cost, tiers: .tiers}' "${LATEST}stats.json"
jq '.stats.evals | to_entries[0].value | {n_trials, n_errors, score: .metrics[0].mean}' "${LATEST}harbor_result.json"

# Compare all committed runs at a glance
for d in reports/tb_runs/20*/; do
    python3 -c "
import json, sys
stats = json.load(open('${d}stats.json'))
m = stats['_meta']
cost = stats.get('cost_estimate', {}).get('total_cost', 0.0)
try:
    result = json.load(open('${d}harbor_result.json'))
    ev = next(iter(result['stats']['evals'].values()))
    score = ev['metrics'][0]['mean']
    n = ev['n_trials']
except (FileNotFoundError, KeyError, StopIteration):
    score, n = float('nan'), 0
print(f\"{m['timestamp']}  p={m.get('strong_probability', 'n/a')}  n={n:3d}  score={score:.2%}  cost=\${cost:.2f}  ({m.get('git_branch', '?')}@{m.get('git_commit', '?')})\")
"
done
```

## See also

- [`docs/terminal_bench_testing.md`](../../docs/terminal_bench_testing.md) — full TB 2.0 testing guide
- [`.claude/skills/run-tb-experiment/SKILL.md`](../../.claude/skills/run-tb-experiment/SKILL.md) — agent skill that drives the full flow
- [`benchmark/run_terminal_bench_harbor.sh`](../../benchmark/run_terminal_bench_harbor.sh) — the harness itself
