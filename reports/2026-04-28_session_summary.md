# 2026-04-28 — Session summary

> Working session covering the **Basic Local Coding Agent UX** milestones (parent: SWITCH-161) and one full TerminalBench 2.0 measurement of Nemotron Super v3 on the public NVIDIA Inference Hub. Captured in a single report so the artifacts, findings, and open questions are recoverable without replaying the conversation.
>
> **Author:** Lin Jia (`linj@nvidia.com`) · **Date:** 2026-04-28 (UTC)
> **Branches:** `linj_command_smoke` → merged main → pushed (MR !163); `linj_refactor_22` → created off latest main, ready for next work
> **Repo HEAD when session started:** `dcd9324` (`fix: TB2.0 sweep correctness — opus_47 routing, session_id, streaming usage`)
> **Repo HEAD when session ended on `main`:** `a9cbb7b`

## 1. Linear tickets filed

### SWITCH-173 — Add `verify proxy|claude|codex` smoke-test subcommands

- **Project:** Basic Local Coding Agent UX
- **Milestone:** MVP Docs & Validation (target 2026-04-28)
- **Parent:** SWITCH-161 (Document and smoke-test Basic Local Coding Agent UX)
- **Status:** In Progress · **Priority:** Urgent · **Assignee:** Lin Jia
- **Branch:** `linj_command_smoke`

Captures the work on the `linj_command_smoke` branch: a sequenced pass/fail checklist as a first-class CLI subcommand of the V2 server (`nemo-switchyard verify {proxy,claude,codex}`) so users — and CI — can prove a fresh Switchyard install works end-to-end against their backend in seconds. The same binary doubles as our offline e2e production gate via `tests/offline_production_tests/v2/test_verify_e2e.py`.

The ticket description was iterated three times during the session to keep it accurate to the branch state:

1. Initial filing — described the verify subcommands, scope, acceptance criteria.
2. Added full `git log main..linj_command_smoke` commit table with per-file line counts (one commit, +2798 / -0 across 4 files).
3. Added a "Working-tree changes not yet committed" subsection capturing the +10 / -8 cleanup in `_diagnose_credential_resolution` (variable rename + drop of a redundant `isinstance(section, Mapping)` check that `load_secrets` already enforces via the `SecretsFile` type).

After the session, the branch had three commits ahead of main (`46beae0`, `52272d1`, `48669c6`), all merged into the same MR (`!163`).

### SWITCH-177 — Announce Switchyard for Claude Code & Codex on Inference Hub

- **Project:** Basic Local Coding Agent UX
- **Milestone:** Internal Announcement (target 2026-04-29 — **tomorrow**)
- **Status:** In Progress · **Priority:** Urgent · **Assignee:** Lin Jia

Tracks the company-wide internal announcement that any NVIDIAN can use Claude Code or Codex against models hosted on NVIDIA Inference Hub via Switchyard. Out-of-scope items called out explicitly to head off scope creep:

- External (customer / press) announcement.
- Performance numbers vs frontier (the 0.360 Nemotron-Super-on-NIM figure from this session is *not* in the announcement draft — the announcement is about availability, not benchmarking).
- `/metrics` skill / per-user-cost dashboard.
- A fully non-technical PM-only cut.

Acceptance criteria are a checkbox list including: Scot/Ryan sign-off, `#nemo-switchyard` Slack channel exists, all "How to start" commands verified end-to-end on clean macOS+Linux envs, Inference Hub model strings re-validated, posted by 2026-04-29, at least one follow-up amplification scheduled.

## 2. Branch operations

### `linj_command_smoke` — merged main, pushed

Three commits behind / two ahead at session start. Steps performed:

1. `git fetch origin main:main` — fast-forwarded local main from `dcd9324` → `884afff`.
2. `git merge main --no-edit` — `ort` strategy auto-resolved the only overlapping file (`nemo_switchyard/foundation/server/launch_claude.py`); 11 files / +690 / -13 pulled in (`ResourceCache`, processor lifecycle hooks, the `launch_claude` proxy-URL/stats-curl fix).
3. `uv run ruff check .` — all checks passed (project gate before push).
4. `git push origin linj_command_smoke` — pushed `46beae0..92fb7b1`. MR !163 picked up the merge commit automatically.

### `linj_refactor_22` — created off latest main, pushed with upstream

After merging main into `linj_command_smoke`, switched to main and pulled to pick up three more commits that had landed during the session (`884afff` → `a9cbb7b`). Then:

```
git checkout -b linj_refactor_22
git push -u origin linj_refactor_22
```

Branch is empty, tracking `origin/linj_refactor_22`, ready for the next round of refactor work.

### MR title and description for `linj_command_smoke`

Generated a GitLab MR title (`Add \`verify proxy|claude|codex\` smoke-test subcommands`, 54 chars) and a structured description with:

- Closing keyword for Linear (SWITCH-173) + parent + milestone reference.
- Per-subcommand summary of what each verify mode does.
- Files changed, with line counts.
- Test-plan checkboxes (deliberately unchecked, to be ticked by reviewer as smokes run).
- Notes flagging the uncommitted cleanup that should fold into a follow-up commit before merge.

## 3. Documentation work — announcement draft

Created and iterated on `docs/announcement_switchyard_for_coding_agents.md` through ten distinct revisions during the session. Final form is **leadership-facing**, **non-technical**, **bullet-based**, with a concrete five-step "How to start" walkthrough for any NVIDIAN with a terminal.

The journey, summarised so future-me can find the artifact:

1. **Engineer-facing first cut** — long-form prose, code-fenced commands, preset table, full technical pitch (`pip install`, `--strong-probability`, etc.).
2. **Leadership rewrite** — non-technical prose, no commands or tables, lead with cost / model choice / data sovereignty / observability framing.
3. **Bullet-ification + concrete "How to start"** — the ask was to be *both* leadership-friendly *and* actionable. Resolved with leadership framing at the top followed by an explicit five-step `git clone` → `./setup.sh` → `nemo-switchyard verify proxy` → `nemo-switchyard launch claude|codex` walkthrough.
4. **Removed "The ask" section, promoted `#nemo-switchyard` Slack** — the announcement now focuses on availability and amplification path instead of asking leadership for endorsement explicitly.
5. **Removed Status section** — drove the doc to a tighter "What is Switchyard / What it lets NVIDIANs do / Why it matters / How to start / Contacts" five-section flow.
6. **Tightened "What is Switchyard"** — final two-bullet form leads with **central control plane for LLM traffic** and the consequence: every coding-assistant request flows through one library, so NVIDIA can route, enforce policy, capture logs, and switch backends without users changing tools.
7. **Team section under Contacts** — pulled regular contributors from `git log` (last 6 months, identity-deduplicated): Lin Jia (370 commits, tech lead), Eric Liu (98), Nachiket Bhatt (34), Sabhatina Palani Selvam (22). Managers: Scot Junkin, Ryan Leary.

The final doc is ~80 lines, primarily bullets, no tables, no jargon.

## 4. TerminalBench 2.0 experiment — Nemotron Super v3 all-weak

The substantive measurement of the session. Goal: produce a defensible single-model score for Nemotron 3 Super on TB2.0 via the public NVIDIA Inference Hub endpoint, using the `terminus-2` agent (Anthropic's published methodology) and the empirically-best knob settings from the existing `run-tb-experiment` skill.

### Configuration (final, run 3)

```
Strong model:             aws/anthropic/bedrock-claude-opus-4-7   (cosmetic — never fires at p=0.0)
Weak model:               nvidia/nvidia/nemotron-3-super-v3
Strong backend format:    anthropic
Weak backend format:      openai
Strong probability:       0.0    ← all-weak
Strong reasoning effort:  disabled
Weak reasoning effort:    disabled
Strong max output tokens: 128000
Weak max output tokens:   16384  ← key fix; see run-1 analysis
Client reasoning effort:  disabled
Port:                     4000
Agent:                    terminus-2
Harbor model:             openai/gpt-5.2     (per known-limitation; cosmetic at p=0.0)
Dataset:                  terminal-bench@2.0
Concurrency:              4
Max retries:              2
Agent timeout multiplier: 2.0
```

### The journey to a successful run

**Run 1 — total failure, output-cap collapse.** Started with the skill's default `--weak-max-output-tokens 128000`. Every Nemotron call 400ed with:

> *You passed 3073 input tokens and requested 128000 output tokens. However, the model's context length is only 131072 tokens, resulting in a maximum input length of 3072 tokens.*

Cause: Nemotron Super's NIM endpoint enforces a 131,072-token total budget shared between input and output (more on this in §5). Reserving 128,000 for output collapses the input cap to 3,072 — every TB2.0 task's prompt blows past it on turn 1. Aborted within minutes.

**Run 2 — different failure, docker-network exhaustion.** Restarted with `--weak-max-output-tokens 16384` (~115k tokens for input, well into useful territory). The router came up healthy, harbor pre-flight passed, but **router stats stayed at zero** even after 36 minutes of wall time. Investigation:

- `jobs/2026-04-28__00-07-18/` was created with 94 task subdirs.
- *Every* task subdir contained an `exception.txt` — none had reached the agent loop.
- The exception was at `harbor.environments.docker.docker:start()`:

  > *Error response from daemon: all predefined address pools have been fully subnetted*

Docker's default subnet pool (default ~30 `/16` networks in a `/8` RFC1918 range) was exhausted from accumulated stale TB2.0 task networks across prior runs. Fixed with:

```
docker network prune -f         # 33 networks → 6 (27 stale freed)
docker rm -f <orphan TB containers>
docker network prune -f         # final cleanup, 6 → 3 (only defaults)
```

Two zombie task containers (`build-pmars__8j4tlf5-main-1`, `sanitize-git-repo__2j44xpz-main-1`) had been running 51 minutes after the harbor parent was killed in run 2; they were the orphans holding the last two task networks open. `docker rm -f` cleaned them.

**Run 3 — success.** Same 16k output cap, but with docker subnet headroom this time. Bench completed in 6h 56m 10s, exit 0. Real LLM traffic flowed through the router — 4,929 turns, 202.4M tokens.

### Final results

| Metric | Value |
|---|---|
| **Score** | **0.360** (32 of 89 attempts passed; mean computed over all 89 including exceptions as 0) |
| Trials with parsed verdict | 83 (32 passed + 51 failed) |
| Trials with exceptions | 11 (6 BadRequestError + 5 AgentTimeoutError) |
| Total turns | 4,929 (100% weak tier — strong never fired at p=0.0) |
| Total tokens | 202,421,833 (prompt: 196,756,247 / completion: 5,665,586) |
| **Total cost** | **$22.51** (input $19.68 + output $2.83) |
| Wall time | 6h 56m 10s |
| Per-trial cost | ≈$0.27 |
| Per-trial mean turns | ≈59 |
| Per-trial mean prompt tokens | ≈2.36M (cumulative across all turns) |

**Reference points** for interpretation:

| Configuration | Score | Notes |
|---|---:|---|
| Anthropic published — Opus 4.7, terminus-2, thinking=disabled, k=5 averaged | 0.694 | Frontier baseline, direct methodology match |
| Switchyard 2026-04-25 — Opus 4.6, terminus-2, thinking=disabled, retries=2, timeout×2.0 | 0.708 | Matches Anthropic's methodology (k=1 single trial; honest framing is "matched", not "outperformed") |
| **This run — Nemotron Super v3, all-weak, same harness/knobs** | **0.360** | ~52% of frontier Opus on TB2.0 |

**Failure-mode breakdown of the 11 exceptions:**

- **6 × BadRequestError** — all at exactly `input=114,689 + max_output=16,384 = 131,073 tokens`, one over NIM's hard ceiling. These are the predicted multi-turn context-wall failures from accumulated conversation history. See §5 for why this is a NIM deployment property, not a model property.
- **5 × AgentTimeoutError** — standard TB2.0 task-budget-exceeded failures. The `--agent-timeout-multiplier 2.0` already widens these by 2× over Anthropic's published methodology; the remaining timeouts are tasks where Nemotron simply doesn't finish in 2× the published task budget.

### Artifacts

- `reports/tb_runs/2026-04-28_07-50-14/stats.json` — per-tier and per-model stats payload, including `_meta` (git branch/commit/dirty, strong_probability, harbor exit code, etc.), `_server_config` (per-tier model + backend_format + reasoning_effort + max_output_tokens + base_url, switchyard_version), and `cost_estimate`.
- `reports/tb_runs/2026-04-28_07-50-14/harbor_result.json` — Harbor's per-task pass/fail with `parser_metrics`.

Suggested commit message:

```
tb_runs: 2026-04-28_07-50-14 — Nemotron Super v3 all-weak, p=0.0, 0.360 / $22.51 / 7h
```

## 5. Technical research — NIM 131K context cap

### The two ceilings

The session uncovered an important distinction between **what the model can do** and **what the deployed endpoint will accept**:

- **Model architecture (weights):** Nemotron Super v3 is designed for **1,048,576 tokens (1M)**. The Mamba-2 hybrid backbone scales linearly in sequence length — the entire point of the architecture is keeping long agentic sessions live without truncation. Marketing leads with this number.
- **NIM API deployment (public Inference Hub):** Hard cap of **131,072 tokens** on `input_tokens + max_output_tokens`. Anything above this returns HTTP 400. This is a *deployment* decision by the team running `inference-api.nvidia.com`, **not** a model limitation.

The error message NIM returns is misleading on this point — it says *"the model's context length is only 131072 tokens"* — but what it really means is *"this NIM deployment has been configured to cap the served context at 131072."* The weights themselves can do 1M.

### Why the gap exists

- **KV-cache memory.** Even with NVIDIA's NVFP4 KV-cache compression (which roughly doubles effective context per fixed GPU memory), 1M-token sessions still cost hundreds of GB of HBM per concurrent request. A shared multi-tenant endpoint cannot realistically allocate that for arbitrary users.
- **Industry-standard ceiling.** `131,072 = 128 × 1024` matches the typical "long-context" cap across most peer hosted endpoints (older Anthropic Claude tiers, OpenAI before GPT-4.1, most vLLM defaults).
- **Quality vs raw acceptance.** Independent reports note **inconsistent answers starting around ~96K tokens** of input on Nemotron Super, even when the API would accept more. The NIM cap roughly matches the practical quality cliff anyway.

### How the rejection works (verified empirically this session)

NIM enforces the cap as a **pre-flight reservation check**, not a runtime check:

1. NIM sums `input_tokens + max_output_tokens` (or `max_completion_tokens`) at request-validation time, before generation starts.
2. If the sum exceeds 131,072, NIM returns HTTP 400 BadRequestError immediately. No truncation, no summarization fallback, no soft cap.
3. The request fails; for terminus-2 (which doesn't summarize chat history), the entire task aborts at that turn.

Practical consequences observed:

- **The cap counts what you *ask for*, not what gets generated.** Reserving `max_tokens=16384` consumes 16,384 of the 131,072-token budget regardless of whether the model actually generates that many.
- **Lowering `max_output_tokens` is the only client-side knob that buys input headroom.** Run 1 (128k cap → 3,072-token input ceiling) failed every call; run 3 (16k cap → 114,688-token input ceiling) cleared most calls but lost 6/89 to long-history overflow; an 8k cap would push the input ceiling to 122,880 and likely recover ~half of those 6 failures.
- **No mid-conversation recovery is possible** because the rejection happens at validation, not during generation. The only mitigation for long-running agentic tasks is harness-level summarization of chat history (which terminus-2 lacks; Claude Code and some others have it).
- **NIM-specific behavior.** Other OpenAI-compatible servers (vLLM with `--max-model-len` and auto-truncate, LiteLLM with `drop_params=True`) silently truncate the prompt instead. NIM does not — it errors loud, which is friendlier for benchmark integrity.

### Implications for benchmarking Nemotron

The 0.360 score for Nemotron Super v3 on TB2.0 is best read as **"Nemotron Super v3 *as served on the public NVIDIA Inference Hub today*"** rather than "Nemotron Super v3 ceiling." A dedicated 1M-context Nemotron deployment (bare-metal NIM, self-hosted vLLM with the published `config.json` extended via RoPE scaling, or a different inference provider) would not exhibit the 6 context-wall failures we saw. The honest framing for any chart that uses this number:

> Nemotron Super v3, terminus-2, thinking=disabled, NVIDIA Inference Hub, max_output=16384 → 0.360 (n=89, 6 trials lost to NIM 131K cap)

### Sources cited during the research

- [Nemotron 3 Super – Unsloth Documentation](https://unsloth.ai/docs/models/nemotron-3-super)
- [Actual context length discussion (Nemotron-3-Nano, same NIM caps) — Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/discussions/12)
- [Nemotron 3 Super with Agentic Coding Tools – NVIDIA docs](https://docs.nvidia.com/nemotron/nightly/usage-cookbook/Nemotron-3-Super/OpenScaffoldingResources/README.html)
- [Introducing Nemotron 3 Super – NVIDIA Technical Blog](https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/)
- [Nemotron 3 Super (free) – OpenRouter pricing/providers](https://openrouter.ai/nvidia/nemotron-3-super-120b-a12b:free)
- [Saiyam Pathak — running on DGX Spark, 96K-token quality degradation](https://saiyampathak.medium.com/heres-what-i-learned-about-nemotron-3-super-i-ran-a-120b-parameter-model-on-nvidia-dgx-spark-fc5b3be12ae1)

## 6. Operational lessons / followups

### Update the run-tb-experiment skill

The skill's parameter table currently defaults `weak_max_output_tokens` to **128000**, which is correct for Opus-on-Bedrock (200K context window) but **catastrophic for Nemotron** (131K NIM cap collapses input to 3,072). Recommended skill change:

- Either drop the default to **16384** universally (safe for both Opus and Nemotron), or
- Add a per-model lookup of "context_cap" with `weak_max_output_tokens = min(skill_default, context_cap - 16k)`.

The skill *did* describe the 131K cap in the "weak_reasoning_effort is mostly a no-op on the open-source tiers" section, but the operational consequence (don't reserve 128k output on a 131k-cap model) was not surfaced in the parameter defaults, so this run failed twice before it succeeded. Worth filing as a separate skill bug.

### Add docker-network sanity check to the bench script

`benchmark/run_terminal_bench_harbor.sh` should pre-flight `docker network ls | wc -l` (or `docker network prune -f` outright) before launching a long bench. Saved 36 minutes of empty wall time in run 2 once we discovered the failure mode; trivial to prevent next time. Optional: also `docker ps` for orphan TB containers from prior killed runs.

### Re-validate Inference Hub model strings before the announcement

The announcement draft references `openai/openai/gpt-5.2`, `nvidia/moonshotai/kimi-k2.5`, and `nvidia/nvidia/nemotron-super`. Hub model paths drift; the announcement is the first time many readers will type these. Run `nemo-switchyard verify proxy --model …` against each before publishing.

### Create `#nemo-switchyard` Slack channel

The announcement draft links there as the primary support channel. Broken link on day 1 is a bad first impression — must exist and be publicly joinable before posting.

### Followup benchmark: Nemotron with `--weak-max-output-tokens 8192`

To confirm or refute the hypothesis that ~half the 6 BadRequestError failures recover at a tighter output cap (122,880 input ceiling vs 114,688). 8k is still plenty for terminus-2's per-turn writes (commands, code edits — not essays). Cheap experiment, ~7h wall, ~$22.

### Followup benchmark: Nemotron with `n_attempts=5` for variance

The 0.360 figure is a single trial; Anthropic's published 0.694 is k=5 averaged. To make a defensible side-by-side claim, we'd want at least k=3 for Nemotron. Multiplies wall time and cost by 3–5× though.

## 7. Memory updates worth considering

These were observed during the session and worth seeding into the persistent memory system if not already there:

- **Project memory:** `weak_max_output_tokens=128000` skill default is unsafe for any model whose context window is ≤ 200K. Always check the served-model's NIM-deployment context cap before launching a TB run.
- **Project memory:** Docker network exhaustion is a real failure mode on this workstation. Run `docker network prune -f` before every multi-hour TB sweep, and add the same as a pre-flight to `run_terminal_bench_harbor.sh`.
- **Project memory:** The public NVIDIA Inference Hub endpoint caps Nemotron Super v3 at 131,072 tokens shared (input + max_output) regardless of the model's 1M architectural window. NIM throws a hard HTTP 400 on overrun; no truncation. For benchmarks that care about the model's true ceiling, use a dedicated deployment.
- **Reference memory:** TB2.0 single-model run via `run-tb-experiment` skill, `terminal-bench@2.0` dataset, terminus-2 agent, max_retries=2, timeout×2.0, `-n 4` concurrency: ~7h wall on this workstation, ~5,000 turns, ~200M tokens for an all-weak (no Opus) run. Useful as a baseline cost/time estimate.
