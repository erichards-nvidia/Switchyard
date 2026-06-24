# LLM Classifier Routing

LLM classifier routing asks a classifier model to analyze each request and
return a structured routing verdict. Switchyard then maps that verdict to a
`weak` or `strong` backend.

Use it when routing should depend on request content, tool use, context needs,
or risk level instead of a fixed traffic split.

## Algorithm

For each request, Switchyard:

1. Builds a compact summary of the incoming request.
2. Sends the summary to the classifier model.
3. Receives structured JSON with a tier recommendation, confidence, abstain
   flag, and profile-specific routing signals.
4. Converts those signals into an internal policy tier: `simple`, `medium`,
   `complex`, or `reasoning`.
5. Maps the policy tier to `weak` or `strong`.

Low-confidence, abstain, missing, or malformed classifier results use the
route's default tier. In the built-in two-tier profiles, that default is
`strong`.

The classifier's tier recommendation is recorded, but the routing decision is
made from the full structured signal set. This keeps the policy deterministic
and auditable.

## Profiles

Start by choosing a profile. The profile controls two things:

- the classifier schema, meaning the JSON fields the classifier returns
- the routing policy, meaning how those fields map to `weak` or `strong`

You do not configure the schema fields in YAML. Switchyard asks the classifier
to fill them for each request.

| Profile | Use for | Routing policy |
|---|---|---|
| `general` | Mixed chat/API traffic | Conservative: `simple` routes to `weak`; `medium`, `complex`, and `reasoning` route to `strong`. |
| `coding_agent` | Claude Code, Codex, Cursor-style agents | `simple` and `medium` route to `weak`; `complex` and `reasoning` route to `strong`. Multi-step tool-planning turns can escalate to `strong`. |
| `openclaw` | OpenClaw personal-assistant traffic | `simple` and `medium` route to `weak`; `complex` and `reasoning` route to `strong`. Tool orchestration and high-risk external actions can escalate to `strong`. |

For coding-agent traffic, start with `profile: coding_agent`.

## Classifier Schema

The classifier response is structured JSON, not free-form text. This section
shows what each profile asks the classifier to return.

Every profile returns these base fields:

| Field | Values | Purpose |
|---|---|---|
| `recommended_tier` | `simple`, `medium`, `complex`, `reasoning` | Classifier's direct tier recommendation. Recorded, but not used alone. |
| `confidence` | `0.0` to `1.0` | Values below `classifier.min_confidence` fall back to the default tier. |
| `abstain` | `true` / `false` | Explicit "not enough information" marker. Abstains fall back to the default tier. |

The selected `profile` adds a schema for the traffic type.

### `general`

Use for mixed chat/API traffic.

| Field | Values | Purpose |
|---|---|
| `task_type` | `chat`, `summarization`, `extraction`, `translation`, `coding`, `debugging`, `math`, `planning`, `creative_writing`, `agentic_task`, `research`, `data_analysis`, `other` | Identifies the broad request family. |
| `complexity` | `simple`, `medium`, `complex`, `reasoning` | Main capability estimate. |
| `reasoning_depth` | `none`, `light`, `multi_step`, `deep` | Distinguishes shallow tasks from multi-step reasoning. |
| `tool_planning_required` | `true` / `false` | Marks requests that need tool orchestration. |
| `precision_requirement` | `low`, `medium`, `high` | Captures how costly small mistakes are. |
| `context_dependency` | `latest_message`, `conversation`, `external_context` | Captures how much context the backend model needs. |
| `structured_output_risk` | `low`, `medium`, `high` | Marks requests where malformed output is costly. |
| `reason_code` | `simple_qa`, `summarization`, `extraction`, `translation`, `coding_simple`, `coding_complex`, `debugging`, `math_reasoning`, `tool_agentic`, `long_context`, `structured_output`, `creative_generation`, `research_synthesis`, `ambiguous`, `other` | Stable audit reason for the classifier output. |

### `coding_agent`

Use for Claude Code, Codex, Cursor-style agents, and similar coding loops.

| Field | Values | Purpose |
|---|---|---|
| `turn_type` | `chitchat`, `planning`, `exploration`, `edit`, `debug`, `explanation`, `clarification`, `summarize` | Identifies what the agent is doing this turn. |
| `code_modification_scope` | `none`, `single_line`, `function`, `file`, `multi_file`, `cross_module` | Estimates the blast radius of expected code changes. |
| `tool_call_count_estimate` | Non-negative integer | Estimates tool-call count for this turn. |
| `requires_codebase_context` | `true` / `false` | Marks turns that need repository context. |

### `openclaw`

Use for OpenClaw personal-assistant traffic.

| Field | Values | Purpose |
|---|---|---|
| `turn_type` | `chitchat`, `lookup`, `memory_recall`, `planning`, `tool_orchestration`, `action`, `explanation`, `clarification` | Identifies what the assistant is doing this message. |
| `tool_call_count_estimate` | Non-negative integer | Estimates tool-call count for this message. |
| `memory_dependency` | `none`, `light`, `heavy` | Captures how much long-term memory is needed. |
| `external_action_required` | `true` / `false` | Marks actions visible outside the model response. |
| `precision_requirement` | `low`, `medium`, `high` | Captures how costly small mistakes are. |
| `ambiguity` | `low`, `medium`, `high` | Captures whether the message is under-specified. |
| `channel_kind` | `casual`, `deliberate` | Captures the channel posture used by the OpenClaw profile. |

## Routing Policy

The policy is intentionally one-way toward safety:

- `general` treats anything above `simple` as `strong`.
- `coding_agent` and `openclaw` allow `medium` traffic to use `weak`, but still
  escalate `complex` and `reasoning` traffic.
- Low-confidence or abstained classifier outputs use `strong`.
- When enabled by the profile, confident classifier recommendations can only
  bump `simple`/`medium` traffic upward to `complex`/`reasoning`; they do not
  demote traffic.
- Tool-planning escalation is also one-way: it can move a turn to `strong`, but
  never from `strong` to `weak`.

## Enable It

Use routing profiles YAML. Set `type: deterministic` on the route to enable
LLM classifier routing, and set `profile` to choose the classifier schema and
routing policy:

```yaml
defaults:
  api_key: ${NVIDIA_API_KEY}
  base_url: https://inference-api.nvidia.com/v1
  format: openai

routes:
  smart:
    type: deterministic
    profile: coding_agent
    fallback_target_on_evict: strong
    strong:
      model: nvidia/moonshotai/kimi-k2.5
    weak:
      model: nvidia/nvidia/nemotron-3-super-v3
    classifier:
      model: gcp/google/gemini-3.5-flash
      api_key: ${NVIDIA_API_KEY}
      base_url: https://inference-api.nvidia.com/v1
      min_confidence: 0.6
      recent_turn_window: 4
      max_request_chars: 16000
```

Run it with server mode or a launcher:

```bash
switchyard --routing-profiles routes.yaml -- serve --port 4000
switchyard --routing-profiles routes.yaml -- launch claude
```

The route id (`smart`) is the model id clients select when they want
classifier-based routing.

Key fields:

- `type: deterministic` selects LLM classifier routing.
- `profile: coding_agent` selects the coding-agent classifier schema and policy.
- `classifier` configures the model used only for classification.
- `strong` and `weak` configure the backend models that receive routed traffic.

## Useful Options

| Option | Use it when |
|---|---|
| `classifier.min_confidence` | You want low-confidence classifier results to fall back to `strong`. |
| `classifier.recent_turn_window` | The classifier needs recent tool or conversation context. |
| `classifier.max_request_chars` | You want to cap classifier prompt size. |
| `session_affinity` | You want confident conversations to stay on one tier. See [Sticky Routing](sticky_routing.md). |

If classifier cost is too high, enable sticky routing or use
[Cascade Routing](cascade_routing.md), which can route many turns without an
extra classifier call.
