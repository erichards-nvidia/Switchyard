# Agent Harness Support

Coding-agent harnesses supported by Switchyard, with the client versions known to work.

## Supported versions

| Harness | Supported version | Inbound format |
|---------|-------------------|----------------|
| Claude Code | 2.1.162 | Anthropic Messages |
| Codex | 0.137.0 | OpenAI |
| OpenClaw | 2026.6.1 | OpenAI |

Other versions may work but are not tested.

## Model requirements for agent harnesses

Agent harnesses require **simultaneous streaming and tool calling**. The launcher selects
a validated route by default; use `--model` or a routing-profile YAML for alternatives:

```bash
switchyard launch claude                                      # validated default
switchyard launch claude --model nvidia/moonshotai/kimi-k2.5 # single-model override
switchyard --routing-profiles routes.yaml -- launch claude   # YAML route bundle
```

If you pass `--model` explicitly, verify the model supports streaming + tool calling
together before reporting issues.

### Troubleshooting: agent stalls or produces no output

**Symptom:** No output, no error. Model returns HTTP 200 with `finish_reason=stop` but
empty content and no tool calls.

**Cause:** The model does not support streaming and tool calling simultaneously — a model
capability gap, not a Switchyard bug. Small/quantised models are more likely to fail, but
size is not a guarantee either way.

**Diagnose:**

1. If you used `--model`, probe it directly (bypassing Switchyard) with a streaming +
   tool calling request. An empty upstream response confirms the model is the cause.
2. Switch to the validated default route. If that works, the issue is model-specific.

In the passthrough path, Switchyard forwards the empty response as-is. Other routing
modes (planner, classifier) treat empty completions as errors and will surface them
explicitly.
