# Harness and Model Compatibility

Switchyard sits between developer harnesses, provider APIs, and model
deployments. That makes it a good place to route, translate, log, and
measure traffic, but it does **not** make every harness/model pair
equivalent.

This page documents compatibility classes we already know about. The
goal is to make failures recognizable and give operators a practical
mitigation, not to promise a complete support matrix for every model.

## Mental Model

Most failures fall on one of three axes:

| Axis | Question | Example |
|------|----------|---------|
| Harness behavior | What does the client send? | Claude Code injects MCP tools and Anthropic thinking fields. |
| Wire format | Which API shape reaches the backend? | OpenAI Chat, OpenAI Responses, or Anthropic Messages. |
| Model/provider capability | What does that deployment accept? | Bedrock Opus 4.7 rejects legacy `thinking.type=enabled`. |

Keep these decisions separate. For example, `BackendFormat.AUTO`
should resolve transport format. It should not also guess the correct
Anthropic thinking mode for every model.

## Quick Rules

| If you see... | Start here |
|---------------|------------|
| A 400 mentioning `thinking`, `output_config`, or `reasoning_effort` | Check the thinking/reasoning mode and wire format. |
| A 400 mentioning context length, prompt length, or max tokens | Lower output-token fallback, choose a larger-context model, or trim harness history. |
| A 400 mentioning tool names or schemas | Check Bedrock limits and JSON Schema compatibility. |
| Tool calls work on one model but not another | Compare tool schema, tool-choice mode, and transcript format. |
| Usage/cost stats look wrong | Check streaming usage support and provider token accounting fields. |

## Known Compatibility Classes

### Context Window and Token Budget

Harnesses can send long histories, tool definitions, cached content,
or large system prompts. Models also differ in how they count context
and output reservations.

| Symptom | Common cause | Mitigation |
|---------|--------------|------------|
| `maximum context length`, `input + max_tokens`, or prompt-too-long errors | Smaller context window than the original harness model, or strict `input + max_tokens <= context_window` enforcement | Lower `--*-max-output-tokens`, trim history, use a larger-context model, or route long-context traffic to the strong tier. |
| Model produces tiny outputs | Backend defaulted to a small output cap | Set a backend tuning fallback such as `max_output_tokens`, but keep it below the model's strict context limit. |
| Works non-streaming on one provider but times out on another | Long-running non-streaming calls hit SDK/provider timeout behavior | Prefer streaming for long calls, or set an explicit timeout where supported. |

### System and Developer Prompt Placement

System instructions are not represented the same way across APIs.

| Format | System instruction shape |
|--------|--------------------------|
| OpenAI Chat | `system` or `developer` messages in `messages` |
| OpenAI Responses | top-level `instructions`, plus input items |
| Anthropic Messages | top-level `system` |

Compatibility issues:

- Some models only honor system prompts at the beginning of the
  conversation.
- Some providers reject system/developer messages after user turns.
- Translating between formats may move a system message to a different
  structural location.
- Harnesses may rely on system prompt precedence that a routed model
  does not implement the same way.

Mitigation:

- Keep system prompts stable and early.
- Prefer format-native routes for harnesses that depend heavily on
  system prompt behavior.
- When debugging behavior drift, test the same prompt without routing
  and compare the exact request body.

### Thinking and Reasoning Controls

Thinking support varies by model, provider, and API path.

| Mode | Wire shape | Notes |
|------|------------|-------|
| OpenAI reasoning effort | `reasoning_effort: "low" \| "medium" \| "high"` | OpenAI-style models generally top out at `high`. |
| Anthropic adaptive thinking | `thinking: {"type": "adaptive"}` plus `output_config.effort` | Required by some newer Claude deployments, including Opus 4.7 on Bedrock. |
| Anthropic legacy thinking | `thinking: {"type": "enabled", "budget_tokens": N}` | Rejected by newer deployments such as Opus 4.7. |
| Passthrough | Caller-supplied thinking fields are left alone | Useful when a harness/provider combination owns the shape. |
| Disabled | `thinking: {"type": "disabled"}` or stripped effort fields | Useful for cheap/fast weak tiers or unsupported models. |

Known failure modes:

- Hub-side Chat Completions translation can turn `reasoning_effort`
  into legacy Anthropic thinking. Newer Bedrock Claude deployments may
  reject that with `thinking.type.enabled is not supported`.
- Some older Claude-compatible deployments reject adaptive thinking.
- `xhigh` and `max` are Anthropic-side concepts and should not be sent
  through OpenAI Chat backends.
- Some provider paths reject `temperature=1.0` unless thinking is
  enabled or adaptive.

Mitigation:

- Keep transport auto-detection separate from thinking-mode selection.
- Use Anthropic-native wire format when the model requires native
  thinking fields.
- Use `reasoning_effort=None` / passthrough when the harness or model
  needs a custom thinking shape.
- Document model-specific thinking behavior when it cannot be safely
  inferred.

### Tool Name and Tool Schema Limits

Tool support is the biggest source of harness/model mismatch for
coding agents.

| Incompatibility | Symptom | Mitigation |
|-----------------|---------|------------|
| Bedrock tool-name length cap | 400 mentioning `toolSpec.name`; common with long MCP names such as `mcp__server__long_tool_name` | Prefer Azure-hosted Anthropic routes for Claude Code with MCP, or shorten MCP server/tool names. |
| JSON Schema subset differences | Tool schema rejected even though it works on another provider | Remove unsupported schema keywords, simplify nested schemas, avoid provider-specific strict mode unless required. |
| Tool-choice semantics differ | Model refuses tools, requires tools, or picks an unexpected tool | Test `auto`, `required`/`any`, and named tool-choice separately per provider. |
| Parallel tool-call behavior differs | Interleaved tool calls work in one format and fail in another | Prefer the harness's native format for complex tool-call workflows. |

### Tool-Call Transcript Translation

Tool transcripts are structurally different:

| Source format | Tool call representation |
|---------------|--------------------------|
| OpenAI Chat | assistant `tool_calls`, then `tool` messages |
| OpenAI Responses | `function_call` and `function_call_output` items |
| Anthropic Messages | `tool_use` and `tool_result` content blocks |

Switchyard translates the common cases, but some interactions are not
lossless:

- parallel tool calls,
- interleaved text and tool calls,
- image/document blocks inside tool results,
- provider-specific tool-call IDs,
- strict function-call output ordering.

Mitigation:

- For heavy tool use, prefer the wire format closest to the harness.
- Keep tool result content text-first when possible.
- Use smoke tests that exercise actual tool calls, not only plain chat.

### Transport Support Is Not Model Support

A provider can expose `/v1/messages` and `/v1/chat/completions` at the
same base URL, while individual model groups only work on one path.

| Symptom | Meaning |
|---------|---------|
| `/v1/messages` probe succeeds, but a selected model 400s or 404s | The endpoint exists, but that model group may not support native Anthropic calls. |
| Chat Completions works, native Anthropic fails | Use OpenAI wire format for that model, or configure an auto fallback. |
| Native Anthropic works, Chat Completions fails | Prefer `BackendFormat.ANTHROPIC`; avoid provider-side translation bugs. |

Mitigation:

- Resolve transport capability at backend construction or first use.
- Cache model/path compatibility per endpoint and model.
- Keep the user's explicit `backend_format` override available.

### Provider Beta and Anthropic-Native Fields

Harnesses can send provider-specific fields that are not universally
accepted:

- `context_management`,
- `container`,
- `cache_control`,
- prompt caching fields,
- `inference_geo`,
- provider beta flags,
- arbitrary harness metadata.

Known examples:

- Bedrock can reject Anthropic-native `context_management` with
  `Extra inputs are not permitted`.
- OpenAI SDKs reject unknown top-level kwargs unless they are routed
  through `extra_body`.
- Provider-side translation can silently drop fields before they reach
  the model.

Mitigation:

- Strip known-incompatible fields only when the compatibility issue is
  deterministic and documented.
- Route SDK-unknown but provider-accepted fields through `extra_body`.
- Prefer native format for provider-specific features like prompt
  caching.

### Sampling Parameter Conflicts

Sampling knobs are not portable.

| Parameter issue | Symptom | Mitigation |
|-----------------|---------|------------|
| `temperature` and `top_p` together | Some Bedrock paths reject the pair | Keep one knob; prefer the harness default unless the provider rejects it. |
| `temperature=1.0` with missing thinking config | Anthropic-compatible model rejects the request | Preserve or set compatible thinking mode, or lower temperature. |
| Unsupported penalties / seeds / logprobs | Unknown-parameter or unsupported-parameter errors | Strip or move to `extra_body` only for providers that accept them. |

### Streaming and Usage Reporting

Streaming protocols do not report usage consistently.

| Format | Streaming shape | Usage caveat |
|--------|-----------------|--------------|
| OpenAI Chat | chunk stream | final usage appears only when `stream_options.include_usage=true`. |
| OpenAI Responses | event stream | usage appears in response events if provider supports it. |
| Anthropic Messages | named SSE events | usage can arrive incrementally and in final events. |

Mitigation:

- Enable stream usage when the provider supports it.
- Treat zero usage on streams as an observability gap, not necessarily
  a model call failure.
- Validate routing with `/v1/routing/stats`, but confirm provider
  usage separately for billing-sensitive runs.

### Multimodal and Content Blocks

Text-only chat is the easiest path. Multimodal and structured content
are less portable.

Known risk areas:

- image blocks,
- document blocks,
- tool results containing non-text content,
- mixed text/image/tool content in one message,
- provider-specific content block metadata.

Mitigation:

- Prefer native provider format for multimodal traffic.
- Convert non-text tool-result content to JSON only when preserving
  recoverability is more important than model-native semantics.
- Document any lossy conversion in the route or benchmark notes.

### Token Accounting and Cost Fields

Providers report token usage differently.

| Field | Compatibility note |
|-------|--------------------|
| prompt/input tokens | May include user messages, system prompts, tool definitions, cache reads, and cache writes. |
| reasoning/thinking tokens | Not reported by every provider. |
| cached tokens | OpenAI and Anthropic use different field names and pricing models. |
| cache-creation tokens | Anthropic has a cache-write premium; many providers omit this field. |

Mitigation:

- Treat Switchyard cost as best-effort unless the provider exposes all
  required usage fields.
- Keep per-model pricing data explicit.
- Include raw provider usage in benchmark artifacts when possible.

### Harness Environment and Auth Behavior

Each harness has its own launch and auth conventions.

| Harness | Compatibility notes |
|---------|---------------------|
| Claude Code | Uses Anthropic env vars, can inject MCP tools, sends Anthropic-native features, and may display a model name separate from the routed backend model. |
| Codex | Uses an OpenAI-style provider config; Responses API traffic may be translated to Chat Completions. |
| Harbor / Terminus | May route through LiteLLM before reaching Switchyard, which can rewrite model IDs and thinking fields. |
| OpenCode | OpenAI-compatible traffic is usually straightforward, but tool schemas and streaming usage still vary by backend. |

Mitigation:

- Keep launcher env overrides scoped to the child process.
- Use `nemo-switchyard status` to confirm saved route and credential
  source.
- Use `nemo-switchyard verify proxy|claude|codex` before benchmarking.
- Capture the Switchyard debug log path from the launch banner.

## What Switchyard Should Solve

Switchyard should implement a compatibility behavior when all of these
are true:

- the failure is deterministic,
- the transformation is local and testable,
- the transformed request preserves user intent,
- the mitigation is safe across the affected provider path.

Examples:

- strip a known Bedrock-incompatible field,
- route SDK-unknown fields through `extra_body`,
- enable streaming usage when the caller did not opt out,
- select an Anthropic-native backend when the provider-side Chat
  translation is known to emit invalid thinking fields.

## What Switchyard Should Document

Switchyard should document, not hide, a compatibility issue when any of
these are true:

- the right behavior is model-specific,
- the provider changes behavior over time,
- mitigation would silently drop important harness semantics,
- the same field is valid on one provider path and invalid on another,
- the fallback changes quality, cost, or tool behavior.

Examples:

- adaptive vs legacy Anthropic thinking,
- MCP tool-name limits on Bedrock,
- tool schema subset differences,
- context-window and `input + max_tokens` differences,
- multimodal content lossiness.

## Debug Checklist

When a harness/model pair fails:

1. Re-run with `nemo-switchyard verify proxy` to confirm the backend
   credential and base URL work.
2. Confirm the actual model and tier in `/v1/routing/stats`.
3. Check whether the request used OpenAI Chat, OpenAI Responses, or
   Anthropic Messages.
4. Reduce the prompt to a plain text, no-tool request.
5. Add tools back one at a time.
6. Add reasoning/thinking controls back last.
7. Compare the error body against the compatibility classes above.

## Documentation Template for New Issues

When adding a new known incompatibility, capture:

| Field | What to record |
|-------|----------------|
| Harness | Claude Code, Codex, Harbor, OpenCode, custom SDK, etc. |
| Model and provider path | Exact model ID, provider, base URL family, and wire format. |
| Symptom | Error message, status code, or behavior drift. |
| Minimal request | Smallest request that reproduces it. |
| Mitigation | Config flag, preset, route choice, or documented limitation. |
| Owner | Whether this belongs in Switchyard code, provider escalation, or user docs. |

