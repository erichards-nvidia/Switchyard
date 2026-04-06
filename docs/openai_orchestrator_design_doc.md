# OpenAI Agents SDK Design Doc

**Central Orchestrator Agent with Specialist LLMs as Tools**
Version: 2.0

## 1. Purpose

This document describes an orchestrator strategy for Nemo Switchyard that uses the OpenAI Agents SDK to implement a central orchestrator agent. The orchestrator receives user prompts, decides whether to answer directly or delegate, and invokes specialist agents, function tools, or longer-running workflows only when needed.

The orchestrator is implemented as a NemoSwitchyardStrategy subclass. It slots into the existing strategy chain in the same position as NemoSwitchyardOpenAIClientStrategy, replacing a single LLM call with an agent-driven execution loop. All surrounding strategies (protocol translation, logging, stats, debug) work unchanged.

The design supports multi-tenant use. Different users may have different model constraints and preferences. A user may allow only OpenAI models, only Claude models, only open-source models such as Qwen, or a mixture. Additional LLMs are not assumed to be fixed at development time. They can be supplied dynamically by the user and registered at runtime, subject to policy and capability validation.

The core design goal is adaptive complexity:
- simple prompt -> answer directly
- moderate prompt -> answer with tools or one specialist
- complex prompt -> orchestrate multiple specialists
- long-running prompt -> escalate to a durable workflow path

## 2. Design Goals

### Primary goals

1. Provide one unified user entry point.
2. Keep the default path simple and low-latency.
3. Allow dynamic delegation to specialist agents only when beneficial.
4. Support user-supplied LLMs and model preferences dynamically.
5. Enforce user and tenant constraints before orchestration.
6. Support resumability, approvals, tracing, and long-running execution.
7. Avoid hard-wiring orchestration to a single vendor.

### Non-goals

1. Do not assume every request needs a multi-agent workflow.
2. Do not assume all models support identical tool-calling features.
3. Do not assume the OpenAI SDK alone is sufficient for 24-hour durable workflows.
4. Do not rely on one giant system prompt as the architecture.

## 3. High-Level Architecture

### Core flow

```
User Prompt
  -> Policy Layer
  -> Main Orchestrator Agent (self-judges complexity via system prompt)
      -> direct response
      -> function tool call
      -> specialist agent as tool
      -> handoff to specialist agent
```

### Conceptual layers

**A. Policy Layer**
- Available LLMs are declared in the strategy config. Each declared LLM is wrapped as a specialist agent and exposed as a tool to the orchestrator.
- The tool set is determined at construction time and remains static across all requests. Per-prompt tool mutation is not supported.
- Policy enforces model allowlists, deny lists, privacy constraints, cost ceilings, and tool restrictions by filtering the declared LLMs before agent construction.
- Policy is enforced structurally: disallowed models and tools are excluded from the orchestrator's manifest, not left to prompt compliance.

**B. Orchestrator Layer**
- The main agent owns the user interaction and decides its own execution mode.
- It answers directly when the task is simple.
- It invokes tools or specialist agents when useful.
- Execution mode selection is embedded in the orchestrator's system prompt, not in a separate classifier.

**C. Capability Layer**
- Function tools
- MCP-backed tools if used
- Specialist agents exposed as tools
- Dynamically registered user-supplied model endpoints

**D. Durable Workflow Layer** *(out of scope for current implementation — see [Section 20](#20-future-plans--out-of-scope-for-current-implementation))*
- Used only for long-running or highly stateful jobs.
- Can be implemented with LangGraph, Temporal, or another workflow substrate.

**E. Observability Layer** *(out of scope for current implementation — see [Section 20](#20-future-plans--out-of-scope-for-current-implementation))*
- Tracing, cost tracking, retry history, approval history, and replay.

### Strategy chain mapping

The conceptual layers above map to Nemo Switchyard's strategy chain as follows:

```
Existing strategy chain (simple):
  [Debug] -> [RequestBuffer] -> [OpenAIClient] -> [Logging] -> [Debug]

Orchestrated strategy chain:
  [Debug] -> [Orchestrator] -> [Debug]
```

The orchestrator strategy replaces the OpenAI client strategy. It encapsulates layers A through C internally:
- Policy resolution and capability filtering happen during agent construction.
- The orchestrator agent and capability layer are the core of `aprocess()`.
- Durable workflow escalation is an internal escape hatch (future scope).

The orchestrated chain is simpler than the existing chain. `RequestBuffer` and `Logging` are not required because:
- The orchestrator owns its own execution loop via the SDK. It does not need `RequestBufferStrategy` to stash the original request — the orchestrator has direct access to the input.
- Detailed logging and tracing are future scope (see [Section 20](#20-future-plans--out-of-scope-for-current-implementation)). When needed, they can be added back as chain strategies or handled internally by the orchestrator's `TraceRecorder`.

Existing strategies that remain relevant:
- `NemoSwitchyardDebugStrategy` prints request/response when enabled.
- Protocol translation strategies (`AnthropicToOpenAI`, `OpenAIToAnthropic`) handle format conversion at the endpoint level.

The orchestrator strategy uses `ProxyContext.metadata` for cross-strategy state, following the same convention as all existing strategies.

## 4. Why Central Orchestrator + Specialist Agents as Tools

This is the default pattern recommended by the thread analysis.

### Concrete pattern

The user declares available LLMs in the strategy config. At construction time, the orchestrator wraps each policy-approved LLM as a specialist agent and exposes it as a tool via the OpenAI Agents SDK's agent-as-tool mechanism. The orchestrator model sees these as callable tools with descriptions derived from the model's capabilities and role. When a request arrives, the orchestrator decides whether to answer directly or invoke one of these agent-tools based on its system prompt and judgment. The set of agent-tools is fixed for the lifetime of the strategy instance.

### Advantages

1. Unified UX: one visible assistant for the user.
2. Adaptive complexity: direct answer for easy tasks, delegation for hard tasks.
3. Modularity: specialists can be developed and tested separately.
4. Policy control: only allowed capabilities are exposed to the orchestrator.
5. Easier product behavior: default is simple, complexity is earned.

### Risks

1. Over-delegation can increase latency and cost.
2. Poorly described tools cause wasted loops.
3. Deep delegation chains become hard to debug.
4. Passing too much context into every subagent increases latency.

### Design response

1. Bias toward direct response.
2. Cap delegation depth and call count.
3. Use structured tool schemas.
4. Filter handoff context.
5. Keep specialist scopes narrow.

## 5. Execution Modes

**These modes are entirely decided by the orchestrator model, not by Switchyard code.** Switchyard does not classify requests, select modes, or route based on complexity. It provides the orchestrator model with tools (agent-tools and function tools) and a system prompt, then lets the model decide what to do. The levels below are descriptions of emergent behavior, not code paths.

**Level 0: Direct Response**
- Greeting, simple chat, lightweight reasoning.
- The model answers from its own knowledge.
- No tools or specialists invoked.

**Level 1: Single-Agent + Tools**
- Normal task requiring one or two tool calls.
- The model decides to use a tool based on its judgment.
- Still synchronous and low overhead.

**Level 2: Orchestrated Multi-Agent**
- The model invokes one or more specialist agent-tools.
- Suitable for research, coding, synthesis, structured analysis.
- The model decides to delegate based on its assessment of task complexity and available specialists.

**Level 3: Durable Workflow** *(out of scope for current implementation — see [Section 20](#20-future-plans--out-of-scope-for-current-implementation))*
- Long-running tasks, approval-heavy flows, or workflows that may run for hours.
- Requires checkpointing, pause/resume, explicit budget limits, and durable state.

The system prompt biases the model toward direct response. The model only delegates when it judges delegation would produce a meaningfully better result. Switchyard's role is to provide the tools and enforce policy — behavioral judgment is the model's job.

## 6. User-Declared LLMs as Agent Tools

This is a first-class requirement.

### Config-driven declaration

Users declare available LLMs in `NemoSwitchyardOrchestratorStrategyConfig` via the `available_models` field. This is the single entry point for telling the orchestrator what models exist. The code wraps each declared LLM as a specialist agent tool at construction time.

Users may declare:
- OpenAI models
- Anthropic Claude models
- Open-source models such as Qwen, Llama, Mistral
- Models exposed through OpenAI-compatible endpoints

Each declared model is described via a `ModelDescriptor` containing its capabilities, provider, endpoint, and constraints.

### Construction-time wrapping

At strategy construction, the orchestrator:
1. Takes the list of declared models from the config.
2. Filters them through the tenant policy (allowlists, deny lists, cost ceilings).
3. Wraps each surviving model as a specialist agent exposed as a tool.
4. Registers these agent-tools on the main orchestrator Agent.

The resulting tool set is static. It does not change per request. Every prompt sees the same set of agent-tools.

### Why static

- Simpler to implement and debug.
- Predictable behavior: the same config always produces the same orchestrator.
- Matches the OpenAI Agents SDK model, which expects tools defined at Agent creation.
- Policy enforcement is a construction-time concern, not a per-prompt concern.
- If per-request overrides are needed later (e.g., a request header restricting to a model subset), that is a policy filter applied before agent construction and is a separate optimization.

### Key rule

Models are resources with capabilities, not just names. The agent-tool description should reflect what the model is good at, not just its model ID.

### SDK requirements for model participation

The OpenAI Agents SDK defines the actual requirements for a model to participate. Our validation aligns with these rather than inventing our own checklist.

**Hard requirements (model will not work without these):**

1. **Implements the SDK `Model` interface** — the model must be callable through an adapter that implements `get_response()` and `stream_response()`, both using OpenAI Responses API format for input/output.
2. **Endpoint is reachable and authenticated** — the adapter must be able to connect and authenticate with the model's API.
3. **Orchestrator model must support tool calling** — the orchestrator is the one invoking agent-tools, so it must support function/tool calling. Specialist models wrapped as agent-tools do not need tool calling unless they themselves use function tools.

**SDK-provided shortcuts:**

- **OpenAI-compatible endpoints** (vLLM, NVIDIA NIM, Ollama, Together, Fireworks): Use the built-in `OpenAIChatCompletionsModel` — just provide an `AsyncOpenAI` client with the right `base_url` and API key. No custom adapter code needed.
- **Non-compatible providers** (e.g., Anthropic native API): Implement a custom `Model` subclass that translates between the SDK's Responses API format and the provider's API.

**Model settings:** The SDK passes `ModelSettings` (temperature, max_tokens, tool_choice, etc.) to the model, but explicitly states: *"Not all models/providers support all of these parameters."* The adapter handles what it can and ignores what it cannot. This is not a validation gate.

**Known issue (resolved):** The SDK had a bug (#663) where custom model providers passed via `RunConfig` were ignored in `Agent.as_tool()` calls, defaulting to `OpenAIResponsesModel`. This was fixed in SDK ~0.8.x (Feb 2026, PR #2463). Custom providers now properly propagate to nested agent-as-tool runs. As a defensive measure, we also set the `model` directly on each Agent instance at construction time.

**Optional metadata (useful for agent-tool descriptions, not validation gates):**

These fields on `ModelDescriptor` help the orchestrator decide *when* to use a model, but a model is not excluded for lacking them:
- Context window size
- Estimated latency
- Cost profile
- Structured output support
- Safety or privacy tags

Models that fail the hard requirements are excluded from the agent-tool set. Validation runs at construction time, not per request.

## 7. Skills

Skills (additional instructions, examples, tool restrictions, prompt packs) are an application-level concern. Switchyard does not store, match, or manage skills. The calling application provides any skill-related context as part of the request, and the orchestrator passes it through to the Agent's system prompt.

This keeps Switchyard focused on orchestration and avoids building an application framework. If the caller wants to augment the orchestrator's behavior with domain-specific instructions, it includes them in the request — the same way a user would customize a system prompt today.

## 8. Request/Response Format and SDK Integration

### Wire format: Chat Completions throughout

Switchyard's API is Chat Completions (`/v1/◊chat/completions`). The underlying LLMs are hosted behind Chat Completions endpoints. To avoid lossy format translation (especially for tool calls, multi-turn history, and streaming), we keep Chat Completions as the wire format everywhere.

The OpenAI Agents SDK supports this via a global configuration:

Rather than relying on the global `set_default_openai_api("chat_completions")` setting (which mutates process-wide SDK state), we pass explicit `OpenAIChatCompletionsModel` instances to every Agent — both the orchestrator and each specialist. This avoids global state mutation and makes the API format choice per-agent, not per-process. The SDK's internal `chatcmpl_converter.py` handles translation between its internal Responses API format and Chat Completions format for all LLM calls — including tool calls, multi-turn conversations, and streaming. This converter is maintained by OpenAI and handles edge cases (assistant role in multi-turn, thinking blocks from Claude, strict JSON schemas).

Tracing is disabled at module import time via `set_tracing_disabled(True)`. This is a global SDK setting with no per-run alternative, but is appropriate since we don't need OpenAI platform tracing.

### Input boundary: Switchyard → SDK (near-lossless)

`Runner.run()` accepts `input` as:
- A **string** — treated as a user message.
- A **list of `TResponseInputItem`** — for full conversation history.

The SDK's `TResponseInputItem` union includes `EasyInputMessageParam`, which accepts Chat Completions-style `{"role": …, "content": …}` dicts directly. This means most messages require **zero conversion**:

| Chat Completions message type | Conversion | Notes |
|---|---|---|
| `user` (text or multimodal) | **None** — pass directly | `EasyInputMessageParam` |
| `assistant` (text only) | **None** — pass directly | `EasyInputMessageParam` |
| `system` / `developer` | **Extracted** → `dynamic_instructions` | Merged with orchestrator base prompt |
| `assistant` with `tool_calls` | **Field rename** → `{"type": "function_call", …}` | `call_id`, `name`, `arguments` |
| `tool` result | **Field rename** → `{"type": "function_call_output", …}` | `call_id`, `output` |

The `_prepare_input()` method handles this:
1. System/developer messages → extracted and merged into a single string for `dynamic_instructions`.
2. Tool call messages → restructured from Chat Completions field layout to Responses API field layout (no semantic change).
3. All other messages → passed through unchanged.

The SDK's internal `Converter.items_to_messages()` then converts these items back to Chat Completions messages when calling the LLM — completing a lossless round-trip for simple messages and a field-rename-only conversion for tool calls.

### Output boundary: SDK → Switchyard

`Runner.run()` returns a `RunResult`. We convert this back to a Chat Completions response:
- `result.final_output` → `choices[0].message.content`
- `result.last_response_id` → `ChatCompletion.id` (preserves the SDK's response ID)
- `result.raw_responses` → aggregated `usage` (prompt_tokens, completion_tokens)
- If the orchestrator's last response contains tool_calls for client-defined tools (not agent-tools), return them as-is so the client can handle them.

### Two-outcome behavior

`aprocess` has two possible outcomes:
1. **Self-resolved**: The orchestrator answers directly, or uses agent-tools that self-resolve within the SDK loop. Returns a final Chat Completions response to the client.
2. **External tool call**: The orchestrator's response contains tool_calls for tools the client defined (not agent-tools). Returns the tool_call response to the client. The client executes the tool, sends back the result, and the flow continues. This is the same contract as the existing `NemoSwitchyardOpenAIClientStrategy`.

Agent-tool calls are invisible to the client — they happen inside the SDK execution loop. External tool calls return control to the client, same as any normal LLM response with tool_calls.

## 9. Core Class Model

The following classes fall into two categories:

- **Strategy classes** are `NemoSwitchyardStrategy` subclasses that plug into the existing strategy chain.
- **Internal classes** are used by the orchestrator strategy internally and are not visible to the rest of the chain.

### 8A. Strategy Classes

#### NemoSwitchyardOrchestratorStrategy

**Purpose:** The core strategy. Replaces `NemoSwitchyardOpenAIClientStrategy` in the chain. Instead of making a single LLM API call, it runs an OpenAI Agents SDK execution loop that can answer directly, invoke tools, or delegate to specialists.

**Extends:** `NemoSwitchyardStrategy`

**Config:** `NemoSwitchyardOrchestratorStrategyConfig`
- `orchestrator_model: str` — the model used for the main orchestrator agent
- `available_models: list[ModelDescriptor]` — LLMs declared by the user, each wrapped as an agent-tool at construction
- `allowed_model_ids: list[str] | None` — optional allowlist; if set, only these models from `available_models` are used
- `specialist_overrides: list[SpecialistAgentSpec]` — optional, custom specialist definitions that override auto-generated agent-tools
- `max_delegation_depth: int` — default 3

**Methods**
- `process(ctx, data)` -> response
- `aprocess(ctx, data)` -> response
- `aprocess_responses(ctx, data)` -> response (for Responses API)
- `alist_models()` -> model listing from registry

**Construction (`__init__`):**
1. Filter `available_models` by `tenant_policy`. Validate each model against SDK hard requirements.
2. Wrap each surviving model as an agent-tool: create an SDK `Agent` per model, call `Agent.as_tool()`.
3. Construct the main orchestrator `Agent` with agent-tools, function tools, and dynamic instructions. The Agent uses `dynamic_instructions` (an SDK-supported callback) so that caller-provided system messages can be incorporated at runtime.
4. The orchestrator Agent is fully constructed and ready to handle requests. No lazy initialization.

**Per-request flow (`aprocess`):**
1. `_prepare_input()` separates the incoming `messages` into: (a) system/developer text for `dynamic_instructions`, and (b) a list of SDK input items. Simple messages pass through as `EasyInputMessageParam`; tool call messages are restructured to Responses API format.
2. Call `Runner.run()` with the input items and a context dict containing the system message. The `dynamic_instructions` callback merges the system message with the orchestrator's base prompt.
3. The SDK runs the orchestrator in Chat Completions mode. All LLM calls use Chat Completions format natively (the SDK's internal `Converter.items_to_messages()` reconstructs Chat Completions messages from the input items).
4. If the orchestrator calls an agent-tool, the SDK self-resolves it (runs the specialist, returns result). If the final response contains tool_calls for client-defined tools, return them to the client.
5. Convert `RunResult` to a `ChatCompletion` response (using `last_response_id` and aggregated usage) and return to the chain.

**Why the SDK owns the execution loop:** The agent-as-tool pattern requires a multi-turn execution loop: the orchestrator calls a tool, the tool (a sub-agent) runs, its result returns to the orchestrator, and the orchestrator decides the next step. Building this loop correctly requires handling streaming, error recovery, depth limits, and tracing. The OpenAI Agents SDK provides this via `Runner.run()` and `agent.as_tool()`, eliminating the need to implement it ourselves.

**ProxyContext usage:**
- Reads the incoming request data directly from the `data` parameter passed through the chain.
- The response flows to downstream strategies (debug) as usual.

### 8B. Internal Classes

Keep these minimal. Only fields that serve the core agent-as-tool functionality are included. Additional fields can be added when a concrete need arises.

#### ModelDescriptor

**Purpose:** Everything needed to construct an SDK `Model` adapter and an agent-tool description. Reuses the existing `ModelBackendConfig` and `ModelConfig` classes from the RouteLLM strategy config to avoid duplication and keep per-model parameters consistent across strategies.

**Fields**
- `model_id: str` — identifier used by the provider's API (e.g., `"gpt-4o"`, `"qwen-72b"`)
- `config: ModelConfig` — reuses the existing RouteLLM `ModelConfig` dataclass, which contains:
  - `reasoning_effort_policy` — how to handle reasoning effort (passthrough, strip, force high/medium/low)
  - `max_output_tokens` — explicit max output token limit
  - `backend: ModelBackendConfig` — reuses the existing RouteLLM `ModelBackendConfig` dataclass:
    - `api_base` — base URL for the model endpoint
    - `api_key` — authentication credential
    - `api_format` — `"openai"` for Chat Completions, `"anthropic"` for Anthropic Messages
    - `model_name` — optional override for the model name sent to the backend
    - `timeout` — request timeout in seconds
- `description: str | None` — description for the agent-tool; if not provided, auto-generated from `model_id`

**Methods**
- `to_sdk_model()` -> `OpenAIChatCompletionsModel` — constructs an `AsyncOpenAI` client from `config.backend.api_base` + `config.backend.api_key`, returns `OpenAIChatCompletionsModel(model=model_id, openai_client=client)`
- `to_model_settings()` -> `ModelSettings` — converts `ModelConfig` fields to the SDK's `ModelSettings`:
  - `config.max_output_tokens` → `ModelSettings(max_tokens=...)`
  - `config.reasoning_effort_policy` → `ModelSettings(reasoning=Reasoning(effort=...))` (mapped from the policy enum)

**Why reuse `ModelBackendConfig` and `ModelConfig`:**
These classes already exist in `nemo_switchyard_routellm_strategy_config.py` and capture per-model connection and capability parameters. Reusing them means:
- The same model config works across RouteLLM and Orchestrator strategies.
- Parameters like `max_output_tokens`, `reasoning_effort_policy`, `api_base`, `api_key`, and `timeout` are already well-tested.
- No duplication of model configuration logic.

#### SpecialistAgentSpec

**Purpose:** Optional override for how a declared model is wrapped as an agent-tool. By default, the orchestrator auto-generates agent-tools from `ModelDescriptor` alone. Use `specialist_overrides` in the config only when you need to customize the agent's behavior beyond what `ModelDescriptor` provides.

**Fields**
- `model_id: str` — which model this override applies to
- `name: str | None` — custom tool name (defaults to `model_id`)
- `description: str | None` — custom tool description (defaults to `ModelDescriptor.description`)
- `instructions: str | None` — custom system prompt for the specialist agent

The orchestrator's `__init__` constructs an SDK `Agent` per model, calls `Agent.as_tool()`, and registers the result on the main orchestrator Agent. No separate factory or registry classes are needed — this logic lives directly in `NemoSwitchyardOrchestratorStrategy.__init__`.

Execution is equally simple: `aprocess` calls `Runner.run()` or `Runner.run_streamed()` on the pre-built orchestrator Agent. No wrapper class around the SDK Runner is needed.

*Future internal classes (`WorkflowEscalator`, `ExecutionState`, `TraceRecorder`) are out of scope. Their specifications are preserved in [Section 20](#20-future-plans--out-of-scope-for-current-implementation).*

## 9. Request Lifecycle

The request lifecycle follows the standard Switchyard strategy chain. Each step corresponds to a strategy's `aprocess()` call.

**Step 1: Request arrives (server endpoint)**
- FastAPI endpoint receives the HTTP request.
- Protocol translation happens at the endpoint level if needed (e.g., `AnthropicMessagesEndpoint` translates to OpenAI format).
- The server creates a `ProxyContext` and passes request data into the strategy chain.

**Step 2: Orchestration (`NemoSwitchyardOrchestratorStrategy`)**
- The orchestrator Agent is already fully constructed in `__init__` (Chat Completions mode set, models wrapped as agent-tools). Per-request, `aprocess`:
  1. Extract messages from the Chat Completions request. System message → `dynamic_instructions`. User message → string input.
  2. Call `Runner.run()` or `Runner.run_streamed()`. The SDK uses Chat Completions for all LLM calls. Agent-tool calls self-resolve within the SDK loop.
  3. Convert `RunResult` back to a Chat Completions response. If the result contains external tool_calls, return them to the client.

**Step 3: Debug (`NemoSwitchyardDebugStrategy`, optional)**
- Prints response data if debug is enabled.
- Passes data unchanged.

## 10. OpenAI Agents SDK Mapping

This design maps naturally to the OpenAI Agents SDK. All SDK usage is encapsulated inside `NemoSwitchyardOrchestratorStrategy`.

### Why the OpenAI Agents SDK

The core problem agent-as-tool introduces is the execution loop: the orchestrator returns a `tool_call`, something must execute that call (run the sub-agent LLM), format the result, return it to the orchestrator, and repeat until the orchestrator produces a final response. Building this loop correctly requires handling streaming, error recovery, depth limits, cost tracking, and tracing. The OpenAI Agents SDK provides all of this via `Runner.run()` and `Agent.as_tool()`. It is open-source (MIT), actively maintained, and designed for exactly this pattern.

### Why not build our own execution loop

- The loop is non-trivial: streaming from nested agents, error recovery, budget enforcement.
- The SDK is tested at scale and handles edge cases we would have to discover ourselves.
- Our value is in the Switchyard strategy chain, policy layer, and config-driven model declaration — not in reimplementing an agent execution loop.

### Use the SDK for

- Main orchestrator agent
- Specialist agents (one per declared model)
- Agent-as-tool wrapping (`Agent.as_tool()`)
- The execution loop (`Runner.run` / `Runner.run_streamed`)
- Function tools
- Handoffs
- Sessions and resumable runs
- Approvals / HITL flows

### How the main pattern maps

- **Main agent** = `Agent` (constructed in `__init__`)
- **Each declared LLM** = `Agent` wrapped via `Agent.as_tool()` — the orchestrator calls it like any other tool
- **Function tool** = non-LLM tool (search, code execution, MCP-backed)
- **Execution loop** = `Runner.run(...)` inside `aprocess()` — the SDK handles tool_call -> execute -> return -> repeat
- **Streaming** = `Runner.run_streamed(...)` inside `aprocess()`
- **Agent-tool set** = built once at construction, static across requests

### How agent-as-tool works concretely

1. For each policy-approved model in `available_models`, the orchestrator's `__init__` creates an `Agent` instance backed by that model.
2. It calls `Agent.as_tool()` on each to produce a tool wrapper with a description derived from the model's capabilities.
3. These tool wrappers are registered on the main orchestrator Agent.
4. When the orchestrator decides to delegate, it emits a `tool_call`. The SDK Runner intercepts this, runs the sub-agent's execution loop, and returns the result to the orchestrator as a `tool_result`.
5. The orchestrator sees the result and decides the next step (more tool calls, or final response).

### Supporting non-OpenAI models

Because we pass explicit `OpenAIChatCompletionsModel` instances to every Agent, any model behind an OpenAI-compatible `/chat/completions` endpoint (vLLM, NVIDIA NIM, Ollama, Together, Fireworks) works by pointing an `AsyncOpenAI` client at the right `base_url`. No custom `Model` adapter needed.

For each specialist agent, the orchestrator's `__init__` creates an `OpenAIChatCompletionsModel` with the provider's endpoint:

```python
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel

client = AsyncOpenAI(base_url="https://nim.example.com/v1", api_key="...")
specialist = Agent(
    name="qwen_specialist",
    model=OpenAIChatCompletionsModel(model="qwen-72b", openai_client=client),
    instructions="You are a helpful assistant.",
)
```

The orchestrator can be GPT-4o while specialists can be Qwen on NIM, Llama on vLLM, etc. — the SDK execution loop and Chat Completions translation work identically regardless of provider.

### How Switchyard and the SDK relate

- **Switchyard** owns the HTTP layer, strategy chain, protocol translation, logging, config-driven model declaration, policy filtering, and observability.
- **The OpenAI Agents SDK** owns the execution loop: agent execution, tool calling, agent-as-tool mechanics, handoffs, and multi-turn agent loops.
- **`NemoSwitchyardOrchestratorStrategy`** is the bridge: it receives data from the chain, constructs the SDK Agent with policy-filtered agent-tools, delegates execution to the SDK Runner, and returns the result to the chain.
- Policy and capability filtering happen in Switchyard before the SDK sees them. Disallowed models are never wrapped as agent-tools. This is structural enforcement.
- Behavioral judgment (what the orchestrator chooses to do with the tools it can see) is the model's job via its system prompt.

## 11. Latency Strategy

**Principle:** Latency is primarily controlled by routing and serial depth, not just model speed.

### Design rules

1. Keep trivial prompts off the heavy path.
2. Bias the main agent toward answering directly.
3. Limit the number of specialist invocations.
4. Parallelize only independent work.
5. Trim context aggressively for specialists.
6. Use prompt caching where supported.
7. Stream early when possible.
8. Move maintenance work off the hot path.

## 12. Long-Running Jobs

*Out of scope for current implementation. See [Section 20](#20-future-plans--out-of-scope-for-current-implementation) for the durable workflow design.*

The current implementation targets synchronous request-response flows (Levels 0–2). Long-running durable workflows (Level 3) will be addressed in a future iteration.

## 13. Security and Governance

### Key policies

1. Only expose allowed capabilities to the orchestrator.
2. Validate user-supplied model endpoints before registration.
3. Require approval for high-risk tools.
4. Log every model/tool/handoff action.
5. Enforce cost ceilings and runtime ceilings.
6. Redact or constrain sensitive context where necessary.

## 14. Failure Modes and Mitigations

| Failure mode | Mitigation |
|---|---|
| Orchestrator over-delegates | Delegation budget, better tool descriptions, answer-directly bias |
| User-supplied model is slow or incompatible | Registration validation, health checks, fallback policy |
| Context bloat | Summary + filtered handoff context |
| Long-running task dies mid-run | Durable workflow backend, checkpoints, resumability |
| Unclear ownership of final answer | Main orchestrator remains responsible for final synthesis unless explicit handoff semantics say otherwise |

## 15. Recommended MVP

### Build first

1. `NemoSwitchyardOrchestratorStrategy` with config dataclass
2. `NemoSwitchyardOrchestratorStrategyConfig` with `available_models` as the primary input
3. `ModelDescriptor` and model validation
4. SDK tracing disabled at module level via `set_tracing_disabled(True)`
5. Agent-as-tool wrapping logic in `__init__`: create `OpenAIChatCompletionsModel` per model, create SDK `Agent` per model, call `Agent.as_tool()`, build system prompt with `dynamic_instructions`
6. `aprocess`: extract messages, pass user message to `Runner.run()`, convert `RunResult` back to Chat Completions response
8. Orchestrator recipe in `NemoSwitchyardRecipes`
9. Unit tests in `tests/test_orchestrator_strategy.py`

### Do not build now

The following are explicitly out of scope for the current implementation. They are documented in [Section 20](#20-future-plans--out-of-scope-for-current-implementation).

1. Durable workflow layer (`WorkflowEscalator`, `ExecutionState`)
2. Full observability layer (`TraceRecorder`, detailed cost/latency telemetry)
3. Session persistence
4. Fully free-form workflow synthesis
5. Deep recursive multi-agent systems
6. Skill registries or matching logic — skills are caller-provided, not Switchyard-managed
7. A separate admission classifier — let the orchestrator judge
8. A new HTTP server or framework — use the existing FastAPI server

## 16. Orchestrator System Prompt Design

The orchestrator's system prompt is the primary mechanism for controlling execution behavior. It replaces the need for a separate admission controller or complexity classifier.

The system prompt should convey three things:

### 1. Identity and default behavior

- You are a general-purpose assistant.
- Answer directly whenever you can. Most requests do not need tools or delegation.
- Bias toward simplicity. Use tools and specialists only when they would produce a meaningfully better result.

### 2. Available capabilities

- Dynamically constructed based on policy-filtered agent-tools and function tools.
- Any caller-provided instructions or context are incorporated into the prompt.
- Each tool and specialist should have a clear, concise description so the orchestrator can judge when to use it.
- Poorly described tools cause unnecessary delegation. Tool descriptions are load-bearing.

### 3. Delegation guidance

- If a task matches a specialist's expertise and is beyond your own, delegate to that specialist.
- If a task requires external data or actions, use the appropriate tool.
- Do not delegate subtasks you can handle yourself.
- If you are unsure whether to delegate, try answering directly first.

### Design principles for system prompt construction

- The prompt is assembled dynamically in `__init__`, not hard-coded.
- Only models passing the `allowed_model_ids` filter are wrapped as agent-tools. If a model is not wrapped, the orchestrator cannot call it. This is structural enforcement.
- The prompt should be kept concise. Including too many tool and specialist descriptions increases latency and degrades model attention. Filter aggressively.

### Why this works

Modern tool-calling models are trained to decide when to use tools. The system prompt provides the judgment criteria, and the model applies them. This is the same pattern used by production agent systems (Cursor, Claude Code, ChatGPT with plugins). A separate classifier adds latency, maintenance burden, and a second point of failure without meaningfully improving routing accuracy for most workloads.

### When to reconsider

If cost becomes a concern at scale (e.g., the orchestrator model is expensive and a large fraction of requests are trivial), a cheap pre-classifier can be added as an optimization. This is a scaling decision, not an architectural one, and should be driven by production cost data rather than built speculatively.

## 17. Final Recommendation

The orchestrator is implemented as a Nemo Switchyard strategy:

- `NemoSwitchyardOrchestratorStrategy` replaces `NemoSwitchyardOpenAIClientStrategy` in the chain.
- It uses the OpenAI Agents SDK with explicit `OpenAIChatCompletionsModel` instances (no global `set_default_openai_api` mutation) to run a central orchestrator agent.
- Chat Completions is the wire format throughout: incoming requests, all LLM calls, and outgoing responses. No Responses API translation at our layer — the SDK handles it internally.
- The orchestrator self-judges complexity via its system prompt and decides when to answer directly, use tools, or delegate to specialists.
- Each declared LLM is wrapped as a specialist agent (backed by `OpenAIChatCompletionsModel`) and exposed as a tool via `Agent.as_tool()`.
- The SDK Runner owns the execution loop: tool_call interception, sub-agent execution, result passing, and repeat until final response.
- Agent-tool calls are invisible to the client. External tool calls return control to the client, same as the existing strategy.
- User-declared LLMs are passed in the strategy config, validated at construction, and wrapped as agent-tools. The tool set is static across requests.
- Policy is enforced structurally by filtering the capability manifest before agent construction, not by prompt compliance.

All existing Switchyard infrastructure — the strategy chain, ProxyContext, protocol translation, logging, debug, stats, recipes, FastAPI server, and CLI entry points — is reused without modification.

This gives the product the right balance of simplicity, extensibility, and control. Users adopt the orchestrator by switching one strategy in their recipe. Everything else works as before.

## 18. Phased Implementation Plan

This section breaks the implementation into incremental phases. Each phase is independently testable and builds on the previous one. No phase should require more than a few days of focused work.

### Phase 1: Orchestrator strategy with full message passthrough (no delegation)

**Goal:** Prove the SDK integration works end-to-end with lossless message translation. The orchestrator model answers directly — no specialist agents, no tools, no delegation. The full Chat Completions `messages` array passes through to the SDK with near-zero conversion.

**Deliverables:**
1. `NemoSwitchyardOrchestratorStrategyConfig` dataclass with `orchestrator_model: str` and `available_models: list[ModelDescriptor]` (unused in this phase).
2. `ModelDescriptor` dataclass reusing existing `ModelBackendConfig` and `ModelConfig` from the RouteLLM strategy config, plus `description` for agent-tool descriptions.
3. `NemoSwitchyardOrchestratorStrategy` class extending `NemoSwitchyardStrategy`.
4. SDK tracing disabled at module level via `set_tracing_disabled(True)`.
5. `__init__` creates the orchestrator `Agent` with explicit `OpenAIChatCompletionsModel`, no tools, `dynamic_instructions` callback.
6. `_prepare_input()` separates system messages (for `dynamic_instructions`) from conversation messages (passed as `list[TResponseInputItem]`). Tool call messages are restructured from Chat Completions format to Responses API format. Simple messages pass through unchanged.
7. `aprocess` calls `Runner.run()` with the prepared input items and run context, converts `RunResult` to a `ChatCompletion` response using `last_response_id` and aggregated usage.
8. Non-streaming only.

**Tests:**
- Unit test: simple prompt → direct response.
- Unit test: response format is valid Chat Completions.
- Unit test: full multi-turn conversation passed to Runner.
- Unit test: system message extracted and passed via context.
- Unit test: tool call messages converted to Responses API format.
- Unit test: dynamic instructions merge system message with base prompt.
- Integration test (if API key available): real LLM call through the SDK.

**What this proves:** SDK Chat Completions mode works. Full message passthrough is lossless. System messages flow through `dynamic_instructions`. `Runner.run()` executes. Response conversion is correct. The strategy plugs into the chain.

### Phase 2: Agent-as-tool with specialist models

**Goal:** The orchestrator can delegate to specialist LLMs. This is the core value of the design.

**Deliverables:**
1. `__init__` reads `available_models` from config, creates an `OpenAIChatCompletionsModel` + `Agent` per model, calls `Agent.as_tool()` to produce tool wrappers.
2. Tool wrappers registered on the orchestrator Agent.
3. System prompt construction: base instructions + dynamically generated tool descriptions.
4. `aprocess` unchanged — `Runner.run()` now handles agent-tool calls internally.

**Tests:**
- Unit test with mocked specialist: orchestrator delegates a coding task to a specialist, returns the specialist's answer.
- Unit test: orchestrator answers a simple greeting directly (Level 0), does not delegate.
- Unit test: multiple specialists available, orchestrator picks the right one based on task.
- Unit test: tool descriptions are correctly generated from `ModelDescriptor`.
- **Integration test:** orchestrator with single real specialist, verify delegation end-to-end.
- **Integration test:** orchestrator with 2+ real specialists on different providers, verify cross-provider delegation.

**What this proves:** Agent-as-tool works. The SDK self-resolves specialist calls. The orchestrator correctly decides when to delegate vs. answer directly.

### Phase 3: Specialist agent customization

**Goal:** Specialist agents can be customized via `SpecialistAgentSpec`.

*Note: `dynamic_instructions` and system message passthrough were implemented in Phase 1 as part of the lossless message translation design.*

**Deliverables:**
1. `SpecialistAgentSpec` support: if a `specialist_overrides` entry matches a model, use the custom name/description/instructions instead of auto-generated defaults.

**Tests:**
- Unit test: specialist override changes tool name and description.
- Unit test: specialist override provides custom instructions.

**What this proves:** Specialist customization works.

### Phase 4: Streaming support

**Goal:** Support streaming responses back to the client when `stream=True` in the request.

**Deliverables:**
1. `aprocess` detects `stream=True` in the request data.
2. When streaming, use `Runner.run_streamed()` instead of `Runner.run()`.
3. Convert SDK streaming events to SSE-formatted Chat Completions chunks (`data: {"choices": [{"delta": ...}]}`)
4. Return an async generator / SSE response compatible with Switchyard's existing streaming infrastructure.

**Tests:**
- Unit test: non-streaming request → full response.
- Unit test: streaming request → sequence of SSE chunks.
- Unit test: streaming with agent-tool delegation → chunks arrive after delegation resolves.
- **Integration test:** streaming direct response with real LLM, verify chunks arrive.
- **Integration test:** streaming with delegation, verify end-to-end.

**What this proves:** Streaming works end-to-end through the SDK execution loop.

### Phase 5: Policy filtering and validation

**Goal:** `allowed_model_ids` filtering and model validation at construction time.

**Deliverables:**
1. `__init__` applies `allowed_model_ids` filter: if set, only models in the allowlist are wrapped as agent-tools.
2. `ModelDescriptor.validate()`: checks endpoint reachability and authentication at construction time. Models that fail are excluded with a warning, not a hard error.
3. Graceful degradation: if no models pass validation, the orchestrator still works (Level 0 direct response only).

**Tests:**
- Unit test: `allowed_model_ids` filters correctly.
- Unit test: unreachable model excluded, orchestrator still works with remaining models.
- Unit test: all models filtered out → orchestrator answers directly, no tools.

**What this proves:** Policy enforcement is structural and construction-time.

### Phase 6: Recipe, documentation, and final sweep

**Goal:** Make the orchestrator easy to adopt and production-ready.

*Note: integration tests are built incrementally alongside each phase (see phases 1–4). Phase 6 adds the recipe and polishes.*

**Deliverables:**
1. Orchestrator recipe in `NemoSwitchyardRecipes` — a one-liner to create the orchestrated strategy chain.
2. Example usage in `examples/`.
3. `ruff check` and `mypy` clean.
4. Update `__init__.py` exports and `__all__`.
5. Integration test: recipe end-to-end with real models.

**Tests:**
- Integration test: `NemoSwitchyardRecipes.orchestrator_recipe()` creates a working chain.
- Integration test: recipe end-to-end request with real model.
- Lint and type check pass.

**What this proves:** Production-ready, follows all Switchyard conventions, easy to adopt.

### Phase summary

| Phase | What it adds | Integration tests added | Key risk addressed |
|---|---|---|---|
| 1 | Strategy skeleton, SDK integration, full message passthrough, dynamic_instructions | Direct response, response format, system message, multi-turn | Does the SDK work with a real LLM? Is message translation lossless? |
| 2 | Agent-as-tool, specialist delegation | Single specialist, cross-provider multi-model | Does agent-as-tool work with real models across providers? |
| 3 | Specialist agent customization (overrides) | *(unit tests only — builds on Phase 2 integration)* | Can specialists be customized? |
| 4 | Streaming | Streaming direct, streaming with delegation | Does streaming work through the SDK execution loop? |
| 5 | Policy filtering, model validation | *(unit tests only — construction-time logic)* | Is policy enforcement correct? |
| 6 | Recipe, docs, final sweep | Recipe end-to-end | Is it production-ready and easy to adopt? |

Each phase includes its own integration tests (where applicable) so that real-backend risks are caught immediately, not deferred to a final phase. Phase 1 can be deployed as a basic passthrough orchestrator. Phase 2 is the inflection point where the design delivers its core value.

## 19. Test Plan

Tests follow Switchyard conventions: `pytest` with `asyncio_mode = "auto"`, `respx` for HTTP mocking, `pytest-mock` for general mocking. Unit tests live in `tests/`, integration tests in `tests/offline_production_tests/`. All tests stop on first failure by default.

### 19A. Unit Tests (`tests/test_orchestrator_strategy.py`)

No API keys needed. All LLM calls are mocked.

#### Config and construction

| Test | What it verifies |
|---|---|
| `test_config_minimal` | Strategy constructs with only `orchestrator_model` and empty `available_models`. No crash. |
| `test_config_with_models` | Strategy constructs with multiple `ModelDescriptor` entries. Each becomes an agent-tool on the orchestrator Agent. |
| `test_allowed_model_ids_filters` | When `allowed_model_ids` is set, only listed models become agent-tools. Others are excluded. |
| `test_allowed_model_ids_none_includes_all` | When `allowed_model_ids` is None, all declared models become agent-tools. |
| `test_specialist_override_applied` | A `SpecialistAgentSpec` override changes the tool name, description, and instructions for a specific model. |
| `test_model_descriptor_to_sdk_model` | `ModelDescriptor.to_sdk_model()` returns an `OpenAIChatCompletionsModel` with the correct `base_url` and model name. |
| `test_model_descriptor_to_model_settings` | `ModelDescriptor.to_model_settings()` correctly maps `max_output_tokens` and `reasoning_effort_policy` to SDK `ModelSettings`. |
| `test_reuses_routellm_model_config` | `ModelDescriptor.config` accepts a `ModelConfig` instance from the RouteLLM strategy config. Fields pass through correctly. |

#### Direct response (Level 0)

| Test | What it verifies |
|---|---|
| `test_simple_prompt_direct_response` | A simple greeting returns a direct response. No tools invoked. Mock the orchestrator LLM to return text. |
| `test_response_format_is_chat_completions` | The response from `aprocess` is a valid Chat Completions response dict with `choices[0].message.content`. |
| `test_system_message_passed_to_instructions` | When the incoming request has a system message, it is appended to the orchestrator's dynamic instructions. |
| `test_no_system_message_uses_base_instructions` | When no system message is present, the orchestrator uses only its base instructions. |

#### Agent-tool delegation (Level 2)

| Test | What it verifies |
|---|---|
| `test_orchestrator_delegates_to_specialist` | Mock the orchestrator to emit a tool_call for a specialist. Mock the specialist to return a result. Verify the final response contains the specialist's answer. |
| `test_agent_tool_call_invisible_to_client` | The final response does not contain tool_calls for agent-tools. Agent-tool calls are resolved within the SDK loop. |
| `test_external_tool_call_returned_to_client` | If the orchestrator emits a tool_call for a tool NOT in the agent-tool set, the response contains that tool_call for the client to handle. |
| `test_multiple_specialists_correct_routing` | With 2+ specialists, the orchestrator delegates to the correct one based on the task. |

#### Streaming

| Test | What it verifies |
|---|---|
| `test_streaming_request_uses_run_streamed` | When `stream=True`, `aprocess` uses `Runner.run_streamed()`. |
| `test_streaming_response_format` | Streaming output produces valid SSE-formatted Chat Completions chunks. |
| `test_non_streaming_request_uses_run` | When `stream=False` or absent, `aprocess` uses `Runner.run()`. |

#### Edge cases

| Test | What it verifies |
|---|---|
| `test_empty_available_models` | With no specialist models, the orchestrator works in Level 0 only (direct response). |
| `test_max_delegation_depth_respected` | Delegation depth is capped at `max_delegation_depth`. |
| `test_process_sync_delegates_to_aprocess` | The sync `process()` method correctly delegates to `aprocess()`. |

### 19B. E2E Integration Tests (`tests/offline_production_tests/test_orchestrator_e2e.py`)

Require API keys (OPENAI_API_KEY or NVIDIA_API_KEY). Make real LLM calls.

```bash
pytest tests/offline_production_tests/test_orchestrator_e2e.py -v
# Run a single class to stay within rate limits:
pytest tests/offline_production_tests/test_orchestrator_e2e.py -v -k TestOrchestratorBasic
```

#### Basic orchestration (`TestOrchestratorBasic`)

| Test | What it verifies |
|---|---|
| `test_direct_response_real_llm` | Send a simple greeting to the orchestrator. Verify it responds directly without delegation. |
| `test_response_format_valid` | Response is a valid Chat Completions response with `id`, `choices`, `usage`. |
| `test_orchestrator_with_single_specialist` | Configure one specialist. Send a task that requires delegation. Verify the orchestrator delegates and returns the specialist's result. |

#### Multi-model orchestration (`TestOrchestratorMultiModel`)

| Test | What it verifies |
|---|---|
| `test_two_specialists_different_providers` | Orchestrator on OpenAI, specialists on different providers (e.g., NVIDIA NIM). Verify delegation works cross-provider. |
| `test_orchestrator_chooses_correct_specialist` | With 2+ specialists with distinct descriptions, send tasks that clearly match each. Verify correct routing. |

#### Streaming (`TestOrchestratorStreaming`)

| Test | What it verifies |
|---|---|
| `test_streaming_direct_response` | Stream a simple prompt. Collect all chunks. Verify concatenated content is coherent. |
| `test_streaming_with_delegation` | Stream a prompt that triggers delegation. Verify chunks arrive after delegation resolves. |

#### System message passthrough (`TestOrchestratorSystemMessage`)

| Test | What it verifies |
|---|---|
| `test_system_message_influences_behavior` | Send the same prompt with different system messages. Verify the orchestrator's behavior changes accordingly. |

#### Recipe (`TestOrchestratorRecipe`)

| Test | What it verifies |
|---|---|
| `test_orchestrator_recipe_creates_valid_chain` | `NemoSwitchyardRecipes.orchestrator_recipe()` returns a working strategy chain. |
| `test_recipe_end_to_end` | Send a real request through the recipe. Verify response. |

### 19C. Test infrastructure notes

**Mocking strategy for unit tests:**
- Use `respx` to mock HTTP calls to LLM endpoints. The SDK's `OpenAIChatCompletionsModel` uses the `openai` Python client under the hood, which makes HTTP calls via `httpx` — `respx` intercepts these.
- Mock the orchestrator's LLM response to control whether it returns direct text or tool_calls.
- Mock specialist LLM responses to verify delegation flow.

**Test fixtures:**
- `make_strategy(orchestrator_model, available_models, ...)` — factory that creates a configured `NemoSwitchyardOrchestratorStrategy` with mocked endpoints.
- `make_model_descriptor(model_id, base_url, ...)` — factory for `ModelDescriptor` with test defaults.
- `sample_chat_request(messages, stream=False)` — creates a Chat Completions request dict.

**Integration test prerequisites:**
- `OPENAI_API_KEY` or `NVIDIA_API_KEY` environment variable.
- Tests use real models; rate limits may apply. Run one class at a time if throttled.

## 20. Future Plans — Out of Scope for Current Implementation

The following capabilities are part of the long-term design but are explicitly excluded from the current implementation. They are documented here to preserve design intent and guide future work.

### 18A. Durable Workflow Layer

OpenAI Agents SDK is a strong runtime for agent orchestration, but very long-running tasks (hours, days) may require a more durable outer layer.

**When it applies:** Level 3 execution mode — long-running tasks, approval-heavy flows, or workflows that may run for hours.

**Recommended approach**
- Short and moderate tasks: use the SDK directly (current implementation).
- Very long tasks: use a workflow engine or durable substrate around or under the agent runtime.

**Possible durable backends**
- **LangGraph** for agent-centric checkpointed graph execution
- **Temporal** for industrial workflow durability and retries
- **Hybrid model:** durable outer orchestration + agent runtime inside

**Escalation trigger:** The orchestrator (or a monitoring layer) escalates to a durable runtime when execution exceeds synchronous limits (runtime ceiling, cost ceiling, or explicit user request).

### 18B. Observability Layer

Full runtime telemetry including tracing, cost tracking, retry history, approval history, and replay.

**Current state:** The current implementation stores basic orchestration metadata in `ctx.metadata["orchestrator_trace"]`. Full structured tracing is future work.

**Future goals**
- Structured trace capture for every agent call, tool call, handoff, and cost event.
- Trace export for debugging and analytics.
- Integration with existing Switchyard logging strategies.

### 18C. Future Internal Classes

The following classes were designed as part of the full architecture but are not needed for the current implementation.

#### WorkflowEscalator

**Purpose:** Moves a request from the SDK orchestration path into a durable workflow system.

**Methods**
- `should_escalate(execution_state, runtime_signals)`
- `compile_to_workflow(request_context)`
- `launch_durable_job(workflow_spec)`

#### ExecutionState

**Purpose:** Stores runtime state for retries, resumptions, and observability.

**Fields**
- `request_id`
- `current_mode`
- `current_agent`
- `current_step`
- `checkpoints`
- `tool_invocation_history`
- `specialist_invocation_history`
- `approval_state`
- `accumulated_cost`
- `accumulated_runtime`
- `artifacts`

#### TraceRecorder

**Purpose:** Captures full runtime telemetry.

**Methods**
- `record_agent_call(...)`
- `record_tool_call(...)`
- `record_handoff(...)`
- `record_cost(...)`
- `record_error(...)`
- `export_trace(request_id)`

### 18D. Session Persistence

Persistent session state across requests, enabling multi-turn conversations with durable context. Depends on the OpenAI Agents SDK session abstraction or a custom session store.

### 18E. Approval and Human-in-the-Loop Flows

Structured approval gates for high-risk tool calls or specialist invocations. Requires the `ExecutionState` class and durable workflow support to pause and resume execution across approval boundaries.
