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
  -> Request Pre-Filter (lightweight, deterministic)
  -> Policy Layer
  -> Main Orchestrator Agent (self-judges complexity via system prompt)
      -> direct response
      -> function tool call
      -> skill activation
      -> specialist agent as tool
      -> handoff to specialist agent
      -> escalation to durable workflow runtime
```

### Conceptual layers

**A. Request Pre-Filter**
- Lightweight deterministic checks before involving the orchestrator LLM.
- Rejects malformed or empty requests.
- Short-circuits trivial non-tasks (health checks, empty messages) to avoid paying for a full LLM call.
- This is not a classifier. It is a small set of cheap structural checks.

**B. Policy Layer**
- Available LLMs are declared in the strategy config. Each declared LLM is wrapped as a specialist agent and exposed as a tool to the orchestrator.
- The tool set is determined at construction time and remains static across all requests. Per-prompt tool mutation is not supported.
- Policy enforces model allowlists, deny lists, privacy constraints, cost ceilings, and tool restrictions by filtering the declared LLMs before agent construction.
- Policy is enforced structurally: disallowed models and tools are excluded from the orchestrator's manifest, not left to prompt compliance.

**C. Orchestrator Layer**
- The main agent owns the user interaction and decides its own execution mode.
- It answers directly when the task is simple.
- It invokes tools or specialist agents when useful.
- Execution mode selection is embedded in the orchestrator's system prompt and skill definitions, not in a separate classifier.

**D. Capability Layer**
- Function tools
- MCP-backed tools if used
- Skills, defined at the application level
- Specialist agents exposed as tools
- Dynamically registered user-supplied model endpoints

**E. Durable Workflow Layer** *(out of scope for current implementation — see [Section 18](#18-future-plans--out-of-scope-for-current-implementation))*
- Used only for long-running or highly stateful jobs.
- Can be implemented with LangGraph, Temporal, or another workflow substrate.

**F. Observability Layer** *(out of scope for current implementation — see [Section 18](#18-future-plans--out-of-scope-for-current-implementation))*
- Tracing, cost tracking, retry history, approval history, and replay.

### Strategy chain mapping

The conceptual layers above map to Nemo Switchyard's strategy chain as follows:

```
Existing strategy chain (simple):
  [Debug] -> [RequestBuffer] -> [OpenAIClient] -> [Logging] -> [Debug]

Orchestrated strategy chain:
  [Debug] -> [RequestBuffer] -> [PreFilter] -> [Orchestrator] -> [Logging] -> [Debug]
```

The orchestrator strategy replaces the OpenAI client strategy. It encapsulates layers A through D internally:
- Pre-filter logic runs at the start of `aprocess()`.
- Policy resolution and capability filtering happen during agent construction.
- The orchestrator agent and capability layer are the core of `aprocess()`.
- Durable workflow escalation is an internal escape hatch (future scope).

Existing strategies remain unchanged:
- `NemoSwitchyardRequestBufferStrategy` stores the original request in `ctx.metadata`.
- `NemoSwitchyardStreamingDataLoggingStrategy` logs the response stream.
- `NemoSwitchyardDebugStrategy` prints request/response when enabled.
- Protocol translation strategies (`AnthropicToOpenAI`, `OpenAIToAnthropic`) handle format conversion at the endpoint level.

The orchestrator strategy uses `ProxyContext.metadata` for cross-strategy state, following the same convention as all existing strategies. Internal orchestration state (tool call history, specialist invocations, accumulated cost) is stored in `ctx.metadata` under a namespaced key.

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

The orchestrator naturally operates at different levels of complexity depending on the request. These are not discrete modes selected by a classifier. They are emergent behaviors of a single agent guided by its system prompt and available tools.

**Level 0: Direct Response**
- Greeting, simple chat, lightweight reasoning.
- The orchestrator answers from its own knowledge.
- No tools or specialists invoked.

**Level 1: Single-Agent + Tools/Skills**
- Normal task requiring one or two tool calls.
- The orchestrator decides to use a tool based on its judgment.
- Still synchronous and low overhead.

**Level 2: Orchestrated Multi-Agent**
- The orchestrator invokes one or more specialists as tools.
- Suitable for research, coding, synthesis, structured analysis.
- The orchestrator decides to delegate based on its assessment of task complexity and available specialists.

**Level 3: Durable Workflow** *(out of scope for current implementation — see [Section 18](#18-future-plans--out-of-scope-for-current-implementation))*
- Long-running tasks, approval-heavy flows, or workflows that may run for hours.
- Requires checkpointing, pause/resume, explicit budget limits, and durable state.
- The orchestrator (or a monitoring layer) escalates to a durable runtime when execution exceeds synchronous limits.

The orchestrator's system prompt should bias toward direct response. Delegation to tools and specialists should happen only when the orchestrator judges it would produce a better result. This keeps the default path simple and low-latency without requiring a separate classification step.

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

### Validation checklist

Before a declared model is wrapped as an agent-tool, it should pass:

1. Provider identity
2. Endpoint reachability
3. Authentication status
4. Context length
5. Tool-calling support
6. Structured output support
7. Streaming support
8. Latency estimate
9. Cost estimate if available
10. Safety or privacy tags
11. Availability / health status

Models that fail validation are excluded from the agent-tool set. Validation runs at construction time, not per request.

## 7. Skills as an App-Level Abstraction

Skills are not assumed to be a native OpenAI Agents SDK primitive in this design. Instead, a Skill is an application-level reusable capability bundle.

A Skill may contain:
- name
- description
- instructions or prompt pack
- examples
- allowed tools
- optional preferred model hints
- expected input schema
- expected output schema

### How skills are used

1. The orchestrator detects that a task matches a skill based on its system prompt and skill descriptions.
2. The skill augments the active context or triggers a specialist/tool invocation.
3. The orchestrator can answer directly using the skill, or route to a specialist that uses the skill.

Skills help keep behavior modular without forcing everything into one monolithic agent prompt.

## 8. Core Class Model

The following classes fall into two categories:

- **Strategy classes** are `NemoSwitchyardStrategy` subclasses that plug into the existing strategy chain.
- **Internal classes** are used by the orchestrator strategy internally and are not visible to the rest of the chain.

### 8A. Strategy Classes

#### 8A.1 NemoSwitchyardRequestPreFilterStrategy

**Purpose:** Optional strategy that runs before the orchestrator. Performs lightweight deterministic checks to short-circuit trivial requests without paying for an LLM call.

**Extends:** `NemoSwitchyardStrategy`

**Config:** `NemoSwitchyardRequestPreFilterStrategyConfig`
- `max_prompt_length` (optional)
- `blocked_patterns` (optional)

**Methods**
- `process(ctx, data)` -> data or short-circuit response
- `aprocess(ctx, data)` -> data or short-circuit response

**Implementation note**
- Rejects empty or malformed requests.
- Short-circuits health-check or ping messages with a canned response.
- Returns data unchanged for all substantive requests.
- This strategy is optional. The orchestrator works without it.

#### 8A.2 NemoSwitchyardOrchestratorStrategy

**Purpose:** The core strategy. Replaces `NemoSwitchyardOpenAIClientStrategy` in the chain. Instead of making a single LLM API call, it runs an OpenAI Agents SDK execution loop that can answer directly, invoke tools, or delegate to specialists.

**Extends:** `NemoSwitchyardStrategy`

**Config:** `NemoSwitchyardOrchestratorStrategyConfig`
- `orchestrator_model: str` — the model used for the main orchestrator agent
- `available_models: list[ModelDescriptor]` — LLMs declared by the user, each wrapped as an agent-tool at construction
- `tenant_policy: TenantPolicy` — optional, filters available_models at construction
- `specialist_overrides: list[SpecialistAgentSpec]` — optional, custom specialist definitions that override auto-generated agent-tools
- `skill_definitions: list[SkillDefinition]` — optional
- `function_tools: list[ToolDefinition]` — optional, non-LLM tools like search, code execution
- `max_delegation_depth: int` — default 3
- `max_tool_calls: int` — default 10

**Methods**
- `process(ctx, data)` -> response
- `aprocess(ctx, data)` -> response
- `aprocess_responses(ctx, data)` -> response (for Responses API)
- `alist_models()` -> model listing from registry

**Internal flow within `aprocess`:**
1. On first call, build the agent-tool set from `available_models` filtered by `tenant_policy`. Cache the result. The tool set is static across requests.
2. Build system prompt via `OrchestratorAgentFactory` with the static agent-tool set.
3. Construct the OpenAI Agents SDK Agent with agent-tools and any function tools.
4. Delegate execution to the SDK via `Runner.run()` or `Runner.run_streamed()`. The SDK owns the execution loop: it intercepts tool calls from the orchestrator, executes agent-tools (sub-agent LLM calls), returns results, and loops until the orchestrator produces a final response.
5. Store orchestration trace in `ctx.metadata["orchestrator_trace"]`.
6. Return the final response (passes to next strategy in the chain).

**Why the SDK owns the execution loop:** The agent-as-tool pattern requires a multi-turn execution loop: the orchestrator calls a tool, the tool (a sub-agent) runs, its result returns to the orchestrator, and the orchestrator decides the next step. Building this loop correctly requires handling streaming, error recovery, depth limits, and tracing. The OpenAI Agents SDK provides this via `Runner.run()` and `agent.as_tool()`, eliminating the need to implement it ourselves.

**ProxyContext usage:**
- Reads `ctx.metadata["original_request"]` (set by `RequestBufferStrategy`).
- Writes `ctx.metadata["orchestrator_trace"]` with tool calls, specialist invocations, costs.
- The response flows to downstream strategies (logging, debug) as usual.

### 8B. Internal Classes

The following classes are internal to `NemoSwitchyardOrchestratorStrategy`. They are not visible to the rest of the strategy chain.

#### 8B.1 TenantPolicy

**Purpose:** Represents per-user or per-tenant constraints.

**Fields**
- `tenant_id`
- `allowed_model_ids`
- `denied_model_ids`
- `preferred_models_by_role`
- `allowed_tool_ids`
- `denied_tool_ids`
- `max_cost_per_request`
- `max_latency_ms_sync`
- `max_runtime_sec_job`
- `privacy_tier`
- `data_residency`
- `approval_rules`
- `allow_remote_execution`
- `allow_user_supplied_models`

**Methods**
- `is_model_allowed(model_id)`
- `is_tool_allowed(tool_id)`
- `validate_capability(capability)`
- `get_budget_for_request(request_type)`

#### 8B.2 ModelDescriptor

**Purpose:** Represents metadata about a model.

**Fields**
- `model_id`
- `provider_id`
- `display_name`
- `endpoint_type`
- `context_window`
- `supports_tool_calling`
- `supports_structured_output`
- `supports_streaming`
- `estimated_latency_ms`
- `estimated_cost_profile`
- `safety_tags`
- `health_status`
- `is_user_supplied`

**Methods**
- `is_compatible_with(required_features)`
- `health_check()`

#### 8B.3 ModelRegistry

**Purpose:** Internal helper built from the `available_models` list in the strategy config. Indexes models for lookup and policy filtering. Not exposed outside the strategy.

**Fields**
- `models_by_id`

**Methods**
- `from_config(available_models)` -> `ModelRegistry` (class method, builds from config)
- `get_model(model_id)`
- `list_models(filter)`
- `filter_by_policy(policy)` -> `list[ModelDescriptor]`
- `validate_model(model_descriptor)` -> `ValidationResult`

#### 8B.4 CapabilityRegistry

**Purpose:** Stores non-LLM capabilities: function tools, skills, and workflow templates. Agent-tools (LLM-backed specialists) are not managed here — they are built from `available_models` in the strategy config.

**Fields**
- `function_tools_by_id`
- `skills_by_id`
- `workflow_templates_by_id`

**Methods**
- `register_function_tool(tool)`
- `register_skill(skill)`
- `get_function_tools(policy)` -> `list[ToolDefinition]`
- `get_skills(policy)` -> `list[SkillDefinition]`

#### 8B.5 SkillDefinition

**Purpose:** Represents a reusable skill.

**Fields**
- `skill_id`
- `name`
- `description`
- `instructions`
- `examples`
- `allowed_tools`
- `preferred_model_hints`
- `input_schema`
- `output_schema`

**Methods**
- `matches_request(request)`
- `render_context(request)`

#### 8B.6 ToolDefinition

**Purpose:** Represents an invocable capability visible to the orchestrator.

**Fields**
- `tool_id`
- `name`
- `description`
- `input_schema`
- `output_schema`
- `execution_mode`
- `safety_level`
- `backing_runtime`

**Methods**
- `invoke(input)`
- `validate_input(input)`

#### 8B.7 SpecialistAgentSpec

**Purpose:** Represents a specialist agent exposed as a tool to the orchestrator. By default, one is auto-generated for each declared model in `available_models`. Custom specs can be provided via `specialist_overrides` in the config to replace or augment auto-generated ones.

**Auto-generated fields (from ModelDescriptor)**
- `agent_id` — derived from `model_id`
- `name` — derived from `display_name`
- `description` — derived from model capabilities
- `backing_model: ModelDescriptor`

**Customizable fields (via specialist_overrides)**
- `default_instructions`
- `visible_tools` — function tools the specialist can use
- `supported_skills`
- `supports_handoff`

**Methods**
- `from_model_descriptor(model_descriptor)` -> `SpecialistAgentSpec` (auto-generate from model metadata)
- `build_runtime_agent(policy)` -> `Agent` (OpenAI Agents SDK Agent instance)
- `as_tool()` -> tool wrapper for the orchestrator (calls `Agent.as_tool()` from the SDK)

#### 8B.8 RequestContext

**Purpose:** Internal request-level data used within the orchestrator strategy.

This is not a new top-level type for the Switchyard chain. The orchestrator constructs it internally from `ProxyContext.metadata` and the incoming request data. It bridges the Switchyard chain's `ProxyContext` with the orchestrator's internal needs.

**Fields**
- `request_id`
- `tenant_id`
- `session_id`
- `user_prompt`
- `conversation_summary`
- `attachments`
- `user_preferences`
- `policy_snapshot`
- `visible_capabilities`

**Construction**
- Built inside `NemoSwitchyardOrchestratorStrategy.aprocess()` from:
  - The incoming data dict (request kwargs from the chain)
  - `ctx.metadata["original_request"]` (if `RequestBufferStrategy` is in the chain)
  - Tenant/session info from the request headers or config

#### 8B.9 PreFilterLogic

**Purpose:** Internal pre-filter logic used by `NemoSwitchyardRequestPreFilterStrategy`. Pure functions, no state.

**Methods**
- `check(request_data)` -> `FilterResult`
- `is_trivial_reject(request_data)` -> `bool`

**FilterResult fields**
- `action`: pass | reject | short_circuit
- `reason`
- `short_circuit_response` (optional)

#### 8B.10 OrchestratorAgentFactory

**Purpose:** Builds the OpenAI Agents SDK Agent inside `NemoSwitchyardOrchestratorStrategy`. Responsible for wrapping declared models as agent-tools and constructing the system prompt that guides the orchestrator's self-judgment about when to answer directly vs. delegate.

**Methods**
- `build_main_agent(request_context)` -> `Agent`
- `build_agent_tools(model_descriptors, specialist_overrides)` -> `list[Tool]` (wraps each model as an agent-tool via `Agent.as_tool()`)
- `wrap_model_as_agent_tool(model_descriptor, override)` -> `Tool` (creates an Agent for the model, returns `agent.as_tool()`)
- `build_system_prompt(agent_tools, function_tools, skills)`
- `attach_function_tools(agent, function_tools)`
- `attach_handoffs(agent, specialists)`

The factory runs once at construction time to produce the static agent-tool set. The system prompt produced by this factory is the primary mechanism for controlling orchestrator behavior. See [Section 16](#16-orchestrator-system-prompt-design) for system prompt design.

#### 8B.11 OrchestratorRuntime

**Purpose:** Thin wrapper around the OpenAI Agents SDK Runner. Invokes `Runner.run()` or `Runner.run_streamed()` with the pre-built orchestrator Agent. The SDK Runner owns the execution loop: it intercepts tool calls, executes agent-tools (sub-agent LLM calls), returns results to the orchestrator, and repeats until the orchestrator produces a final response.

**Methods**
- `run(agent, input, context)` -> result (delegates to `Runner.run()`)
- `run_streamed(agent, input, context)` -> async iterator (delegates to `Runner.run_streamed()`)
- `resume(run_state)` -> result

*Classes 8B.12 (`WorkflowEscalator`), 8B.13 (`ExecutionState`), and 8B.14 (`TraceRecorder`) are out of scope for the current implementation. Their specifications are preserved in [Section 18](#18-future-plans--out-of-scope-for-current-implementation).*

## 9. Request Lifecycle

The request lifecycle follows the standard Switchyard strategy chain. Each step corresponds to a strategy's `aprocess()` call.

**Step 1: Request arrives (server endpoint)**
- FastAPI endpoint receives the HTTP request.
- Protocol translation happens at the endpoint level if needed (e.g., `AnthropicMessagesEndpoint` translates to OpenAI format).
- The server creates a `ProxyContext` and passes request data into the strategy chain.

**Step 2: Request buffering (`NemoSwitchyardRequestBufferStrategy`)**
- Stores a copy of the original request in `ctx.metadata["original_request"]`.
- Passes data unchanged to the next strategy.

**Step 3: Pre-filter (`NemoSwitchyardRequestPreFilterStrategy`, optional)**
- Rejects malformed or empty requests.
- Short-circuits trivial non-tasks (health checks, pings) with a canned response.
- All substantive requests pass through unchanged.

**Step 4: Orchestration (`NemoSwitchyardOrchestratorStrategy`)**
- This is where the orchestrator design lives. Internally:
  1. Filter declared models from config by tenant policy (done once at construction, cached).
  2. Wrap policy-approved models as agent-tools via `OrchestratorAgentFactory` (done once at construction, cached).
  3. Build the main Agent with the static agent-tool set and a dynamically constructed system prompt.
  4. Delegate to the SDK via `Runner.run()` or `Runner.run_streamed()`. The SDK owns the execution loop: orchestrator calls agent-tool -> SDK runs the sub-agent -> result returns to orchestrator -> orchestrator decides next step -> repeat until final response.
  5. The agent self-judges complexity: answers directly, invokes agent-tools, or uses function tools.
  6. Store orchestration trace in `ctx.metadata["orchestrator_trace"]` (basic version; full tracing is future scope).
  7. Return the final response to the chain.

**Step 5: Logging (`NemoSwitchyardStreamingDataLoggingStrategy`)**
- Logs the response stream using the original request from `ctx.metadata`.
- Formats log entries via the configured processor (pair or message_history).

**Step 6: Debug (`NemoSwitchyardDebugStrategy`, optional)**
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

- **Main agent** = `Agent` (constructed by `OrchestratorAgentFactory`)
- **Each declared LLM** = `Agent` wrapped via `Agent.as_tool()` — the orchestrator calls it like any other tool
- **Function tool** = non-LLM tool (search, code execution, MCP-backed)
- **Execution loop** = `Runner.run(...)` inside `aprocess()` — the SDK handles tool_call -> execute -> return -> repeat
- **Streaming** = `Runner.run_streamed(...)` inside `aprocess()`
- **Agent-tool set** = built once at construction, static across requests

### How agent-as-tool works concretely

1. For each policy-approved model in `available_models`, `OrchestratorAgentFactory` creates an `Agent` instance backed by that model.
2. It calls `Agent.as_tool()` on each to produce a tool wrapper with a description derived from the model's capabilities.
3. These tool wrappers are registered on the main orchestrator Agent.
4. When the orchestrator decides to delegate, it emits a `tool_call`. The SDK Runner intercepts this, runs the sub-agent's execution loop, and returns the result to the orchestrator as a `tool_result`.
5. The orchestrator sees the result and decides the next step (more tool calls, or final response).

### Supporting non-OpenAI models

The OpenAI Agents SDK supports custom model providers via the `Model` interface. For each non-OpenAI model (Anthropic, Qwen, NVIDIA NIM, etc.), we implement a thin Model adapter that translates the SDK's internal protocol to the provider's API. This means the orchestrator can be GPT-4o while specialists can be Claude, Qwen, or Llama — the SDK execution loop works identically regardless of which provider backs each agent.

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

*Out of scope for current implementation. See [Section 18](#18-future-plans--out-of-scope-for-current-implementation) for the durable workflow design.*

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
4. `OrchestratorAgentFactory`: wrap each declared model as an agent-tool via `Agent.as_tool()`, build dynamic system prompt
5. `OrchestratorRuntime`: thin wrapper around SDK `Runner.run()` / `Runner.run_streamed()`
6. `TenantPolicy` with basic model and tool filtering
7. Custom `Model` adapters for non-OpenAI providers (Anthropic, NVIDIA NIM)
8. Orchestrator recipe in `NemoSwitchyardRecipes`
9. Unit tests in `tests/test_orchestrator_strategy.py`
10. Optional: `NemoSwitchyardRequestPreFilterStrategy`

### Do not build now

The following are explicitly out of scope for the current implementation. They are documented in [Section 18](#18-future-plans--out-of-scope-for-current-implementation).

1. Durable workflow layer (`WorkflowEscalator`, `ExecutionState`)
2. Full observability layer (`TraceRecorder`, detailed cost/latency telemetry)
3. Session persistence
4. Fully free-form workflow synthesis
5. Deep recursive multi-agent systems
6. Enormous skill registries with no filtering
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

- Dynamically constructed per request based on policy-filtered tools, skills, and specialists.
- Each tool and specialist should have a clear, concise description so the orchestrator can judge when to use it.
- Poorly described tools cause unnecessary delegation. Tool descriptions are load-bearing.

### 3. Delegation guidance

- If a task matches a specialist's expertise and is beyond your own, delegate to that specialist.
- If a task requires external data or actions, use the appropriate tool.
- Do not delegate subtasks you can handle yourself.
- If you are unsure whether to delegate, try answering directly first.

### Design principles for system prompt construction

- The prompt is assembled dynamically by `OrchestratorAgentFactory`, not hard-coded.
- Capabilities visible to the orchestrator are filtered by `TenantPolicy` before prompt assembly. If a tool is not in the prompt, the orchestrator cannot call it. This is structural enforcement.
- Skill definitions can inject additional context or instructions into the prompt when matched.
- The prompt should be kept concise. Including too many tool and specialist descriptions increases latency and degrades model attention. Filter aggressively.

### Why this works

Modern tool-calling models are trained to decide when to use tools. The system prompt provides the judgment criteria, and the model applies them. This is the same pattern used by production agent systems (Cursor, Claude Code, ChatGPT with plugins). A separate classifier adds latency, maintenance burden, and a second point of failure without meaningfully improving routing accuracy for most workloads.

### When to reconsider

If cost becomes a concern at scale (e.g., the orchestrator model is expensive and a large fraction of requests are trivial), a cheap pre-classifier can be added as an optimization. This is a scaling decision, not an architectural one, and should be driven by production cost data rather than built speculatively.

## 17. Final Recommendation

The orchestrator is implemented as a Nemo Switchyard strategy:

- `NemoSwitchyardOrchestratorStrategy` replaces `NemoSwitchyardOpenAIClientStrategy` in the chain.
- It uses the OpenAI Agents SDK internally to run a central orchestrator agent.
- The orchestrator self-judges complexity via its system prompt and decides when to answer directly, use tools, or delegate to specialists.
- Each declared LLM is wrapped as a specialist agent and exposed as a tool via the SDK's `Agent.as_tool()` mechanism.
- The SDK Runner owns the execution loop: tool_call interception, sub-agent execution, result passing, and repeat until final response.
- Handoffs only when a specialist should take over the conversation.
- Skills are an application-level reusable capability layer.
- User-declared LLMs are passed in the strategy config, validated at construction, and wrapped as agent-tools. The tool set is static across requests.
- Policy is enforced structurally by filtering the capability manifest before agent construction, not by prompt compliance.
- An optional `NemoSwitchyardRequestPreFilterStrategy` handles trivial rejections before the orchestrator.

All existing Switchyard infrastructure — the strategy chain, ProxyContext, protocol translation, logging, debug, stats, recipes, FastAPI server, and CLI entry points — is reused without modification.

This gives the product the right balance of simplicity, extensibility, and control. Users adopt the orchestrator by switching one strategy in their recipe. Everything else works as before.

## 18. Future Plans — Out of Scope for Current Implementation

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
