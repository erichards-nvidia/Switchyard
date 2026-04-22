# Design Doc: V2 Random Routing (Dice-Roll LLM Backend)

**Author:** Lin Jia
**Date:** 2026-04-21
**Status:** Draft

---

## 1. Motivation

V1 does random strong/weak routing by configuring
`NemoSwitchyardRouteLLMStrategy` with `router_type="random"`
(`nemo_switchyard/strategy/routellm.py`). Under the hood,
`_classify_and_route` asks the RouteLLM `Controller` for the `"random"`
router and calls `router.calculate_strong_win_rate(prompt)` — which, for
RouteLLM's `RandomRouter`, is a `random.random()` call on a uniform
`[0, 1)` distribution. The resulting sample is compared against
`config.threshold`; score ≥ threshold → strong, else → weak.

That path gets the right behaviour, but drags a lot of machinery
behind it:

- **RouteLLM `Controller` boot cost.** Even for `router_type="random"`,
  constructing the Controller instantiates every registered router class
  and wires up LiteLLM client pools, strong/weak model resolution, and
  (optionally) HuggingFace tokenizer downloads. The library is designed
  for semantic routing; random routing rides along for free, but we pay
  the import-time and memory cost.
- **Inverted `threshold` semantics.** Documented in
  `nemo_switchyard/config/routellm.py`: `threshold=0.3` → most traffic
  to strong, `threshold=0.7` → most traffic to weak. It matches the
  semantic case (higher threshold = more confidence required to pick
  strong), but for the random case it is a "high number means less of
  the thing you named" footgun.
- **Per-tier wire-format flexibility is missing in V1.** V1's
  `ModelBackendConfig` supports `api_format="openai"|"anthropic"` but
  only when coupled with the RouteLLM strategy; plain `router_type="random"`
  goes through LiteLLM for both tiers. V2's four-role chain already
  separates routing from the LLM call, which means a clean way to
  express "strong tier on Anthropic-native `/v1/messages`, weak tier on
  OpenAI Chat Completions" falls out naturally if we build the router
  as an `LLMBackend` that delegates to another `LLMBackend` per tier.

PinchBench shows that a 50/50 random split across Claude Opus 4.6 and
Nemotron-3-super matches all-strong quality (90.0% vs 88.7% top
accuracy) at roughly half the cost, so a clean V2 native path is worth
shipping on its own merits — not just to drop the RouteLLM dependency.

V1's `NemoSwitchyardRouteLLMStrategy` stays in maintenance; V1's
`claude_code_recipe` keeps working unchanged. This doc is about
delivering a V2 equivalent that new work can build on.

---

## 2. System Overview

Drop a dedicated `LLMBackend` into the V2 chain that takes a single
`RandomRoutingConfig` (strong tier + weak tier + coin bias), builds
each tier's concrete inner `LLMBackend` on construction by
dispatching on a `BackendFormat` enum, then flips a weighted coin per
request, rewrites the body's `model` field, and delegates to the
picked inner backend.

```
Client (OpenAI Chat / Anthropic / Responses)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                        SwitchyardV2                        │
│                                                            │
│  [RequestProcessor*] ──► RandomRoutingLLMBackend ──► [ResponseProcessor*] ──► ResponseTranslator
│                                │                           │
│                                │ rng.random() < p_strong   │
│                                │                           │
│              ┌─────────────────┼─────────────────┐         │
│              ▼                                   ▼         │
│      ┌──────────────┐                   ┌──────────────┐   │
│      │ strong tier  │                   │  weak tier   │   │
│      │  (Anthropic) │                   │   (OpenAI)   │   │
│      │  model=X ────┼── /v1/messages    │  model=Y ────┼── /v1/chat/completions
│      └──────────────┘                   └──────────────┘   │
└───────────────────────────────────────────────────────────┘
```

The outer backend is format-agnostic — it advertises all
`ChatRequestType` values in `supported_request_types` and does no
translation of its own. Translation is the inner backend's job, exactly
as it is today for `OpenAILLMBackend.call()` and
`AnthropicNativeLLMBackend.call()` (both of which call
`ChatRequestTranslationEngine.to_any_of(...)` as their first line).

```mermaid
flowchart LR
    Client[Client request] --> EP[SwitchyardV2 endpoint]
    EP --> Chain[SwitchyardV2 chain]
    Chain --> RRBackend["RandomRoutingLLMBackend.call()"]
    RRBackend -->|"rng.random() < strong_probability"| Strong["strong tier backend.call()"]
    RRBackend -->|else| Weak["weak tier backend.call()"]
    Strong --> RespStrong["ChatResponse (strong model)"]
    Weak --> RespWeak["ChatResponse (weak model)"]
    RespStrong --> Translator[DefaultResponseTranslator]
    RespWeak --> Translator
    Translator --> Client
```

---

## 3. Core Components

Three small value types + one `LLMBackend`, all inside
`nemo_switchyard/foundation/usage_cases/random_routing/`.

### 3.1 `BackendFormat`

```python
# foundation/usage_cases/random_routing/random_routing_config.py

class BackendFormat(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
```

Inherits `str` so values survive JSON / YAML round-trips. Each enum
member maps to exactly one inner `LLMBackend`:

- `OPENAI` → `OpenAILLMBackend` wrapping an `OpenAILLMClient` (hits
  `/v1/chat/completions`).
- `ANTHROPIC` → `AnthropicNativeLLMBackend` wrapping an
  `AsyncAnthropic` client (hits `/v1/messages`).

### 3.2 `RandomRoutingTier`

```python
@dataclass(frozen=True)
class RandomRoutingTier:
    model: str                                        # body["model"] override, non-empty
    backend_format: BackendFormat = BackendFormat.OPENAI
    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None
```

Pure configuration — no pre-built `LLMBackend` here. The router turns
each tier into its concrete inner backend on construction. Three knobs
that used to be separate concerns collapse into one value: *which
model, on which wire format, with which credentials*.

Dropped from the earlier draft: `label`. The tier is always one of
exactly two positional roles (strong or weak), and the router writes
`"strong"` / `"weak"` positionally to `ctx.metadata`. An explicit label
field added a third source of truth with no payoff.

### 3.3 `RandomRoutingConfig`

```python
@dataclass(frozen=True)
class RandomRoutingConfig:
    strong: RandomRoutingTier
    weak: RandomRoutingTier
    strong_probability: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.strong_probability <= 1.0:
            raise ValueError(...)
```

Single configuration surface for the whole backend. Validation lives
here, not on the backend, so config bugs fail at config construction
rather than at backend construction (and definitely not at the first
request).

### 3.4 `RandomRoutingLLMBackend`

```python
class RandomRoutingLLMBackend(LLMBackend):
    def __init__(
        self,
        config: RandomRoutingConfig,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self._config = config
        self._strong_backend = self._build_backend(config.strong)
        self._weak_backend = self._build_backend(config.weak)
        self._rng = rng if rng is not None else random.Random()

    @property
    def supported_request_types(self) -> list[ChatRequestType]:
        return list(ChatRequestType)  # format-agnostic; inner backend normalises

    @staticmethod
    def _build_backend(tier: RandomRoutingTier) -> LLMBackend:
        if tier.backend_format is BackendFormat.OPENAI:
            return OpenAILLMBackend(OpenAILLMClient(
                api_key=tier.api_key,
                base_url=tier.base_url,
                timeout=tier.timeout,
            ))
        if tier.backend_format is BackendFormat.ANTHROPIC:
            kwargs = {"api_key": tier.api_key}
            if tier.base_url is not None:
                kwargs["base_url"] = strip_v1_suffix(tier.base_url)
            if tier.timeout is not None:
                kwargs["timeout"] = tier.timeout
            return AnthropicNativeLLMBackend(AsyncAnthropic(**kwargs))
        raise ValueError(f"Unsupported backend_format: {tier.backend_format!r}")

    async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse:
        use_strong = self._rng.random() < self._config.strong_probability
        tier = self._config.strong if use_strong else self._config.weak
        backend = self._strong_backend if use_strong else self._weak_backend
        request.body["model"] = tier.model  # type: ignore[attr-defined]
        ctx.metadata["_random_routing_tier"] = "strong" if use_strong else "weak"
        ctx.metadata["_proxy_actual_model"] = tier.model
        return await backend.call(ctx, request)
```

### 3.5 Why this shape

- **Config-first, not tier-first.** The backend's public constructor
  takes one `RandomRoutingConfig` argument (plus an injectable RNG for
  tests). No pre-built `LLMBackend` escape hatch — users describe
  intent (model + format + credentials) and the backend materialises
  it. Advanced callers who genuinely need a third-party backend (e.g.
  `LatencyServiceLLMBackend` as a tier) can subclass and override
  `_build_backend`, or skip the recipe and hand-wire `SwitchyardV2`
  directly.
- **Enum dispatch, not polymorphism.** A tier is *config*, not *code*.
  Using an enum keeps the tier serialisable to YAML/JSON (inherits
  `str`), lets operators spell config in flat files, and centralises
  SDK-specific quirks (like Anthropic's `/v1` stripping) in one
  `_build_backend` method.
- **`strong_probability` replaces inverted `threshold`.** `1.0` =
  always strong, `0.0` = always weak, `0.5` = 50/50. Migration note for
  anyone porting V1 configs: `strong_probability = 1.0 - v1_threshold`.
- **`supported_request_types = list(ChatRequestType)`.** The outer
  wrapper does no translation — it hands the `ChatRequest` straight
  through to the picked inner backend, which runs
  `ChatRequestTranslationEngine.to_any_of(...)` against its own
  `supported_request_types`. This is why heterogeneous-tier setups
  (Anthropic-native strong + OpenAI-compat weak) just work.
- **Anthropic `/v1` stripping on construction.** The Anthropic SDK
  appends `/v1/messages` itself, so `base_url="https://host/v1"` would
  become `https://host/v1/v1/messages`. The existing
  `strip_v1_suffix` helper in `foundation/server/anthropic_probe.py`
  handles the trim; we reuse it so both callers behave identically.
- **`rng` is injectable.** Tests pass `random.Random(seed=...)` for
  reproducible distribution assertions; default is a fresh
  per-instance RNG so tests don't collide on module-level state.

### 3.6 Backend tuning

Two per-tier concerns land on the LLM backend itself (not on the
router or the tier) so they apply uniformly whether the backend is
used inside `random_routing_recipe`, inside `passthrough_recipe`, or
hand-wired by a caller:

1. **`max_output_tokens` fallback.** NVIDIA NIM returns 32-token
   completions when `max_tokens` is omitted. `OpenAILLMBackend`
   injects `body["max_tokens"] = tuning.max_output_tokens` only when
   the caller's body has neither `max_tokens` nor
   `max_completion_tokens`. `AnthropicNativeLLMBackend` does the
   equivalent check against `max_tokens` alone (Anthropic requires
   it). A client-supplied cap is **never** overridden.
2. **Reasoning effort.** A cross-format `ReasoningEffort` enum —
   `DISABLED / LOW / MEDIUM / HIGH / XHIGH / MAX` — that each backend
   translates to its native wire field. The tuning field is nullable
   so `None` means "passthrough" (leave the body's reasoning fields
   alone); this distinguishes "respect client intent" from
   `ReasoningEffort.DISABLED` which forces thinking off explicitly.
   Values match the wire strings used by both OpenAI
   (`reasoning_effort`) and Anthropic (`output_config.effort`),
   so no translation table is needed — each backend just passes the
   enum's `.value` through.

```python
# foundation/infra/llm_backend_tuning.py

class ReasoningEffort(str, Enum):
    DISABLED = "disabled"
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    XHIGH    = "xhigh"   # Anthropic Opus 4.7 only
    MAX      = "max"     # Anthropic Opus 4.6 / 4.7 / Sonnet 4.6


@dataclass(frozen=True)
class LLMBackendTuning:
    max_output_tokens: int | None = None
    reasoning_effort: ReasoningEffort | None = None
```

Per-format mapping of `tuning.reasoning_effort`:

| tuning value | OpenAI backend | Anthropic backend |
|---|---|---|
| `None` (passthrough) | body untouched | body["thinking"] and body["output_config"] untouched; body["reasoning_effort"] always stripped (not an Anthropic field) |
| `DISABLED` | pop `reasoning_effort` | `thinking = {"type": "disabled"}` |
| `LOW` | `reasoning_effort = "low"` | `thinking = {"type": "adaptive"}` + `output_config["effort"] = "low"` |
| `MEDIUM` | `reasoning_effort = "medium"` | `thinking = {"type": "adaptive"}` + `output_config["effort"] = "medium"` |
| `HIGH` | `reasoning_effort = "high"` | `thinking = {"type": "adaptive"}` + `output_config["effort"] = "high"` |
| `XHIGH` | **ValueError** at `OpenAILLMBackend(...)` construction | `thinking = {"type": "adaptive"}` + `output_config["effort"] = "xhigh"` |
| `MAX` | **ValueError** at `OpenAILLMBackend(...)` construction | `thinking = {"type": "adaptive"}` + `output_config["effort"] = "max"` |

**Why adaptive + `output_config.effort` on Anthropic.** The older
`thinking = {"type": "enabled", "budget_tokens": N}` pattern is
deprecated on Claude Opus 4.6 / Sonnet 4.6 and **returns a 400 on
Claude Opus 4.7 and later**. Anthropic's replacement is adaptive
thinking combined with the new top-level `output_config.effort`
parameter, which affects all output tokens (thinking, text, tool
calls) — matching the high-level "effort" concept that OpenAI's
`reasoning_effort` also expresses. The tuning layer targets these
new-generation models; a caller with an older Claude model sets
`reasoning_effort=None` and writes `body["thinking"]` explicitly.

**Why OpenAI throws on XHIGH / MAX.** OpenAI's `reasoning_effort`
top-level value tops out at `"high"` — passing `"xhigh"` or `"max"`
would either be silently ignored or 400 depending on the server. We
prefer the misconfiguration to surface at backend construction
(recipe wiring / test setup) rather than at first request. Callers
who need those levels either move the tier to
`BackendFormat.ANTHROPIC`, cap at `HIGH`, or set `reasoning_effort=None`
and write the custom field directly (escape hatch for any
OpenAI-compat server with non-standard reasoning knobs).

**Supported models.** This tuning layer targets Claude Opus 4.6,
Claude Opus 4.7, and Claude Sonnet 4.6 on the Anthropic side — the
"4.6/4.7 generation". `XHIGH` is Opus 4.7 only; older Claude 4
models (Opus 4.5 and earlier) reject the adaptive thinking mode and
should be driven with `reasoning_effort=None` plus a caller-supplied
`body["thinking"]`. On the OpenAI side, any model that understands
`reasoning_effort` works (GPT-5.x, o-series, newer NIM deployments).

### 3.7 NVIDIA Inference Hub examples

Three practical configurations against `inference-api.nvidia.com`:

**Example 1 — Claude Opus 4.7 via Anthropic-native with HIGH effort:**

```python
strong_tier = RandomRoutingTier(
    model="aws/anthropic/bedrock-claude-opus-4-7",
    backend_format=BackendFormat.ANTHROPIC,
    api_key=nvidia_api_key,
    base_url="https://inference-api.nvidia.com/v1",
    tuning=LLMBackendTuning(
        max_output_tokens=32000,
        reasoning_effort=ReasoningEffort.HIGH,
    ),
)
# Outgoing Anthropic body carries:
#   max_tokens    = 32000   (when client omits it)
#   thinking      = {"type": "adaptive"}
#   output_config = {"effort": "high"}
#   reasoning_effort stripped regardless
```

**Example 1a — Maximum-effort coding / deep-reasoning tier on Opus 4.7:**

```python
strong_tier = RandomRoutingTier(
    model="aws/anthropic/bedrock-claude-opus-4-7",
    backend_format=BackendFormat.ANTHROPIC,
    api_key=nvidia_api_key,
    base_url="https://inference-api.nvidia.com/v1",
    tuning=LLMBackendTuning(
        max_output_tokens=65536,
        reasoning_effort=ReasoningEffort.XHIGH,   # Opus 4.7 only
    ),
)
# Anthropic's own guidance for Opus 4.7: "Start with xhigh for coding
# and agentic use cases."  The MAX level is reserved for frontier
# problems; on most workloads it adds cost without meaningful gain.
```

**Example 2 — Nemotron Super (open-source, reasoning baked in at model
level):**

```python
weak_tier = RandomRoutingTier(
    model="nvidia/nvidia/nemotron-3-super-v3",
    backend_format=BackendFormat.OPENAI,
    api_key=nvidia_api_key,
    base_url="https://inference-api.nvidia.com/v1",
    tuning=LLMBackendTuning(
        max_output_tokens=16000,
        reasoning_effort=ReasoningEffort.DISABLED,
    ),
)
# Outgoing OpenAI body carries:
#   max_tokens = 16000   (when client omits both caps)
#   reasoning_effort stripped
# Server ignores the strip (Nemotron's reasoning is baked in); the
# strip is defensive against clients that happen to send one.
```

**Example 3 — Qwen3-style open-source with a non-standard thinking
field (`extra_body.chat_template_kwargs.enable_thinking: bool`):**

```python
weak_tier = RandomRoutingTier(
    model="alibaba/qwen/qwen3-32b",
    backend_format=BackendFormat.OPENAI,
    api_key=nvidia_api_key,
    base_url="https://inference-api.nvidia.com/v1",
    tuning=LLMBackendTuning(
        max_output_tokens=16000,
        reasoning_effort=None,            # passthrough — don't touch
    ),
)

# Caller (or a RequestProcessor earlier in the chain) sets the
# Qwen-specific field on the request body directly:
#   request.body["extra_body"] = {
#       "chat_template_kwargs": {"enable_thinking": True},
#   }
# The OpenAI backend forwards extra_body unchanged because tuning is
# None; nothing fights for the reasoning slot.
```

The third pattern — tuning yields control, caller supplies custom
wire shape — is the escape hatch for any OSS server whose reasoning
field doesn't match OpenAI's `reasoning_effort` convention.

---

## 4. File Layout

Follows the AGENTS.md rule "file name = snake_case of the primary
class". Three files in the usage case folder:

- `nemo_switchyard/foundation/usage_cases/random_routing/__init__.py` —
  re-exports `BackendFormat`, `RandomRoutingConfig`,
  `RandomRoutingTier`, `RandomRoutingLLMBackend`.
- `nemo_switchyard/foundation/usage_cases/random_routing/random_routing_config.py` —
  the enum + two frozen dataclasses from §3.1–3.3. Co-locating these
  three mirrors
  `foundation/usage_cases/latency_service/latency_service_backend_config.py`,
  which similarly bundles `LatencyServiceEndpoint` +
  `LatencyServiceBackendConfig`.
- `nemo_switchyard/foundation/usage_cases/random_routing/random_routing_llm_backend.py` —
  the backend from §3.4.

Plus:

- `nemo_switchyard/__init__.py` adds `BackendFormat`,
  `RandomRoutingConfig`, `RandomRoutingTier`,
  `RandomRoutingLLMBackend`, `LLMBackendTuning`, `ReasoningEffort` to
  `__all__`.
- `nemo_switchyard/foundation/infra/llm_backend_tuning.py` — new
  module housing the tuning dataclass + enum + Anthropic thinking-budget
  constants. Sits alongside the other infra primitives because the
  tuning is a backend-level contract, not a random-routing-level one.
- `nemo_switchyard/foundation/infra/recipes.py` adds
  `SwitchyardV2Recipes.random_routing_recipe`.

---

## 5. Recipe

Because the whole configuration is already bundled in one
`RandomRoutingConfig`, the recipe just wires it into a `SwitchyardV2`:

```python
# Added to SwitchyardV2Recipes in foundation/infra/recipes.py

@staticmethod
def random_routing_recipe(
    config: RandomRoutingConfig,
    *,
    rng: random.Random | None = None,
) -> SwitchyardV2:
    """Chain: ``RandomRoutingLLMBackend → DefaultResponseTranslator``."""
    return SwitchyardV2(
        backend=RandomRoutingLLMBackend(config, rng=rng),
        translator=DefaultResponseTranslator(),
    )
```

### 5.1 Same-format usage (PinchBench / Claude Code 50/50)

```python
from nemo_switchyard import (
    BackendFormat, RandomRoutingConfig, RandomRoutingTier, SwitchyardV2Recipes,
)

config = RandomRoutingConfig(
    strong=RandomRoutingTier(
        model="openai/aws/anthropic/bedrock-claude-opus-4-6",
        backend_format=BackendFormat.OPENAI,
        api_key=nvidia_api_key,
        base_url="https://inference-api.nvidia.com/v1",
    ),
    weak=RandomRoutingTier(
        model="openai/nvidia/nvidia/nemotron-3-super-v3",
        backend_format=BackendFormat.OPENAI,
        api_key=nvidia_api_key,
        base_url="https://inference-api.nvidia.com/v1",
    ),
    strong_probability=0.5,
)
switchyard = SwitchyardV2Recipes.random_routing_recipe(config)
```

### 5.2 Heterogeneous tiers (the reason the enum exists)

```python
config = RandomRoutingConfig(
    strong=RandomRoutingTier(
        model="claude-opus-4-6",
        backend_format=BackendFormat.ANTHROPIC,
        api_key=anthropic_key,
        base_url="https://api.anthropic.com",
    ),
    weak=RandomRoutingTier(
        model="nvidia/moonshotai/kimi-k2.5",
        backend_format=BackendFormat.OPENAI,
        api_key=nvidia_key,
        base_url="https://inference-api.nvidia.com/v1",
    ),
    strong_probability=0.5,
)
switchyard = SwitchyardV2Recipes.random_routing_recipe(config)
```

The strong tier hits `POST /v1/messages` natively via
`AnthropicNativeLLMBackend`; the weak tier hits
`POST /v1/chat/completions` via `OpenAILLMBackend`. Inbound format
translation (Anthropic ↔ OpenAI Chat) happens inside each inner
backend via `ChatRequestTranslationEngine` — the router itself never
touches the request shape.

---

## 6. Tests

Unit-only, no live API, placed under `tests/`:

### `tests/test_llm_backend_tuning.py`

- `ReasoningEffort` — str inheritance, value strings (`"disabled"`,
  `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`), constructible
  from string, rejects unknown values.
- `OPENAI_UNSUPPORTED_REASONING_EFFORTS` — contract: exactly `XHIGH`
  and `MAX` are flagged; `DISABLED / LOW / MEDIUM / HIGH` must stay
  valid.
- `LLMBackendTuning` — default empty is passthrough; all-field
  construction; frozen semantics; equality. The dataclass itself
  accepts every enum level (backend-specific rejection happens
  downstream).

### `tests/test_switchyard_v2.py` (`TestOpenAILLMBackendTuning`)

- Default tuning is passthrough (no `max_tokens`, no
  `reasoning_effort` injection; caller body not mutated).
- `max_output_tokens` injected only when both `max_tokens` and
  `max_completion_tokens` are absent on the caller's body; parametrised
  over both client-provided variants.
- `reasoning_effort=DISABLED` strips the caller's `reasoning_effort`.
- `reasoning_effort=LOW/MEDIUM/HIGH` writes the matching wire value.
- `reasoning_effort=None` passes the caller's value through unchanged.
- Caller body is not mutated across two back-to-back calls.
- `reasoning_effort=XHIGH / MAX` raises `ValueError` at
  `OpenAILLMBackend(...)` construction (parametrised); message
  mentions "Anthropic-only".
- All supported levels (`DISABLED / LOW / MEDIUM / HIGH`) construct
  cleanly (parametrised).

### `tests/test_anthropic_native_llm_backend.py` (`TestAnthropicNativeLLMBackendTuning`)

- `reasoning_effort` is stripped unconditionally, even with passthrough
  tuning.
- Passthrough + caller `thinking={...}` → caller value preserved.
- `DISABLED` sets `body["thinking"] = {"type": "disabled"}` even when
  the caller had supplied a different `thinking` block.
- `LOW / MEDIUM / HIGH / XHIGH / MAX` all emit
  `body["thinking"] = {"type": "adaptive"}` and
  `body["output_config"] = {"effort": <level>}` (parametrised).
- Caller-supplied `output_config` siblings are preserved; only the
  `effort` key is set by the tuning (merge, not clobber).
- `max_output_tokens` injected when client omits `max_tokens`;
  client-supplied `max_tokens` wins.

### `tests/test_random_routing_config.py`

- `BackendFormat` — value names match V1 strings (`"openai"`,
  `"anthropic"`), inherits `str`, rejects unknown values.
- `RandomRoutingTier` — default `backend_format` is `OPENAI`; all-fields
  construction; rejects empty `model`; frozen semantics; equality.
- `RandomRoutingConfig` — default `strong_probability=0.5`; rejects
  out-of-range probabilities (parametrised over `{-0.1, -1.0, 1.1, 2.0,
  inf}`); accepts valid probabilities (parametrised over
  `{0.0, 0.25, 0.5, 0.75, 1.0}`); frozen semantics.
- Tier `tuning` field — default is empty `LLMBackendTuning()`, explicit
  value preserved, immutable, participates in equality.

### `tests/test_random_routing_llm_backend.py`

- **`_build_backend` dispatcher.** Parametrised: `OPENAI` builds
  `OpenAILLMBackend` with the right client kwargs; `ANTHROPIC` builds
  `AnthropicNativeLLMBackend`; Anthropic's `/v1` suffix is stripped;
  `None` values for `base_url` / `timeout` are omitted from the
  `AsyncAnthropic` call (not passed as `None`).
- **Tuning propagation.** Custom per-tier `LLMBackendTuning` flows
  through `_build_backend` into the inner backend's constructor
  (`tuning=tier.tuning`) for both OPENAI and ANTHROPIC paths.
- **Distribution sanity.** Seeded `random.Random(seed=42)` + 10k draws.
  Two mock `LLMBackend`s (`_RecordingBackend`). Assert strong share
  falls within `strong_probability ± 0.02` for `p ∈ {0.25, 0.5, 0.75}`.
  `p=0.0` always picks weak; `p=1.0` always picks strong.
- **Model rewrite.** Body's `model` is set to the picked tier's
  `model`; other body fields untouched.
- **Metadata tags.** `ctx.metadata["_random_routing_tier"]` is
  `"strong"` or `"weak"` positionally; `_proxy_actual_model` matches
  the picked model.
- **Delegation integrity.** Response from the inner backend flows back
  through `call()` unmodified; exactly one inner backend per request.
- **Heterogeneous tiers.** Strong tier on Anthropic, weak on OpenAI —
  seeded 100 draws, assert each tier only ever sees its own model
  name.

### `tests/test_random_routing_recipe.py`

- Structural: recipe returns `SwitchyardV2`, contains one
  `RandomRoutingLLMBackend`, translator is `DefaultResponseTranslator`,
  config identity flows through to the backend, `rng` flows through.
- Validation passthrough — config-level `ValueError`s surface
  untouched.
- End-to-end smoke: seeded 50 requests against a recipe with two
  patched `OpenAILLMClient.acompletion` mocks; assert each tier's
  client only ever sees its own model and both tiers were used.

---

## 7. Out of Scope (called out as follow-ups, not built here)

- **RoutingStats endpoint parity.** V1 exposes per-tier request counts
  and token breakdowns at `GET /v1/routing/stats` via
  `RoutingStatsEndpoint`. A future follow-up can land a
  `RandomRoutingStatsResponseProcessor` that reads
  `ctx.metadata["_random_routing_tier"]`, aggregates stats, and exposes
  `get_endpoint()` so `SwitchyardV2.iter_components()` picks it up
  automatically — same hook the V1 strategy uses today.
- **V2 CLI subcommand.** No `nemo-switchyard-v2 random-route ...` in
  this scope. `run_server_v2.py` stays lean; the library API
  (recipe plus direct assembly) covers us until there's real user
  demand.
- **N-way weighted routing.** `RandomRoutingConfig` hard-codes
  `strong` / `weak`. Going to 3+ tiers (a `list[RandomRoutingTier]`
  plus weights) is a mechanical extension later.
- **Per-request weight overrides.** V1 supports
  `extra_body["switchyard_router_threshold"]` for per-request threshold
  overrides. Revisit if a benchmark needs per-request control.
- **Additional backend formats.** Today the enum has two values
  (`OPENAI`, `ANTHROPIC`). Adding a new format (e.g. Google's Gemini
  SDK) is a matter of appending an enum member and a `_build_backend`
  branch.
- **V1 `claude_code_recipe` port.** The V1 recipe stays as-is. A
  follow-up PR can add `SwitchyardV2Recipes.claude_code_recipe()` that
  wraps `random_routing_recipe` with Anthropic inbound defaults.

---

## 8. Risks and Alternatives

### Alternative: keep `RandomRoutingTier.backend: LLMBackend` escape hatch

Earlier drafts accepted a pre-built `LLMBackend` on the tier. That
made the "I want a `LatencyServiceLLMBackend` as a tier" case trivial
but added three problems: (1) dataclass field types become untyped
because `LLMBackend` is an ABC with dozens of concrete subclasses,
(2) the config is no longer serialisable because you can't put a live
SDK client in a YAML file, and (3) it leaks construction concerns into
the caller (credentials, timeouts, shared-client sharing) that the
backend should own.

**Rejected.** The enum-driven path covers the two wire formats
we care about today and leaves the door open for more. Advanced
callers who need exotic backends can subclass
`RandomRoutingLLMBackend` and override `_build_backend`, or bypass the
recipe entirely and hand-wire `SwitchyardV2`.

### Alternative: keep V1's `threshold` semantics

**Rejected.** The inversion is the main UX bug we want to drop. The
migration cost is one line of arithmetic
(`strong_probability = 1.0 - v1_threshold`), called out in the doc and
in the recipe's docstring.

### Risk: `body["model"]` mutation on the shared `ChatRequest`

`request.body` is the SDK-native `TypedDict` (e.g.
`CompletionCreateParamsBase`), so writing to it mutates the caller's
dict reference. This matches what `_ModelRewriteRequestProcessor` in
`launch_claude.py` already does, and nothing in V2's chain reads
`body["model"]` after the backend call — the response translator keys
off `request.request_type`, not `model`. If a future response
processor cares, it can read the original model off the
pre-mutation body via a `RequestProcessor` that snapshots it, or the
rewritten model off `ctx.metadata` (we write it there by design).

### Risk: two independent `OpenAILLMClient` instances for a shared-backend config

The `_build_backend` factory builds one fresh client per tier, even
when both tiers point at the same `base_url` / `api_key`. That's two
httpx connection pools instead of one — measurably more memory,
negligibly slower connect time on cold start. The trade-off is
uniformity: the config says "two tiers" and the code creates two
backends, regardless of whether they happen to share a remote. If
per-process HTTP pool sharing becomes a real issue, we can thread an
`OpenAILLMClient` cache behind `_build_backend` keyed on
`(api_key, base_url, timeout)` — but that's premature today.

### Risk: enum exhaustiveness

`_build_backend` raises `ValueError` on unknown `backend_format`
values. Because `BackendFormat` is a closed enum, callers can only
construct known members, so the raise is effectively unreachable —
but it exists to keep the method honest if a new enum member is added
without a matching branch. mypy `--strict` plus the `Literal`-like
exhaustiveness of an `if/is/is/raise` chain gives us the coverage we
need without a `match` statement (which requires Python 3.10+, already
our floor).

---

## 9. Stats & cost accounting

Token usage flows through the router in a single place —
`RandomRoutingLLMBackend.call()` — so stats collection lives there
too. Two new files in the usage-case package carry the work:

- `random_routing_stats.py` — `ModelTokenStats` + `RoutingStats`
  dataclasses. Thread-safe when used through the backend's
  `threading.Lock`. Primary store is a per-model dict keyed by model
  name; the strong/weak tier summary is a derived view.
- `random_routing_llm_backend.py` grows `_record_routing_decision`,
  `_record_routing_usage`, and a per-`ChatResponse`-subclass
  extractor for every non-streaming and streaming response type.

### 9.1 Wire shape (what `GET /v1/routing/stats` returns)

Redesigned fresh for V2 — no V1 RouteLLM constraints. Hybrid: per-
model primary (so `cost_estimator.estimate_cost(stats["models"])`
works directly) plus a compact `tiers` summary for random-routing
attribution.

```json
{
  "total_requests": 42,
  "total_tokens": {
    "prompt": 12340,
    "completion": 5670,
    "total": 18010,
    "reasoning": 1200,
    "cached": 4000,
    "cache_creation": 800
  },
  "models": {
    "aws/anthropic/bedrock-claude-opus-4-7": {
      "tier": "strong",
      "calls": 21,
      "prompt_tokens": 7000,
      "completion_tokens": 4000,
      "total_tokens": 11000,
      "reasoning_tokens": 1200,
      "cached_tokens": 3200,
      "cache_creation_tokens": 800,
      "token_pct": 61.08
    },
    "nvidia/nvidia/nemotron-3-super-v3": {
      "tier": "weak",
      "calls": 21,
      "prompt_tokens": 5340,
      "completion_tokens": 1670,
      "total_tokens": 7010,
      "reasoning_tokens": 0,
      "cached_tokens": 800,
      "cache_creation_tokens": 0,
      "token_pct": 38.92
    }
  },
  "tiers": {
    "strong": {
      "model": "aws/anthropic/bedrock-claude-opus-4-7",
      "calls": 21, "request_pct": 50.0,
      "total_tokens": 11000, "token_pct": 61.08
    },
    "weak": {
      "model": "nvidia/nvidia/nemotron-3-super-v3",
      "calls": 21, "request_pct": 50.0,
      "total_tokens": 7010, "token_pct": 38.92
    }
  }
}
```

Note `cache_creation_tokens` as a first-class subset of
`prompt_tokens`. It's 0 on every OpenAI-shaped response and non-zero
on every Anthropic response where the request hit a cache write
event (5-minute TTL by default).

### 9.2 The Anthropic three-bucket input accuracy fix

Anthropic's `usage.input_tokens`,
`usage.cache_creation_input_tokens`, and
`usage.cache_read_input_tokens` are **three sibling fields**, not
parent/child. V1 stats (and the existing langgraph orchestrator
stats) only read OpenAI-shaped
`usage.prompt_tokens_details.cached_tokens`, which the Anthropic SDK
never populates — so on cache-heavy Anthropic traffic V1
undercounts `prompt_tokens` by 20-40 % and silently folds cache
writes into the base bucket, missing the 25 % write premium.

V2 stats normalise to OpenAI semantics: `prompt_tokens = input +
cache_read + cache_creation`, with `cached_tokens` =
`cache_read_input_tokens` and `cache_creation_tokens` =
`cache_creation_input_tokens`. Downstream cost math is then uniform
across backends.

The OpenAI Responses API fix is smaller but real: its cached-tokens
counter lives under `usage.input_tokens_details.cached_tokens`, not
the `prompt_tokens_details` name V1 RouteLLM reads on a Responses
object (silent 0). The V2 extractor reads the correct nested field.

### 9.3 Streaming

Install a `tap()` on every streaming response type unconditionally.
The tap fires for every chunk; it records usage once when a
usage-bearing chunk arrives:

- OpenAI Chat: `ChatCompletionChunk.usage` is non-None only when
  the caller sent `stream_options.include_usage=True` — the SDK
  emits exactly one usage-bearing chunk at stream end. Opt-in.
- OpenAI Responses: `ResponseCompletedEvent.response.usage` carries
  the final usage.
- Anthropic: `RawMessageStartEvent.message.usage` seeds the cache
  numbers; `RawMessageDeltaEvent.usage` refines the cumulative
  output count. We commit once we see `RawMessageStopEvent`.

### 9.4 Cost accounting (`nemo_switchyard/core/cost_estimator.py`)

`estimate_model_cost` now takes a `cache_creation_tokens` parameter
and a `cache_write` pricing key. Input cost splits into three
priced buckets:

```
base_input       = prompt_tokens - cached_tokens - cache_creation_tokens
input_cost       = base_input        * input       / 1e6
                 + cached_tokens     * cached      / 1e6
                 + cache_creation    * cache_write / 1e6
```

For OpenAI models `cache_write` equals `input` (no write premium).
For Anthropic Claude Opus 4.7 the multipliers are base $5 / MTok,
cache write $6.25 / MTok (1.25×), cache read $0.50 / MTok (0.1×),
output $25 / MTok — sourced from
`docs.anthropic.com/en/docs/about-claude/pricing`.

Backward compatible: `cache_creation_tokens` defaults to 0, so
callers that pass only the old four positional args get the same
cost the old two-bucket math would have produced.

`estimate_cost(stats["models"])` consumes the V2 stats shape
directly — no adapter.

### 9.5 Endpoint

The backend implements the existing `RoutingStatsProvider` protocol
(`get_routing_stats` + `reset_routing_stats`) and contributes
`RoutingStatsEndpoint` through `get_endpoint()`.
`NemoSwitchyardServer.create_app()` iterates
`switchyard.iter_components()` at startup and auto-mounts any
component-contributed endpoint, so `GET /v1/routing/stats` and
`POST /v1/routing/stats/reset` appear automatically when the random-
routing recipe is used. Setting `RandomRoutingConfig.enable_stats =
False` makes `get_endpoint()` return `None` — suppresses the route
and short-circuits all recording for micro-benchmarks.

### 9.6 Out of scope (follow-ups)

- Latency tracking (routing overhead, per-tier model-call latency,
  p50 / p99 ring buffers).
- Cross-worker aggregation. Multi-worker mode forks each worker with
  its own `_stats`; scraping `/v1/routing/stats` from different
  workers yields different answers. Needs external state (Redis /
  Prometheus) and is a separate project.
- 1-hour TTL cache pricing. Anthropic's 2× write multiplier needs
  per-tier opt-in because the TTL is chosen at `cache_control` write
  time, not inferred from usage. Add a `RandomRoutingTier` cache-TTL
  field and a per-tier pricing override when we start pinning the
  1-hour TTL.

---

## 10. Summary

One small usage-case folder
(`foundation/usage_cases/random_routing/`) with three value types,
one `LLMBackend`, and one stats module, one new recipe
(`SwitchyardV2Recipes.random_routing_recipe`), a few lines of
`__init__.py` re-exports, and two unit test files. No RouteLLM, no
HuggingFace, no LiteLLM — just a seeded RNG, a weighted coin, and
enum-driven dispatch to the per-tier inner backend. Supports strong +
weak on the same wire format *and* heterogeneous tiers (Anthropic +
OpenAI) with a single config type. Per-model + per-tier token stats
over `/v1/routing/stats` with accurate Anthropic three-bucket cache
accounting and a backwards-compatible `cost_estimator.py` upgrade.
Removes the `threshold`-inversion footgun while it's at it.
