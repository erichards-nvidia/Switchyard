# Rust Core Migration Boundary

The Rust rewrite should preserve Switchyard's public Python API, but it should
not preserve Python's internal architecture when that architecture is the wrong
shape for Rust.

The guiding rule is:

```text
Rust core owns semantic contracts.
PyO3 owns Python compatibility.
```

This means the port should preserve Python's observable behavior, wire
compatibility, and user-facing contracts, while the Rust implementation is free
to replace Python's internal wrappers, inheritance shapes, and design decisions.
Behavioral parity is the contract; Python's implementation structure is not.
Where Python needs to participate in migrated paths, it should use Rust-owned
types through PyO3 bindings rather than passing untyped dictionaries through
helper functions.

The current Rust direction is table-driven:

```text
serde config -> typed component configs -> shared runtime objects -> SwitchyardTable -> host
```

The Rust Axum server already follows that shape. It serves from a
`SwitchyardTable` rather than from Python factory output or per-request config
assembly. Python registries, factories, and plugin entry points remain important
compatibility and integration surfaces, but they should adapt into this Rust
runtime graph instead of becoming Rust core architecture.

## Compatibility Surface

The following should be treated as public interface compatibility requirements.

- Top-level exports from `switchyard.__all__`.
- Common import paths under `switchyard.lib.*` used by tests and users.
- Python-facing chain classes and ABCs:
  - `Switchyard`
  - `RequestProcessor`
  - `LLMBackend`
  - `ResponseProcessor`
  - `TranslationEngine`
  - `RequestPipeline`
  - `ResponsePipeline`
- Request and response behavior:
  - existing SDK-style request and response bodies are accepted
  - existing wire-format names and enum values remain stable while exposed
  - callers see the same request mutation and response streaming behavior
  - Python wrapper identity and `isinstance` dispatch are compatibility details
    to preserve only as long as the legacy Python surface requires them
- Config and wire schemas:
  - `LlmTarget`
  - `BackendFormat`
  - `RandomRoutingConfig`
  - factory config models
- Python compatibility registry and factory APIs:
  - `MiddlewareFactory`
  - `MiddlewareBundle`
  - `register`
  - `lookup`
  - `registered_names`
  - `MiddlewareRegistry`
- Streaming behavior:
  - `tap`
  - `map`
  - `on_complete`
  - single-consume enforcement
  - failed tap quarantine
- Stats and cost snapshot shapes consumed by endpoints, scripts, and tests.

These are the pieces Python tests should continue to assert while internals move
to Rust. They are Python compatibility requirements, not a requirement to keep
the same internal Rust object graph.

## Implementation Details We Can Redesign

The following should not be blindly ported into Rust as core architecture.

- The exact four-role Python chain:

  ```text
  RequestProcessor* -> LLMBackend -> ResponseProcessor* -> TranslationEngine
  ```

- A separate terminal response-translation trait or adapter.
- `MiddlewareBundle` as a Rust concept; it remains a Python compatibility wrapper only.
- Python-style model and factory registries as Rust core concepts.
- Random routing as a separate backend instead of a request processor plus
  `MultiLlmBackend` dispatch.
- Dict-shaped `ProxyContext.metadata` as the primary Rust state model.
- Pydantic as the actual validation engine.
- Python request/response wrapper classes as Rust architecture.
- Python SDK object internals.

Python compatibility wrappers may still expose these concepts. The Rust core
does not need to model them directly unless the semantic contract truly needs
them.

## Translation Boundary

Response finalization should not be modeled as a separate translator trait.
Switchyard exposes a Python-facing `TranslationEngine` wrapper over the Rust
translation crate for compatibility.

The Rust core should instead model response finalization explicitly:

```text
backend response
  -> response conversion plan
  -> client response format
  -> Python compatibility wrapper, if needed
```

The actual format conversion engine belongs in `switchyard-translation`. The
core should depend on clear conversion inputs and outputs, not on a vague
terminal translator trait copied from the old Python implementation.

For Rust-server paths, translation is host-owned. The Axum server owns the
shared translation engine and applies it after route execution. A chain inserted
into a `SwitchyardTable` should not need to carry its own translator unless a
Python compatibility wrapper still requires that constructor shape.

## Rust Core Contracts

The core should move toward semantic contracts like these:

- `ChatRequest`
  - canonical Rust request value and request envelope
  - tagged inbound wire format
  - raw JSON body or typed body representation
  - helpers for semantic fields such as model
- `LlmTarget`
  - model
  - backend format
  - connection metadata
- `RoutingDecision`
  - selected tier
  - selected target/model
  - original model
  - decision metadata
  - exclusion or fallback reasons
- `ConversionPlan`
  - source format
  - target format
  - request conversion needed
  - response conversion needed
- `ResponseEnvelope`
  - backend response format
  - streaming or non-streaming
  - raw response body/events
- `StatsEvent`
  - request start
  - backend success/error
  - token usage
  - latency
  - selected tier/model
- `SwitchyardTable`
  - public model/route ID to shared runnable chain lookup
  - startup and shutdown lifecycle for every route it owns
  - served-model listing for host endpoints such as `/v1/models`
- `ComponentCatalog`
  - typed component specs used during config validation and build
  - config-driven construction without Python-specific factory registries

Do not add a second `RequestEnvelope` abstraction on top of `ChatRequest`.
`ChatRequest` already carries the wire-format tag and body. Request-scoped state
belongs in context, and routing output belongs in `RoutingDecision` / `LlmTarget`.

These contracts are easier to bind into Python, Flow, or future hosts than the
current Python chain internals.

## Rust Serving Boundary

Rust serving should use one resolved runtime table for all request handling:

```text
SwitchyardConfig::build(...) -> SwitchyardTable -> Axum routes
```

The table is the serving object. It owns the model/route lookup, shared backend
handles, request and response pipelines, direct-target routes, and lifecycle.
Server endpoints should not rebuild chains, reinterpret config, or go through a
parallel Python registry path.

Python can still be a control plane:

- loading user config
- discovering Python plugins
- building Python compatibility chains where needed
- handing resolved chains or config to Rust
- starting and stopping a Rust-owned server

That control plane should cross into Rust through explicit PyO3 APIs. The
future bridge should expose a small surface such as:

```text
SwitchyardTable.insert(model_id, switchyard)
SwitchyardTable.startup()
SwitchyardTable.shutdown()
SwitchyardTable.served_models()
serve(table, host, port)
```

The exact Python names can change, but the boundary should stay the same: Python
assembles or discovers compatibility objects; Rust owns the runtime table,
Tokio/Axum server, lifecycle, and hot request path.

## Migration Strategy

Move public APIs one at a time, with Python tests proving compatibility.

1. Bind Rust-owned request/response/context types into Python.
   - Python should be able to use PyO3 classes backed by Rust `ChatRequest`,
     `ChatResponse`, `ProxyContext`, `LlmTarget`, and routing decisions.
   - Python compatibility wrappers may adapt to these types temporarily, but
     Rust-backed PyO3 classes are the migration target.

2. Treat legacy Python request/response wrappers as temporary compatibility edges.
   - The Rust side should operate on `ChatRequest`, `ChatResponse`, context,
     routing decisions, and component-owned types.
   - PyO3 should expose Rust-owned values directly where Python still needs to
     call into migrated code.
   - Preserve observable Python behavior while legacy tests and APIs still cover
     it, but do not model wrapper identity or subclass dispatch as Rust core
     design constraints.

3. Start with deterministic, low-I/O core logic.
   - config parsing
   - target and backend-format compatibility
   - random routing decisions
   - model/registry lookup
   - stats snapshot math

4. Add PyO3 bindings around those semantic APIs.
   - Preserve Python import paths and class names.
   - Keep Python ABCs as compatibility adapters where needed.
   - Avoid exposing Rust's internal structure as the Python API.

5. Replace Python internals behind existing tests.
   - Swap one module at a time.
   - Keep the Python test suite as the compatibility contract.
   - Add Rust adversarial tests for invariants that Python tests do not cover.

6. Move Python serving onto Rust-owned runtime objects.
   - The Rust Axum server should serve from `SwitchyardTable`.
   - Python should be able to hand config or a table to Rust rather than
     rebuilding the same graph through FastAPI-specific state.
   - PyO3 server bindings should own the Tokio runtime and graceful shutdown.

## Historical First Vertical Slice

The first useful slice was random routing/model selection, not a server.

That slice established the pattern for deterministic Rust APIs shaped roughly
like:

```text
RoutingEngine::from_config(config) -> RoutingEngine
RoutingEngine::evaluate(request, context) -> RoutingDecision
```

The Python `RandomRoutingRequestProcessor` can call this through PyO3, then
apply the selected model/tier back onto the existing Python request and
`ProxyContext`.

Success criteria:

- Existing Python random-routing tests pass unchanged.
- Existing config wire values remain compatible.
- Seeded routing is reproducible.
- The Python public API does not reveal the Rust internal redesign.
- The Rust core has adversarial tests for malformed config, deterministic RNG,
  and model/tier selection edge cases.

That guidance still applies to new processors and backends, but the current
serving direction is now the resolved `SwitchyardTable` described above.
