# Rust TOML Config Architecture

Switchyard should be configurable from one TOML file, but that does not mean
the Rust code should grow one giant config type or a factory framework for
every small object.

The target design is:

```text
one typed central config object with named routes
  -> shared component definitions
  -> per-route backend + pipeline order
  -> component-local config traits
  -> macro-generated component config enums and dispatch
  -> one or more Switchyard routes
```

The central config owns composition. Individual components own their own typed
configuration. A server config can build many routes without duplicating target,
backend, request processor, or response processor definitions.

## Design Rule

Config definitions stay near the runtime implementation they configure.

For example:

```text
src/backends/multi.rs
  MultiLlmBackend
  MultiLlmBackendConfig

src/request_processors/random_routing.rs
  RandomRoutingRequestProcessor
  RandomRoutingRequestProcessorConfig
```

The central config module should not re-declare the field set for every backend,
request processor, or response processor. It should know the composition
grammar. Component-specific fields, config enums, validation dispatch, and
build dispatch stay under the matching component namespace:

```text
src/backends/config.rs
src/request_processors/config.rs
src/response_processors/config.rs
```

For the first version, this is a closed built-in component set. We should use
Rust enums and pattern matching instead of a runtime factory or plugin system.
Components should implement role-specific config traits near their runtime
implementation. Macros should generate the repeated enum, validation dispatch,
and build dispatch while keeping the available component kinds explicit in
source.

## Central Config Scope

The central config should stay small and stable. It should describe only shared
named resources and the named routes that compose them:

- targets
- backend definitions
- request processor definitions
- response processor definitions
- route IDs
- selected backend for each route
- request processor order for each route
- response processor order for each route
- shared references, such as target IDs
- environment-variable resolution for secrets

It should not contain every possible component knob.

The central object should start as a typed Rust value before we add file parsing.
The config is intentionally split into three concepts:

- `ComponentCatalog`: shared target and processor definitions.
- `PipelineConfig`: only the ordered request/response processor references.
- `RouteConfig`: one executable route profile, selecting a backend and a
  pipeline order.

Full server mode adds backend definitions and maps public route/model IDs to
`RouteConfig` values:

```rust
pub struct SwitchyardConfig {
    #[serde(flatten)]
    pub components: ComponentCatalog,

    pub backends: BTreeMap<BackendId, BackendConfig>,

    #[serde(rename = "route")]
    pub routes: BTreeMap<ModelId, RouteConfig>,
}

pub struct ComponentCatalog {
    pub endpoints: BTreeMap<EndpointId, EndpointConfig>,
    pub targets: BTreeMap<LlmTargetId, TargetConfig>,
    pub request_processors: BTreeMap<ComponentId, RequestProcessorConfig>,
    pub response_processors: BTreeMap<ComponentId, ResponseProcessorConfig>,
}

pub struct PipelineConfig {
    pub request_pipeline: Vec<ComponentId>,
    pub response_pipeline: Vec<ComponentId>,
}

pub struct RouteConfig {
    pub backend: BackendId,
    #[serde(flatten)]
    pub pipeline: PipelineConfig,
}
```

`PipelineConfig` must not own targets or processor definitions. It is the
route-local execution order only. This avoids duplicating component definitions
when multiple routes reuse the same backend, target, stats processor, intake
processor, or routing processor.

Host-owned-backend integrations, such as NMP, still need a middleware-only
shape. That should be explicit rather than overloading `PipelineConfig`:

```rust
pub struct MiddlewareConfig {
    #[serde(flatten)]
    pub components: ComponentCatalog,
    #[serde(flatten)]
    pub pipeline: PipelineConfig,
}
```

`MiddlewareConfig` builds a `MiddlewareBundle`. `SwitchyardConfig` builds a
named dispatch table of full `Switchyard` routes.

`TargetConfig` is the file-facing shape: the map key is the target ID, and the
value carries model, format, endpoint reference, optional endpoint overrides,
and per-target request/headers. `LlmTarget` remains the runtime shape built
after validation, where the target ID is useful for routing decisions, stats,
and diagnostics.

Use existing ID types from `switchyard-core/src/ids.rs` wherever they are real
domain concepts:

- `LlmTargetId` for configured upstream targets.
- `EndpointId` for shared endpoint definitions.
- `BackendId` for named backend instances.
- `ModelId` inside `LlmTarget`.
- Add one `ComponentId` using the existing string-ID macro for named request and
  response processor instances.

Do not use `FactoryId` for this design. Do not add separate
`RequestProcessorId` and `ResponseProcessorId` unless the type distinction
starts catching real bugs.

## Component Scope

Each configurable component contributes three things:

- a stable `type` name
- a typed config struct colocated with the implementation
- a role-specific config trait impl that validates and builds the runtime object

This keeps the component boundary explicit without copying Python's
`MiddlewareFactory` structure everywhere.

## Macro Shape

Macros should remove repetitive enum and builder boilerplate, not hide the route
shape or create a runtime registration system.

```rust
define_request_processor_configs! {
    pub enum RequestProcessorConfig {
        "random_routing" => RandomRouting(RandomRoutingRequestProcessorConfig),
        "stats" => Stats(StatsRequestProcessorConfig),
    }
}
```

The generated enum should behave like a normal serde tagged enum:

```rust
#[serde(tag = "type", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
pub enum RequestProcessorConfig {
    RandomRouting(RandomRoutingRequestProcessorConfig),
    Stats(StatsRequestProcessorConfig),
}
```

The same namespace-local macro generates the role-specific `validate` and
`build` matches, so a new built-in component is not repeated across enum,
validation, and builder functions. Component-specific behavior lives in trait
impls beside the config:

```rust
impl RequestProcessorConfigSpec for RandomRoutingRequestProcessorConfig {
    fn validate(&self, catalog: &ComponentCatalog) -> Result<()> {
        self.to_runtime_config_from_catalog(catalog).map(|_| ())
    }

    fn build(&self, catalog: &ComponentCatalog) -> Result<Arc<dyn RequestProcessor>> {
        let runtime_config = self.to_runtime_config_from_catalog(catalog)?;
        Ok(Arc::new(RandomRoutingRequestProcessor::new(runtime_config)?))
    }
}
```

Backend configs should use a resolved-config trait shape because they commonly
reference shared targets and build nested backend handles:

```rust
impl BackendConfigSpec for MultiLlmBackendConfig {
    type Resolved = ResolvedMultiLlmBackendConfig;

    fn resolve(&self, ctx: &BackendConfigContext<'_>) -> Result<Self::Resolved> {
        let targets = ctx.resolve_unique_native_targets("multi_llm", &self.targets)?;
        Ok(ResolvedMultiLlmBackendConfig {
            targets,
            default_target: self.default_target.clone(),
        })
    }

    fn build_resolved(
        &self,
        resolved: Self::Resolved,
        ctx: &BackendBuildContext<'_>,
        resources: &BuildResources,
    ) -> Result<Arc<dyn LlmBackend>> {
        let targets = resolved
            .targets
            .into_iter()
            .map(|target| ctx.build_native_target_backend(target))
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(MultiLlmBackend::new(targets)?))
    }
}
```

Request processor configs can stay on the simpler `validate` / `build` trait,
but that trait should receive a catalog-like context instead of
`PipelineConfig`. The pipeline order decides which configured processor IDs run;
the catalog lets a specific processor resolve shared targets or other component
references. Response processor configs already receive `BuildResources` because
stats processors share an accumulator across configured routes. Avoid adding
backend-style resolved config types to processors until they need shared
reference resolution.

Avoid `inventory`, linker-based registration, erased factories, and plugin
catalogs until external crates need to add components without editing
Switchyard's built-in enum list.

Use the same pattern for native backend format dispatch under `backends/`, but
do not macro-generate the `BackendFormat` enum itself. `BackendFormat` is a
small core wire/config contract and should stay readable. The backend config
module should instead define the native implementation table once:

```rust
define_native_backend_formats! {
    BackendFormat::OpenAi => OpenAiNativeBackend,
    BackendFormat::Anthropic => AnthropicNativeBackend,
}
```

That table should generate the repeated validation and construction matches for
native backends. `BackendFormat::Auto` remains in core for Python compatibility,
but the Rust native builder rejects it until the target format is resolved.

`BackendFormat` describes the upstream backend protocol that a target speaks.
It is intentionally not the same axis as the inbound HTTP endpoint. The Rust
server can accept `/v1/responses` and translate that request through an
OpenAI-compatible Chat Completions backend, so `format = "openai"` remains
correct for those targets. A future native `/v1/responses` upstream caller
should add an `openai_responses` backend format and backend implementation
together; adding the enum value alone would make configs claim a protocol the
runtime cannot call.

## TOML Shape

The loader-facing TOML server config should look like this:

```toml
[endpoint.openai]
base_url = "https://api.openai.com/v1"
api_key = "${OPENAI_API_KEY}"

[target.strong]
model = "openai/gpt-5.2"
format = "openai"
endpoint = "openai"

[target.weak]
model = "nvidia/nemotron"
format = "openai"
endpoint = "openai"

[request_processors.route]
type = "random_routing"
strong_target = "strong"
weak_target = "weak"
strong_probability = 0.3

[request_processors.stats_in]
type = "stats"

[response_processors.stats_out]
type = "stats"

[backends.raw_router]
type = "multi_llm"
targets = ["strong", "weak"]
default_target = "strong"

[backends.router]
type = "stats"
inner = "raw_router"

[route.random-profile]
backend = "router"
request_pipeline = ["stats_in", "route"]
response_pipeline = ["stats_out"]

[route.direct-default]
backend = "router"
request_pipeline = ["stats_in"]
response_pipeline = ["stats_out"]
```

Named tables define reusable component instances. `[endpoint.<id>]` tables
define shared upstream connectivity once; each target can reference one with
`endpoint = "<id>"` and optionally override individual endpoint fields inline. Each
`[route.<id>]` table selects a backend and orders the request/response
processors for one executable profile. The route table key is the public
model/profile ID that a Rust server can expose through `/v1/models` and use for
dispatch.

`direct-default` above relies on `multi_llm.default_target = "strong"`. If we
want route-local direct-target profiles without changing the backend default,
add a tiny fixed-target request processor later:

```toml
[request_processors.pick_strong]
type = "fixed_target"
target = "strong"

[route.direct-strong]
backend = "router"
request_pipeline = ["stats_in", "pick_strong"]
response_pipeline = ["stats_out"]
```

That keeps target selection policy in request processors and keeps `multi_llm`
as mechanical target dispatch.

Stats is deliberately represented in all three roles:

- `StatsRequestProcessor` records request-side timing and prompt accounting.
- `StatsLlmBackend` wraps another backend and records backend call count,
  latency, errors, and selected model/tier stats.
- `StatsResponseProcessor` records response-side token accounting.

Config that wants full stats must wire all needed roles explicitly. A stats
request/response processor must not implicitly mutate the selected backend into
a stats backend wrapper.

This TOML shape is direct `serde` input for `SwitchyardConfig`. The server
loader recursively resolves `${VAR}` placeholders in TOML/JSON string values
before decoding into the typed Rust config. Missing, empty, malformed, or
unterminated environment placeholders fail during config load rather than on
the first request.

The eventual parser treats each component table as:

```text
type = component key
remaining fields = component-owned config
```

The component's local typed config validates the remaining fields.

## What We Need

- One central server config object with many named routes.
- Reusable named endpoint definitions with per-target overrides.
- One `ComponentCatalog` shared by server and middleware-only modes.
- One `PipelineConfig` shape that only represents request/response processor
  order.
- One `MiddlewareConfig` shape for host-owned-backend integrations.
- One builder that turns a validated `SwitchyardConfig` into a named dispatch
  table of `Switchyard` routes.
- Role-specific config traits plus macro-generated tagged enums and dispatch for:
  - request processor configs
  - response processor configs
  - backend configs
- Local config structs beside implementations.
- Strict validation for cross-references and component-specific fields.
- `BuildResources` that give builder arms access to shared runtime resources
  such as stats accumulators, resolved secrets, and shared clients.

The first implementation should create and validate `SwitchyardConfig` directly
from Rust tests. File parsing can come after the typed object and builder are
clean.

## Switchyard Runtime Shape

The `Switchyard` object should not become the multi-route server object.

`Switchyard` is already the right runtime primitive: one request pipeline, one
backend, and one response pipeline. It owns startup/shutdown ordering and the
call path for exactly one executable chain. Making it understand many routes
would blur the invariant that a `Switchyard` is one fixed chain:

```text
RequestProcessor* -> LLMBackend -> ResponseProcessor*
```

Keep that invariant. Add a separate server-facing dispatch type, for example
`SwitchyardRouter` or `SwitchyardTable`, that owns:

```rust
pub struct SwitchyardTable {
    entries: BTreeMap<ModelId, SwitchyardTableEntry>,
    resources: BuildResources,
    stats_enabled: bool,
}
```

That type should:

- choose a route from the inbound request model/profile ID
- expose route IDs and direct target IDs through `/v1/models`
- register each configured target ID as a direct native-backend route, so
  callers can bypass routing profiles by sending `"model": "<target id>"`
- keep upstream target model names as display/metadata, not routing identity,
  so two targets can point at the same model through different endpoints or
  headers
- start all routes and roll back already-started routes if startup fails
- shut routes down in deterministic reverse order
- share one `BuildResources` instance across built routes when the config wants
  shared stats or shared clients
- expose the `BuildResources` used to build the table, so stats and other
  shared runtime state remain reachable even when callers use `build()`

This keeps the core runtime small and lets the Rust server own model dispatch.
The Python `MiddlewareRegistry` concept does not need to be copied into the
route object.

## Validation Model

Serde should own file shape, field strictness, and ID parsing. The builder should
own only cross-reference checks that serde cannot know about. Do not add
separate internal "validated config" structs unless they remove real runtime
ambiguity; most cases should decode directly into `SwitchyardConfig` /
`MiddlewareConfig` and build from there.

Cross-reference validation should happen at the object that owns the reference
graph.

`ComponentCatalog` validates:

- target and endpoint references resolve
- component-local config invariants
- processor configs can resolve any target references they contain

`SwitchyardConfig` validates:

- at least one route is configured
- every route references a configured backend
- every route references configured request and response processors
- request processors that can stamp `selected_target` only select targets the
  route's configured backend can serve, including through backend wrappers
- each configured backend validates against the shared catalog
- duplicate processors are rejected inside a single route's pipeline
- configured processors are used by at least one route, unless we explicitly
  decide to allow reusable dormant definitions
- configured backends are used by at least one route or by another referenced
  backend wrapper

`MiddlewareConfig` validates the same processor and target rules as
`ComponentCatalog`, plus one pipeline order, but it does not require a backend.

Validation should fail closed. Unknown fields, unknown component types, missing
IDs, and misspelled references should be errors.

## Build Model

The build path should avoid duplicated component definitions and avoid sharing
runtime state accidentally.

Recommended build surfaces:

```rust
impl MiddlewareConfig {
    pub fn build_with_resources(&self, resources: &BuildResources) -> Result<MiddlewareBundle>;
}

impl SwitchyardConfig {
    pub fn build_with_resources(&self, resources: &BuildResources) -> Result<SwitchyardTable>;
    pub fn build_route_with_resources(
        &self,
        route_id: &ModelId,
        resources: &BuildResources,
    ) -> Result<Switchyard>;
}
```

`SwitchyardConfig::build()` should still be usable, but it must not hide
stateful build resources. The returned `SwitchyardTable` exposes the fresh
`BuildResources` it used, so stats accumulation is observable without forcing
every caller onto `build_with_resources`.

Each route should get its own processor instances unless a processor config
explicitly builds a shared handle through `BuildResources`. The stats processors
are the current example: separate processor objects can write into the same
`StatsAccumulator`.

Backends can be built per route at first. If backend sharing becomes necessary
for connection pooling or lifecycle cost, add it through `BuildResources` or a
dedicated backend cache after tests prove the semantics.

## What We Do Not Need Yet

- A separate factory file for every component.
- Runtime registries or catalogs for built-in components.
- Python-style `MiddlewareFactory` copied into Rust.
- Full-route factories for every recipe.
- A large recipe system before the TOML flow proves it needs one.
- Components mutating or appending fields into a central config object.
- Format loaders for every config syntax on day one.

The right mental model is not "components contribute fields to a central
struct." It is "components own local typed configs; the central config composes
named component instances into routes."

## Strictness

Configuration should fail loudly.

- Component configs should use `#[serde(deny_unknown_fields)]`.
- Unknown component `type` values should fail during deserialization.
- Empty IDs should be rejected by the existing validated ID types.
- The builder should reject route references to missing processors or backends.
- The builder should reject backend configs that reference missing targets.
- Duplicate TOML keys should remain parser errors.
- A processor or backend listed in config but not referenced by any route is
  allowed only if we intentionally support reusable dormant definitions;
  otherwise reject it.

## File Formats

The durable contract is the typed `SwitchyardConfig`, not TOML itself.

The Rust server now has the first thin loader over this typed contract:
`switchyard-server --config <path>` reads TOML or JSON into `SwitchyardConfig`
and then builds a `SwitchyardTable`. Additional loader surfaces should keep the
same shape:

```text
TOML -> SwitchyardConfig or MiddlewareConfig
YAML -> SwitchyardConfig or MiddlewareConfig
JSON -> SwitchyardConfig or MiddlewareConfig
```

TOML is the best hand-written local config format. JSON is supported because it
is useful for generated deployment configs. YAML may be useful for Kubernetes,
but it is not P0. Supporting multiple formats should remain a thin parsing
layer over the same typed config, not three different config models.

The loader can choose the output shape from top-level sections. A document with
`[route.<id>]` selects full server mode. A document with `request_pipeline` /
`response_pipeline` and no `[route]` selects middleware-only mode.

## Blast Radius

This refactor is mostly in `switchyard-components`, but it changes the typed
config API enough that tests and PyO3 bindings must move deliberately.

High impact:

- `crates/switchyard-components/src/config.rs`: split `PipelineConfig`,
  introduce `ComponentCatalog` and `MiddlewareConfig`, change `SwitchyardConfig`
  from one route to many named routes, and add the multi-route build surface.
- `crates/switchyard-components/src/request_processors/config.rs`: processor
  config traits should receive a catalog-like context, not the old
  all-in-one `PipelineConfig`.
- `crates/switchyard-components/src/response_processors/config.rs`: same
  catalog context change, while preserving `BuildResources`.
- `crates/switchyard-components/src/backends/config.rs`: backend config
  validation should resolve targets and nested backend references through the
  shared component catalog inside the full server config.
- `crates/switchyard-components/tests/config*.rs`: central-config tests need
  fixtures for multi-route validation, serde strictness, nested backends, and
  middleware-only validation.

Medium impact:

- `crates/switchyard-components/src/lib.rs`: new public config exports.
- `crates/switchyard-core/src/model.rs`: `ModelEntry` should carry a typed
  public route metadata instead of encoding target routes as synthetic backend IDs.
- `crates/switchyard-core/src/bundle.rs`: `MiddlewareBundle` remains useful for
  NMP. A new table/dispatch type should live beside config or in server code,
  not replace `MiddlewareBundle`.
- `crates/switchyard-py/src/component_bindings/config.rs`: bindings that expose
  the current one-route `SwitchyardConfig` will need signature updates if they
  remain in scope.

Low impact:

- `crates/switchyard-core/src/switchyard.rs`: should not change for this
  refactor. Keeping it stable is the point.
- Native backend implementations and processor implementations: most runtime
  code should not change unless their config trait signatures change.
- File loaders: keep them thin. `switchyard-server` currently supports TOML and
  JSON for full server configs; YAML and middleware-only file loading can wait.

The riskiest behavior change is validation around unused components. In a
single-route config, "unused" meant "not referenced by this one pipeline." In a
multi-route config, it must mean "not referenced by any route." Tests should
cover that explicitly.

## Initial Scope

The first implementation supported the central typed object and its
validation/build path. The next server slice adds TOML/JSON loading only after
that typed contract exists.

P0:

- Split the current all-in-one `PipelineConfig` into `ComponentCatalog` and a
  smaller `PipelineConfig`.
- Add `MiddlewareConfig` for NMP and other host-owned-backend flows.
- Change `SwitchyardConfig.route` from one `RouteConfig` to
  `BTreeMap<ModelId, RouteConfig>` serialized as `[route.<id>]`.
- Add a server-facing `SwitchyardTable` or equivalent dispatch output without
  changing `Switchyard`.
- Update config trait contexts so processors and backends resolve shared
  targets through the catalog.
- Validate references across all routes and reject truly unused definitions.
- Support explicit backend wrappers, starting with stats wrapping another
  configured backend.
- Add direct Rust tests for:
  - two routes reusing the same component definitions
  - middleware-only config building without a backend
  - `/v1/models`-ready model entries containing configured route IDs and direct
    target IDs, with upstream model names as display metadata
  - missing backend, missing processor, missing target, duplicate processor
    references, and unused definitions
  - stats request/backend/response accounting across a built multi-route table

P1:

- native OpenAI targets
- native Anthropic targets
- `multi_llm` backend
- `random_routing` request processor
- stats request/response processors

P2:

- TOML loader.
- Optional JSON/YAML loaders if deployment workflows need them.
