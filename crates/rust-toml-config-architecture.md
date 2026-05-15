# Rust TOML Config Architecture

Switchyard should be configurable from one TOML file, but that does not mean
the Rust code should grow one giant config type or a factory framework for
every small object.

The target design is:

```text
one typed central config object with named chains
  -> shared component definitions
  -> per-chain backend + pipeline order
  -> component-local config traits
  -> macro-generated component config enums and dispatch
  -> one or more Switchyard chains
```

The central config owns composition. Individual components own their own typed
configuration. A server config can build many chains without duplicating target,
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
named resources and the named chains that compose them:

- targets
- backend definitions
- request processor definitions
- response processor definitions
- chain IDs
- selected backend for each chain
- request processor order for each chain
- response processor order for each chain
- shared references, such as target IDs
- environment-variable resolution for secrets

It should not contain every possible component knob.

The central object should start as a typed Rust value before we add file parsing.
The config is intentionally split into three concepts:

- `ComponentCatalog`: shared target and processor definitions.
- `PipelineConfig`: only the ordered request/response processor references.
- `ChainConfig`: one executable chain profile, selecting a backend and a
  pipeline order.

Full server mode adds backend definitions and maps public chain/model IDs to
`ChainConfig` values:

```rust
pub struct SwitchyardConfig {
    #[serde(flatten)]
    pub components: ComponentCatalog,

    pub backends: BTreeMap<BackendId, BackendConfig>,

    #[serde(rename = "chain")]
    pub chains: BTreeMap<ModelId, ChainConfig>,
}

pub struct ComponentCatalog {
    pub targets: BTreeMap<LlmTargetId, LlmTarget>,
    pub request_processors: BTreeMap<ComponentId, RequestProcessorConfig>,
    pub response_processors: BTreeMap<ComponentId, ResponseProcessorConfig>,
}

pub struct PipelineConfig {
    pub request_pipeline: Vec<ComponentId>,
    pub response_pipeline: Vec<ComponentId>,
}

pub struct ChainConfig {
    pub backend: BackendId,
    #[serde(flatten)]
    pub pipeline: PipelineConfig,
}
```

`PipelineConfig` must not own targets or processor definitions. It is the
chain-local execution order only. This avoids duplicating component definitions
when multiple chains reuse the same backend, target, stats processor, intake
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
named dispatch table of full `Switchyard` chains.

`LlmTarget` already contains the target ID, model, format, and endpoint config.
Do not add a second target config object unless a future loader proves that we
need a small format-specific adapter.

Use existing ID types from `switchyard-core/src/ids.rs` wherever they are real
domain concepts:

- `LlmTargetId` for configured upstream targets.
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

Macros should remove repetitive enum and builder boilerplate, not hide the chain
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
stats processors share an accumulator across configured chains. Avoid adding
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

## TOML Shape

An eventual loader-facing TOML server config should look like this:

```toml
[targets.strong]
model = "openai/gpt-5.2"
format = "openai"
base_url = { env = "OPENAI_BASE_URL" }
api_key = { env = "OPENAI_API_KEY" }

[targets.weak]
model = "nvidia/nemotron"
format = "openai"
api_key = { env = "NVIDIA_API_KEY" }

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

[chain.random-profile]
backend = "router"
request_pipeline = ["stats_in", "route"]
response_pipeline = ["stats_out"]

[chain.direct-default]
backend = "router"
request_pipeline = ["stats_in"]
response_pipeline = ["stats_out"]
```

Named tables define reusable component instances. Each `[chain.<id>]` table
selects a backend and orders the request/response processors for one executable
profile. The chain table key is the public model/profile ID that a Rust server
can expose through `/v1/models` and use for dispatch.

`direct-default` above relies on `multi_llm.default_target = "strong"`. If we
want chain-local direct-target profiles without changing the backend default,
add a tiny fixed-target request processor later:

```toml
[request_processors.pick_strong]
type = "fixed_target"
target = "strong"

[chain.direct-strong]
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

This TOML shape is not direct `serde` input for `SwitchyardConfig`. The loader
will adapt it into the typed Rust object by deriving `LlmTarget.id` from the
table key and resolving target-level conveniences such as `base_url` /
`api_key` environment references into `LlmTarget.endpoint`. Direct serde tests
should construct the fully typed shape.

The eventual parser treats each component table as:

```text
type = component key
remaining fields = component-owned config
```

The component's local typed config validates the remaining fields.

## What We Need

- One central server config object with many named chains.
- One `ComponentCatalog` shared by server and middleware-only modes.
- One `PipelineConfig` shape that only represents request/response processor
  order.
- One `MiddlewareConfig` shape for host-owned-backend integrations.
- One builder that turns a validated `SwitchyardConfig` into a named dispatch
  table of `Switchyard` chains.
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

The `Switchyard` object should not become the multi-chain server object.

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
    chains: BTreeMap<ModelId, Switchyard>,
    model_entries: Vec<ModelEntry>,
    resources: BuildResources,
}
```

That type should:

- choose a chain from the inbound request model/profile ID
- expose chain IDs through `/v1/models`
- expose target model IDs only when the config defines explicit chains for
  those model IDs
- start all chains and roll back already-started chains if startup fails
- shut chains down in deterministic reverse order
- share one `BuildResources` instance across built chains when the config wants
  shared stats or shared clients
- expose the `BuildResources` used to build the table, so stats and other
  shared runtime state remain reachable even when callers use `build()`

This keeps the core runtime small and lets the Rust server own model dispatch.
The Python `MiddlewareRegistry` concept does not need to be copied into the
chain object.

## Validation Model

Validation should happen at the object that owns the reference graph.

`ComponentCatalog` validates:

- target map keys match `LlmTarget.id`
- component-local config invariants
- processor configs can resolve any target references they contain

`SwitchyardConfig` validates:

- at least one chain is configured
- every chain references a configured backend
- every chain references configured request and response processors
- request processors that can stamp `selected_target` only select targets the
  chain's configured backend can serve, including through backend wrappers
- each configured backend validates against the shared catalog
- duplicate processors are rejected inside a single chain's pipeline
- configured processors are used by at least one chain, unless we explicitly
  decide to allow reusable dormant definitions
- configured backends are used by at least one chain or by another referenced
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
    pub fn build_chain_with_resources(
        &self,
        chain_id: &ModelId,
        resources: &BuildResources,
    ) -> Result<Switchyard>;
}
```

`SwitchyardConfig::build()` should still be usable, but it must not hide
stateful build resources. The returned `SwitchyardTable` exposes the fresh
`BuildResources` it used, so stats accumulation is observable without forcing
every caller onto `build_with_resources`.

Each chain should get its own processor instances unless a processor config
explicitly builds a shared handle through `BuildResources`. The stats processors
are the current example: separate processor objects can write into the same
`StatsAccumulator`.

Backends can be built per chain at first. If backend sharing becomes necessary
for connection pooling or lifecycle cost, add it through `BuildResources` or a
dedicated backend cache after tests prove the semantics.

## What We Do Not Need Yet

- A separate factory file for every component.
- Runtime registries or catalogs for built-in components.
- Python-style `MiddlewareFactory` copied into Rust.
- Full-chain factories for every recipe.
- A large recipe system before the TOML flow proves it needs one.
- Components mutating or appending fields into a central config object.
- Format loaders for every config syntax on day one.

The right mental model is not "components contribute fields to a central
struct." It is "components own local typed configs; the central config composes
named component instances into chains."

## Strictness

Configuration should fail loudly.

- Component configs should use `#[serde(deny_unknown_fields)]`.
- Unknown component `type` values should fail during deserialization.
- Empty IDs should be rejected by the existing validated ID types.
- The builder should reject chain references to missing processors or backends.
- The builder should reject backend configs that reference missing targets.
- Duplicate TOML keys should remain parser errors.
- A processor or backend listed in config but not referenced by any chain is
  allowed only if we intentionally support reusable dormant definitions;
  otherwise reject it.

## File Formats

The durable contract is the typed `SwitchyardConfig`, not TOML itself.

Once the typed config and builder are stable, small loader functions can support
one or more file formats:

```text
TOML -> SwitchyardConfig or MiddlewareConfig
YAML -> SwitchyardConfig or MiddlewareConfig
JSON -> SwitchyardConfig or MiddlewareConfig
```

TOML is the best hand-written local config format. JSON and YAML may be useful
for Kubernetes and generated deployment configs, but they are not P0. Supporting
multiple formats should be a thin parsing layer over the same typed config, not
three different config models.

The loader can choose the output shape from top-level sections. A document with
`[chain.<id>]` selects full server mode. A document with `request_pipeline` /
`response_pipeline` and no `[chain]` selects middleware-only mode.

## Blast Radius

This refactor is mostly in `switchyard-components`, but it changes the typed
config API enough that tests and PyO3 bindings must move deliberately.

High impact:

- `crates/switchyard-components/src/config.rs`: split `PipelineConfig`,
  introduce `ComponentCatalog` and `MiddlewareConfig`, change `SwitchyardConfig`
  from one chain to many named chains, and add the multi-chain build surface.
- `crates/switchyard-components/src/request_processors/config.rs`: processor
  config traits should receive a catalog-like context, not the old
  all-in-one `PipelineConfig`.
- `crates/switchyard-components/src/response_processors/config.rs`: same
  catalog context change, while preserving `BuildResources`.
- `crates/switchyard-components/src/backends/config.rs`: backend config
  validation should resolve targets and nested backend references through the
  shared component catalog inside the full server config.
- `crates/switchyard-components/tests/config*.rs`: central-config tests need
  fixtures for multi-chain validation, serde strictness, nested backends, and
  middleware-only validation.

Medium impact:

- `crates/switchyard-components/src/lib.rs`: new public config exports.
- `crates/switchyard-core/src/model.rs`: may need richer `ModelEntry` metadata
  for chain/profile IDs and target model IDs, but the existing type is probably
  enough for the first pass.
- `crates/switchyard-core/src/bundle.rs`: `MiddlewareBundle` remains useful for
  NMP. A new table/dispatch type should live beside config or in server code,
  not replace `MiddlewareBundle`.
- `crates/switchyard-py/src/component_bindings/config.rs`: bindings that expose
  the current one-chain `SwitchyardConfig` will need signature updates if they
  remain in scope.

Low impact:

- `crates/switchyard-core/src/switchyard.rs`: should not change for this
  refactor. Keeping it stable is the point.
- Native backend implementations and processor implementations: most runtime
  code should not change unless their config trait signatures change.
- File loaders: not P0. They can adapt TOML/YAML/JSON into the typed config
  after the Rust object model is stable.

The riskiest behavior change is validation around unused components. In a
single-chain config, "unused" meant "not referenced by this one pipeline." In a
multi-chain config, it must mean "not referenced by any chain." Tests should
cover that explicitly.

## Initial Scope

The first implementation should support only the central typed object and its
validation/build path. Do not start with file parsing.

P0:

- Split the current all-in-one `PipelineConfig` into `ComponentCatalog` and a
  smaller `PipelineConfig`.
- Add `MiddlewareConfig` for NMP and other host-owned-backend flows.
- Change `SwitchyardConfig.chain` from one `ChainConfig` to
  `BTreeMap<ModelId, ChainConfig>` serialized as `[chain.<id>]`.
- Add a server-facing `SwitchyardTable` or equivalent dispatch output without
  changing `Switchyard`.
- Update config trait contexts so processors and backends resolve shared
  targets through the catalog.
- Validate references across all chains and reject truly unused definitions.
- Support explicit backend wrappers, starting with stats wrapping another
  configured backend.
- Add direct Rust tests for:
  - two chains reusing the same component definitions
  - middleware-only config building without a backend
  - `/v1/models`-ready model entries containing configured chain IDs
  - missing backend, missing processor, missing target, duplicate processor
    references, and unused definitions
  - stats request/backend/response accounting across a built multi-chain table

P1:

- native OpenAI targets
- native Anthropic targets
- `multi_llm` backend
- `random_routing` request processor
- stats request/response processors

P2:

- TOML loader.
- Optional JSON/YAML loaders if deployment workflows need them.
