# Rust TOML Config Architecture

Switchyard should be configurable from one TOML file, but that does not mean
the Rust code should grow one giant config type or a factory framework for
every small object.

The target design is:

```text
one TOML document
  -> one central config loader
  -> role-specific registries
  -> thin component factories
  -> Switchyard chain
```

The central config owns composition. Individual components own their own typed
configuration.

## Design Rule

Config definitions stay near the runtime implementation they configure.

For example:

```text
src/backends/multi.rs
  MultiLlmBackend
  MultiLlmBackendConfig
  MultiLlmBackendFactory

src/request_processors/random_routing.rs
  RandomRoutingRequestProcessor
  RandomRoutingRequestProcessorConfig
  RandomRoutingRequestProcessorFactory
```

The central TOML parser should not know the field set for every backend,
request processor, or response processor. It should know how to read the
composition grammar, find a `type`, and dispatch the remaining config table to
the registered component factory.

## Central Config Scope

The central config should stay small and stable. It should describe only the
shape of the chain and shared named resources:

- targets
- backend definitions
- request processor order
- response processor order
- selected chain backend
- shared references, such as target IDs
- environment-variable resolution for secrets

It should not contain every possible component knob.

## Component Scope

Each configurable component contributes three things:

- a stable `type` name
- a typed config struct colocated with the implementation
- a thin factory that builds the runtime object from that config

This keeps the component boundary explicit without copying Python's
`MiddlewareFactory` structure everywhere.

## Minimal Factory Shape

Factories are needed as the boundary between declarative TOML and runtime trait
objects. They should stay thin and role-specific.

```rust
pub trait ComponentFactory {
    fn kind(&self) -> &'static str;
}

pub trait RequestProcessorFactory: ComponentFactory {
    fn build(
        &self,
        value: serde_json::Value,
        ctx: &BuildContext,
    ) -> Result<Arc<dyn RequestProcessor>>;
}

pub trait ResponseProcessorFactory: ComponentFactory {
    fn build(
        &self,
        value: serde_json::Value,
        ctx: &BuildContext,
    ) -> Result<Arc<dyn ResponseProcessor>>;
}

pub trait BackendFactory: ComponentFactory {
    fn build(
        &self,
        value: serde_json::Value,
        ctx: &BuildContext,
    ) -> Result<Arc<dyn LlmBackend>>;
}
```

The erased factory decodes the untyped value into the component's local config
type, then calls the typed builder. Central code does not match on every
concrete component enum.

## TOML Shape

An example chain should look like this:

```toml
[chain]
backend = "router"

[[targets]]
id = "strong"
model = "openai/gpt-5.2"
format = "openai"
base_url_env = "OPENAI_BASE_URL"
api_key_env = "OPENAI_API_KEY"

[[targets]]
id = "weak"
model = "nvidia/nemotron"
format = "openai"
api_key_env = "NVIDIA_API_KEY"

[[request_processors]]
type = "random_routing"
strong_target = "strong"
weak_target = "weak"
strong_probability = 0.3

[[response_processors]]
type = "stats"

[backends.router]
type = "multi_llm"
targets = ["strong", "weak"]
```

The parser treats each processor/backend section as:

```text
type = component key
rest of table = component-owned config
```

The component factory then validates the rest of the table through its local
typed config.

## What We Need

- One central config loader and builder.
- One registry per role category:
  - request processors
  - response processors
  - backends
- Small local factories only for configurable components.
- Local config structs beside implementations.
- A build context that gives factories access to shared targets, backend
  registries, env resolution, and any shared resources.

## What We Do Not Need Yet

- A separate factory file for every component.
- Python-style `MiddlewareFactory` copied into Rust.
- Full-chain factories for every recipe.
- A large recipe system before the TOML flow proves it needs one.
- A giant enum that must change whenever a component is added.
- Components mutating or appending fields into a central config object.

The right mental model is not "components contribute fields to a central
struct." It is "components contribute typed factories to a central registry."

## Initial Scope

The first implementation should support only the pieces we already have or are
actively building:

- native OpenAI targets
- native Anthropic targets
- `multi_llm` backend
- `random_routing` request processor
- stats only once the Rust stats component exists

That is enough to validate the architecture without building a broad framework
too early.
