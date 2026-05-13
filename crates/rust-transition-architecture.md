# Rust Transition Architecture

Switchyard's Rust rewrite should move deterministic core logic into Rust while
keeping Python as the compatibility shell during migration.

## Target Shape

```text
Python API / CLI / server
        |
        v
switchyard-py bindings
        |
        v
switchyard-core  +  switchyard-components  +  switchyard-translation
```

- `switchyard-core` owns stable orchestration contracts: request processors,
  backends, response processors, registries, model metadata, and typed context.
- `switchyard-components` owns built-in implementations: concrete backends,
  request processors, response processors, and recipes.
- `switchyard-translation` owns loss-aware provider format conversion through a
  neutral conversation IR. It has no Python, SDK, HTTP, or CLI dependency.
- `switchyard-py` owns PyO3 bindings and any thin Python convenience wrappers
  needed to preserve import paths while internals move.

## Migration Plan

1. Move one public `switchyard.lib` behavior at a time into Rust.
2. Bind it through `switchyard-py` without exposing Rust internals as the Python
   public API.
3. Keep existing Python tests as the compatibility contract.
4. Add Rust adversarial tests for invariants that are easier to express in Rust:
   serialization compatibility, deterministic routing, registry safety, and
   lossless translation.
5. Defer Rust HTTP servers, CLI launchers, and provider SDK clients until the
   core decision logic is stable behind Python.

## Quality Rules

- Do not port Python implementation shape blindly; preserve behavior, not bloat.
- Keep core contracts provider-agnostic and host-agnostic.
- Keep concrete implementation crates separate from core contracts. Within
  components, keep request processors and response processors in separate
  modules; routing products are recipes, not a separate top-level category.
- Prefer typed Rust data over dict-shaped metadata.
- Keep translation separate from routing and backend execution.
- Avoid `.expect()` in Rust source and tests; surface explicit errors or use
  clear test panics where a branch is impossible.
