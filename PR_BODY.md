## Summary

Complete V2 repository restructuring from `nemo_switchyard` to `switchyard` with clear architectural separation and de-duplication of stats collection implementations.

### Major Changes

#### 1. Package Rename & Restructuring
- Renamed package from `nemo_switchyard` → `switchyard`
- Restructured as polyglot repository pattern: `switchyard/` contains core, recipes, server, and CLI
- Moved foundation → core (V2 library only)
- Moved recipes into `switchyard/recipes/` subdirectories
- Organized stats collection, processors, and backends under core

#### 2. Stats Collection Consolidation
Separated a single `StatsResponseProcessor` into two clearly-named implementations with distinct purposes:

**`stats_response_processor_accumulator.py`** (async, StatsAccumulator)
- Used by factory recipes (Passthrough, RandomRouting, RouteLLM, RandomRoutingIGW)
- Tracks token usage + total latency + routing overhead
- Works with `StatsLLMBackend` for backend-call timing
- Shared accumulator pattern for coordinated measurement

**`stats_response_processor_live_collector.py`** (sync, LiveStatsCollector)
- Used by launcher and verification modules
- Per-model stats tracking via `record()` method
- Live dashboard-style stats for CLI tools
- No backend coordination needed

Both now consolidated in `switchyard/core/processors/` with explicit filenames that indicate their purpose and dependencies.

#### 3. Project Structure
```
switchyard/
├── core/              # V2 library (roles, processors, backends, translators)
├── recipes/           # Production-grade wiring (factories + configs)
├── cli/               # CLI entry points (launcher, verify)
└── server/            # FastAPI HTTP layer
```

#### 4. Key Files Changed
- Package metadata: version → 1.0.0, name → switchyard
- Imports updated across 50+ files for package rename
- Factory recipe configs consolidated with clear naming
- Test location flattened (no v2/ distinction)
- Lazy-loading pattern for circular import avoidance

### Test Results
✅ All 863 unit tests pass  
✅ 9 skipped (expected)  
✅ No regressions vs. main  

### Commits in this PR
- `70619a9` — Complete repository restructuring (nemo_switchyard → switchyard)
- `f5bbb20` — Rename and consolidate stats_response_processor implementations
- `f152ead` — Fix lint

### Notes for Reviewers
- Stats consolidation maintains 100% behavioral equivalence; no logic changes
- Factory recipes continue to work unchanged; only internal implementation swapped
- Live collector path (launcher) continues to use sync `record()` method
- Future work tracked in SWITCH-254 for de-duplication of response-handling logic

### Next Steps
- Update documentation links (any remaining foundation/ → core/ references)
- Tag release once merged

🤖 Generated with [Claude Code](https://claude.com/claude-code)
