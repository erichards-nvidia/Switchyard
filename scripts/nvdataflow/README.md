# NVDataflow telemetry smoke test

Smoke-test the Switchyard NVDataflow ingest schema against a project: post a
sample per-request document and read it back. Useful for verifying a new
project / index before pointing the intake sink at it.

## Run (NVIDIA internal network / VPN required)

```bash
# Post a sample document (expects HTTP 201)
PROJECT=sandbox-switchyard ./scripts/nvdataflow/smoke_post.sh post

# Read it back (indexing is async; wait a few seconds). Needs a Kibana API key.
NVDATAFLOW_API_KEY=... PROJECT=sandbox-switchyard ./scripts/nvdataflow/smoke_post.sh query
```

- Posting endpoint: `https://nvdataflow.nvidia.com/dataflow/<project>/posting`
- Index created automatically as `df-<project>-<YYYYMM>`.

## Schema (per-request record)

Only top-level fields are indexed/dashboardable; nested JSON is stored but not
queryable. All metric fields are prefixed `switchyard` to avoid collisions, and
typed: `s_` string, `l_` long, `f_` float, `b_` bool, `text_` debug-only.

| Field | Type | Source |
|---|---|---|
| `_id` | id | `<session_id>-<seq>` |
| `ts_created` | long (ms) | request end |
| `s_source` | string | `switchyard` |
| `s_record_type` | string | `switchyard_request` |
| `l_schema_version` | long | schema version |
| `s_switchyard_session_id` | string | session id |
| `s_switchyard_user_id` | string | anonymous per-machine id |
| `s_switchyard_served_model` | string | model actually used |
| `s_switchyard_requested_model` | string | baseline / requested model |
| `s_switchyard_router_type` | string | router type |
| `s_switchyard_routed_to` | string | tier routed to |
| `b_switchyard_routed` | bool | routing active |
| `l_switchyard_input_tokens` | long | usage |
| `l_switchyard_output_tokens` | long | usage |
| `l_switchyard_cached_tokens` | long | usage |
| `f_switchyard_cost_usd` | float | computed (token x price table) |
| `f_switchyard_cost_input_usd` | float | computed |
| `f_switchyard_cost_output_usd` | float | computed |
| `l_switchyard_latency_ms` | long | timing |
| `s_switchyard_inbound_format` | string | inbound wire format |
| `text_switchyard_record_json` | text | raw record, debug only |

All of these map directly from fields the Rust intake payload builder already
computes (`served_model`, usage, cost breakdown, routing, latency, session_id,
user_id), flattened to top level and prefixed.
