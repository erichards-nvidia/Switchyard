#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Smoke-test a Switchyard per-request telemetry document against an NVDataflow
# project, then read it back. Run on the NVIDIA internal network / VPN.
#
#   PROJECT=sandbox-switchyard ./smoke_post.sh post
#   NVDATAFLOW_API_KEY=... PROJECT=sandbox-switchyard ./smoke_post.sh query
#
# A successful post returns HTTP 201. Indexing is async, so allow a few seconds
# before querying. The index is created automatically as df-<project>-<YYYYMM>.

set -euo pipefail

PROJECT="${PROJECT:-sandbox-switchyard}"
HOST="${NVDATAFLOW_HOST:-https://nvdataflow.nvidia.com}"
POST_URL="${HOST}/dataflow/${PROJECT}/posting"
SEARCH_HOST="${NVDATAFLOW_SEARCH_HOST:-https://gpuwa.nvidia.com/elasticsearch}"

now_ms() { date +%s000; }

sample_doc() {
  cat <<JSON
{
  "_id": "switchyard-$(now_ms)-0001",
  "ts_created": $(now_ms),
  "s_source": "switchyard",
  "s_record_type": "switchyard_request",
  "l_schema_version": 1,
  "s_switchyard_session_id": "claude-smoke-0001",
  "s_switchyard_user_id": "0badf00d",
  "s_switchyard_served_model": "nvidia/moonshotai/kimi-k2.5",
  "s_switchyard_requested_model": "openai/openai/gpt-5.2",
  "s_switchyard_router_type": "random",
  "s_switchyard_routed_to": "weak",
  "b_switchyard_routed": true,
  "l_switchyard_input_tokens": 25000,
  "l_switchyard_output_tokens": 6580,
  "l_switchyard_cached_tokens": 0,
  "f_switchyard_cost_usd": 0.0142,
  "f_switchyard_cost_input_usd": 0.0100,
  "f_switchyard_cost_output_usd": 0.0042,
  "l_switchyard_latency_ms": 1840,
  "s_switchyard_inbound_format": "openai_chat",
  "text_switchyard_record_json": "{\"note\":\"smoke test\"}"
}
JSON
}

case "${1:-post}" in
  post)
    echo "POST ${POST_URL}"
    curl -sS -m 15 -i -X POST -H 'Content-Type: application/json' \
      -d "$(sample_doc)" "${POST_URL}"
    echo
    ;;
  query)
    : "${NVDATAFLOW_API_KEY:?set NVDATAFLOW_API_KEY (Kibana API key) to query}"
    index="df-${PROJECT}-$(date +%Y%m)"
    echo "GET ${SEARCH_HOST}/${index}/_search"
    curl -sS -m 15 -H "Authorization: ApiKey ${NVDATAFLOW_API_KEY}" \
      -H 'Content-Type: application/json' \
      "${SEARCH_HOST}/${index}/_search" \
      --data '{"size":5,"query":{"term":{"s_source":"switchyard"}}}'
    echo
    ;;
  *)
    echo "usage: $0 [post|query]" >&2
    exit 2
    ;;
esac
