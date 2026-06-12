# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for components-v2 profile config and runtime bindings."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from switchyard_rust.components import LlmTarget
from switchyard_rust.core import ChatRequest, ChatRequestType, ChatResponse, SwitchyardConfigError
from switchyard_rust.profiles import (
    LatencyServiceProcessedRequest,
    LatencyServiceProfile,
    LatencyServiceProfileConfig,
    NoopProcessedRequest,
    NoopProfile,
    NoopProfileConfig,
    PassthroughProcessedRequest,
    PassthroughProfile,
    PassthroughProfileConfig,
    Profile,
    ProfileConfigDocument,
    ProfileConfigPlan,
    ProfileInput,
    ProfileRequestMetadata,
    RandomRoutingProcessedRequest,
    RandomRoutingProfile,
    RandomRoutingProfileConfig,
    load_profile_config,
    parse_profile_config_path,
    parse_profile_config_str,
)


class _MockOpenAIServer(ThreadingHTTPServer):
    calls: list[dict[str, Any]]

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _MockOpenAIHandler)
        self.calls = []

    @property
    def base_url(self) -> str:
        host, port = self.server_address
        return f"http://{host}:{port}"


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    server: _MockOpenAIServer

    def do_POST(self) -> None:
        content_length = int(self.headers.get("content-length", "0"))
        raw_body = self.rfile.read(content_length)
        body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        self.server.calls.append({"path": self.path, "body": body})

        response = {
            "id": "chatcmpl-profile-bindings",
            "object": "chat.completion",
            "model": body.get("model"),
            "mock_path": self.path,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "total_tokens": 3,
            },
        }
        payload = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, _format: str, *_args: object) -> None:
        return


@pytest.fixture
def mock_openai_server() -> _MockOpenAIServer:
    try:
        server = _MockOpenAIServer()
    except PermissionError as exc:
        pytest.skip(f"loopback socket binding is unavailable in this sandbox: {exc}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _profile_config(base_url: str) -> str:
    return f"""
targets:
  direct:
    model: provider/direct
    format: openai
    base_url: "{base_url}/direct/v1"
    api_key: test-key
  strong:
    model: provider/strong
    format: openai
    base_url: "{base_url}/strong/v1"
    api_key: test-key
  weak:
    model: provider/weak
    format: openai
    base_url: "{base_url}/weak/v1"
    api_key: test-key
  latency:
    model: provider/latency
    format: openai
    base_url: "{base_url}/latency/v1"
    api_key: test-key

profiles:
  direct:
    type: passthrough
    target: direct
  random:
    type: random-routing
    strong: strong
    weak: weak
    strong_probability: 1.0
    rng_seed: 7
  latency:
    type: latency-service
    latency_service_url: "http://latency.invalid"
    targets: [latency]
    max_retries: 0
  bench:
    type: noop
"""


def _plan(base_url: str) -> ProfileConfigPlan:
    document = parse_profile_config_str(_profile_config(base_url))
    assert isinstance(document, ProfileConfigDocument)
    return document.resolve()


def _offline_plan() -> ProfileConfigPlan:
    return _plan("http://127.0.0.1:9")


def _request(model: str) -> ChatRequest:
    return ChatRequest.openai_chat(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hello"}],
        }
    )


def _target(base_url: str, name: str, model: str) -> LlmTarget:
    return LlmTarget(
        id=name,
        model=model,
        format="openai",
        base_url=f"{base_url}/{name}/v1",
        api_key="test-key",
    )


def test_profile_config_plan_is_inspectable() -> None:
    plan = _offline_plan()

    assert isinstance(plan, ProfileConfigPlan)
    assert plan.profile_ids() == ["bench", "direct", "latency", "random"]
    assert plan.target_ids() == ["direct", "latency", "strong", "weak"]
    assert plan.profile_type("direct") == "passthrough"
    assert plan.profile_type("random") == "random-routing"
    assert plan.profile_type("latency") == "latency-service"
    assert plan.profile_type("bench") == "noop"
    assert plan.profile_type("missing") is None

    target = plan.target("direct")
    assert isinstance(target, LlmTarget)
    assert target.id == "direct"
    assert target.model == "provider/direct"
    assert target.base_url == "http://127.0.0.1:9/direct/v1"
    assert plan.target("missing") is None

    profiles = plan.build_profiles()
    assert sorted(profiles) == ["bench", "direct", "latency", "random"]
    assert all(isinstance(profile, Profile) for profile in profiles.values())
    assert profiles["direct"].profile_id == "direct"


def test_profile_config_can_be_loaded_from_path(
    tmp_path: Path,
) -> None:
    path = tmp_path / "profiles.yaml"
    path.write_text(_profile_config("http://127.0.0.1:9"), encoding="utf-8")

    document = parse_profile_config_path(path)
    assert isinstance(document.resolve(), ProfileConfigPlan)

    plan = load_profile_config(path)
    assert plan.profile_ids() == ["bench", "direct", "latency", "random"]


async def test_noop_profile_returns_local_response() -> None:
    profile = _offline_plan().build_profile("bench")

    assert isinstance(profile, Profile)
    assert profile.profile_id == "bench"
    response = await profile.run(_request("client/noop"))

    assert response.body["id"] == "switchyard-noop"
    assert response.body["model"] == "client/noop"
    assert response.body["choices"][0]["message"]["content"] == "ok"


async def test_native_profiles_run_against_local_openai_mock(
    mock_openai_server: _MockOpenAIServer,
) -> None:
    plan = _plan(mock_openai_server.base_url)

    direct_response = await plan.build_profile("direct").run(_request("client/direct"))
    random_response = await plan.build_profile("random").run(_request("client/random"))
    latency_response = await plan.build_profile("latency").run(_request("client/latency"))

    assert direct_response.body["model"] == "provider/direct"
    assert direct_response.body["mock_path"] == "/direct/v1/chat/completions"
    assert random_response.body["model"] == "provider/strong"
    assert random_response.body["mock_path"] == "/strong/v1/chat/completions"
    assert latency_response.body["model"] == "provider/latency"
    assert latency_response.body["mock_path"] == "/latency/v1/chat/completions"
    assert [call["body"]["model"] for call in mock_openai_server.calls] == [
        "provider/direct",
        "provider/strong",
        "provider/latency",
    ]


def test_profile_binding_errors_map_to_switchyard_exceptions() -> None:
    with pytest.raises(SwitchyardConfigError, match="unknown field.*routes"):
        parse_profile_config_str("routes: {}\n")

    unknown_target = """
targets: {}
profiles:
  bad:
    type: passthrough
    target: missing
"""
    with pytest.raises(SwitchyardConfigError, match="profile bad:.*unknown target missing"):
        parse_profile_config_str(unknown_target).resolve()

    with pytest.raises(SwitchyardConfigError, match="unknown profile missing"):
        parse_profile_config_str("profiles:\n  bench:\n    type: noop\n").resolve().build_profile(
            "missing"
        )


async def test_typed_passthrough_profile_lifecycle(
    mock_openai_server: _MockOpenAIServer,
) -> None:
    config = PassthroughProfileConfig(
        target=_target(mock_openai_server.base_url, "direct", "provider/direct"),
    )
    assert config.target.model == "provider/direct"
    profile = config.build()
    assert isinstance(profile, PassthroughProfile)

    # process() prepares the target request without calling the backend.
    processed = await profile.process(_request("client/direct"))
    assert isinstance(processed, PassthroughProcessedRequest)
    assert processed.request.model == "provider/direct"
    assert mock_openai_server.calls == []

    response = await profile.run(_request("client/direct"))
    assert response.body["model"] == "provider/direct"
    assert response.body["mock_path"] == "/direct/v1/chat/completions"

    final = await profile.rprocess(processed, ChatResponse.openai_completion({"ok": True}))
    assert final.body["ok"] is True


async def test_typed_random_routing_profile_exposes_decision(
    mock_openai_server: _MockOpenAIServer,
) -> None:
    config = RandomRoutingProfileConfig(
        strong=_target(mock_openai_server.base_url, "strong", "provider/strong"),
        weak=_target(mock_openai_server.base_url, "weak", "provider/weak"),
        strong_probability=1.0,
        rng_seed=7,
    )
    assert config.strong.model == "provider/strong"
    assert config.weak.model == "provider/weak"
    assert config.strong_probability == 1.0
    assert config.rng_seed == 7
    profile = config.build()
    assert isinstance(profile, RandomRoutingProfile)

    processed = await profile.process(_request("client/random"))
    assert isinstance(processed, RandomRoutingProcessedRequest)
    assert processed.request.model == "provider/strong"
    assert isinstance(processed.decision, dict)
    assert processed.decision["tier"] == "strong"
    assert processed.decision["selected_target"] == "strong"
    assert processed.decision["selected_model"] == "provider/strong"
    assert mock_openai_server.calls == []

    # rprocess() runs the response-side hook against the processed request.
    final = await profile.rprocess(processed, ChatResponse.openai_completion({"ok": True}))
    assert final.body["ok"] is True

    response = await profile.run(_request("client/random"))
    assert response.body["model"] == "provider/strong"
    assert response.body["mock_path"] == "/strong/v1/chat/completions"


async def test_typed_latency_service_profile_exposes_selected(
    mock_openai_server: _MockOpenAIServer,
) -> None:
    config = LatencyServiceProfileConfig(
        latency_service_url="http://latency.invalid",
        targets=[_target(mock_openai_server.base_url, "latency", "provider/latency")],
        max_retries=0,
    )
    assert config.latency_service_url == "http://latency.invalid"
    assert [target.model for target in config.targets] == ["provider/latency"]
    assert config.max_retries == 0
    profile = config.build()
    assert isinstance(profile, LatencyServiceProfile)

    processed = await profile.process(_request("client/latency"))
    assert isinstance(processed, LatencyServiceProcessedRequest)
    assert processed.request.model == "provider/latency"
    assert isinstance(processed.selected, dict)
    assert processed.selected["target_id"] == "latency"
    assert mock_openai_server.calls == []

    final = await profile.rprocess(processed, ChatResponse.openai_completion({"ok": True}))
    assert final.body["ok"] is True

    response = await profile.run(_request("client/latency"))
    assert response.body["model"] == "provider/latency"
    assert response.body["mock_path"] == "/latency/v1/chat/completions"


async def test_typed_noop_profile_lifecycle() -> None:
    profile = NoopProfileConfig().build()
    assert isinstance(profile, NoopProfile)

    processed = await profile.process(_request("client/noop"))
    assert isinstance(processed, NoopProcessedRequest)
    assert processed.request.model == "client/noop"

    response = await profile.run(_request("client/noop"))
    assert response.body["id"] == "switchyard-noop"
    assert response.body["model"] == "client/noop"

    final = await profile.rprocess(processed, ChatResponse.openai_completion({"ok": True}))
    assert final.body["ok"] is True


async def test_typed_profiles_accept_request_metadata(
    mock_openai_server: _MockOpenAIServer,
) -> None:
    metadata = ProfileRequestMetadata.from_headers(
        {
            "X-Request-ID": "req-123",
            "X-Switchyard-Trace": ["trace-a", "trace-b"],
        },
        inbound_format=ChatRequestType.OPENAI_CHAT,
    )
    assert metadata.request_id == "req-123"
    assert metadata.inbound_format == ChatRequestType.OPENAI_CHAT
    assert metadata.headers == {
        "x-request-id": ["req-123"],
        "x-switchyard-trace": ["trace-a", "trace-b"],
    }

    profile = PassthroughProfileConfig(
        target=_target(mock_openai_server.base_url, "direct", "provider/direct"),
    ).build()

    processed = await profile.process(_request("client/direct"), metadata=metadata)
    assert processed.metadata.request_id == "req-123"
    assert processed.metadata.inbound_format == ChatRequestType.OPENAI_CHAT
    assert processed.metadata.headers["x-switchyard-trace"] == ["trace-a", "trace-b"]
    assert processed.request.model == "provider/direct"

    response = await profile.run(_request("client/direct"), metadata=metadata)
    assert response.body["model"] == "provider/direct"


def test_profile_input_binding_wraps_request_and_metadata() -> None:
    metadata = ProfileRequestMetadata(
        request_id="req-profile-input",
        inbound_format=ChatRequestType.OPENAI_CHAT,
        headers={"X-Switchyard-Trace": "trace-profile-input"},
    )

    input = ProfileInput(_request("client/profile-input"), metadata=metadata)

    assert input.request.model == "client/profile-input"
    assert input.metadata.request_id == "req-profile-input"
    assert input.metadata.inbound_format == ChatRequestType.OPENAI_CHAT
    assert input.metadata.headers == {"x-switchyard-trace": ["trace-profile-input"]}


async def test_typed_rprocess_rejects_wrong_processed_request_type(
    mock_openai_server: _MockOpenAIServer,
) -> None:
    random_profile = RandomRoutingProfileConfig(
        strong=_target(mock_openai_server.base_url, "strong", "provider/strong"),
        weak=_target(mock_openai_server.base_url, "weak", "provider/weak"),
        strong_probability=1.0,
        rng_seed=7,
    ).build()
    latency_profile = LatencyServiceProfileConfig(
        latency_service_url="http://latency.invalid",
        targets=[_target(mock_openai_server.base_url, "latency", "provider/latency")],
        max_retries=0,
    ).build()
    latency_processed = await latency_profile.process(_request("client/latency"))

    with pytest.raises(TypeError):
        await random_profile.rprocess(
            latency_processed,
            ChatResponse.openai_completion({"ok": True}),
        )


def test_typed_config_build_errors_map_to_exceptions() -> None:
    config = RandomRoutingProfileConfig(
        strong=_target("http://127.0.0.1:9", "strong", "provider/strong"),
        weak=_target("http://127.0.0.1:9", "weak", "provider/weak"),
        strong_probability=2.0,
    )
    with pytest.raises(SwitchyardConfigError):
        config.build()


def test_bound_profile_types_cover_the_config_registry() -> None:
    # Guards drift between the components-v2 `profile_types!` registry and the
    # binding-side `bind_profile!` list: every profile type a config can resolve
    # must have a typed Python config binding.
    import switchyard_rust.profiles as profiles

    plan = _offline_plan()
    plan_types = {plan.profile_type(profile_id) for profile_id in plan.profile_ids()}
    assert plan_types == {"passthrough", "random-routing", "latency-service", "noop"}

    bindings = {
        "passthrough": "PassthroughProfileConfig",
        "random-routing": "RandomRoutingProfileConfig",
        "latency-service": "LatencyServiceProfileConfig",
        "noop": "NoopProfileConfig",
    }
    for profile_type in plan_types:
        assert hasattr(profiles, bindings[profile_type])
