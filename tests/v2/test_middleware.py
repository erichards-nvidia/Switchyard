"""Tests for nemo_switchyard.v2.core.middleware — Phase 2 of the refactor."""

import dataclasses

import pytest

from nemo_switchyard.v2 import (
    ChainContext,
    ChatRequest,
    ChatResponse,
    ClientInfo,
    LLMBackend,
    MiddlewareError,
    ProviderError,
    RequestProcessor,
    ResponseProcessor,
    RouteDecision,
    Router,
    SwitchyardError,
    TimeoutError,
)

# Re-use fixtures from Phase 1 tests.
from tests.v2.test_types import fake_stream, make_chunk, make_completion

# ---------------------------------------------------------------------------
# Shared concrete stubs for tests
# ---------------------------------------------------------------------------


class _MinimalBackend(LLMBackend):
    """Concrete backend stub — just returns a canned completion."""

    async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
        return ChatResponse.from_completion(make_completion())


# ---------------------------------------------------------------------------
# ChainContext
# ---------------------------------------------------------------------------


class TestChainContext:
    def test_defaults_are_none(self):
        ctx = ChainContext()
        assert ctx.original_request is None
        assert ctx.route_decision is None

    def test_fields_are_settable(self):
        ctx = ChainContext()
        req = ChatRequest.from_dict({"model": "gpt-4o"})
        ctx.original_request = req
        ctx.route_decision = RouteDecision(routed_model="gpt-4o")
        assert ctx.original_request is req
        assert ctx.route_decision.routed_model == "gpt-4o"


# ---------------------------------------------------------------------------
# RouteDecision
# ---------------------------------------------------------------------------


class TestRouteDecision:
    def test_construction(self):
        rd = RouteDecision(routed_model="gpt-4o")
        assert rd.routed_model == "gpt-4o"
        assert rd.extras is None

    def test_with_extras(self):
        rd = RouteDecision(
            routed_model="gpt-4o",
            extras={"tier": "strong", "score": 0.87},
        )
        assert rd.extras["tier"] == "strong"
        assert rd.extras["score"] == 0.87

    def test_frozen(self):
        rd = RouteDecision(routed_model="gpt-4o")
        with pytest.raises(dataclasses.FrozenInstanceError):
            rd.routed_model = "gpt-4o-mini"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ClientInfo
# ---------------------------------------------------------------------------


class TestClientInfo:
    def test_construction(self):
        ci = ClientInfo(client_type="openai", base_url="https://api.openai.com", model="gpt-4o")
        assert ci.client_type == "openai"
        assert ci.base_url == "https://api.openai.com"
        assert ci.model == "gpt-4o"

    def test_frozen(self):
        ci = ClientInfo(client_type="openai", base_url="https://api.openai.com", model="gpt-4o")
        with pytest.raises(dataclasses.FrozenInstanceError):
            ci.model = "gpt-4o-mini"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# RequestProcessor ABC
# ---------------------------------------------------------------------------


class TestRequestProcessor:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            RequestProcessor()  # type: ignore[abstract]

    def test_concrete_subclass(self):
        class PassthroughForward(RequestProcessor):
            async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
                return request

        fwd = PassthroughForward()
        assert fwd.is_ready() is True

    async def test_process_called(self):
        class UpperModel(RequestProcessor):
            async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
                request.model = request.model.upper()
                return request

        fwd = UpperModel()
        req = ChatRequest.from_dict({"model": "gpt-4o"})
        result = await fwd.process(ChainContext(), req)
        assert result.model == "GPT-4O"

    def test_is_ready_overridable(self):
        class NotReady(RequestProcessor):
            async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
                return request

            def is_ready(self) -> bool:
                return False

        assert NotReady().is_ready() is False

    async def test_safe_process_passes_through_switchyard_errors(self):
        class RaisesProvider(RequestProcessor):
            async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
                raise ProviderError("bad gateway", status_code=502)

        with pytest.raises(ProviderError):
            await RaisesProvider().safe_process(ChainContext(), ChatRequest.from_dict({"model": "m"}))

    async def test_safe_process_wraps_unexpected_errors(self):
        class RaisesKeyError(RequestProcessor):
            async def process(self, ctx: ChainContext, request: ChatRequest) -> ChatRequest:
                raise KeyError("missing_field")

        with pytest.raises(MiddlewareError) as exc_info:
            await RaisesKeyError().safe_process(
                ChainContext(), ChatRequest.from_dict({"model": "m"})
            )
        e = exc_info.value
        assert e.stage == "request_processor"
        assert e.middleware == "RaisesKeyError"
        assert isinstance(e.source, KeyError)
        assert "missing_field" in str(e)


# ---------------------------------------------------------------------------
# Router ABC
# ---------------------------------------------------------------------------


class TestRouter:
    def test_cannot_instantiate_without_route(self):
        """Must implement route()."""
        with pytest.raises(TypeError):
            Router()  # type: ignore[abstract]

    def test_only_route_required(self):
        """Implementing route() is sufficient — process() is provided."""

        class MyRouter(Router):
            async def route(
                self, ctx: ChainContext, request: ChatRequest
            ) -> RouteDecision:
                return RouteDecision(routed_model="gpt-4o")

        router = MyRouter()
        assert router.is_ready() is True

    async def test_process_calls_route_and_updates_model(self):
        """The inherited process() calls route(), updates request.model, and stashes decision."""

        class AlwaysStrong(Router):
            async def route(
                self, ctx: ChainContext, request: ChatRequest
            ) -> RouteDecision:
                return RouteDecision(
                    routed_model="gpt-4o",
                    extras={"reason": "always strong"},
                )

        router = AlwaysStrong()
        ctx = ChainContext()
        req = ChatRequest.from_dict({"model": "gpt-4o-mini"})

        result = await router.process(ctx, req)
        assert result.model == "gpt-4o"
        assert ctx.route_decision is not None
        assert ctx.route_decision.routed_model == "gpt-4o"
        assert ctx.route_decision.extras["reason"] == "always strong"

    async def test_route_standalone(self):
        """route() is callable without process() for dry-run routing."""

        class MyRouter(Router):
            async def route(
                self, ctx: ChainContext, request: ChatRequest
            ) -> RouteDecision:
                return RouteDecision(routed_model="gpt-4o")

        decision = await MyRouter().route(
            ChainContext(), ChatRequest.from_dict({"model": "gpt-4o-mini"})
        )
        assert decision.routed_model == "gpt-4o"

    def test_is_forward(self):
        """Router is a RequestProcessor."""
        assert issubclass(Router, RequestProcessor)


# ---------------------------------------------------------------------------
# LLMBackend ABC
# ---------------------------------------------------------------------------


class TestLLMBackend:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            LLMBackend()  # type: ignore[abstract]

    async def test_concrete_backend(self):
        class EchoBackend(LLMBackend):
            async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
                return ChatResponse.from_completion(make_completion(model=request.model))

        backend = EchoBackend()
        req = ChatRequest.from_dict({"model": "gpt-4o"})
        resp = await backend.call(ChainContext(), req)
        assert resp.is_streaming is False
        assert resp.body is not None
        assert resp.body.model == "gpt-4o"

    async def test_streaming_backend(self):
        class StreamBackend(LLMBackend):
            async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
                chunks = [make_chunk(content="a"), make_chunk(content="b")]
                return ChatResponse.from_stream(fake_stream(chunks))

        backend = StreamBackend()
        resp = await backend.call(ChainContext(), ChatRequest.from_dict({"model": "m"}))
        assert resp.is_streaming is True
        collected = [chunk async for chunk in resp.stream]  # type: ignore[union-attr]
        assert len(collected) == 2

    def test_defaults(self):
        b = _MinimalBackend()
        assert b.is_ready() is True
        assert b.get_client_info() == []

    async def test_alist_models_default_none(self):
        assert await _MinimalBackend().alist_models() is None

    def test_get_client_info_overridable(self):
        class MyBackend(_MinimalBackend):
            def get_client_info(self) -> list[ClientInfo]:
                return [ClientInfo(client_type="openai", base_url="http://localhost", model="m")]

        info = MyBackend().get_client_info()
        assert len(info) == 1
        assert info[0].client_type == "openai"

    def test_is_retriable_default(self):
        """Default delegates to global is_retriable heuristic."""
        from nemo_switchyard.v2 import ProviderError, TimeoutError

        b = _MinimalBackend()
        assert b.is_retriable(TimeoutError("backend", 300.0)) is True
        assert b.is_retriable(ProviderError("x", status_code=429)) is True
        assert b.is_retriable(ProviderError("x", status_code=401)) is False
        assert b.is_retriable(ValueError("bad")) is False

    def test_is_retriable_overridable(self):
        """Backends can customize retry logic."""

        class NeverRetry(_MinimalBackend):
            def is_retriable(self, exc: Exception) -> bool:
                return False

        assert NeverRetry().is_retriable(Exception("anything")) is False

    async def test_safe_call_passes_through_switchyard_errors(self):
        class RaisesTimeout(LLMBackend):
            async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
                raise TimeoutError("backend", 300.0)

        with pytest.raises(TimeoutError):
            await RaisesTimeout().safe_call(ChainContext(), ChatRequest.from_dict({"model": "m"}))

    async def test_safe_call_wraps_unexpected_errors(self):
        class RaisesRuntime(LLMBackend):
            async def call(self, ctx: ChainContext, request: ChatRequest) -> ChatResponse:
                raise RuntimeError("connection pool exhausted")

        with pytest.raises(MiddlewareError) as exc_info:
            await RaisesRuntime().safe_call(
                ChainContext(), ChatRequest.from_dict({"model": "m"})
            )
        e = exc_info.value
        assert e.stage == "llm_backend"
        assert e.middleware == "RaisesRuntime"
        assert isinstance(e.source, RuntimeError)


# ---------------------------------------------------------------------------
# ResponseProcessor ABC
# ---------------------------------------------------------------------------


class TestResponseProcessor:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            ResponseProcessor()  # type: ignore[abstract]

    async def test_concrete_backward(self):
        class LoggingResponseProcessor(ResponseProcessor):
            def __init__(self) -> None:
                self.seen: list[str] = []

            async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
                if not response.is_streaming and response.body is not None:
                    self.seen.append(response.body.model)
                return response

        bwd = LoggingResponseProcessor()
        resp = ChatResponse.from_completion(make_completion(model="gpt-4o"))
        result = await bwd.process(ChainContext(), resp)
        assert result is resp
        assert bwd.seen == ["gpt-4o"]

    async def test_streaming_backward_uses_tap(self):
        """ResponseProcessor middleware should tap streams, not consume them."""
        observed: list[str] = []

        class TapResponseProcessor(ResponseProcessor):
            async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
                if response.is_streaming and response.stream is not None:
                    async def _tap(chunk):
                        observed.append(chunk.choices[0].delta.content or "")
                    response.stream.tap(_tap)
                return response

        bwd = TapResponseProcessor()
        chunks = [make_chunk(content="a"), make_chunk(content="b")]
        resp = ChatResponse.from_stream(fake_stream(chunks))

        result = await bwd.process(ChainContext(), resp)
        assert result.is_streaming is True

        # Stream not consumed yet — tap hasn't fired
        assert observed == []

        # Consuming the stream triggers the tap
        _ = [chunk async for chunk in result.stream]  # type: ignore[union-attr]
        assert observed == ["a", "b"]

    def test_is_ready_default(self):
        class MinimalResponseProcessor(ResponseProcessor):
            async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
                return response

        assert MinimalResponseProcessor().is_ready() is True

    async def test_safe_process_passes_through_switchyard_errors(self):
        class RaisesTranslation(ResponseProcessor):
            async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
                from nemo_switchyard.v2 import TranslationError
                raise TranslationError("bad chunk format")

        resp = ChatResponse.from_completion(make_completion())
        with pytest.raises(SwitchyardError):
            await RaisesTranslation().safe_process(ChainContext(), resp)

    async def test_safe_process_wraps_unexpected_errors(self):
        class RaisesIndex(ResponseProcessor):
            async def process(self, ctx: ChainContext, response: ChatResponse) -> ChatResponse:
                raise IndexError("out of range")

        resp = ChatResponse.from_completion(make_completion())
        with pytest.raises(MiddlewareError) as exc_info:
            await RaisesIndex().safe_process(ChainContext(), resp)
        e = exc_info.value
        assert e.stage == "response_processor"
        assert e.middleware == "RaisesIndex"
        assert isinstance(e.source, IndexError)
