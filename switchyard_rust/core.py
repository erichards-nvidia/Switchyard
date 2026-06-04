# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rust-owned Switchyard core bindings."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
from collections.abc import ItemsView, Iterable, Iterator, KeysView, Mapping, ValuesView
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeAlias, cast

JsonScalar: TypeAlias = bool | int | float | str | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


class _ChatRequestType(Protocol):
    """Rust-owned request format tag exposed through PyO3."""

    OPENAI_CHAT: ClassVar[_ChatRequestType]
    OPENAI_RESPONSES: ClassVar[_ChatRequestType]
    ANTHROPIC: ClassVar[_ChatRequestType]

    value: str


class _ChatRequest(Protocol):
    """Rust-owned chat request value exposed through PyO3."""

    request_type: _ChatRequestType
    body: Any
    model: str | None

    @classmethod
    def openai_chat(cls, body: Mapping[str, Any] | JsonValue) -> _ChatRequest: ...

    @classmethod
    def openai_responses(cls, body: Mapping[str, Any] | JsonValue) -> _ChatRequest: ...

    @classmethod
    def anthropic(cls, body: Mapping[str, Any] | JsonValue) -> _ChatRequest: ...

    def set_model(self, model: str) -> None: ...
    def replace_body(self, body: Mapping[str, Any] | JsonValue) -> None: ...
    def to_body(self) -> JsonValue: ...


class _ChatResponseType(Protocol):
    """Rust-owned response format/delivery tag exposed through PyO3."""

    OPENAI_COMPLETION: ClassVar[_ChatResponseType]
    OPENAI_STREAM: ClassVar[_ChatResponseType]
    OPENAI_RESPONSES_COMPLETION: ClassVar[_ChatResponseType]
    OPENAI_RESPONSES_STREAM: ClassVar[_ChatResponseType]
    ANTHROPIC_COMPLETION: ClassVar[_ChatResponseType]
    ANTHROPIC_STREAM: ClassVar[_ChatResponseType]

    value: str


class _ChatResponse(Protocol):
    """Rust-owned chat response value exposed through PyO3."""

    response_type: _ChatResponseType
    body: Any
    stream: Any

    @classmethod
    def openai_completion(cls, body: Mapping[str, Any] | JsonValue | object) -> _ChatResponse: ...

    @classmethod
    def openai_stream(cls, stream: object) -> _ChatResponse: ...

    @classmethod
    def openai_responses_completion(
        cls, body: Mapping[str, Any] | JsonValue | object,
    ) -> _ChatResponse: ...

    @classmethod
    def openai_responses_stream(cls, stream: object) -> _ChatResponse: ...

    @classmethod
    def anthropic_completion(cls, body: Mapping[str, Any] | JsonValue | object) -> _ChatResponse: ...

    @classmethod
    def anthropic_stream(cls, stream: object) -> _ChatResponse: ...

    def replace_body(self, body: Mapping[str, Any] | JsonValue | object) -> None: ...
    def to_body(self) -> JsonValue: ...


class _ChatResponseStream(Protocol):
    """Rust-owned async stream adapter exposed through PyO3."""

    def __init__(self, source: object) -> None: ...
    def tap(self, callback: object) -> _ChatResponseStream: ...
    def map(self, callback: object) -> _ChatResponseStream: ...
    def on_complete(self, callback: object) -> _ChatResponseStream: ...
    def __aiter__(self) -> _ChatResponseStream: ...
    async def __anext__(self) -> Any: ...


class _ProxyMetadata(Protocol):
    """Rust-owned metadata map exposed through PyO3."""

    def __getitem__(self, key: str) -> Any: ...
    def __setitem__(self, key: str, value: Any) -> None: ...
    def __delitem__(self, key: str) -> None: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def setdefault(self, key: str, default: Any = None) -> Any: ...
    def update(self, metadata: Mapping[str, Any] | Iterable[tuple[str, Any]], /) -> None: ...
    def copy(self) -> dict[str, Any]: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[Any]: ...
    def items(self) -> ItemsView[str, Any]: ...


class _ProxyContext(Protocol):
    """Rust-owned per-request context exposed through PyO3."""

    metadata: _ProxyMetadata
    request_id: str | None
    inbound_format: _ChatRequestType | None
    selected_model: str | None
    selected_target: str | None
    backend_call_latency_ms: float | None
    evicted_targets: list[str] | None


class _RequestProcessor(Protocol):
    """Rust-owned request processor role exposed through PyO3."""

    async def process(self, ctx: _ProxyContext, request: _ChatRequest) -> _ChatRequest: ...
    def startup(self) -> Any: ...
    def shutdown(self) -> Any: ...


class _LLMBackend(Protocol):
    """Rust-owned backend role exposed through PyO3."""

    supported_request_types: list[_ChatRequestType]

    async def call(self, ctx: _ProxyContext, request: _ChatRequest) -> _ChatResponse: ...
    def startup(self) -> Any: ...
    def shutdown(self) -> Any: ...


class _ResponseProcessor(Protocol):
    """Rust-owned response processor role exposed through PyO3."""

    async def process(self, ctx: _ProxyContext, response: _ChatResponse) -> _ChatResponse: ...
    def startup(self) -> Any: ...
    def shutdown(self) -> Any: ...


class _RequestPipeline(_RequestProcessor, Protocol):
    """Rust-owned request processor pipeline exposed through PyO3."""

    processors: tuple[_RequestProcessor, ...]
    _processors: tuple[_RequestProcessor, ...]

    def __init__(self, processors: Iterable[_RequestProcessor] | None = None) -> None: ...
    def __iter__(self) -> Iterator[_RequestProcessor]: ...
    def __len__(self) -> int: ...
    def iter_processors(self) -> Iterator[_RequestProcessor]: ...
    def then(self, processor: _RequestProcessor) -> _RequestPipeline: ...


class _ResponsePipeline(_ResponseProcessor, Protocol):
    """Rust-owned response processor pipeline exposed through PyO3."""

    processors: tuple[_ResponseProcessor, ...]
    _processors: tuple[_ResponseProcessor, ...]

    def __init__(self, processors: Iterable[_ResponseProcessor] | None = None) -> None: ...
    def __iter__(self) -> Iterator[_ResponseProcessor]: ...
    def __len__(self) -> int: ...
    def iter_processors(self) -> Iterator[_ResponseProcessor]: ...
    def then(self, processor: _ResponseProcessor) -> _ResponsePipeline: ...


class _Switchyard(Protocol):
    """Rust-owned Python-facing Switchyard chain exposed through PyO3."""

    state_key: ClassVar[str]
    _request_pipeline: _RequestPipeline
    _backend: _LLMBackend
    _response_pipeline: _ResponsePipeline
    _translator: Any

    def __init__(
        self,
        *,
        request_processors: Iterable[_RequestProcessor] | None = None,
        backend: _LLMBackend,
        response_processors: Iterable[_ResponseProcessor] | None = None,
        translator: Any,
    ) -> None: ...
    def iter_components(self) -> list[Any]: ...
    async def call(
        self,
        request: _ChatRequest,
        *,
        ctx: _ProxyContext | None = None,
    ) -> Any: ...


class _SwitchyardTable(Protocol):
    """Rust-owned route table exposed through PyO3."""

    def __init__(self) -> None: ...
    def insert(self, model_id: str, switchyard: _Switchyard) -> None: ...
    def contains(self, model_id: str) -> bool: ...
    def model_entries(self) -> list[tuple[str, str]]: ...
    def stats_accumulator(self) -> Any | None: ...
    async def startup(self) -> None: ...
    async def shutdown(self) -> None: ...
    async def call(
        self,
        request: _ChatRequest,
        *,
        ctx: _ProxyContext | None = None,
    ) -> _ChatResponse: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __contains__(self, model_id: str) -> bool: ...


class _NativeModule(Protocol):
    ChatRequest: type[_ChatRequest]
    ChatRequestType: type[_ChatRequestType]
    ChatResponse: type[_ChatResponse]
    ChatResponseStream: type[_ChatResponseStream]
    ChatResponseType: type[_ChatResponseType]
    LLMBackend: type[_LLMBackend]
    ProxyMetadata: type[_ProxyMetadata]
    ProxyContext: type[_ProxyContext]
    RequestPipeline: type[_RequestPipeline]
    RequestProcessor: type[_RequestProcessor]
    ResponsePipeline: type[_ResponsePipeline]
    ResponseProcessor: type[_ResponseProcessor]
    Switchyard: type[_Switchyard]
    SwitchyardTable: type[_SwitchyardTable]
    SwitchyardRuntimeError: type[RuntimeError]
    SwitchyardConfigError: type[RuntimeError]
    SwitchyardInvalidIdError: type[RuntimeError]
    SwitchyardDuplicateRegistrationError: type[RuntimeError]
    SwitchyardModelNotFoundError: type[RuntimeError]
    SwitchyardUnsupportedRequestTypeError: type[RuntimeError]
    SwitchyardInvalidRequestError: type[RuntimeError]
    SwitchyardProcessorError: type[RuntimeError]
    SwitchyardBackendError: type[RuntimeError]
    SwitchyardUpstreamError: type[RuntimeError]
    SwitchyardContextWindowExceededError: type[RuntimeError]
    SwitchyardContextPoolExhaustedError: type[RuntimeError]


def _ensure_switchyard_version_env() -> None:
    if os.environ.get("SWITCHYARD_VERSION", "").strip():
        return
    for distribution in ("switchyard", "nemo-switchyard"):
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
        if version.strip():
            os.environ["SWITCHYARD_VERSION"] = version
            return


def _load_native() -> _NativeModule:
    _ensure_switchyard_version_env()
    try:
        return cast(_NativeModule, importlib.import_module("switchyard_rust._switchyard_rust"))
    except ImportError as exc:  # pragma: no cover - broken install guard
        raise RuntimeError(
            "Rust core bindings are required. Run `uv run maturin develop` "
            "or install a built switchyard wheel."
        ) from exc


if TYPE_CHECKING:
    class ChatRequestType:
        """Static view of the Rust-owned ChatRequestType class."""

        OPENAI_CHAT: ClassVar[ChatRequestType]
        OPENAI_RESPONSES: ClassVar[ChatRequestType]
        ANTHROPIC: ClassVar[ChatRequestType]
        value: str

    class ChatRequest:
        """Static view of the Rust-owned ChatRequest class."""

        request_type: ChatRequestType
        body: Any
        model: str | None

        @classmethod
        def openai_chat(cls, body: Mapping[str, Any] | JsonValue) -> ChatRequest: ...
        @classmethod
        def openai_responses(cls, body: Mapping[str, Any] | JsonValue) -> ChatRequest: ...
        @classmethod
        def anthropic(cls, body: Mapping[str, Any] | JsonValue) -> ChatRequest: ...
        def validate(self) -> None: ...
        def set_model(self, model: str) -> None: ...
        def replace_body(self, body: Mapping[str, Any] | JsonValue) -> None: ...
        def to_body(self) -> JsonValue: ...

    class ChatResponseType:
        """Static view of the Rust-owned ChatResponseType class."""

        OPENAI_COMPLETION: ClassVar[ChatResponseType]
        OPENAI_STREAM: ClassVar[ChatResponseType]
        OPENAI_RESPONSES_COMPLETION: ClassVar[ChatResponseType]
        OPENAI_RESPONSES_STREAM: ClassVar[ChatResponseType]
        ANTHROPIC_COMPLETION: ClassVar[ChatResponseType]
        ANTHROPIC_STREAM: ClassVar[ChatResponseType]
        value: str

    class ChatResponse:
        """Static view of the Rust-owned ChatResponse class."""

        response_type: ChatResponseType
        body: Any
        stream: Any

        @classmethod
        def openai_completion(
            cls,
            body: Mapping[str, Any] | JsonValue | object,
        ) -> ChatResponse: ...
        @classmethod
        def openai_stream(cls, stream: object) -> ChatResponse: ...
        @classmethod
        def openai_responses_completion(
            cls,
            body: Mapping[str, Any] | JsonValue | object,
        ) -> ChatResponse: ...
        @classmethod
        def openai_responses_stream(cls, stream: object) -> ChatResponse: ...
        @classmethod
        def anthropic_completion(
            cls,
            body: Mapping[str, Any] | JsonValue | object,
        ) -> ChatResponse: ...
        @classmethod
        def anthropic_stream(cls, stream: object) -> ChatResponse: ...
        def replace_body(self, body: Mapping[str, Any] | JsonValue | object) -> None: ...
        def to_body(self) -> JsonValue: ...

    class ChatResponseStream:
        """Static view of the Rust-owned ChatResponseStream class."""

        def __init__(self, source: object) -> None: ...
        def tap(self, callback: object) -> ChatResponseStream: ...
        def map(self, callback: object) -> ChatResponseStream: ...
        def on_complete(self, callback: object) -> ChatResponseStream: ...
        def __aiter__(self) -> ChatResponseStream: ...
        async def __anext__(self) -> Any: ...

    class ProxyMetadata(_ProxyMetadata, Protocol):
        """Static view of the Rust-owned ProxyMetadata class."""

    class ProxyContext:
        """Static view of the Rust-owned ProxyContext class."""

        metadata: _ProxyMetadata
        request_id: str | None
        inbound_format: _ChatRequestType | None
        selected_model: str | None
        selected_target: str | None
        backend_call_latency_ms: float | None

        def __init__(
            self,
            metadata: Mapping[str, Any] | None = None,
            request_id: str | None = None,
        ) -> None: ...

    class RequestProcessor:
        """Static view of the Rust-owned RequestProcessor role class."""

        async def process(self, ctx: ProxyContext, request: ChatRequest) -> ChatRequest: ...
        def startup(self) -> Any: ...
        def shutdown(self) -> Any: ...

    class LLMBackend:
        """Static view of the Rust-owned LLMBackend role class."""

        @property
        def supported_request_types(self) -> list[ChatRequestType]: ...
        async def call(self, ctx: ProxyContext, request: ChatRequest) -> ChatResponse: ...
        def startup(self) -> Any: ...
        def shutdown(self) -> Any: ...

    class ResponseProcessor:
        """Static view of the Rust-owned ResponseProcessor role class."""

        async def process(self, ctx: ProxyContext, response: ChatResponse) -> ChatResponse: ...
        def startup(self) -> Any: ...
        def shutdown(self) -> Any: ...

    class RequestPipeline(RequestProcessor):
        """Static view of the Rust-owned request pipeline."""

        processors: tuple[RequestProcessor, ...]
        _processors: tuple[RequestProcessor, ...]

        def __init__(self, processors: Iterable[RequestProcessor] | None = None) -> None: ...
        def __iter__(self) -> Iterator[RequestProcessor]: ...
        def __len__(self) -> int: ...
        def iter_processors(self) -> Iterator[RequestProcessor]: ...
        def then(self, processor: RequestProcessor) -> RequestPipeline: ...

    class ResponsePipeline(ResponseProcessor):
        """Static view of the Rust-owned response pipeline."""

        processors: tuple[ResponseProcessor, ...]
        _processors: tuple[ResponseProcessor, ...]

        def __init__(self, processors: Iterable[ResponseProcessor] | None = None) -> None: ...
        def __iter__(self) -> Iterator[ResponseProcessor]: ...
        def __len__(self) -> int: ...
        def iter_processors(self) -> Iterator[ResponseProcessor]: ...
        def then(self, processor: ResponseProcessor) -> ResponsePipeline: ...

    class Switchyard:
        """Static view of the Rust-owned Python-facing Switchyard chain."""

        state_key: ClassVar[str]
        _request_pipeline: RequestPipeline
        _backend: LLMBackend
        _response_pipeline: ResponsePipeline
        _translator: Any

        def __init__(
            self,
            *,
            request_processors: Iterable[RequestProcessor] | None = None,
            backend: LLMBackend,
            response_processors: Iterable[ResponseProcessor] | None = None,
            translator: Any,
            fallback_target_on_evict: str | None = None,
        ) -> None: ...
        def iter_components(self) -> list[Any]: ...
        async def call(
            self,
            request: ChatRequest,
            *,
            ctx: ProxyContext | None = None,
        ) -> Any: ...

    class SwitchyardTable:
        """Static view of the Rust-owned route table."""

        def __init__(self) -> None: ...
        def insert(self, model_id: str, switchyard: Switchyard) -> None: ...
        def contains(self, model_id: str) -> bool: ...
        def model_entries(self) -> list[tuple[str, str]]: ...
        def stats_accumulator(self) -> Any | None: ...
        async def startup(self) -> None: ...
        async def shutdown(self) -> None: ...
        async def call(
            self,
            request: ChatRequest,
            *,
            ctx: ProxyContext | None = None,
        ) -> ChatResponse: ...
        def __len__(self) -> int: ...
        def __bool__(self) -> bool: ...
        def __contains__(self, model_id: str) -> bool: ...

    class SwitchyardRuntimeError(RuntimeError):
        """Base class for Rust-owned Switchyard runtime errors."""

    class SwitchyardConfigError(SwitchyardRuntimeError):
        """Raised for invalid Rust Switchyard configuration."""

    class SwitchyardInvalidIdError(SwitchyardRuntimeError):
        """Raised when a Rust Switchyard identifier is invalid."""

    class SwitchyardDuplicateRegistrationError(SwitchyardRuntimeError):
        """Raised when a Rust Switchyard registry receives a duplicate ID."""

    class SwitchyardModelNotFoundError(SwitchyardRuntimeError):
        """Raised when a Rust Switchyard route table cannot find a model."""

    class SwitchyardUnsupportedRequestTypeError(SwitchyardRuntimeError):
        """Raised when a Rust Switchyard component rejects a request format."""

    class SwitchyardInvalidRequestError(SwitchyardRuntimeError):
        """Raised when a request body fails semantic validation (e.g. empty messages)."""

    class SwitchyardProcessorError(SwitchyardRuntimeError):
        """Raised when a Rust Switchyard processor fails."""

    class SwitchyardBackendError(SwitchyardRuntimeError):
        """Raised when a Rust Switchyard backend fails."""

    class SwitchyardUpstreamError(SwitchyardRuntimeError):
        """Raised when a Rust Switchyard upstream call fails."""
        status_code: int
        body: str

    class SwitchyardContextWindowExceededError(SwitchyardBackendError):
        """Raised by an LLMBackend on an upstream context-window overflow."""

    class SwitchyardContextPoolExhaustedError(SwitchyardBackendError):
        """Raised by the chain executor when every target was evicted."""


def __getattr__(name: str) -> object:
    if name == "ChatRequest":
        return _load_native().ChatRequest
    if name == "ChatRequestType":
        return _load_native().ChatRequestType
    if name == "ChatResponse":
        return _load_native().ChatResponse
    if name == "ChatResponseStream":
        return _load_native().ChatResponseStream
    if name == "ChatResponseType":
        return _load_native().ChatResponseType
    if name == "LLMBackend":
        return _load_native().LLMBackend
    if name == "ProxyMetadata":
        return _load_native().ProxyMetadata
    if name == "ProxyContext":
        return _load_native().ProxyContext
    if name == "RequestPipeline":
        return _load_native().RequestPipeline
    if name == "RequestProcessor":
        return _load_native().RequestProcessor
    if name == "ResponsePipeline":
        return _load_native().ResponsePipeline
    if name == "ResponseProcessor":
        return _load_native().ResponseProcessor
    if name == "Switchyard":
        return _load_native().Switchyard
    if name == "SwitchyardTable":
        return _load_native().SwitchyardTable
    if name in {
        "SwitchyardRuntimeError",
        "SwitchyardConfigError",
        "SwitchyardInvalidIdError",
        "SwitchyardDuplicateRegistrationError",
        "SwitchyardModelNotFoundError",
        "SwitchyardUnsupportedRequestTypeError",
        "SwitchyardInvalidRequestError",
        "SwitchyardProcessorError",
        "SwitchyardBackendError",
        "SwitchyardUpstreamError",
        "SwitchyardContextWindowExceededError",
        "SwitchyardContextPoolExhaustedError",
    }:
        return getattr(_load_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def request_type_value(value: object) -> str:
    """Normalize Rust request-format tags and wire strings."""
    raw = value.value if hasattr(value, "value") else value
    if not isinstance(raw, str):
        raise TypeError(f"Request type must be a string-like value, got {type(raw).__name__}")
    if raw == "anthropic_messages":
        return "anthropic"
    if raw in {"openai_chat", "openai_responses", "anthropic"}:
        return raw
    raise ValueError(f"Unknown request type: {value!r}")


def request_type_enum(value: object) -> _ChatRequestType:
    """Normalize a request-format tag to the Rust-bound enum object."""
    normalized = request_type_value(value)
    request_type = _load_native().ChatRequestType
    if normalized == "openai_chat":
        return request_type.OPENAI_CHAT
    if normalized == "openai_responses":
        return request_type.OPENAI_RESPONSES
    if normalized == "anthropic":
        return request_type.ANTHROPIC
    raise ValueError(f"Unknown request type: {value!r}")


def request_type_matches(request: object, request_type: object) -> bool:
    """Return whether a Rust-backed request has the requested wire format."""
    return request_type_value(cast(Any, request).request_type) == request_type_value(request_type)


def request_with_type(request_type: object, body: Mapping[str, Any] | JsonValue) -> ChatRequest:
    """Build a Rust-backed request with the given wire format."""
    normalized = request_type_value(request_type)
    chat_request = _load_native().ChatRequest
    if normalized == "openai_chat":
        return cast("ChatRequest", chat_request.openai_chat(body))
    if normalized == "openai_responses":
        return cast("ChatRequest", chat_request.openai_responses(body))
    if normalized == "anthropic":
        return cast("ChatRequest", chat_request.anthropic(body))
    raise ValueError(f"Unknown request type: {request_type!r}")


def response_type_value(value: object) -> str:
    """Normalize Rust response-format tags and wire strings."""
    raw = value.value if hasattr(value, "value") else value
    if not isinstance(raw, str):
        raise TypeError(f"Response type must be a string-like value, got {type(raw).__name__}")
    legacy_aliases = {
        "completion": "openai_completion",
        "stream": "openai_stream",
        "responses_api_completion": "openai_responses_completion",
        "responses_api_stream": "openai_responses_stream",
    }
    raw = legacy_aliases.get(raw, raw)
    if raw in {
        "openai_completion",
        "openai_stream",
        "openai_responses_completion",
        "openai_responses_stream",
        "anthropic_completion",
        "anthropic_stream",
    }:
        return raw
    raise ValueError(f"Unknown response type: {value!r}")


def response_type_enum(value: object) -> _ChatResponseType:
    """Normalize a response-format tag to the Rust-bound enum object."""
    normalized = response_type_value(value)
    response_type = _load_native().ChatResponseType
    if normalized == "openai_completion":
        return response_type.OPENAI_COMPLETION
    if normalized == "openai_stream":
        return response_type.OPENAI_STREAM
    if normalized == "openai_responses_completion":
        return response_type.OPENAI_RESPONSES_COMPLETION
    if normalized == "openai_responses_stream":
        return response_type.OPENAI_RESPONSES_STREAM
    if normalized == "anthropic_completion":
        return response_type.ANTHROPIC_COMPLETION
    if normalized == "anthropic_stream":
        return response_type.ANTHROPIC_STREAM
    raise ValueError(f"Unknown response type: {value!r}")


def response_type_matches(response: object, response_type: object) -> bool:
    """Return whether a Rust-backed response has the requested wire shape."""
    return response_type_value(cast(Any, response).response_type) == response_type_value(response_type)


def response_with_type(
    response_type: object,
    body_or_stream: Mapping[str, Any] | JsonValue | object,
) -> ChatResponse:
    """Build a Rust-backed response with the given wire shape."""
    normalized = response_type_value(response_type)
    chat_response = _load_native().ChatResponse
    if normalized == "openai_completion":
        return cast("ChatResponse", chat_response.openai_completion(body_or_stream))
    if normalized == "openai_stream":
        return cast("ChatResponse", chat_response.openai_stream(body_or_stream))
    if normalized == "openai_responses_completion":
        return cast("ChatResponse", chat_response.openai_responses_completion(body_or_stream))
    if normalized == "openai_responses_stream":
        return cast("ChatResponse", chat_response.openai_responses_stream(body_or_stream))
    if normalized == "anthropic_completion":
        return cast("ChatResponse", chat_response.anthropic_completion(body_or_stream))
    if normalized == "anthropic_stream":
        return cast("ChatResponse", chat_response.anthropic_stream(body_or_stream))
    raise ValueError(f"Unknown response type: {response_type!r}")


def response_type_for_request_type(
    request_type: object,
    *,
    stream: bool,
) -> _ChatResponseType:
    """Return the response shape that corresponds to a request format."""
    normalized = request_type_value(request_type)
    if normalized == "openai_chat":
        return response_type_enum("openai_stream" if stream else "openai_completion")
    if normalized == "openai_responses":
        return response_type_enum(
            "openai_responses_stream" if stream else "openai_responses_completion"
        )
    if normalized == "anthropic":
        return response_type_enum("anthropic_stream" if stream else "anthropic_completion")
    raise ValueError(f"Unknown request type: {request_type!r}")


def response_matches_request_type(
    response: object,
    request_type: object,
) -> bool:
    """Return whether a response's provider format matches a request format."""
    response_type = response_type_value(cast(Any, response).response_type)
    request_type_normalized = request_type_value(request_type)
    if request_type_normalized == "openai_chat":
        return response_type in {"openai_completion", "openai_stream"}
    if request_type_normalized == "openai_responses":
        return response_type in {
            "openai_responses_completion",
            "openai_responses_stream",
        }
    if request_type_normalized == "anthropic":
        return response_type in {"anthropic_completion", "anthropic_stream"}
    raise ValueError(f"Unknown request type: {request_type!r}")


def response_is_streaming(response: object) -> bool:
    """Return whether a response carries a live stream."""
    return response_type_value(cast(Any, response).response_type).endswith("_stream")


__all__ = [
    "ChatRequest",
    "ChatRequestType",
    "ChatResponse",
    "ChatResponseStream",
    "ChatResponseType",
    "LLMBackend",
    "ProxyMetadata",
    "ProxyContext",
    "RequestPipeline",
    "RequestProcessor",
    "ResponsePipeline",
    "ResponseProcessor",
    "Switchyard",
    "SwitchyardTable",
    "SwitchyardBackendError",
    "SwitchyardConfigError",
    "SwitchyardContextPoolExhaustedError",
    "SwitchyardContextWindowExceededError",
    "SwitchyardDuplicateRegistrationError",
    "SwitchyardInvalidIdError",
    "SwitchyardInvalidRequestError",
    "SwitchyardModelNotFoundError",
    "SwitchyardProcessorError",
    "SwitchyardRuntimeError",
    "SwitchyardUnsupportedRequestTypeError",
    "SwitchyardUpstreamError",
    "request_type_enum",
    "request_type_matches",
    "request_type_value",
    "request_with_type",
    "response_is_streaming",
    "response_matches_request_type",
    "response_type_enum",
    "response_type_for_request_type",
    "response_type_matches",
    "response_type_value",
    "response_with_type",
]
