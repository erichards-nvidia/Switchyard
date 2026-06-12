# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from os import PathLike
from typing import Literal

from switchyard_rust.components import LlmTarget
from switchyard_rust.core import ChatRequest, ChatRequestType, ChatResponse

ProfileConfigFormat = Literal["yaml", "yml", "json", "toml"]

# --- Erased serving surface ---------------------------------------------------

class ProfileConfigDocument:
    def resolve(self) -> ProfileConfigPlan: ...

class ProfileConfigPlan:
    def profile_ids(self) -> list[str]: ...
    def target_ids(self) -> list[str]: ...
    def profile_type(self, profile_id: str) -> str | None: ...
    def target(self, target_id: str) -> LlmTarget | None: ...
    def build_profile(self, profile_id: str) -> Profile: ...
    def build_profiles(self) -> dict[str, Profile]: ...

class Profile:
    profile_id: str

    async def run(self, request: ChatRequest) -> ChatResponse: ...

def parse_profile_config_str(
    input: str,
    format: ProfileConfigFormat = "yaml",
) -> ProfileConfigDocument: ...
def parse_profile_config_path(path: str | PathLike[str]) -> ProfileConfigDocument: ...
def load_profile_config(path: str | PathLike[str]) -> ProfileConfigPlan: ...

# --- Metadata for direct typed profile calls ----------------------------------

class ProfileInput:
    request: ChatRequest
    metadata: ProfileRequestMetadata

    def __init__(
        self,
        request: ChatRequest,
        metadata: ProfileRequestMetadata | None = None,
    ) -> None: ...

class ProfileRequestMetadata:
    request_id: str | None
    inbound_format: ChatRequestType | None
    headers: dict[str, list[str]]

    def __init__(
        self,
        request_id: str | None = None,
        inbound_format: ChatRequestType | str | None = None,
        headers: dict[str, str | list[str]] | None = None,
    ) -> None: ...
    @classmethod
    def from_headers(
        cls,
        headers: dict[str, str | list[str]],
        inbound_format: ChatRequestType | str | None = None,
    ) -> ProfileRequestMetadata: ...
    def to_dict(self) -> dict[str, object]: ...

# --- Typed per-profile config / runtime / processed-request trios -------------

class PassthroughProfileConfig:
    target: LlmTarget

    def __init__(self, target: LlmTarget) -> None: ...
    def build(self) -> PassthroughProfile: ...
    def to_dict(self) -> dict[str, object]: ...

class PassthroughProcessedRequest:
    request: ChatRequest
    metadata: ProfileRequestMetadata

class PassthroughProfile:
    async def run(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> ChatResponse: ...
    async def process(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> PassthroughProcessedRequest: ...
    async def rprocess(
        self, processed: PassthroughProcessedRequest, response: ChatResponse
    ) -> ChatResponse: ...

class RandomRoutingProfileConfig:
    strong: LlmTarget
    weak: LlmTarget
    strong_probability: float
    rng_seed: int | None

    def __init__(
        self,
        strong: LlmTarget,
        weak: LlmTarget,
        strong_probability: float = ...,
        rng_seed: int | None = ...,
    ) -> None: ...
    def build(self) -> RandomRoutingProfile: ...
    def to_dict(self) -> dict[str, object]: ...

class RandomRoutingProcessedRequest:
    request: ChatRequest
    metadata: ProfileRequestMetadata
    decision: dict[str, object]

class RandomRoutingProfile:
    async def run(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> ChatResponse: ...
    async def process(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> RandomRoutingProcessedRequest: ...
    async def rprocess(
        self, processed: RandomRoutingProcessedRequest, response: ChatResponse
    ) -> ChatResponse: ...

class LatencyServiceProfileConfig:
    latency_service_url: str
    targets: list[LlmTarget]
    poll_timeout_secs: float
    max_retries: int

    def __init__(
        self,
        latency_service_url: str,
        targets: list[LlmTarget],
        poll_timeout_secs: float = ...,
        max_retries: int = ...,
    ) -> None: ...
    def build(self) -> LatencyServiceProfile: ...
    def to_dict(self) -> dict[str, object]: ...

class LatencyServiceProcessedRequest:
    request: ChatRequest
    metadata: ProfileRequestMetadata
    selected: dict[str, object]

class LatencyServiceProfile:
    async def run(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> ChatResponse: ...
    async def process(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> LatencyServiceProcessedRequest: ...
    async def rprocess(
        self, processed: LatencyServiceProcessedRequest, response: ChatResponse
    ) -> ChatResponse: ...

class NoopProfileConfig:
    def __init__(self) -> None: ...
    def build(self) -> NoopProfile: ...
    def to_dict(self) -> dict[str, object]: ...

class NoopProcessedRequest:
    request: ChatRequest
    metadata: ProfileRequestMetadata

class NoopProfile:
    async def run(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> ChatResponse: ...
    async def process(
        self, request: ChatRequest, metadata: ProfileRequestMetadata | None = None
    ) -> NoopProcessedRequest: ...
    async def rprocess(
        self, processed: NoopProcessedRequest, response: ChatResponse
    ) -> ChatResponse: ...
