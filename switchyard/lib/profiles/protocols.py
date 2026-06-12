# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python profile protocols matching the components-v2 runtime shape."""

from typing import Any, ClassVar, Protocol, TypeVar, runtime_checkable

from switchyard_rust.core import ChatResponse
from switchyard_rust.profiles import ProfileInput

ProcessedRequestT = TypeVar("ProcessedRequestT")
ProfileT_co = TypeVar("ProfileT_co", bound="Profile[Any]", covariant=True)


@runtime_checkable
class ProfileRunner(Protocol):
    """Object-safe profile execution surface.

    Generic callers, servers, and config loaders use this surface when they only
    need to execute a complete profile and receive the final response.
    """

    async def run(self, input: ProfileInput) -> ChatResponse:
        """Execute the complete profile lifecycle for one request."""
        ...


@runtime_checkable
class ProfileHooks(Protocol[ProcessedRequestT]):
    """Typed profile hook surface for library-style embedding.

    Profiles use ``ProcessedRequestT`` to expose profile-owned request-side
    state, such as a routing decision, without a generic metadata bag.
    """

    async def process(self, input: ProfileInput) -> ProcessedRequestT:
        """Prepare a request and return profile-owned request-side state."""
        ...

    async def rprocess(
        self,
        processed: ProcessedRequestT,
        response: ChatResponse,
    ) -> ChatResponse:
        """Process a backend response using the matching request-side state."""
        ...


@runtime_checkable
class Profile(ProfileRunner, ProfileHooks[ProcessedRequestT], Protocol[ProcessedRequestT]):
    """Full Python profile authoring contract.

    A profile config must build this complete surface, not just a run-only
    wrapper. The split remains useful because callers may either execute the
    whole profile through ``run`` or embed Switchyard as middleware by invoking
    ``process`` and ``rprocess`` around their own backend call.
    """


class ProfileConfig(Protocol[ProfileT_co]):
    """Config contract implemented by each Python profile config dataclass."""

    PROFILE_TYPE: ClassVar[str]

    def build(self) -> ProfileT_co:
        """Build this config into a concrete profile runtime."""
        ...


__all__ = [
    "ProcessedRequestT",
    "Profile",
    "ProfileConfig",
    "ProfileHooks",
    "ProfileInput",
    "ProfileRunner",
    "ProfileT_co",
]
