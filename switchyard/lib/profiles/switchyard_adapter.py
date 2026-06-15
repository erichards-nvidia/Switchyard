# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility adapter that serves a Profile through the legacy endpoint contract."""

from typing import Any

from switchyard.lib.profiles.protocols import ContextAwareProfile, Profile, ProfileLifecycle
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.roles import TranslatedResponse
from switchyard_rust.core import ChatRequest, request_type_value
from switchyard_rust.profiles import ProfileInput, ProfileRequestMetadata
from switchyard_rust.translation import TranslationEngine


class ProfileSwitchyard:
    """Expose a Profile through the existing ``Switchyard.call`` protocol.

    Endpoints and route registries currently call ``obj.call(request, ctx=...)``
    and expect a response translated back to the inbound request format. Profiles
    return provider-native ``ChatResponse`` values instead, so this adapter keeps
    the serving contract stable while chain construction moves to Profile-owned
    runtimes.
    """

    state_key = "switchyard"

    def __init__(
        self,
        profile: Profile[Any],
        *,
        translator: TranslationEngine | None = None,
    ) -> None:
        """Create an adapter around one concrete Profile runtime."""
        self._profile = profile
        self._translator = translator or TranslationEngine()

    def iter_components(self) -> list[object]:
        """Return lifecycle components in startup order."""
        if isinstance(self._profile, ProfileLifecycle):
            components = self._profile.iter_components()
        else:
            components = [self._profile]
        return [*components, self._translator]

    async def call(
        self,
        request: ChatRequest,
        *,
        ctx: ProxyContext | None = None,
    ) -> TranslatedResponse:
        """Run the wrapped Profile and translate its response for the caller."""
        context = ctx if ctx is not None else ProxyContext()
        profile_input = ProfileInput(
            request,
            metadata=ProfileRequestMetadata(
                request_id=context.request_id,
                inbound_format=(
                    request_type_value(context.inbound_format)
                    if context.inbound_format is not None
                    else None
                ),
            ),
        )
        if isinstance(self._profile, ContextAwareProfile):
            response = await self._profile.run_with_context(profile_input, context)
        else:
            response = await self._profile.run(profile_input)
        return await self._translator.translate(context, request, response)


__all__ = ["ProfileSwitchyard"]
