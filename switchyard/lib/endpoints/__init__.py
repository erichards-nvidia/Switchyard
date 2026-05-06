# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V2 HTTP endpoint modules (and their SSE helpers).

Note: HTTP endpoint classes require fastapi (install with [server] extra).
They are lazily loaded to avoid hard dependency on fastapi for library-only users.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from switchyard.lib.endpoints.anthropic_messages_endpoint import (
        SwitchyardV2AnthropicMessagesEndpoint,
    )
    from switchyard.lib.endpoints.openai_chat_endpoint import (
        SwitchyardV2OpenAIChatEndpoint,
    )
    from switchyard.lib.endpoints.responses_endpoint import SwitchyardV2ResponsesEndpoint
    from switchyard.lib.endpoints.stats_endpoint import StatsEndpoint

__all__ = [
    "StatsEndpoint",
    "SwitchyardV2AnthropicMessagesEndpoint",
    "SwitchyardV2OpenAIChatEndpoint",
    "SwitchyardV2ResponsesEndpoint",
]


def __getattr__(name: str) -> Any:
    """Lazy load HTTP endpoint classes that require fastapi."""
    if name == "StatsEndpoint":
        from switchyard.lib.endpoints.stats_endpoint import StatsEndpoint
        return StatsEndpoint
    elif name == "SwitchyardV2AnthropicMessagesEndpoint":
        from switchyard.lib.endpoints.anthropic_messages_endpoint import (
            SwitchyardV2AnthropicMessagesEndpoint,
        )
        return SwitchyardV2AnthropicMessagesEndpoint
    elif name == "SwitchyardV2OpenAIChatEndpoint":
        from switchyard.lib.endpoints.openai_chat_endpoint import (
            SwitchyardV2OpenAIChatEndpoint,
        )
        return SwitchyardV2OpenAIChatEndpoint
    elif name == "SwitchyardV2ResponsesEndpoint":
        from switchyard.lib.endpoints.responses_endpoint import (
            SwitchyardV2ResponsesEndpoint,
        )
        return SwitchyardV2ResponsesEndpoint
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
