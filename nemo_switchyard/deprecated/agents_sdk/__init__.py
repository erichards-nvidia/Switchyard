"""OpenAI Agents SDK orchestrator — deprecated.

The Agents SDK orchestrator cannot propagate ``interrupt()`` across
nested ``Runner.run()`` boundaries, which blocks external client-tool
passthrough.  The V2 LangGraph orchestrator
(:mod:`nemo_switchyard.internal_usage_cases.langgraph_orchestrator`) is
the recommended replacement.

The public names below remain importable for backward compatibility
but should not be used for new code.
"""

from nemo_switchyard.deprecated.agents_sdk.config import (
    ModelDescriptor,
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
    SpecialistAgentSpec,
)
from nemo_switchyard.deprecated.agents_sdk.recipes import (
    OrchestratorRecipeFactory,
    OrchestratorRoles,
)
from nemo_switchyard.deprecated.agents_sdk.strategy import (
    NemoSwitchyardAgentsSdkOrchestratorStrategy,
    OrchestratorStats,
)

__all__ = [
    "ModelDescriptor",
    "NemoSwitchyardAgentsSdkOrchestratorStrategy",
    "NemoSwitchyardAgentsSdkOrchestratorStrategyConfig",
    "OrchestratorRecipeFactory",
    "OrchestratorRoles",
    "OrchestratorStats",
    "SpecialistAgentSpec",
]
