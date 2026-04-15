"""Orchestrator configuration subpackage.

Re-exports from the Agents SDK config and shared recipes:

    from nemo_switchyard.config.orchestrator import ModelDescriptor
    from nemo_switchyard.config.orchestrator import OrchestratorRecipeFactory
"""

from nemo_switchyard.config.orchestrator.agents_sdk import (
    ModelDescriptor,
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
    SpecialistAgentSpec,
)
from nemo_switchyard.config.orchestrator.recipes import (
    OrchestratorRecipeFactory,
    OrchestratorRoles,
)

__all__ = [
    "ModelDescriptor",
    "NemoSwitchyardAgentsSdkOrchestratorStrategyConfig",
    "SpecialistAgentSpec",
    "OrchestratorRecipeFactory",
    "OrchestratorRoles",
]
