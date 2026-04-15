"""Orchestrator configuration subpackage.

Re-exports from the Agents SDK config and shared recipes for backward
compatibility.  All existing import paths continue to work:

    from nemo_switchyard.config.orchestrator import ModelDescriptor
    from nemo_switchyard.config.orchestrator import OrchestratorRecipeFactory

Backward-compatible alias:
    ``NemoSwitchyardOrchestratorStrategyConfig`` → ``NemoSwitchyardAgentsSdkOrchestratorStrategyConfig``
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

NemoSwitchyardOrchestratorStrategyConfig = NemoSwitchyardAgentsSdkOrchestratorStrategyConfig

__all__ = [
    "ModelDescriptor",
    "NemoSwitchyardAgentsSdkOrchestratorStrategyConfig",
    "NemoSwitchyardOrchestratorStrategyConfig",
    "SpecialistAgentSpec",
    "OrchestratorRecipeFactory",
    "OrchestratorRoles",
]
