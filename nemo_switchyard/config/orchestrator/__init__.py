"""Orchestrator configuration subpackage.

Re-exports from the Agents SDK config and shared recipes for backward
compatibility.  All existing import paths continue to work:

    from nemo_switchyard.config.orchestrator import ModelDescriptor
    from nemo_switchyard.config.orchestrator import OrchestratorRecipeFactory
"""

from nemo_switchyard.config.orchestrator.agents_sdk import (
    ModelDescriptor,
    NemoSwitchyardOrchestratorStrategyConfig,
    SpecialistAgentSpec,
)
from nemo_switchyard.config.orchestrator.recipes import (
    OrchestratorRecipeFactory,
    OrchestratorRoles,
)

__all__ = [
    "ModelDescriptor",
    "NemoSwitchyardOrchestratorStrategyConfig",
    "SpecialistAgentSpec",
    "OrchestratorRecipeFactory",
    "OrchestratorRoles",
]
