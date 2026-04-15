"""Orchestrator configuration subpackage.

Re-exports from the Agents SDK config, LangGraph config, and shared recipes:

    from nemo_switchyard.config.orchestrator import ModelDescriptor
    from nemo_switchyard.config.orchestrator import OrchestratorRecipeFactory
    from nemo_switchyard.config.orchestrator import NemoSwitchyardLangGraphOrchestratorStrategyConfig
"""

from nemo_switchyard.config.orchestrator.agents_sdk import (
    ModelDescriptor,
    NemoSwitchyardAgentsSdkOrchestratorStrategyConfig,
    SpecialistAgentSpec,
)
from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    MCPServerSpec,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)
from nemo_switchyard.config.orchestrator.recipes import (
    LangGraphRecipeFactory,
    OrchestratorRecipeFactory,
    OrchestratorRoles,
)

__all__ = [
    "ModelDescriptor",
    "NemoSwitchyardAgentsSdkOrchestratorStrategyConfig",
    "SpecialistAgentSpec",
    "LangGraphCheckpointerConfig",
    "LangGraphNodeConfig",
    "MCPServerSpec",
    "NemoSwitchyardLangGraphOrchestratorStrategyConfig",
    "LangGraphRecipeFactory",
    "OrchestratorRecipeFactory",
    "OrchestratorRoles",
]
