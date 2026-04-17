"""Orchestrator configuration subpackage.

Re-exports the LangGraph orchestrator config and recipe factory.
Deprecated Agents SDK config types live in
:mod:`nemo_switchyard.deprecated.agents_sdk` and are available
via the top-level :mod:`nemo_switchyard` package.

Example::

    from nemo_switchyard.config.orchestrator import (
        LangGraphRecipeFactory,
        NemoSwitchyardLangGraphOrchestratorStrategyConfig,
    )
"""

from nemo_switchyard.config.orchestrator.langgraph import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    MCPServerSpec,
    NemoSwitchyardLangGraphOrchestratorStrategyConfig,
)
from nemo_switchyard.config.orchestrator.recipes import (
    LangGraphRecipeFactory,
)

__all__ = [
    "LangGraphCheckpointerConfig",
    "LangGraphNodeConfig",
    "MCPServerSpec",
    "NemoSwitchyardLangGraphOrchestratorStrategyConfig",
    "LangGraphRecipeFactory",
]
