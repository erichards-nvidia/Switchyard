"""Orchestrator strategy subpackage.

Re-exports the OpenAI Agents SDK implementation.  A LangGraph-based
implementation will be added alongside it.

Backward-compatible alias:
    ``NemoSwitchyardOrchestratorStrategy`` → ``NemoSwitchyardAgentsSdkOrchestratorStrategy``
"""

from nemo_switchyard.strategy.orchestrator.agents_sdk import (
    NemoSwitchyardAgentsSdkOrchestratorStrategy,
    OrchestratorStats,
)

NemoSwitchyardOrchestratorStrategy = NemoSwitchyardAgentsSdkOrchestratorStrategy

__all__ = [
    "NemoSwitchyardAgentsSdkOrchestratorStrategy",
    "NemoSwitchyardOrchestratorStrategy",
    "OrchestratorStats",
]
