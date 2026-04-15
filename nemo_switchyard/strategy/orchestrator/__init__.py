"""Orchestrator strategy subpackage.

Re-exports the OpenAI Agents SDK implementation.  A LangGraph-based
implementation will be added alongside it.
"""

from nemo_switchyard.strategy.orchestrator.agents_sdk import (
    NemoSwitchyardAgentsSdkOrchestratorStrategy,
    OrchestratorStats,
)

__all__ = [
    "NemoSwitchyardAgentsSdkOrchestratorStrategy",
    "OrchestratorStats",
]
