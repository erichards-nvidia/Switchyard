"""Orchestrator strategy subpackage.

Re-exports the OpenAI Agents SDK implementation for backward compatibility.
A LangGraph-based implementation will be added alongside it.
"""

from nemo_switchyard.strategy.orchestrator.agents_sdk import (
    NemoSwitchyardOrchestratorStrategy,
    OrchestratorStats,
)

__all__ = [
    "NemoSwitchyardOrchestratorStrategy",
    "OrchestratorStats",
]
