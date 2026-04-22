"""LangGraph orchestrator — V2 usage case.

Multi-LLM orchestration over a LangGraph state machine.  The graph
exposes four topologies (``executor``, ``evaluator``, ``plan_execute``,
``reflexion``) and supports ``interrupt()`` / ``Command(resume=...)``
for client-tool passthrough at any graph depth — solving the nested
``Runner.run()`` limitation of the (deprecated) OpenAI Agents SDK
orchestrator.

Rather than a monolithic ``NemoSwitchyardStrategy``, this usage case is
implemented as a custom :class:`LLMBackend` that owns:

- the LangGraph graph (compiled lazily from
  :class:`LangGraphOrchestratorBackendConfig`),
- a checkpointer for graph state persistence between HTTP round trips
  (needed for ``interrupt()`` / resume),
- an MCP client lazily connected on the first request (internal tools),
- per-model token / request stats contributed to ``/v1/routing/stats``
  via :meth:`LangGraphOrchestratorLLMBackend.get_endpoint`.

The backend fits into the standard V2 chain::

    [RequestProcessor*] → LangGraphOrchestratorLLMBackend → [ResponseProcessor*] → ResponseTranslator

Request-format translation (Anthropic / Responses API → OpenAI Chat) is
delegated to :class:`ChatRequestTranslationEngine`, so the backend
transparently accepts any inbound format supported by V2.

See ``docs/Orchestrator_langgraph.md`` for the broader design rationale.
"""

from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.backend import (
    LangGraphOrchestratorLLMBackend,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.config import (
    LangGraphCheckpointerConfig,
    LangGraphNodeConfig,
    LangGraphOrchestratorBackendConfig,
    MCPServerSpec,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.recipes import (
    LangGraphRecipeFactory,
    build_switchyard,
)
from nemo_switchyard.internal_usage_cases.langgraph_orchestrator.stats import (
    LangGraphOrchestratorStats,
)

__all__ = [
    "LangGraphCheckpointerConfig",
    "LangGraphNodeConfig",
    "LangGraphOrchestratorBackendConfig",
    "LangGraphOrchestratorLLMBackend",
    "LangGraphOrchestratorStats",
    "LangGraphRecipeFactory",
    "MCPServerSpec",
    "build_switchyard",
]
