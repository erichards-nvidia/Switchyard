"""End-to-end test for the V2 RouteLLM stack with a real GPU classifier.

Loads ``routellm/causal_llm_mmlu_augmented`` via the ``routellm[serve]``
package's ``causal_llm`` router, wires it into a full ``SwitchyardV2``
chain backed by NVIDIA Inference Hub for both tiers, and exercises
routing decisions against real prompts.

Required env vars (set externally — never commit):

* ``NVIDIA_API_KEY`` — NVIDIA Inference Hub key for the strong/weak
  backends. Also bound to ``OPENAI_API_KEY`` for the routellm
  Controller's internal OpenAI-compatible client init.
* ``HF_TOKEN`` — HuggingFace access token for downloading the
  classifier weights.

Optional:

* ``NVIDIA_BASE_URL`` — defaults to ``https://inference-api.nvidia.com/v1``.
* ``ROUTELLM_E2E_STRONG_MODEL`` / ``ROUTELLM_E2E_WEAK_MODEL`` — override
  the default strong/weak model ids on Inference Hub.

Run:

    HF_TOKEN=hf_... NVIDIA_API_KEY=nvapi-... \\
      OPENAI_API_KEY=$NVIDIA_API_KEY \\
      uv run pytest tests/offline_production_tests/test_routellm_v2_causal_llm_e2e.py -v -s

Skipped when ``routellm`` isn't installed (the ``[gpu]`` extra) or when
``NVIDIA_API_KEY`` isn't set.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import pytest

from nemo_switchyard.core.proxy_context import ProxyContext
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.infra.backends.backend_tier import (
    BackendFormat,
    BackendTier,
)
from nemo_switchyard.foundation.infra.backends.routellm_llm_backend import (
    CTX_ROUTELLM_TIER,
)
from nemo_switchyard.foundation.infra.factories.routellm import (
    RouteLLMConfig,
    RouteLLMFactory,
)
from nemo_switchyard.foundation.infra.processors.routellm_request_processor import (
    RouteLLMRequestProcessor,
)
from tests.offline_production_tests.conftest import get_nvidia_config

logger = logging.getLogger(__name__)


# ``routellm.controller`` (transitively, via ``routers/similarity_weighted/
# utils.py``) instantiates an OpenAI client at import time, which requires
# OPENAI_API_KEY to be set in the environment. Bind it to NVIDIA_API_KEY if
# present, otherwise to a sentinel — the actual classifier scoring runs
# locally and the Inference Hub calls in this test use the explicit api_key
# on each BackendTier, not this env var.
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("NVIDIA_API_KEY", "dummy-for-import"))

# Skip the whole module when routellm isn't installed. ``importorskip``
# raises ``pytest.skip`` at module load if the import fails — the rest
# of the module never executes.
pytest.importorskip("routellm.controller", reason="routellm[gpu] not installed")

# Per-condition skipif so the reason on the test report is precise.
pytestmark = [
    pytest.mark.skipif(
        not (os.environ.get("NVIDIA_API_KEY") or get_nvidia_config().get("api_key")),
        reason="NVIDIA_API_KEY not set (required for live-LLM tests)",
    ),
    pytest.mark.skipif(
        not os.environ.get("HF_TOKEN"),
        reason="HF_TOKEN not set (required to download classifier weights)",
    ),
]


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

CLASSIFIER_MODEL = "routellm/causal_llm_mmlu_augmented"
ROUTER_TYPE = "causal_llm"


@pytest.fixture(scope="module")
def nvidia_config() -> dict[str, Any]:
    cfg = get_nvidia_config()
    if not cfg.get("api_key"):
        pytest.skip("NVIDIA_API_KEY not set")
    # routellm Controller pre-builds OpenAI-compatible clients for the
    # strong/weak models during init; it reads OPENAI_API_KEY when the
    # explicit kwarg is absent. Bind it to NVIDIA's key so the
    # Controller doesn't fail at construction in CI environments that
    # only expose NVIDIA_API_KEY.
    os.environ.setdefault("OPENAI_API_KEY", cfg["api_key"])
    return cfg


@pytest.fixture(scope="module")
def routellm_config(nvidia_config: dict[str, Any]) -> RouteLLMConfig:
    strong_model = (
        os.environ.get("ROUTELLM_E2E_STRONG_MODEL")
        or "openai/openai/gpt-5.2"
    )
    weak_model = (
        os.environ.get("ROUTELLM_E2E_WEAK_MODEL")
        or "openai/gpt-5.2-mini"
    )
    return RouteLLMConfig(
        strong=BackendTier(
            model=strong_model,
            api_key=nvidia_config["api_key"],
            base_url=nvidia_config["base_url"],
            backend_format=BackendFormat.OPENAI,
        ),
        weak=BackendTier(
            model=weak_model,
            api_key=nvidia_config["api_key"],
            base_url=nvidia_config["base_url"],
            backend_format=BackendFormat.OPENAI,
        ),
        threshold=0.5,
        router_type=ROUTER_TYPE,
        classifier_model=CLASSIFIER_MODEL,
        enable_stats=True,
    )


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


class TestClassifierLoadAndScore:
    """Verify the GPU classifier loads and scores prompts deterministically."""

    async def test_loads_causal_llm_classifier_and_scores(
        self, routellm_config: RouteLLMConfig,
    ) -> None:
        """Single startup → score → shutdown cycle, no LLM call."""
        proc = RouteLLMRequestProcessor(routellm_config)
        await proc.startup()
        try:
            assert proc._classifier is not None
            assert hasattr(proc._classifier, "calculate_strong_win_rate")

            # Score two prompts of very different complexity. The exact
            # numeric scores are model-dependent but must be in [0, 1].
            simple_score = float(
                proc._classifier.calculate_strong_win_rate("hi"),
            )
            complex_score = float(
                proc._classifier.calculate_strong_win_rate(
                    "Prove that the harmonic series diverges using the "
                    "Cauchy condensation test, and explain how the result "
                    "generalises to p-series.",
                ),
            )
            logger.info(
                "causal_llm scores: simple=%.4f complex=%.4f",
                simple_score, complex_score,
            )
            assert 0.0 <= simple_score <= 1.0
            assert 0.0 <= complex_score <= 1.0
        finally:
            await proc.shutdown()


class TestRoutingDecision:
    """Exercise the processor end-to-end and verify tier metadata is stamped."""

    async def test_processor_stamps_tier_for_user_prompt(
        self, routellm_config: RouteLLMConfig,
    ) -> None:
        proc = RouteLLMRequestProcessor(routellm_config)
        await proc.startup()
        try:
            ctx = ProxyContext()
            req = OpenAIChatRequest({
                "model": "placeholder",
                "messages": [
                    {"role": "user", "content": "what is 2+2?"},
                ],
            })
            await proc.process(ctx, req)
            tier = ctx.metadata.get(CTX_ROUTELLM_TIER)
            assert tier in ("strong", "weak"), tier
            logger.info("Routed simple arithmetic to %s", tier)
        finally:
            await proc.shutdown()

    async def test_two_processors_share_classifier_via_resource_cache(
        self, routellm_config: RouteLLMConfig,
    ) -> None:
        """Two processors with the same router_type+classifier_model load once."""
        a = RouteLLMRequestProcessor(routellm_config)
        b = RouteLLMRequestProcessor(routellm_config)
        await a.startup()
        await b.startup()
        try:
            assert a._classifier is not None
            assert a._classifier is b._classifier
        finally:
            await a.shutdown()
            await b.shutdown()


class TestFactoryWiring:
    """Confirm the factory builds a coherent chain end-to-end."""

    async def test_factory_build_starts_classifier(
        self, routellm_config: RouteLLMConfig,
    ) -> None:
        factory = RouteLLMFactory()
        request_pipeline = factory.build_request_pipeline(routellm_config)
        # The first processor in the request pipeline is our routellm
        # processor; validate that its lifecycle hook actually loads
        # the GPU classifier.
        proc = request_pipeline.processors[0]
        assert isinstance(proc, RouteLLMRequestProcessor)
        await proc.startup()
        try:
            assert proc._classifier is not None
        finally:
            await proc.shutdown()
