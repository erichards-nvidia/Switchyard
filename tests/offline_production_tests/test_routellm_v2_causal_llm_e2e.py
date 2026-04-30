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

from nemo_switchyard.core.proxy_context import CTX_PROXY_ACTUAL_MODEL, ProxyContext
from nemo_switchyard.foundation.chat_request.openai_chat import OpenAIChatRequest
from nemo_switchyard.foundation.chat_response.openai_chat import (
    CompletionChatResponse,
)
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
from nemo_switchyard.foundation.infra.middleware_bundle import MiddlewareBundle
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
    # Defaults match the LiteLLM-gateway catalog format
    # (``<cloud>/<provider>/<model>``) at
    # ``inference-api.nvidia.com``. Override via the env vars below if
    # your key is whitelisted for different ids.
    strong_model = (
        os.environ.get("ROUTELLM_E2E_STRONG_MODEL")
        or "azure/openai/gpt-5.2"
    )
    weak_model = (
        os.environ.get("ROUTELLM_E2E_WEAK_MODEL")
        or "azure/openai/gpt-5.2-mini"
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


@pytest.fixture(scope="module", autouse=True)
async def _classifier_keeper(routellm_config: RouteLLMConfig):  # type: ignore[no-untyped-def]
    """Hold one ResourceCache reference for the entire module run.

    Without this fixture, every test that does ``startup()`` + ``shutdown()``
    drops the cache refcount back to 0 between tests, evicting the entry
    and forcing a full HF download + GPU load on every test. The
    eviction-on-zero behaviour is correct for production
    (cleanly-torn-down chains shouldn't leak GPU memory) but pessimal
    for a test module where six tests share the same classifier.

    This fixture acquires one reference at module setup, yields, then
    releases at module teardown — keeping refcount ≥ 1 across every
    individual test. Tests' own startup/shutdown cycles just bump 1→2→1
    and the loader runs exactly once for the whole file.

    ``autouse=True`` so individual tests don't need to know it exists.
    """
    keeper = RouteLLMRequestProcessor(routellm_config)
    await keeper.startup()
    try:
        logger.info(
            "Classifier loaded once for module (router=%s model=%s)",
            ROUTER_TYPE, CLASSIFIER_MODEL,
        )
        yield keeper
    finally:
        await keeper.shutdown()
        logger.info("Classifier released at module teardown")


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


# --------------------------------------------------------------------------
# Chain-driver helpers (mirror tests/offline_production_tests/v2/
# test_random_routing_llm_backend.py:_call_through_chain)
# --------------------------------------------------------------------------


async def _startup_chain(bundle: MiddlewareBundle) -> None:
    """Call ``startup()`` on every component that defines one.

    ``SwitchyardV2.call`` doesn't auto-startup — that's the host server's
    job. For tests we drive lifecycle directly so the routellm classifier
    loads before the first request.
    """
    for proc in bundle.request_pipeline.processors:
        startup = getattr(proc, "startup", None)
        if startup is not None:
            await startup()
    if bundle.backend is not None:
        startup = getattr(bundle.backend, "startup", None)
        if startup is not None:
            await startup()


async def _shutdown_chain(bundle: MiddlewareBundle) -> None:
    """Inverse of ``_startup_chain``. Idempotent on missing hooks."""
    if bundle.backend is not None:
        shutdown = getattr(bundle.backend, "shutdown", None)
        if shutdown is not None:
            await shutdown()
    for proc in bundle.request_pipeline.processors:
        shutdown = getattr(proc, "shutdown", None)
        if shutdown is not None:
            await shutdown()


async def _call_through_chain(
    bundle: MiddlewareBundle,
    request: OpenAIChatRequest,
) -> tuple[ProxyContext, Any]:
    """Run a request through the bundle's full chain, returning ctx + response."""
    ctx = ProxyContext()
    request = await bundle.request_pipeline.process(ctx, request)
    assert bundle.backend is not None, "RouteLLMFactory must produce a backend"
    response = await bundle.backend.call(ctx, request)
    response = await bundle.response_pipeline.process(ctx, response)
    return ctx, response


def _chat_request(prompt: str = "What is 2+2? Reply with just the number.") -> OpenAIChatRequest:
    return OpenAIChatRequest({
        "model": "placeholder",  # routellm rewrites this to the picked tier's model
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
    })


class TestEndToEndCompletion:
    """Full chain: build SwitchyardV2 from factory, dispatch real completion.

    Forces tier selection via threshold extremes:

    * ``threshold=0.0`` — every score >= 0.0, so every request lands on
      ``strong``.
    * ``threshold=1.0`` — score must be exactly 1.0 to pick strong; for
      causal_llm classifier the score is bounded below 1.0 in practice,
      so traffic lands on ``weak``.

    Each test makes one real Inference Hub call. Cost scales with the
    test count.
    """

    @staticmethod
    def _config_with_threshold(
        nvidia_config: dict[str, Any], threshold: float,
    ) -> RouteLLMConfig:
        strong_model = (
            os.environ.get("ROUTELLM_E2E_STRONG_MODEL") or "azure/openai/gpt-5.2"
        )
        weak_model = (
            os.environ.get("ROUTELLM_E2E_WEAK_MODEL") or "azure/openai/gpt-5.2-mini"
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
            threshold=threshold,
            router_type=ROUTER_TYPE,
            classifier_model=CLASSIFIER_MODEL,
            enable_stats=True,
        )

    async def test_force_strong_returns_completion(
        self, nvidia_config: dict[str, Any],
    ) -> None:
        cfg = self._config_with_threshold(nvidia_config, threshold=0.0)
        bundle = MiddlewareBundle.from_factory(RouteLLMFactory(), cfg)
        await _startup_chain(bundle)
        try:
            ctx, response = await _call_through_chain(bundle, _chat_request())
        finally:
            await _shutdown_chain(bundle)

        assert ctx.metadata[CTX_ROUTELLM_TIER] == "strong"
        assert ctx.metadata[CTX_PROXY_ACTUAL_MODEL] == cfg.strong.model
        assert isinstance(response, CompletionChatResponse), type(response).__name__

        choice = response.body.choices[0]
        content = choice.message.content or ""
        assert content.strip(), (
            f"Expected non-empty completion; finish_reason={choice.finish_reason!r} "
            f"usage={response.body.usage}"
        )
        logger.info(
            "[strong] model=%s content[:80]=%r",
            cfg.strong.model, content[:80],
        )

    async def test_force_weak_returns_completion(
        self, nvidia_config: dict[str, Any],
    ) -> None:
        cfg = self._config_with_threshold(nvidia_config, threshold=1.0)
        bundle = MiddlewareBundle.from_factory(RouteLLMFactory(), cfg)
        await _startup_chain(bundle)
        try:
            ctx, response = await _call_through_chain(bundle, _chat_request())
        finally:
            await _shutdown_chain(bundle)

        assert ctx.metadata[CTX_ROUTELLM_TIER] == "weak"
        assert ctx.metadata[CTX_PROXY_ACTUAL_MODEL] == cfg.weak.model
        assert isinstance(response, CompletionChatResponse), type(response).__name__

        choice = response.body.choices[0]
        content = choice.message.content or ""
        assert content.strip(), (
            f"Expected non-empty completion; finish_reason={choice.finish_reason!r} "
            f"usage={response.body.usage}"
        )
        logger.info(
            "[weak] model=%s content[:80]=%r",
            cfg.weak.model, content[:80],
        )
