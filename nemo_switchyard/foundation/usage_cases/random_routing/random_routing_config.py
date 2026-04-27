"""Configuration types for :class:`RandomRoutingLLMBackend`.

Three small value types bundled in one module (same pattern as
``latency_service_backend_config.py``):

- :class:`BackendFormat` — enum of supported wire formats.  Keeps V1's
  ``api_format="openai"|"anthropic"`` string contract but upgrades it
  to a proper enum for V2.
- :class:`RandomRoutingTier` — one tier of random routing (strong or
  weak).  Config-only: model name + backend format + connection
  params; the backend instance is built internally by
  :class:`RandomRoutingLLMBackend`.
- :class:`RandomRoutingConfig` — strong tier + weak tier + coin bias.
  The complete configuration surface for random routing.

Two separate tier instances — ``strong`` and ``weak`` — are the whole
point: they can point at different wire formats (strong on
``/v1/messages``, weak on ``/v1/chat/completions``) with independent
credentials.  The router still picks exactly one per request via a
weighted coin toss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import LLMBackendTuning


class BackendFormat(str, Enum):
    """Wire format of an LLM backend tier.

    Each value maps to exactly one :class:`LLMBackend` implementation
    that :class:`RandomRoutingLLMBackend` builds on construction:

    * :attr:`OPENAI` → :class:`OpenAILLMBackend` wrapping an
      :class:`OpenAILLMClient`.  Hits ``POST /v1/chat/completions``.
    * :attr:`ANTHROPIC` → :class:`AnthropicNativeLLMBackend` wrapping
      an :class:`AsyncAnthropic` client.  Hits ``POST /v1/messages``.

    Inherits :class:`str` so the value survives JSON / YAML
    round-trips with zero ceremony — callers can spell tiers in
    config files as ``backend_format: "openai"`` and the dataclass
    coerces on load.
    """

    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass(frozen=True)
class RandomRoutingTier:
    """One tier of random routing — which model on which backend format.

    The tier is pure configuration: model name, wire format, connection
    params, and per-tier :class:`LLMBackendTuning`.
    :class:`RandomRoutingLLMBackend` turns each tier into a concrete
    inner :class:`LLMBackend` on construction, dispatching on
    :attr:`backend_format` and forwarding :attr:`tuning` to the
    backend's constructor.

    Attributes:
        model: Model name written into ``request.body["model"]`` before
            the picked tier's backend is called.  Must be non-empty.
        backend_format: Wire format — :attr:`BackendFormat.OPENAI` for
            OpenAI-compatible Chat Completions, or
            :attr:`BackendFormat.ANTHROPIC` for Anthropic-native
            ``/v1/messages``.  Defaults to :attr:`BackendFormat.OPENAI`.
        api_key: API key for the tier's backend.  When ``None`` the
            underlying SDK resolves it from environment variables
            (``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY``).
        base_url: Base URL for the tier's backend.  Follow the OpenAI
            convention (include ``/v1``) even for Anthropic tiers —
            :class:`RandomRoutingLLMBackend` strips the trailing
            ``/v1`` for Anthropic automatically, so a single
            ``base_url`` value works for both formats.
        timeout: Request timeout in seconds.  ``None`` uses the SDK's
            default.
        tuning: Optional :class:`LLMBackendTuning` applied by the inner
            backend on every request (``max_output_tokens`` fallback +
            cross-format reasoning-effort policy).  Defaults to an
            empty tuning object (``max_output_tokens=None`` +
            ``reasoning_effort=None``) that behaves as a pure
            passthrough.
    """

    model: str
    backend_format: BackendFormat = BackendFormat.OPENAI
    api_key: str | None = None
    base_url: str | None = None
    timeout: float | None = None
    tuning: LLMBackendTuning = field(default_factory=LLMBackendTuning)

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError(
                "RandomRoutingTier.model must be a non-empty string",
            )


@dataclass(frozen=True)
class RandomRoutingConfig:
    """Configuration for :class:`RandomRoutingLLMBackend`.

    Bundles the two tiers and the coin bias that together define the
    routing behaviour.  Passed directly to
    :class:`RandomRoutingLLMBackend` and to
    :meth:`SwitchyardV2Recipes.random_routing_recipe`.

    Attributes:
        strong: Strong tier — typically the expensive / higher-quality
            model.  Picked with probability ``strong_probability``.
        weak: Weak tier — typically the cheap / fast model.  Picked
            with probability ``1 - strong_probability``.
        strong_probability: Probability in ``[0.0, 1.0]`` of routing a
            given request to :attr:`strong`.  Defaults to ``0.5``
            (even coin flip).  Migration note: V1
            ``NemoSwitchyardRouteLLMStrategyConfig.threshold`` was
            inverted (higher threshold = more weak traffic); the V2
            knob has the intuitive polarity (higher = more strong).
            To port a V1 config: ``strong_probability = 1.0 -
            v1_threshold``.
        enable_stats: When ``True`` (default), the backend records
            per-model + per-tier token usage in a
            :class:`RoutingStats` instance and exposes it over HTTP
            via ``GET /v1/routing/stats`` /
            ``POST /v1/routing/stats/reset`` (the endpoint is
            contributed automatically through the backend's
            ``get_endpoint()``).  Setting ``False`` skips all
            recording (hot path is one ``if``) and suppresses the HTTP
            endpoint — useful for micro-benchmarks that want to
            eliminate the lock contention entirely.

    Raises:
        ValueError: If :attr:`strong_probability` is outside
            ``[0.0, 1.0]``.
    """

    strong: RandomRoutingTier
    weak: RandomRoutingTier
    strong_probability: float = 0.5
    enable_stats: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.strong_probability <= 1.0:
            raise ValueError(
                "strong_probability must be in [0.0, 1.0], got "
                f"{self.strong_probability!r}"
            )
