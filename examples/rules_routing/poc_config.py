# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Example RoutingConfig for the rules-routing POC.

Two ways to use this:

* As a starting point — copy + edit the dict, build your own
  ``RoutingConfig``, plug into ``rules_routing_recipe``.
* As a smoke check — ``poc_routing_config()`` returns a valid
  ``RoutingConfig`` you can hand to the recipe directly.

The four primary models below are placeholders. Replace with whatever
your deployment ships; the scoring weights + tier boundaries are the
ClawRouter defaults and work as-is.
"""

from __future__ import annotations

from switchyard.experimental.rules_routing import (
    ModelPricing,
    RoutingConfig,
    Tier,
    TierConfig,
)


def poc_routing_config() -> RoutingConfig:
    """A minimal :class:`RoutingConfig` ready for the POC recipe.

    Tier choices:

    * ``SIMPLE`` → ``nvidia/nvidia/Nemotron-3-Nano-30B-A3B``
        — cheapest, free or near-free on NVIDIA Inference Hub.
    * ``MEDIUM`` → ``nvidia/moonshotai/kimi-k2.5``
        — strong tool use, mid pricing.
    * ``COMPLEX`` → ``anthropic/claude-opus-4.7``
        — premium baseline.
    * ``REASONING`` → ``anthropic/claude-opus-4.7``
        — same as COMPLEX in the POC; swap to a dedicated reasoner
        once one's wired in.
    """
    return RoutingConfig(
        tiers={
            Tier.SIMPLE: TierConfig(
                primary="nvidia/nvidia/Nemotron-3-Nano-30B-A3B",
                fallback=("nvidia/moonshotai/kimi-k2.5",),
            ),
            Tier.MEDIUM: TierConfig(
                primary="nvidia/moonshotai/kimi-k2.5",
                fallback=("anthropic/claude-opus-4.7",),
            ),
            Tier.COMPLEX: TierConfig(
                primary="anthropic/claude-opus-4.7",
                fallback=(),
            ),
            Tier.REASONING: TierConfig(
                primary="anthropic/claude-opus-4.7",
                fallback=(),
            ),
        },
        model_pricing={
            "nvidia/nvidia/Nemotron-3-Nano-30B-A3B": ModelPricing(
                input_price=0.0,
                output_price=0.0,
            ),
            "nvidia/moonshotai/kimi-k2.5": ModelPricing(
                input_price=0.60,
                output_price=3.00,
            ),
            "anthropic/claude-opus-4.7": ModelPricing(
                input_price=5.00,
                output_price=25.00,
            ),
        },
        baseline_model="anthropic/claude-opus-4.7",
    )


if __name__ == "__main__":
    cfg = poc_routing_config()
    print(f"RoutingConfig v{cfg.version} with {len(cfg.tiers)} tiers:")
    for tier, tier_config in cfg.tiers.items():
        print(f"  {tier.value:9s} → {tier_config.primary}")
    print(f"baseline model = {cfg.baseline_model}")
