from nemo_switchyard.foundation.cli.config.user_config import LaunchRouteConfig
from nemo_switchyard.foundation.cli.routing.route_builder import (
    LaunchTierConnectivity,
    build_random_routing_config,
)
from nemo_switchyard.foundation.infra.backends.llm_backend_tuning import ReasoningEffort
from nemo_switchyard.foundation.usage_cases.random_routing import BackendFormat


def _connectivity() -> LaunchTierConnectivity:
    return LaunchTierConnectivity(
        api_key="sk-test",
        base_url="https://inference-api.nvidia.com/v1",
    )


def test_random_launch_routes_use_auto_backend_format_for_both_tiers() -> None:
    route = LaunchRouteConfig(
        type="random",
        model="strong-model",
        weak_model="weak-model",
        reasoning_effort="low",
    )

    config = build_random_routing_config(
        route,
        primary=_connectivity(),
        weak=_connectivity(),
        timeout=None,
    )

    assert config.strong.backend_format is BackendFormat.AUTO
    assert config.strong.tuning.reasoning_effort is ReasoningEffort.LOW
    assert config.weak.backend_format is BackendFormat.AUTO
