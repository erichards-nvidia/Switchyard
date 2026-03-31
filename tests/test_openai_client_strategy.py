"""Unit tests for NemoSwitchyardOpenAIClientStrategy."""

from nemo_switchyard.config.nemo_switchyard_openai_client_strategy_config import (
    NemoSwitchyardOpenAIClientStrategyConfig,
)
from nemo_switchyard.strategy.nemo_switchyard_openai_client_strategy import (
    NemoSwitchyardOpenAIClientStrategy,
)


class TestDefaultMaxTokens:
    """Tests for default_max_tokens config option."""

    def _make_strategy(self, default_max_tokens: int | None = None) -> NemoSwitchyardOpenAIClientStrategy:
        config = NemoSwitchyardOpenAIClientStrategyConfig(
            api_key="test-key",
            base_url="http://localhost:9999/v1",
            default_max_tokens=default_max_tokens,
        )
        return NemoSwitchyardOpenAIClientStrategy(config)

    def test_default_max_tokens_applied_when_missing(self):
        strategy = self._make_strategy(default_max_tokens=50000)
        request = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
        prepared = strategy._prepare_request(request)
        assert prepared["max_tokens"] == 50000

    def test_default_max_tokens_not_applied_when_present(self):
        strategy = self._make_strategy(default_max_tokens=50000)
        request = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1024}
        prepared = strategy._prepare_request(request)
        assert prepared["max_tokens"] == 1024

    def test_no_default_max_tokens_leaves_request_unchanged(self):
        strategy = self._make_strategy(default_max_tokens=None)
        request = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
        prepared = strategy._prepare_request(request)
        assert "max_tokens" not in prepared
