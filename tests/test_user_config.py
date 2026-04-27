from __future__ import annotations

import stat

from nemo_switchyard.foundation.cli.config.user_config import (
    DEFAULT_INFERENCE_HUB_BASE_URL,
    LaunchConfig,
    ProviderConfig,
    UserConfig,
    UserCredentials,
    build_redacted_snapshot,
    load_user_config,
    load_user_credentials,
    resolve_provider_connectivity,
    save_user_config,
    save_user_credentials,
)


def test_user_config_round_trips_and_credentials_are_private(tmp_path):
    save_user_config(
        UserConfig(
            providers={
                "nvidia": ProviderConfig(base_url="https://example.test/v1"),
            },
            launch={
                "claude": LaunchConfig(
                    model="aws/anthropic/bedrock-claude-opus-4-7",
                    reasoning_effort="high",
                ),
                "codex": LaunchConfig(model="openai/openai/openai/gpt-5.5"),
            },
        ),
        config_dir=tmp_path,
    )
    save_user_credentials(
        UserCredentials(api_keys={"nvidia": "nvapi-secret"}),
        config_dir=tmp_path,
    )

    config = load_user_config(tmp_path)
    credentials = load_user_credentials(tmp_path)

    assert config.provider("nvidia").base_url == "https://example.test/v1"
    assert config.launch_target("claude").model == "aws/anthropic/bedrock-claude-opus-4-7"
    assert config.launch_target("claude").reasoning_effort == "high"
    assert config.launch_target("codex").model == "openai/openai/openai/gpt-5.5"
    assert credentials.api_key("nvidia") == "nvapi-secret"

    mode = stat.S_IMODE((tmp_path / "credentials.json").stat().st_mode)
    assert mode == 0o600


def test_resolve_provider_connectivity_precedence(monkeypatch, tmp_path):
    save_user_config(
        UserConfig(
            providers={"nvidia": ProviderConfig(base_url="https://user.test/v1")},
        ),
        config_dir=tmp_path,
    )
    save_user_credentials(
        UserCredentials(api_keys={"nvidia": "user-key"}),
        config_dir=tmp_path,
    )
    secrets = {
        "nvidia": {
            "api_key": "secrets-key",
            "base_url": "https://secrets.test/v1",
        },
    }

    resolved = resolve_provider_connectivity(
        cli_api_key=None,
        cli_base_url=None,
        api_key_env_vars=("NVIDIA_API_KEY",),
        base_url_env_vars=("NVIDIA_BASE_URL",),
        secrets=secrets,
        config_dir=tmp_path,
    )
    assert resolved.api_key == "user-key"
    assert resolved.base_url == "https://user.test/v1"

    monkeypatch.setenv("NVIDIA_API_KEY", "env-key")
    monkeypatch.setenv("NVIDIA_BASE_URL", "https://env.test/v1")
    resolved = resolve_provider_connectivity(
        cli_api_key="cli-key",
        cli_base_url="https://cli.test/v1",
        api_key_env_vars=("NVIDIA_API_KEY",),
        base_url_env_vars=("NVIDIA_BASE_URL",),
        secrets=secrets,
        config_dir=tmp_path,
    )
    assert resolved.api_key == "cli-key"
    assert resolved.base_url == "https://cli.test/v1"


def test_resolve_provider_connectivity_uses_default_base_url(tmp_path):
    resolved = resolve_provider_connectivity(
        cli_api_key=None,
        cli_base_url=None,
        api_key_env_vars=("NVIDIA_API_KEY",),
        base_url_env_vars=("NVIDIA_BASE_URL",),
        config_dir=tmp_path,
    )
    assert resolved.api_key is None
    assert resolved.base_url == DEFAULT_INFERENCE_HUB_BASE_URL


def test_redacted_snapshot_hides_api_key(tmp_path):
    save_user_config(
        UserConfig(
            providers={"nvidia": ProviderConfig(base_url="https://example.test/v1")},
            launch={"codex": LaunchConfig(model="openai/openai/openai/gpt-5.5")},
        ),
        config_dir=tmp_path,
    )
    save_user_credentials(
        UserCredentials(api_keys={"nvidia": "nvapi-abcdef123456"}),
        config_dir=tmp_path,
    )

    snapshot = build_redacted_snapshot(tmp_path)
    providers = snapshot["providers"]
    assert isinstance(providers, dict)
    provider = providers["nvidia"]
    assert isinstance(provider, dict)
    assert provider["api_key"] == "nvap...3456"
