"""User-level configuration for the V2 launcher UX.

This module owns the persistent, cross-repo defaults used by
``nemo-switchyard configure`` and the one-command launchers.  It is
intentionally independent of argparse so tests and future non-CLI entry
points can reuse the same read/write and resolution behavior.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

DEFAULT_PROVIDER = "nvidia"
DEFAULT_INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"
CONFIG_DIR_ENV_VAR = "NEMO_SWITCHYARD_CONFIG_DIR"
CONFIG_FILENAME = "config.json"
CREDENTIALS_FILENAME = "credentials.json"

LaunchTarget = Literal["claude", "codex"]


class UserConfigError(RuntimeError):
    """Raised when a persisted user config file is malformed."""


@dataclass(frozen=True)
class ProviderConfig:
    """Non-secret provider defaults."""

    base_url: str | None = None


@dataclass(frozen=True)
class LaunchConfig:
    """Per-launcher defaults."""

    model: str | None = None
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class UserConfig:
    """Non-secret Switchyard defaults stored under the user config dir."""

    default_provider: str = DEFAULT_PROVIDER
    providers: dict[str, ProviderConfig] | None = None
    launch: dict[LaunchTarget, LaunchConfig] | None = None

    def provider(self, name: str | None = None) -> ProviderConfig:
        providers = self.providers or {}
        return providers.get(name or self.default_provider, ProviderConfig())

    def launch_target(self, target: LaunchTarget) -> LaunchConfig:
        launch = self.launch or {}
        return launch.get(target, LaunchConfig())


@dataclass(frozen=True)
class UserCredentials:
    """Secret provider credentials stored separately from config."""

    api_keys: dict[str, str] | None = None

    def api_key(self, provider: str) -> str | None:
        return (self.api_keys or {}).get(provider)


@dataclass(frozen=True)
class ProviderConnectivity:
    """Resolved provider connectivity after applying precedence rules."""

    provider: str
    api_key: str | None
    base_url: str


def get_user_config_dir() -> Path:
    """Return the directory where Switchyard user config is stored."""

    override = os.environ.get(CONFIG_DIR_ENV_VAR)
    if override:
        return Path(override).expanduser()

    xdg_config_home = os.environ.get("XDG_CONFIG_HOME")
    if xdg_config_home:
        return Path(xdg_config_home).expanduser() / "nemo-switchyard"

    return Path.home() / ".config" / "nemo-switchyard"


def get_config_path(config_dir: Path | None = None) -> Path:
    return (config_dir or get_user_config_dir()) / CONFIG_FILENAME


def get_credentials_path(config_dir: Path | None = None) -> Path:
    return (config_dir or get_user_config_dir()) / CREDENTIALS_FILENAME


def _read_json_object(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        with path.open() as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise UserConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise UserConfigError(f"{path} must contain a JSON object")
    return cast(dict[str, object], raw)


def _mapping_value(data: Mapping[str, object], key: str) -> dict[str, object]:
    value = data.get(key)
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return {}


def _str_value(data: Mapping[str, object], key: str) -> str | None:
    value = data.get(key)
    return value if isinstance(value, str) and value else None


def load_user_config(config_dir: Path | None = None) -> UserConfig:
    """Load non-secret user config, returning defaults when absent."""

    data = _read_json_object(get_config_path(config_dir))
    providers_data = _mapping_value(data, "providers")
    providers: dict[str, ProviderConfig] = {}
    for name, raw_provider in providers_data.items():
        if not isinstance(raw_provider, dict):
            continue
        provider_data = cast(dict[str, object], raw_provider)
        providers[name] = ProviderConfig(base_url=_str_value(provider_data, "base_url"))

    launch_data = _mapping_value(data, "launch")
    launch: dict[LaunchTarget, LaunchConfig] = {}
    for target in ("claude", "codex"):
        raw_launch = launch_data.get(target)
        if not isinstance(raw_launch, dict):
            continue
        target_data = cast(dict[str, object], raw_launch)
        launch[target] = LaunchConfig(
            model=_str_value(target_data, "model"),
            reasoning_effort=_str_value(target_data, "reasoning_effort"),
        )

    default_provider = _str_value(data, "default_provider") or DEFAULT_PROVIDER
    return UserConfig(
        default_provider=default_provider,
        providers=providers,
        launch=launch,
    )


def load_user_credentials(config_dir: Path | None = None) -> UserCredentials:
    """Load secret user credentials, returning empty credentials when absent."""

    data = _read_json_object(get_credentials_path(config_dir))
    providers_data = _mapping_value(data, "providers")
    api_keys: dict[str, str] = {}
    for name, raw_provider in providers_data.items():
        if not isinstance(raw_provider, dict):
            continue
        provider_data = cast(dict[str, object], raw_provider)
        api_key = _str_value(provider_data, "api_key")
        if api_key:
            api_keys[name] = api_key
    return UserCredentials(api_keys=api_keys)


def _config_to_json(config: UserConfig) -> dict[str, object]:
    providers: dict[str, object] = {}
    for name, provider in (config.providers or {}).items():
        body: dict[str, object] = {}
        if provider.base_url:
            body["base_url"] = provider.base_url
        providers[name] = body

    launch: dict[str, object] = {}
    for target, target_config in (config.launch or {}).items():
        body = {}
        if target_config.model:
            body["model"] = target_config.model
        if target_config.reasoning_effort:
            body["reasoning_effort"] = target_config.reasoning_effort
        launch[target] = body

    return {
        "default_provider": config.default_provider,
        "providers": providers,
        "launch": launch,
    }


def _credentials_to_json(credentials: UserCredentials) -> dict[str, object]:
    providers: dict[str, object] = {}
    for name, api_key in (credentials.api_keys or {}).items():
        providers[name] = {"api_key": api_key}
    return {"providers": providers}


def _write_json(path: Path, data: dict[str, object], *, private: bool) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with tmp_path.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    if private:
        os.chmod(tmp_path, 0o600)
    tmp_path.replace(path)
    if private:
        os.chmod(path, 0o600)


def save_user_config(config: UserConfig, config_dir: Path | None = None) -> None:
    """Persist non-secret user config."""

    _write_json(get_config_path(config_dir), _config_to_json(config), private=False)


def save_user_credentials(
    credentials: UserCredentials, config_dir: Path | None = None,
) -> None:
    """Persist secret user credentials with owner-only permissions."""

    _write_json(
        get_credentials_path(config_dir),
        _credentials_to_json(credentials),
        private=True,
    )


def reset_user_config(config_dir: Path | None = None) -> list[Path]:
    """Delete persisted user config and credentials, returning removed paths."""

    removed: list[Path] = []
    for path in (get_config_path(config_dir), get_credentials_path(config_dir)):
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


def redact_secret(secret: str | None) -> str | None:
    """Return a display-safe representation of *secret*."""

    if not secret:
        return None
    if len(secret) <= 8:
        return "***"
    return f"{secret[:4]}...{secret[-4:]}"


def build_redacted_snapshot(config_dir: Path | None = None) -> dict[str, object]:
    """Return config and credentials with secret values redacted."""

    config = load_user_config(config_dir)
    credentials = load_user_credentials(config_dir)
    providers: dict[str, object] = {}
    provider_names = set((config.providers or {}).keys()) | set((credentials.api_keys or {}).keys())
    for provider in sorted(provider_names):
        provider_config = config.provider(provider)
        body: dict[str, object] = {}
        if provider_config.base_url:
            body["base_url"] = provider_config.base_url
        redacted = redact_secret(credentials.api_key(provider))
        if redacted:
            body["api_key"] = redacted
        providers[provider] = body

    launch: dict[str, object] = {}
    for target, target_config in sorted((config.launch or {}).items()):
        body = {}
        if target_config.model:
            body["model"] = target_config.model
        if target_config.reasoning_effort:
            body["reasoning_effort"] = target_config.reasoning_effort
        launch[target] = body

    return {
        "config_path": str(get_config_path(config_dir)),
        "credentials_path": str(get_credentials_path(config_dir)),
        "default_provider": config.default_provider,
        "providers": providers,
        "launch": launch,
    }


def get_configured_launch_model(
    target: LaunchTarget, config_dir: Path | None = None,
) -> str | None:
    """Return the configured default model for a launcher, if any."""

    return load_user_config(config_dir).launch_target(target).model


def _first_env_value(env_vars: tuple[str, ...]) -> str | None:
    for env_var in env_vars:
        value = os.environ.get(env_var)
        if value:
            return value
    return None


def _secrets_provider_values(
    secrets: Mapping[str, Mapping[str, object]] | None,
    *,
    secrets_section_priority: tuple[str, ...],
) -> tuple[str | None, str | None]:
    if not secrets:
        return None, None

    api_key: str | None = None
    base_url: str | None = None
    for section_name in secrets_section_priority:
        section = secrets.get(section_name, {})
        if api_key is None:
            api_key = _str_value(section, "api_key")
        if base_url is None:
            base_url = _str_value(section, "base_url")

    if api_key is None:
        first_provider = next(iter(secrets.values()), {})
        api_key = _str_value(first_provider, "api_key")
        if base_url is None:
            base_url = _str_value(first_provider, "base_url")

    return api_key, base_url


def resolve_provider_connectivity(
    *,
    cli_api_key: str | None,
    cli_base_url: str | None,
    api_key_env_vars: tuple[str, ...],
    base_url_env_vars: tuple[str, ...],
    secrets: Mapping[str, Mapping[str, object]] | None = None,
    secrets_section_priority: tuple[str, ...] = (DEFAULT_PROVIDER,),
    default_provider: str | None = None,
    default_base_url: str = DEFAULT_INFERENCE_HUB_BASE_URL,
    config_dir: Path | None = None,
) -> ProviderConnectivity:
    """Resolve provider connectivity using the launcher precedence rules.

    Precedence:
        CLI flag > environment variable > user config/credentials >
        repo-local secrets.json > built-in base-url default.
    """

    user_config = load_user_config(config_dir)
    provider = default_provider or user_config.default_provider or DEFAULT_PROVIDER
    user_provider = user_config.provider(provider)
    user_credentials = load_user_credentials(config_dir)
    secrets_api_key, secrets_base_url = _secrets_provider_values(
        secrets,
        secrets_section_priority=secrets_section_priority,
    )

    api_key = (
        cli_api_key
        or _first_env_value(api_key_env_vars)
        or user_credentials.api_key(provider)
        or secrets_api_key
    )
    base_url = (
        cli_base_url
        or _first_env_value(base_url_env_vars)
        or user_provider.base_url
        or secrets_base_url
        or default_base_url
    )

    return ProviderConnectivity(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
    )
