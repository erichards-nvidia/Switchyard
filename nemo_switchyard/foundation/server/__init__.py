"""HTTP serving primitives shared by V1 and V2 switchyards.

Exposes:

* ``server_util`` — CLI helpers used by both
  :mod:`nemo_switchyard.server.run_server` (V1) and
  :mod:`nemo_switchyard.foundation.cli.switchyard_v2_cli` (V2).
* ``switchyard_v2_app`` — FastAPI app factory for a ``SwitchyardV2`` chain.

``NemoSwitchyardServer`` / ``NemoSwitchyardServerConfig`` / the
``ServableSwitchyard`` Protocol still live in ``nemo_switchyard.server``
today; they're scheduled to relocate here, but that migration is left
for a follow-up so this change stays focused.
"""

from nemo_switchyard.foundation.server.server_util import (
    DEFAULT_SECRETS_FILE,
    REPO_ROOT,
    add_common_args,
    add_rl_logging_args,
    add_transport_args,
    build_and_serve,
    ensure_openai_api_key_env,
    load_secrets,
    resolve_config_with_secrets,
    resolve_credentials_from_env,
)

__all__ = [
    "DEFAULT_SECRETS_FILE",
    "REPO_ROOT",
    "add_common_args",
    "add_rl_logging_args",
    "add_transport_args",
    "build_and_serve",
    "ensure_openai_api_key_env",
    "load_secrets",
    "resolve_config_with_secrets",
    "resolve_credentials_from_env",
]
