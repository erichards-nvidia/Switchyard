// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI entrypoint for running the Rust Axum server from typed config files.
//!
//! This module owns config loading, environment interpolation, startup logging,
//! and the small amount of socket configuration needed before serving.

use std::env;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};
use switchyard_components::{SwitchyardConfig, SwitchyardTable};
use switchyard_core::{Result, SwitchyardError};
use switchyard_server::{serve_addr_with_backlog, ServerState, DEFAULT_LISTEN_BACKLOG};

const DEFAULT_HOST: IpAddr = IpAddr::V4(Ipv4Addr::UNSPECIFIED);
const DEFAULT_PORT: u16 = 4000;

/// Command-line arguments accepted by the Rust server binary.
#[derive(Debug, Parser)]
#[command(
    name = "switchyard-server",
    about = "Run the Rust Switchyard Axum server from a typed config file",
    version
)]
pub(crate) struct ServerArgs {
    /// Path to the typed Switchyard config file.
    #[arg(short, long, env = "SWITCHYARD_CONFIG", value_name = "PATH")]
    pub(crate) config: PathBuf,

    /// Host address to bind.
    #[arg(long, default_value_t = DEFAULT_HOST)]
    pub(crate) host: IpAddr,

    /// Port to bind.
    #[arg(short, long, default_value_t = DEFAULT_PORT)]
    pub(crate) port: u16,

    /// TCP listen backlog passed to the socket before Axum accepts traffic.
    #[arg(long, default_value_t = DEFAULT_LISTEN_BACKLOG)]
    pub(crate) backlog: u32,

    /// Explicit config format, or `auto` to infer it from the file extension.
    #[arg(long, value_enum, default_value_t = ConfigFormat::Auto)]
    pub(crate) config_format: ConfigFormat,

    /// Validate and build the config without starting the HTTP listener.
    #[arg(long)]
    pub(crate) dry_run: bool,
}

impl ServerArgs {
    /// Parses command-line arguments using clap.
    pub(crate) fn parse_args() -> Self {
        Self::parse()
    }

    /// Converts host and port flags into the socket address Axum will bind.
    fn addr(&self) -> SocketAddr {
        SocketAddr::new(self.host, self.port)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum ConfigFormat {
    /// Infer format from the config file extension.
    Auto,
    /// Decode config as JSON.
    Json,
    /// Decode config as TOML.
    Toml,
}

/// Loads config, optionally validates it, then starts the Rust server.
pub(crate) async fn run(args: ServerArgs) -> Result<()> {
    let config = load_switchyard_config(&args.config, args.config_format)?;
    let configured_routes = config.routes.len();
    let table = config.build()?;
    let expose_stats = table.stats_enabled();
    if args.dry_run {
        println!(
            "config OK: configured_routes={}, routable_models={}",
            configured_routes,
            table.len()
        );
        return Ok(());
    }

    eprintln!("{}", startup_banner(&args, &table, expose_stats));
    let state = ServerState::from_table(table);
    serve_addr_with_backlog(args.addr(), args.backlog, state).await
}

/// Renders the startup instructions printed once the config has built cleanly.
fn startup_banner(args: &ServerArgs, table: &SwitchyardTable, expose_stats: bool) -> String {
    let addr = args.addr();
    let listen_url = url_for_addr(addr);
    let local_url = local_url_for_addr(addr);
    let mut output = String::new();

    push_line(&mut output, "Switchyard Rust server");
    push_line(&mut output, format!("  config: {}", args.config.display()));
    push_line(&mut output, format!("  listening: {listen_url}"));
    if local_url != listen_url {
        push_line(&mut output, format!("  local: {local_url}"));
    }
    push_line(&mut output, "");
    push_line(&mut output, "  endpoints:");
    push_line(&mut output, "    GET  /health");
    push_line(&mut output, "    GET  /v1/models");
    push_line(&mut output, "    POST /v1/chat/completions");
    push_line(&mut output, "    POST /v1/messages");
    push_line(&mut output, "    POST /v1/responses");
    if expose_stats {
        push_line(&mut output, "    GET  /v1/routing/stats");
        push_line(&mut output, "    POST /v1/routing/stats/reset");
    } else {
        push_line(
            &mut output,
            "    stats endpoints disabled; add stats components to expose them",
        );
    }
    push_line(&mut output, "");
    push_line(&mut output, "  available models:");
    let served_models = table.served_models();
    for entry in &served_models {
        if entry.display_name == entry.id.as_str() {
            push_line(&mut output, format!("    - {}", entry.id.as_str()));
        } else {
            push_line(
                &mut output,
                format!("    - {} ({})", entry.id.as_str(), entry.display_name),
            );
        }
    }
    push_line(&mut output, "");
    push_line(&mut output, "  try:");
    push_line(&mut output, format!("    curl -s {local_url}/health"));
    push_line(&mut output, format!("    curl -s {local_url}/v1/models"));
    if let Some(entry) = served_models.first() {
        let payload = serde_json::json!({
            "model": entry.id.as_str(),
            "messages": [{"role": "user", "content": "Say ok"}],
            "max_tokens": 8,
        });
        push_line(
            &mut output,
            format!(
                "    curl -s {local_url}/v1/chat/completions -H 'content-type: application/json' -d '{}'",
                payload
            ),
        );
    }
    push_line(&mut output, "");
    push_line(&mut output, "  stop: Ctrl-C");

    output
}

/// Appends one line to the startup banner.
fn push_line(output: &mut String, line: impl AsRef<str>) {
    output.push_str(line.as_ref());
    output.push('\n');
}

/// Formats a listening socket as a browser-friendly URL.
fn url_for_addr(addr: SocketAddr) -> String {
    format!("http://{}:{}", host_for_url(addr.ip()), addr.port())
}

/// Rewrites wildcard binds to localhost for copy-paste client commands.
fn local_url_for_addr(addr: SocketAddr) -> String {
    let host = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => "127.0.0.1".to_string(),
        IpAddr::V6(ip) if ip.is_unspecified() => "[::1]".to_string(),
        ip => host_for_url(ip),
    };
    format!("http://{host}:{}", addr.port())
}

/// Formats IPv4 and IPv6 addresses correctly for URLs.
fn host_for_url(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(ip) => ip.to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
    }
}

/// Reads and decodes the requested config file.
fn load_switchyard_config(path: &Path, format: ConfigFormat) -> Result<SwitchyardConfig> {
    let raw = fs::read_to_string(path).map_err(|error| {
        SwitchyardError::InvalidConfig(format!(
            "failed to read config file {}: {error}",
            path.display()
        ))
    })?;
    parse_switchyard_config(&raw, resolve_config_format(path, format)?)
}

/// Resolves `auto` config format from the file extension.
fn resolve_config_format(path: &Path, format: ConfigFormat) -> Result<ConfigFormat> {
    if format != ConfigFormat::Auto {
        return Ok(format);
    }

    match path.extension().and_then(|extension| extension.to_str()) {
        Some("json") => Ok(ConfigFormat::Json),
        Some("toml") => Ok(ConfigFormat::Toml),
        Some(extension) => Err(SwitchyardError::InvalidConfig(format!(
            "cannot infer config format from extension {extension:?}; pass --config-format"
        ))),
        None => Err(SwitchyardError::InvalidConfig(
            "cannot infer config format without a file extension; pass --config-format".to_string(),
        )),
    }
}

/// Parses config using the real process environment for interpolation.
fn parse_switchyard_config(raw: &str, format: ConfigFormat) -> Result<SwitchyardConfig> {
    let env_lookup = |name: &str| env::var(name);
    parse_switchyard_config_with_env(raw, format, &env_lookup)
}

/// Parses config with an injectable environment lookup for deterministic tests.
fn parse_switchyard_config_with_env(
    raw: &str,
    format: ConfigFormat,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<SwitchyardConfig> {
    match format {
        ConfigFormat::Json => parse_json_config(raw, env_lookup),
        ConfigFormat::Toml => parse_toml_config(raw, env_lookup),
        ConfigFormat::Auto => Err(SwitchyardError::InvalidConfig(
            "config format must be resolved before parsing".to_string(),
        )),
    }
}

/// Parses JSON config after applying recursive environment interpolation.
fn parse_json_config(
    raw: &str,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<SwitchyardConfig> {
    let mut value = serde_json::from_str::<serde_json::Value>(raw).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to parse JSON config: {error}"))
    })?;
    interpolate_json_env(&mut value, env_lookup)?;
    serde_json::from_value(value).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to decode JSON config: {error}"))
    })
}

/// Parses TOML config after applying recursive environment interpolation.
fn parse_toml_config(
    raw: &str,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<SwitchyardConfig> {
    let mut value = toml::from_str::<toml::Value>(raw).map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to parse TOML config: {error}"))
    })?;
    interpolate_toml_env(&mut value, env_lookup)?;
    value.try_into().map_err(|error| {
        SwitchyardError::InvalidConfig(format!("failed to decode TOML config: {error}"))
    })
}

/// Recursively replaces `${VAR}` placeholders in JSON string values.
fn interpolate_json_env(
    value: &mut serde_json::Value,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<()> {
    match value {
        serde_json::Value::String(text) => interpolate_env_string_in_place(text, env_lookup),
        serde_json::Value::Array(values) => values
            .iter_mut()
            .try_for_each(|value| interpolate_json_env(value, env_lookup)),
        serde_json::Value::Object(values) => values
            .values_mut()
            .try_for_each(|value| interpolate_json_env(value, env_lookup)),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            Ok(())
        }
    }
}

/// Recursively replaces `${VAR}` placeholders in TOML string values.
fn interpolate_toml_env(
    value: &mut toml::Value,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<()> {
    match value {
        toml::Value::String(text) => interpolate_env_string_in_place(text, env_lookup),
        toml::Value::Array(values) => values
            .iter_mut()
            .try_for_each(|value| interpolate_toml_env(value, env_lookup)),
        toml::Value::Table(values) => values
            .iter_mut()
            .try_for_each(|(_, value)| interpolate_toml_env(value, env_lookup)),
        toml::Value::Integer(_)
        | toml::Value::Float(_)
        | toml::Value::Boolean(_)
        | toml::Value::Datetime(_) => Ok(()),
    }
}

/// Replaces placeholders inside one mutable string value.
fn interpolate_env_string_in_place(
    text: &mut String,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<()> {
    *text = interpolate_env_string(text, env_lookup)?;
    Ok(())
}

/// Expands every `${VAR}` placeholder in one string.
fn interpolate_env_string(
    input: &str,
    env_lookup: &dyn Fn(&str) -> std::result::Result<String, env::VarError>,
) -> Result<String> {
    let mut output = String::new();
    let mut remaining = input;

    while let Some(start) = remaining.find("${") {
        output.push_str(&remaining[..start]);
        let after_start = &remaining[start + 2..];
        let Some(end) = after_start.find('}') else {
            return Err(SwitchyardError::InvalidConfig(format!(
                "unterminated environment placeholder in {input:?}"
            )));
        };
        let name = &after_start[..end];
        validate_env_name(name)?;
        // Keep interpolation string-only so TOML/JSON types remain owned by
        // serde and config structs rather than by ad hoc string parsing.
        let value = env_lookup(name).map_err(|error| {
            SwitchyardError::InvalidConfig(format!(
                "failed to resolve environment placeholder ${{{name}}}: {error}"
            ))
        })?;
        if value.trim().is_empty() {
            return Err(SwitchyardError::InvalidConfig(format!(
                "environment variable {name} is empty"
            )));
        }
        output.push_str(&value);
        remaining = &after_start[end + 1..];
    }

    output.push_str(remaining);
    Ok(output)
}

/// Restricts placeholder names to shell-style environment identifiers.
fn validate_env_name(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(SwitchyardError::InvalidConfig(
            "environment placeholder name must not be empty".to_string(),
        ));
    };
    if !(first == '_' || first.is_ascii_alphabetic()) {
        return Err(SwitchyardError::InvalidConfig(format!(
            "invalid environment placeholder name {name:?}"
        )));
    }
    if chars.any(|ch| !(ch == '_' || ch.is_ascii_alphanumeric())) {
        return Err(SwitchyardError::InvalidConfig(format!(
            "invalid environment placeholder name {name:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verifies clap wiring for every server flag we expose.
    #[test]
    fn parses_cli_flags() -> TestResult {
        let args = ServerArgs::try_parse_from([
            "switchyard-server",
            "--config",
            "config.toml",
            "--host",
            "127.0.0.1",
            "--port",
            "4100",
            "--backlog",
            "256",
            "--config-format",
            "toml",
            "--dry-run",
        ])?;

        assert_eq!(args.config, PathBuf::from("config.toml"));
        assert_eq!(args.host, IpAddr::from([127, 0, 0, 1]));
        assert_eq!(args.port, 4100);
        assert_eq!(args.backlog, 256);
        assert_eq!(args.config_format, ConfigFormat::Toml);
        assert!(args.dry_run);
        Ok(())
    }

    // Keeps auto-detection strict so unsupported formats fail with guidance.
    #[test]
    fn rejects_unknown_config_extension_in_auto_mode() -> TestResult {
        let error = match resolve_config_format(Path::new("switchyard.yaml"), ConfigFormat::Auto) {
            Ok(_) => {
                return Err(SwitchyardError::Other(
                    "yaml extension should be rejected until yaml parsing is supported".to_string(),
                )
                .into());
            }
            Err(error) => error,
        };

        assert!(error.to_string().contains("pass --config-format"));
        Ok(())
    }

    // Covers the smallest valid TOML config that builds a route table.
    #[test]
    fn parses_toml_switchyard_config() -> TestResult {
        let config = parse_switchyard_config(
            r#"
                [route.primary-profile]
                backend = "primary-backend"

                [target.primary]
                model = "primary-model"
                format = "openai"
                base_url = "https://example.test/v1"
                api_key = "test-key"
                timeout_secs = 5.0

                [backends.primary-backend]
                type = "openai_native"
                target = "primary"
            "#,
            ConfigFormat::Toml,
        )?;

        assert_eq!(config.routes.len(), 1);
        assert!(config
            .components
            .targets
            .contains_key(&switchyard_core::LlmTargetId::from_static("primary")));
        assert!(!config.build()?.stats_enabled());
        Ok(())
    }

    // Ensures endpoint-level env placeholders are resolved before serde decode.
    #[test]
    fn interpolates_environment_placeholders_before_decoding_config() -> TestResult {
        let config = parse_switchyard_config_with_test_env(
            r#"
                [endpoint.shared]
                base_url = "https://example.test/v1"
                api_key = "${SWITCHYARD_TEST_ENDPOINT_API_KEY}"
                timeout_secs = 5.0

                [route.primary-profile]
                backend = "primary-backend"

                [target.primary]
                model = "primary-model"
                format = "openai"
                endpoint = "shared"

                [backends.primary-backend]
                type = "openai_native"
                target = "primary"
            "#,
            ConfigFormat::Toml,
            &[("SWITCHYARD_TEST_ENDPOINT_API_KEY", "resolved-key")],
        )?;

        let endpoint = config
            .components
            .endpoints
            .get(&switchyard_core::EndpointId::from_static("shared"))
            .ok_or_else(|| SwitchyardError::Other("shared endpoint missing".to_string()))?;
        assert_eq!(endpoint.api_key.as_deref(), Some("resolved-key"));
        assert_eq!(
            endpoint.base_url.as_deref(),
            Some("https://example.test/v1")
        );
        Ok(())
    }

    // Ensures nested JSON strings are interpolated wherever users can place data.
    #[test]
    fn interpolates_json_environment_placeholders_recursively() -> TestResult {
        let config = parse_switchyard_config_with_test_env(
            r#"
            {
              "route": {
                "primary-profile": {
                  "backend": "primary-backend"
                }
              },
              "target": {
                "primary": {
                  "model": "primary-model",
                  "format": "openai",
                  "base_url": "https://${SWITCHYARD_TEST_JSON_HOST}/v1",
                  "api_key": "${SWITCHYARD_TEST_JSON_SECRET}",
                  "extra_headers": {
                    "x-test-secret": "Bearer ${SWITCHYARD_TEST_JSON_SECRET}"
                  },
                  "extra_body": {
                    "metadata": [
                      "${SWITCHYARD_TEST_JSON_SECRET}",
                      {"nested": "value-${SWITCHYARD_TEST_JSON_SECRET}"}
                    ]
                  }
                }
              },
              "backends": {
                "primary-backend": {
                  "type": "openai_native",
                  "target": "primary"
                }
              }
            }
            "#,
            ConfigFormat::Json,
            &[
                ("SWITCHYARD_TEST_JSON_HOST", "example.test"),
                ("SWITCHYARD_TEST_JSON_SECRET", "resolved-json"),
            ],
        )?;

        let target = config
            .components
            .targets
            .get(&switchyard_core::LlmTargetId::from_static("primary"))
            .ok_or_else(|| SwitchyardError::Other("primary target missing".to_string()))?;
        assert_eq!(target.base_url.as_deref(), Some("https://example.test/v1"));
        assert_eq!(target.api_key.as_deref(), Some("resolved-json"));
        assert_eq!(
            target
                .extra_headers
                .get("x-test-secret")
                .map(String::as_str),
            Some("Bearer resolved-json")
        );

        let extra_body = target
            .extra_body
            .as_ref()
            .ok_or_else(|| SwitchyardError::Other("extra body missing".to_string()))?;
        assert_eq!(
            extra_body
                .pointer("/metadata/0")
                .and_then(serde_json::Value::as_str),
            Some("resolved-json")
        );
        assert_eq!(
            extra_body
                .pointer("/metadata/1/nested")
                .and_then(serde_json::Value::as_str),
            Some("value-resolved-json")
        );
        Ok(())
    }

    // Missing placeholders should fail at config load instead of reaching runtime.
    #[test]
    fn rejects_missing_environment_placeholders() -> TestResult {
        let error = match parse_switchyard_config_with_test_env(
            r#"
                [route.primary-profile]
                backend = "primary-backend"

                [target.primary]
                model = "primary-model"
                format = "openai"
                api_key = "${SWITCHYARD_TEST_MISSING_API_KEY}"

                [backends.primary-backend]
                type = "openai_native"
                target = "primary"
            "#,
            ConfigFormat::Toml,
            &[],
        ) {
            Ok(_) => {
                return Err(SwitchyardError::Other(
                    "missing environment placeholder should fail".to_string(),
                )
                .into());
            }
            Err(error) => error,
        };

        assert!(error
            .to_string()
            .contains("SWITCHYARD_TEST_MISSING_API_KEY"));
        Ok(())
    }

    // Placeholder names must stay compatible with shell environment names.
    #[test]
    fn rejects_invalid_json_environment_placeholder_names() -> TestResult {
        let error = match parse_switchyard_config(
            r#"
            {
              "route": {
                "primary-profile": {
                  "backend": "${1INVALID}"
                }
              }
            }
            "#,
            ConfigFormat::Json,
        ) {
            Ok(_) => {
                return Err(SwitchyardError::Other(
                    "invalid environment placeholder name should fail".to_string(),
                )
                .into());
            }
            Err(error) => error,
        };

        assert!(error
            .to_string()
            .contains("invalid environment placeholder name"));
        Ok(())
    }

    // Unterminated placeholders should produce a precise config error.
    #[test]
    fn rejects_unterminated_json_environment_placeholders() -> TestResult {
        let error = match parse_switchyard_config(
            r#"
            {
              "route": {
                "primary-profile": {
                  "backend": "${SWITCHYARD_TEST_UNTERMINATED"
                }
              }
            }
            "#,
            ConfigFormat::Json,
        ) {
            Ok(_) => {
                return Err(SwitchyardError::Other(
                    "unterminated environment placeholder should fail".to_string(),
                )
                .into());
            }
            Err(error) => error,
        };

        assert!(error
            .to_string()
            .contains("unterminated environment placeholder"));
        Ok(())
    }

    // Stats routes become public only when the config includes stats components.
    #[test]
    fn detects_configured_stats_components() -> TestResult {
        let config = parse_switchyard_config(
            r#"
                [route.primary-profile]
                backend = "primary-backend"
                request_pipeline = ["stats_in"]
                response_pipeline = ["stats_out"]

                [target.primary]
                model = "primary-model"
                format = "openai"
                base_url = "https://example.test/v1"
                api_key = "test-key"

                [request_processors.stats_in]
                type = "stats"

                [response_processors.stats_out]
                type = "stats"

                [backends.primary-backend]
                type = "openai_native"
                target = "primary"
            "#,
            ConfigFormat::Toml,
        )?;

        assert!(config.build()?.stats_enabled());
        Ok(())
    }

    // The startup banner should give enough routes and curl examples to smoke test.
    #[test]
    fn startup_banner_lists_runtime_routes_and_models() -> TestResult {
        let config = parse_switchyard_config(
            r#"
                [route.primary-profile]
                backend = "primary-stats"
                request_pipeline = ["stats_in"]
                response_pipeline = ["stats_out"]

                [target.primary]
                expose = true
                model = "primary-model"
                format = "openai"
                base_url = "https://example.test/v1"
                api_key = "test-key"

                [request_processors.stats_in]
                type = "stats"

                [response_processors.stats_out]
                type = "stats"

                [backends.primary-backend]
                type = "openai_native"
                target = "primary"

                [backends.primary-stats]
                type = "stats"
                inner = "primary-backend"
            "#,
            ConfigFormat::Toml,
        )?;
        let table = config.build()?;
        let args = ServerArgs {
            config: PathBuf::from("server.toml"),
            host: IpAddr::from([0, 0, 0, 0]),
            port: 4242,
            backlog: 256,
            config_format: ConfigFormat::Toml,
            dry_run: false,
        };

        let banner = startup_banner(&args, &table, true);

        assert!(banner.contains("Switchyard Rust server"));
        assert!(banner.contains("config: server.toml"));
        assert!(banner.contains("listening: http://0.0.0.0:4242"));
        assert!(banner.contains("local: http://127.0.0.1:4242"));
        assert!(banner.contains("GET  /health"));
        assert!(banner.contains("POST /v1/chat/completions"));
        assert!(banner.contains("GET  /v1/routing/stats"));
        assert!(banner.contains("available models:"));
        assert!(banner.contains("- primary (primary-model)"));
        assert!(banner.contains("- primary-model (primary)"));
        assert!(banner.contains("- primary-profile"));
        assert!(banner.contains("\"model\":\"primary\""));
        assert!(banner.contains("stop: Ctrl-C"));
        Ok(())
    }

    // Test-only parser path that avoids process-global environment mutation.
    fn parse_switchyard_config_with_test_env(
        raw: &str,
        format: ConfigFormat,
        variables: &[(&str, &str)],
    ) -> Result<SwitchyardConfig> {
        let env_lookup = |name: &str| {
            variables
                .iter()
                .find_map(|(key, value)| (*key == name).then(|| (*value).to_string()))
                .ok_or(std::env::VarError::NotPresent)
        };
        parse_switchyard_config_with_env(raw, format, &env_lookup)
    }

    type TestResult = std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>;
}
