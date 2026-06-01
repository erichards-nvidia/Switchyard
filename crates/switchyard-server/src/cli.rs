// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI entrypoint for running the Rust Axum server from typed config files.
//!
//! This module owns CLI parsing, startup logging, and the small amount of
//! socket configuration needed before serving.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use switchyard_components::{
    ConfigFormat as ComponentConfigFormat, SwitchyardConfig, SwitchyardTable,
};
use switchyard_core::Result;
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
    #[arg(long, value_enum, default_value_t = CliConfigFormat::Auto)]
    pub(crate) config_format: CliConfigFormat,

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
pub(crate) enum CliConfigFormat {
    /// Infer format from the config file extension.
    Auto,
    /// Decode config as JSON.
    Json,
    /// Decode config as TOML.
    Toml,
    /// Decode config as YAML.
    Yaml,
}

impl From<CliConfigFormat> for ComponentConfigFormat {
    /// Converts clap-facing values into the reusable config-loader format enum.
    fn from(format: CliConfigFormat) -> Self {
        match format {
            CliConfigFormat::Auto => Self::Auto,
            CliConfigFormat::Json => Self::Json,
            CliConfigFormat::Toml => Self::Toml,
            CliConfigFormat::Yaml => Self::Yaml,
        }
    }
}

/// Loads config, optionally validates it, then starts the Rust server.
pub(crate) async fn run(args: ServerArgs) -> Result<()> {
    let config = SwitchyardConfig::from_path(&args.config, args.config_format.into())?;
    let configured_profiles = config.profiles.len();
    let table = config.build()?;
    let expose_stats = table.stats_enabled();
    if args.dry_run {
        println!(
            "config OK: configured_profiles={}, routable_models={}",
            configured_profiles,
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
    let model_entries = table.model_entries();
    for (model_id, display_name) in &model_entries {
        if display_name == model_id.as_str() {
            push_line(&mut output, format!("    - {}", model_id.as_str()));
        } else {
            push_line(
                &mut output,
                format!("    - {} ({})", model_id.as_str(), display_name),
            );
        }
    }
    push_line(&mut output, "");
    push_line(&mut output, "  try:");
    push_line(&mut output, format!("    curl -s {local_url}/health"));
    push_line(&mut output, format!("    curl -s {local_url}/v1/models"));
    if let Some((model_id, _display_name)) = model_entries.first() {
        let payload = serde_json::json!({
            "model": model_id.as_str(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use switchyard_core::ModelId;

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
        assert_eq!(args.config_format, CliConfigFormat::Toml);
        assert!(args.dry_run);
        Ok(())
    }

    // YAML is accepted by the binary because config parsing is shared with components.
    #[test]
    fn parses_yaml_config_format_flag() -> TestResult {
        let args = ServerArgs::try_parse_from([
            "switchyard-server",
            "--config",
            "config.yaml",
            "--config-format",
            "yaml",
        ])?;

        assert_eq!(args.config_format, CliConfigFormat::Yaml);
        assert_eq!(
            ComponentConfigFormat::from(args.config_format),
            ComponentConfigFormat::Yaml
        );
        Ok(())
    }

    // The startup banner should give enough routes and curl examples to smoke test.
    #[test]
    fn startup_banner_lists_runtime_routes_and_models() -> TestResult {
        let config = SwitchyardConfig::from_str(
            r#"
                [targets.primary]
                expose = true
                model = "primary-model"
                format = "openai"
                base_url = "https://example.test/v1"
                api_key = "test-key"

                [profiles.primary-profile]
                type = "passthrough"
                target = "primary"
            "#,
            ComponentConfigFormat::Toml,
        )?;
        let table = config.build()?;
        let args = ServerArgs {
            config: PathBuf::from("server.toml"),
            host: IpAddr::from([0, 0, 0, 0]),
            port: 4242,
            backlog: 256,
            config_format: CliConfigFormat::Toml,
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

    // The checked-in live smoke config should stay on the profile-facing schema.
    #[test]
    fn smoke_example_uses_profile_config_and_builds_table() -> TestResult {
        let config = SwitchyardConfig::from_str_with_env_lookup(
            include_str!("../examples/smoke.toml"),
            ComponentConfigFormat::Toml,
            &|name| match name {
                "NVIDIA_API_KEY" => Ok("test-key".to_string()),
                _ => Err(env::VarError::NotPresent),
            },
        )?;

        assert_eq!(config.profiles.len(), 2);
        let table = config.build()?;
        assert_eq!(table.len(), 6);
        for model_id in [
            "random-profile",
            "direct-strong",
            "strong",
            "weak",
            "azure/openai/gpt-5.5",
            "gcp/google/gemini-3.1-flash-lite-preview",
        ] {
            assert!(table.contains(&ModelId::new(model_id.to_string())?));
        }
        Ok(())
    }

    type TestResult = std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>;
}
