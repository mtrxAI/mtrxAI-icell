use crate::models::settings::{add, find_option, fits_in_file, Kind, Settings};
use anyhow::{bail, Context, Result};
use std::net::IpAddr;
use std::time::Duration;

/// Only inference engine shipped by icell (single distribution).
pub const ENGINE: &str = "llamacpp";
/// API dialect of the engine.
pub const INFERENCE_API: &str = "openai";

#[derive(Clone, Debug)]
pub struct Config {
    pub https_bind: String,
    pub https_port: u16,
    pub tls_rotate_secs: u64,
    pub tls_cert_cn: String,
    pub cell_admin_token: String,
    /// Bearer token for inference routes (`/v1/*`, sealed). Empty = open (internal network only).
    pub inference_token: String,
    /// Random per-boot key the engine requires; never leaves the cell.
    pub engine_api_key: String,
    pub hf_token: Option<String>,
    pub llama_server_bin: String,
    pub llama_host: String,
    pub llama_port: u16,
    pub models_dir: String,
    pub models_max: u32,
    pub llama_extra_args: Vec<String>,
    pub model_max_bytes: u64,
    pub auto_load_after_pull: bool,
    /// Largest request body accepted on any route.
    pub max_body_bytes: usize,
    /// Concurrent TLS connections served.
    pub max_connections: usize,
    /// Plaintext inference routes (`/v1/*`). When false only sealed requests are served.
    pub allow_plaintext_inference: bool,
    /// Rotation interval of the sealed-E2EE key (0 = never, key lives for the process).
    pub e2ee_rotate_secs: u64,
    /// `none` | `tsm` (configfs-tsm TDX / SEV-SNP quote) | `tpm` (TPM 2.0 PCR quote),
    /// each binding the E2EE key.
    pub attestation: AttestationMode,
    /// TPM device for `CELL_ATTESTATION=tpm`.
    pub tpm_device: String,
    /// SHA-256 PCRs quoted for `CELL_ATTESTATION=tpm`.
    pub tpm_pcrs: Vec<u8>,
    /// Binary SHA-256 IMA log sent with challenge evidence (`CELL_IMA_LOG`; `off` disables).
    pub ima_log: Option<String>,
    /// True when `CELL_IMA_LOG` was set explicitly: a missing log is then an error.
    pub ima_required: bool,
    /// Development mode: allows missing admin token and non-loopback engine.
    pub dev: bool,
}

/// Per-bank SHA-256 IMA log (kernel 5.12+). Mount `/sys/kernel/security` read-only into the
/// cell to expose it.
pub const DEFAULT_IMA_LOG: &str = "/sys/kernel/security/ima/binary_runtime_measurements_sha256";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttestationMode {
    None,
    /// Confidential VM quote via configfs-tsm (TDX / SEV-SNP).
    Tsm,
    /// TPM 2.0 quote over measured-boot PCRs (host-state evidence, not memory isolation).
    Tpm,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let dev = env_truthy("INFERENCE_DEV");

        if let Ok(raw) = std::env::var("INFERENCE_BACKEND") {
            let v = raw.trim().to_ascii_lowercase();
            if !v.is_empty() && !matches!(v.as_str(), "llamacpp" | "llama.cpp" | "llama_cpp") {
                bail!(
                    "INFERENCE_BACKEND={raw} is no longer supported: icell ships a single \
                     llama.cpp engine (see README, \"Migrating from the Ollama image\")"
                );
            }
        }
        if std::env::var("LLAMA_API_KEY").is_ok_and(|v| !v.trim().is_empty()) {
            bail!(
                "LLAMA_API_KEY is no longer used: icell generates a random engine key at boot. \
                 Use CELL_INFERENCE_TOKEN to protect inference routes"
            );
        }

        let config = Self {
            https_bind: std::env::var("HTTPS_BIND").unwrap_or_else(|_| "0.0.0.0".into()),
            https_port: parse_env("HTTPS_PORT", 8443)?,
            tls_rotate_secs: parse_env("TLS_ROTATE_SECS", 3600)?,
            tls_cert_cn: std::env::var("TLS_CERT_CN")
                .unwrap_or_else(|_| "llama-inference.local".into()),
            cell_admin_token: secret_env("CELL_ADMIN_TOKEN", "CELL_ADMIN_TOKEN_FILE")?
                .unwrap_or_default(),
            inference_token: secret_env("CELL_INFERENCE_TOKEN", "CELL_INFERENCE_TOKEN_FILE")?
                .unwrap_or_default(),
            engine_api_key: random_token(),
            hf_token: secret_env("HF_TOKEN", "HF_TOKEN_FILE")?,
            llama_server_bin: std::env::var("LLAMA_SERVER_BIN")
                .unwrap_or_else(|_| "/app/llama-server".into()),
            llama_host: std::env::var("LLAMA_HOST").unwrap_or_else(|_| "127.0.0.1".into()),
            llama_port: parse_env("LLAMA_PORT", 8080)?,
            models_dir: std::env::var("MODELS_DIR").unwrap_or_else(|_| "/models".into()),
            models_max: parse_env("MODELS_MAX", 4)?,
            llama_extra_args: parse_extra_args(
                &std::env::var("LLAMA_EXTRA_ARGS").unwrap_or_default(),
            )?,
            model_max_bytes: parse_env("MODEL_MAX_BYTES", 80_u64 * 1024 * 1024 * 1024)?,
            auto_load_after_pull: parse_bool_env("AUTO_LOAD_AFTER_PULL", true),
            max_body_bytes: parse_env("MAX_BODY_BYTES", 32 * 1024 * 1024)?,
            max_connections: parse_env("MAX_CONNECTIONS", 256)?,
            allow_plaintext_inference: parse_bool_env("ALLOW_PLAINTEXT_INFERENCE", true),
            e2ee_rotate_secs: parse_env("E2EE_ROTATE_SECS", 24 * 3600)?,
            attestation: match std::env::var("CELL_ATTESTATION")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "" | "none" | "off" => AttestationMode::None,
                "tsm" | "tdx" | "sev" | "sev-snp" => AttestationMode::Tsm,
                "tpm" | "tpm2" => AttestationMode::Tpm,
                other => bail!("unsupported CELL_ATTESTATION: {other} (use none, tsm or tpm)"),
            },
            tpm_device: std::env::var("CELL_TPM_DEVICE").unwrap_or_else(|_| "/dev/tpmrm0".into()),
            tpm_pcrs: mtrxai_tpm::parse_pcr_list(
                &std::env::var("CELL_TPM_PCRS").unwrap_or_else(|_| "0,1,2,3,4,5,6,7".into()),
            )
            .map_err(|e| anyhow::anyhow!("CELL_TPM_PCRS: {e}"))?,
            ima_log: match std::env::var("CELL_IMA_LOG") {
                Ok(v) if matches!(v.trim(), "" | "off" | "none") => None,
                Ok(v) => Some(v.trim().to_string()),
                Err(_) => Some(DEFAULT_IMA_LOG.to_string()),
            },
            ima_required: std::env::var("CELL_IMA_LOG")
                .is_ok_and(|v| !matches!(v.trim(), "" | "off" | "none")),
            dev,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let host: IpAddr = self
            .llama_host
            .parse()
            .with_context(|| format!("LLAMA_HOST must be an IP address: {}", self.llama_host))?;
        if !host.is_loopback() && !self.dev {
            bail!("LLAMA_HOST must be a loopback address; the engine must never leave the cell");
        }
        if self.cell_admin_token.is_empty() && !self.dev {
            bail!(
                "CELL_ADMIN_TOKEN (or CELL_ADMIN_TOKEN_FILE) is required; \
                 set INFERENCE_DEV=1 only for local development"
            );
        }
        if !self.cell_admin_token.is_empty() && self.cell_admin_token.len() < 24 {
            bail!("CELL_ADMIN_TOKEN must be at least 24 characters");
        }
        if !self.inference_token.is_empty() && self.inference_token.len() < 24 {
            bail!("CELL_INFERENCE_TOKEN must be at least 24 characters");
        }
        if !self.inference_token.is_empty() && self.inference_token == self.cell_admin_token {
            bail!("CELL_INFERENCE_TOKEN must differ from CELL_ADMIN_TOKEN");
        }
        if self.max_connections == 0 || self.max_body_bytes == 0 {
            bail!("MAX_CONNECTIONS and MAX_BODY_BYTES must be greater than zero");
        }
        Ok(())
    }

    pub fn upstream_base(&self) -> String {
        format!("http://{}:{}", self.llama_host, self.llama_port)
    }

    pub fn health_url(&self) -> String {
        format!("{}/health", self.upstream_base())
    }

    /// HTTP client for icell → engine calls (loopback, with the per-boot engine key).
    pub fn engine_client(&self, timeout: Duration) -> Result<reqwest::Client> {
        let mut headers = reqwest::header::HeaderMap::new();
        let mut value =
            reqwest::header::HeaderValue::from_str(&format!("Bearer {}", self.engine_api_key))
                .context("engine key header")?;
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
        reqwest::Client::builder()
            .default_headers(headers)
            .timeout(timeout)
            .no_proxy()
            .build()
            .context("build engine client")
    }
}

/// Flags about the router itself, which cannot differ between models.
const ROUTER_FLAGS: &[&str] = &["--timeout"];

/// Validate `LLAMA_EXTRA_ARGS` against the options a model may have.
pub fn parse_extra_args(raw: &str) -> Result<Vec<String>> {
    let tokens: Vec<String> = raw.split_whitespace().map(str::to_string).collect();
    let mut i = 0;
    while i < tokens.len() {
        let (flag, inline_value) = split_flag(&tokens[i]);
        let Some(takes_value) = flag_takes_value(flag) else {
            bail!("LLAMA_EXTRA_ARGS: flag {flag} is not allowed in a sealed inference cell");
        };
        if takes_value && inline_value.is_none() {
            let Some(value) = tokens.get(i + 1) else {
                bail!("LLAMA_EXTRA_ARGS: flag {flag} needs a value");
            };
            if value.starts_with('-') && value.parse::<f64>().is_err() {
                bail!("LLAMA_EXTRA_ARGS: flag {flag} needs a value");
            }
            i += 1;
        } else if !takes_value && inline_value.is_some() {
            bail!("LLAMA_EXTRA_ARGS: flag {flag} takes no value");
        }
        i += 1;
    }
    Ok(tokens)
}

fn split_flag(token: &str) -> (&str, Option<&str>) {
    match token.split_once('=') {
        Some((f, v)) if f.starts_with('-') => (f, Some(v)),
        _ => (token, None),
    }
}

/// `None` when the flag is not allowed.
fn flag_takes_value(flag: &str) -> Option<bool> {
    if ROUTER_FLAGS.contains(&flag) {
        return Some(true);
    }
    let name = flag.strip_prefix("--").or_else(|| flag.strip_prefix('-'))?;
    let (option, _) = find_option(name)?;
    Some(!matches!(option.kind, Kind::Bool | Kind::Flag))
}

/// Split validated `LLAMA_EXTRA_ARGS` into settings for every model, which each model can
/// override, and arguments that only the command line can hold. llama-server lets its command
/// line win over the preset file, so nothing that a model may change can stay there.
pub fn split_extra_args(tokens: &[String]) -> (Settings, Vec<String>) {
    let (mut settings, mut rest) = (Settings::new(), Vec::new());
    let mut i = 0;
    while i < tokens.len() {
        let start = i;
        let (flag, inline) = split_flag(&tokens[i]);
        let takes_value = flag_takes_value(flag).unwrap_or(false);
        let value = match inline {
            Some(v) => v,
            None if takes_value => {
                i += 1;
                tokens.get(i).map(String::as_str).unwrap_or("")
            }
            None => "true",
        };
        i += 1;
        match find_option(flag.trim_start_matches('-')) {
            Some((option, off)) if fits_in_file(value) => {
                let value = if off { "false" } else { value };
                add(&mut settings, option.key.to_string(), value.to_string());
            }
            _ => rest.extend_from_slice(&tokens[start..i.min(tokens.len())]),
        }
    }
    (settings, rest)
}

pub fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn random_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("OS randomness");
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Read a secret from `NAME`, or from the file named by `NAME_FILE` (Docker secrets).
fn secret_env(key: &str, file_key: &str) -> Result<Option<String>> {
    if let Some(path) = non_empty_env(file_key) {
        let raw =
            std::fs::read_to_string(&path).with_context(|| format!("read {file_key} ({path})"))?;
        let value = raw.trim().to_string();
        return Ok((!value.is_empty()).then_some(value));
    }
    Ok(non_empty_env(key))
}

fn parse_env<T>(key: &str, default: T) -> Result<T>
where
    T: std::str::FromStr,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    match std::env::var(key) {
        Ok(raw) if !raw.is_empty() => raw
            .parse()
            .with_context(|| format!("invalid value for {key}")),
        _ => Ok(default),
    }
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn parse_bool_env(key: &str, default: bool) -> bool {
    match std::env::var(key) {
        Ok(raw) if raw.eq_ignore_ascii_case("true") || raw == "1" => true,
        Ok(raw) if raw.eq_ignore_ascii_case("false") || raw == "0" => false,
        Ok(_) => default,
        Err(_) => default,
    }
}

#[cfg(test)]
pub(crate) fn test_config() -> Config {
    Config {
        https_bind: "127.0.0.1".into(),
        https_port: 8443,
        tls_rotate_secs: 3600,
        tls_cert_cn: "test".into(),
        cell_admin_token: "admin-token-admin-token-admin".into(),
        inference_token: String::new(),
        engine_api_key: "engine-key".into(),
        hf_token: None,
        llama_server_bin: String::new(),
        llama_host: "127.0.0.1".into(),
        llama_port: 8080,
        models_dir: "/models".into(),
        models_max: 4,
        llama_extra_args: Vec::new(),
        model_max_bytes: 0,
        auto_load_after_pull: true,
        max_body_bytes: 1024 * 1024,
        max_connections: 16,
        allow_plaintext_inference: true,
        e2ee_rotate_secs: 0,
        attestation: AttestationMode::None,
        tpm_device: "/dev/tpmrm0".into(),
        tpm_pcrs: vec![0, 7],
        ima_log: None,
        ima_required: false,
        dev: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_args_allow_performance_flags() {
        let args = parse_extra_args("--n-gpu-layers 99 -c 8192 --flash-attn=on --mlock").unwrap();
        assert_eq!(args.len(), 6);
    }

    #[test]
    fn extra_args_reject_flags_that_leak_conversations() {
        for bad in [
            "--slots",
            "--slot-save-path /models/x",
            "--log-prompts-dir /models",
            "--log-file /models/log",
            "-v",
            "--verbose",
            "--tools all",
            "--connect",
            "--host 0.0.0.0",
            "--api-key x",
            "--media-path /",
            "--metrics",
            "--props",
            "--webui",
        ] {
            assert!(parse_extra_args(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn extra_args_reject_missing_value_and_smuggling() {
        assert!(parse_extra_args("-c").is_err());
        assert!(parse_extra_args("-c --slots").is_err());
        assert!(parse_extra_args("-c -v").is_err());
        assert!(parse_extra_args("-ngl -1").is_ok());
        assert!(parse_extra_args("--mlock=1").is_err());
    }

    #[test]
    fn extra_args_become_defaults_that_a_model_can_override() {
        let tokens =
            parse_extra_args("-ngl 99 --no-jinja --timeout 900 -fa=on --device a#b --mlock")
                .unwrap();
        let (settings, rest) = split_extra_args(&tokens);
        let settings: Vec<_> = settings.iter().map(|(k, v)| format!("{k}={v}")).collect();
        assert_eq!(
            settings,
            [
                "flash-attn=on",
                "jinja=false",
                "mlock=true",
                "n-gpu-layers=99"
            ]
        );
        assert_eq!(rest, ["--timeout", "900", "--device", "a#b"]);
    }

    #[test]
    fn validate_requires_loopback_engine_and_admin_token() {
        let mut cfg = test_config();
        assert!(cfg.validate().is_ok());
        cfg.llama_host = "0.0.0.0".into();
        assert!(cfg.validate().is_err());
        cfg.llama_host = "127.0.0.1".into();
        cfg.cell_admin_token.clear();
        assert!(cfg.validate().is_err());
        cfg.dev = true;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_rejects_short_or_shared_tokens() {
        let mut cfg = test_config();
        cfg.cell_admin_token = "short".into();
        assert!(cfg.validate().is_err());
        let mut cfg = test_config();
        cfg.inference_token = cfg.cell_admin_token.clone();
        assert!(cfg.validate().is_err());
    }
}
