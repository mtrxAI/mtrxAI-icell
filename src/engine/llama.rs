use crate::config::Config;
use anyhow::{bail, Context, Result};
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use tracing::info;
#[cfg(unix)]
use tracing::warn;

/// Environment variables the engine may inherit (GPU runtime and dynamic linking only).
const PASSTHROUGH_ENV: &[&str] = &[
    "PATH",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
    "TZ",
];
const PASSTHROUGH_ENV_PREFIXES: &[&str] = &["NVIDIA_", "GGML_VK_", "GGML_SYCL_"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlamaMode {
    Router,
    Model { path: String },
}

pub struct LlamaEngine {
    child: Option<Child>,
    config: Config,
    mode: LlamaMode,
}

impl LlamaEngine {
    pub fn new(config: Config) -> Self {
        Self {
            child: None,
            config,
            mode: LlamaMode::Router,
        }
    }

    pub async fn start(&mut self) -> Result<()> {
        self.start_mode(self.mode.clone()).await
    }

    pub async fn restart_mode(&mut self, mode: LlamaMode) -> Result<()> {
        self.stop();
        self.mode = mode.clone();
        self.start_mode(mode).await
    }

    pub fn mode(&self) -> LlamaMode {
        self.mode.clone()
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            info!("stopping llama-server");
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    async fn start_mode(&mut self, mode: LlamaMode) -> Result<()> {
        if let Err(err) = std::fs::create_dir_all(&self.config.models_dir) {
            tracing::warn!(
                error = %err,
                dir = %self.config.models_dir,
                "could not create models dir; using existing mount"
            );
        }

        let mut cmd = Command::new(&self.config.llama_server_bin);
        cmd.arg("--host")
            .arg(&self.config.llama_host)
            .arg("--port")
            .arg(self.config.llama_port.to_string())
            // Never expose or persist conversation state from inside the cell.
            .arg("--no-webui")
            .arg("--no-slots");

        match &mode {
            LlamaMode::Router => {
                cmd.arg("--models-dir")
                    .arg(&self.config.models_dir)
                    .arg("--models-autoload")
                    .arg("--models-max")
                    .arg(self.config.models_max.to_string());
            }
            LlamaMode::Model { path } => {
                cmd.arg("--model").arg(path);
                // Vision models: attach the paired projector so chat requests accept images.
                if let Some(mmproj) =
                    crate::models::mmproj::find_for_model(std::path::Path::new(path))
                {
                    info!(mmproj = %mmproj.display(), "enabling image input");
                    cmd.arg("--mmproj").arg(mmproj);
                }
            }
        }

        for arg in &self.config.llama_extra_args {
            cmd.arg(arg);
        }

        // Start from an empty environment: llama-server reads LLAMA_ARG_* variables, so an
        // inherited LLAMA_ARG_ENDPOINT_SLOTS / LLAMA_ARG_SLOT_SAVE_PATH / LLAMA_ARG_TOOLS
        // set on the container would silently bypass the flag allowlist above.
        cmd.env_clear();
        for key in PASSTHROUGH_ENV {
            if let Ok(value) = std::env::var(key) {
                cmd.env(key, value);
            }
        }
        for (key, value) in std::env::vars() {
            if PASSTHROUGH_ENV_PREFIXES
                .iter()
                .any(|prefix| key.starts_with(prefix))
            {
                cmd.env(key, value);
            }
        }
        // Key the engine with a per-boot secret (env, not argv: argv is world-readable in /proc).
        cmd.env("LLAMA_API_KEY", &self.config.engine_api_key);
        cmd.env("HOME", "/tmp");
        cmd.env("HF_HOME", "/tmp/huggingface");
        cmd.env("XDG_CACHE_HOME", "/tmp/.cache");

        cmd.stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        crate::privilege::harden_child(&mut cmd);

        info!(
            bin = %self.config.llama_server_bin,
            host = %self.config.llama_host,
            port = self.config.llama_port,
            models_dir = %self.config.models_dir,
            mode = ?mode,
            "starting llama-server"
        );

        let child = cmd.spawn().context("spawn llama-server")?;
        self.child = Some(child);

        self.wait_for_health().await?;
        Ok(())
    }

    async fn wait_for_health(&mut self) -> Result<()> {
        let url = self.config.health_url();
        let client = self.config.engine_client(Duration::from_secs(5))?;

        for attempt in 1..=120 {
            if self
                .child
                .as_mut()
                .and_then(|child| child.try_wait().ok())
                .flatten()
                .is_some()
            {
                bail!("llama-server exited during startup");
            }

            match client.get(&url).send().await {
                Ok(resp) if resp.status().is_success() => {
                    info!(url = %url, "llama-server is healthy");
                    return Ok(());
                }
                Ok(resp) => {
                    tracing::debug!(status = %resp.status(), attempt, "waiting for llama-server health");
                }
                Err(err) => {
                    tracing::debug!(error = %err, attempt, "waiting for llama-server health");
                }
            }

            tokio::time::sleep(Duration::from_secs(1)).await;
        }

        bail!("llama-server health check timed out");
    }
}

impl Drop for LlamaEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(unix)]
pub fn spawn_child_reaper() {
    tokio::spawn(async {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigchld = match signal(SignalKind::child()) {
            Ok(sig) => sig,
            Err(err) => {
                warn!(error = %err, "failed to register SIGCHLD handler");
                return;
            }
        };
        loop {
            sigchld.recv().await;
            loop {
                let mut status = 0;
                let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
                if pid <= 0 {
                    break;
                }
                warn!(pid, status, "reaped child process");
            }
        }
    });
}

#[cfg(not(unix))]
pub fn spawn_child_reaper() {}
