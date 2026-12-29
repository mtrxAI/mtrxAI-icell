use crate::config::Config;
use anyhow::{bail, Context, Result};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{error, info, warn};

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
    /// Started and not stopped on purpose: a missing process is then a crash.
    wanted: bool,
}

impl LlamaEngine {
    pub fn new(config: Config) -> Self {
        Self {
            child: None,
            config,
            mode: LlamaMode::Router,
            wanted: false,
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

    /// The engine should be running and its process is gone.
    pub fn crashed(&mut self) -> bool {
        self.wanted && !self.child_alive()
    }

    fn child_alive(&mut self) -> bool {
        let alive = match self.child.as_mut().map(Child::try_wait) {
            Some(Ok(None)) => true,
            // An error means that the reaper collected the exit status first.
            Some(Ok(Some(_)) | Err(_)) | None => false,
        };
        if !alive {
            // Its pid may belong to another process by now: never signal it.
            self.child = None;
        }
        alive
    }

    pub fn stop(&mut self) {
        self.wanted = false;
        if !self.child_alive() {
            return;
        }
        if let Some(mut child) = self.child.take() {
            info!("stopping llama-server");
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    async fn start_mode(&mut self, mode: LlamaMode) -> Result<()> {
        self.wanted = true;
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

        if let Some(mib) = default_cache_ram_mib(&self.config.llama_extra_args, memory_limit_mib())
        {
            cmd.arg("--cache-ram").arg(mib.to_string());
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
            if !self.child_alive() {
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

/// llama-server keeps earlier prompts in up to 8 GiB of RAM by default. That is more than a
/// container on a desktop often has (Docker Desktop gives its VM half of the PC's memory), and
/// the kernel then kills the engine in the middle of a request. Use a quarter at most.
fn default_cache_ram_mib(extra_args: &[String], memory_mib: Option<u64>) -> Option<u64> {
    const ENGINE_DEFAULT_MIB: u64 = 8192;
    let set_by_operator = extra_args.iter().any(|arg| {
        let flag = arg.split('=').next().unwrap_or(arg);
        matches!(flag, "-cram" | "--cache-ram")
    });
    if set_by_operator {
        return None;
    }
    memory_mib
        .map(|mib| mib / 4)
        .filter(|mib| *mib < ENGINE_DEFAULT_MIB)
}

/// Memory this container can use: the smaller of the machine's and the cgroup's limit.
fn memory_limit_mib() -> Option<u64> {
    let total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|raw| parse_mem_total_mib(&raw));
    let cgroup = [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ]
    .iter()
    .find_map(|path| std::fs::read_to_string(path).ok())
    .and_then(|raw| raw.trim().parse::<u64>().ok())
    .map(|bytes| bytes / (1024 * 1024));
    total.into_iter().chain(cgroup).min()
}

fn parse_mem_total_mib(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024)
}

const CRASH_CHECK_INTERVAL: Duration = Duration::from_millis(500);
const MAX_RESTART_DELAY: Duration = Duration::from_secs(30);
/// After this many failed restarts of a dedicated model, go back to router mode so that the
/// cell can serve its other models.
const MODEL_RESTART_ATTEMPTS: u32 = 3;

/// Restart llama-server when it dies (out of memory, GPU error, ...). Without this the cell
/// stays up and refuses every request until somebody loads a model by hand.
pub fn spawn_supervisor(engine: Arc<Mutex<LlamaEngine>>) {
    tokio::spawn(async move {
        let mut failures = 0u32;
        loop {
            tokio::time::sleep(CRASH_CHECK_INTERVAL).await;
            // Held while restarting: a model load asked for meanwhile waits for its turn.
            let mut engine = engine.lock().await;
            if !engine.crashed() {
                continue;
            }
            let mut mode = engine.mode();
            if failures >= MODEL_RESTART_ATTEMPTS && mode != LlamaMode::Router {
                warn!(mode = ?mode, "model keeps failing; going back to router mode");
                mode = LlamaMode::Router;
            }
            warn!(
                mode = ?mode,
                "llama-server stopped unexpectedly (often out of memory); restarting it"
            );
            match engine.restart_mode(mode).await {
                Ok(()) => failures = 0,
                Err(err) => {
                    failures += 1;
                    error!(error = %format!("{err:#}"), failures, "llama-server restart failed");
                    drop(engine);
                    tokio::time::sleep(restart_delay(failures)).await;
                }
            }
        }
    });
}

fn restart_delay(failures: u32) -> Duration {
    Duration::from_secs(1 << failures.min(5)).min(MAX_RESTART_DELAY)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_cache_fits_small_machines_and_operator_wins() {
        assert_eq!(default_cache_ram_mib(&[], Some(8000)), Some(2000));
        assert_eq!(default_cache_ram_mib(&[], Some(64 * 1024)), None);
        assert_eq!(default_cache_ram_mib(&[], None), None);
        for args in ["--cache-ram 512", "-cram 0", "--cache-ram=512"] {
            let args: Vec<String> = args.split(' ').map(str::to_string).collect();
            assert_eq!(default_cache_ram_mib(&args, Some(8000)), None);
        }
        assert_eq!(
            parse_mem_total_mib("MemTotal:       16473088 kB\nMemFree: 1 kB\n"),
            Some(16087)
        );
    }

    #[test]
    fn restart_delay_grows_and_is_bounded() {
        assert_eq!(restart_delay(1), Duration::from_secs(2));
        assert_eq!(restart_delay(3), Duration::from_secs(8));
        assert_eq!(restart_delay(50), MAX_RESTART_DELAY);
    }

    /// A stand-in for llama-server: writes its pid, then answers `/health` on the given port.
    #[cfg(unix)]
    fn fake_engine(dir: &std::path::Path) -> Config {
        use std::os::unix::fs::PermissionsExt;
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let bin = dir.join("llama-server");
        std::fs::write(
            &bin,
            format!(
                "#!/bin/sh\necho $$ >> {}/pids\nexec python3 -c '\nimport http.server as h\n\
                 class H(h.BaseHTTPRequestHandler):\n def do_GET(s):\n  s.send_response(200); s.end_headers()\n\
                 h.HTTPServer((\"127.0.0.1\", {port}), H).serve_forever()'\n",
                dir.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut config = crate::config::test_config();
        config.llama_server_bin = bin.display().to_string();
        config.llama_port = port;
        config.models_dir = dir.display().to_string();
        config
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn killed_engine_is_restarted_but_a_stopped_one_is_not() {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let dir = std::env::temp_dir().join(format!("icell-engine-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pids = || -> Vec<i32> {
            std::fs::read_to_string(dir.join("pids"))
                .unwrap_or_default()
                .lines()
                .filter_map(|l| l.parse().ok())
                .collect()
        };
        let engine = Arc::new(Mutex::new(LlamaEngine::new(fake_engine(&dir))));
        engine.lock().await.start().await.unwrap();
        spawn_supervisor(Arc::clone(&engine));

        unsafe { libc::kill(pids()[0], libc::SIGKILL) };
        for _ in 0..100 {
            if pids().len() == 2 && !engine.lock().await.crashed() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(pids().len(), 2, "restarted once");

        engine.lock().await.stop();
        tokio::time::sleep(CRASH_CHECK_INTERVAL * 3).await;
        assert_eq!(pids().len(), 2, "a deliberate stop is respected");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
