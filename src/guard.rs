//! Runtime self-defence. Root on the host can always defeat checks that run on the same
//! machine; the point is to make the obvious ways in (attaching a debugger, `docker exec`
//! into the cell, preloading a library) destroy the secret instead of revealing it.
//!
//! On detection the cell wipes its sealed-E2EE keys and exits. The engine dies with it
//! (PDEATHSIG / PID-namespace teardown), so no plaintext path survives. A restarted cell has a
//! new key, and consumers that pin TEE/TPM evidence notice any change in host state.

use crate::sealed::SealedKeys;
use anyhow::{bail, Result};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tracing::{error, info, warn};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardMode {
    /// Wipe keys and exit on intrusion (default).
    Enforce,
    /// Only log (development).
    Log,
    Off,
}

impl GuardMode {
    pub fn from_env() -> Result<Self> {
        match std::env::var("CELL_GUARD")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "enforce" | "on" => Ok(Self::Enforce),
            "log" => Ok(Self::Log),
            "off" => Ok(Self::Off),
            other => bail!("unsupported CELL_GUARD: {other} (use enforce, log or off)"),
        }
    }
}

const CHECK_INTERVAL: Duration = Duration::from_millis(500);
/// Variables that inject code into the cell or the engine at load time.
const INJECTION_ENV: &[&str] = &["LD_PRELOAD", "LD_AUDIT", "LD_DEBUG", "MALLOC_CHECK_"];

/// Checks that must pass before any key exists.
pub fn preflight(mode: GuardMode) -> Result<()> {
    if mode == GuardMode::Off {
        return Ok(());
    }
    for key in INJECTION_ENV {
        if std::env::var_os(key).is_some() {
            bail!("{key} is set: refusing to start a sealed cell with injected code");
        }
    }
    #[cfg(target_os = "linux")]
    if let Some(tracer) = tracer_pid("self") {
        if tracer != 0 {
            bail!("icell is being traced (TracerPid {tracer}): refusing to start");
        }
    }
    Ok(())
}

/// Start the watchdog. Runs until intrusion (enforce: wipe + exit) or forever.
pub fn spawn(mode: GuardMode, keys: Arc<SealedKeys>) {
    if mode == GuardMode::Off {
        warn!("CELL_GUARD=off: runtime intrusion detection disabled");
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let own_pid_ns = std::process::id() == 1;
        info!(
            ?mode,
            foreign_process_check = own_pid_ns,
            "intrusion guard active"
        );
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(CHECK_INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut reported = HashSet::new();
            loop {
                interval.tick().await;
                let findings = tokio::task::spawn_blocking(move || scan(own_pid_ns))
                    .await
                    .unwrap_or_default();
                for finding in findings {
                    if mode == GuardMode::Enforce {
                        error!(%finding, "intrusion detected: wiping sealed keys and stopping the cell");
                        keys.wipe();
                        std::process::exit(70);
                    }
                    if reported.insert(finding.clone()) {
                        warn!(%finding, "intrusion detected (CELL_GUARD=log, not stopping)");
                    }
                }
            }
        });
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = keys;
        warn!("intrusion guard is only implemented on Linux");
    }
}

#[derive(Debug, Clone, Default)]
struct ProcInfo {
    ppid: u32,
    tracer: u32,
    name: String,
}

#[cfg(target_os = "linux")]
fn scan(own_pid_ns: bool) -> Vec<String> {
    let procs = read_procs();
    findings(std::process::id(), own_pid_ns, &procs)
}

/// Pure decision logic, testable without /proc.
fn findings(self_pid: u32, own_pid_ns: bool, procs: &HashMap<u32, ProcInfo>) -> Vec<String> {
    // Our process tree: icell and everything it spawned (llama-server, router children).
    let mut ours: HashSet<u32> = HashSet::from([self_pid]);
    loop {
        let before = ours.len();
        for (pid, info) in procs {
            if ours.contains(&info.ppid) {
                ours.insert(*pid);
            }
        }
        if ours.len() == before {
            break;
        }
    }

    let mut out = Vec::new();
    for pid in &ours {
        if let Some(info) = procs.get(pid) {
            if info.tracer != 0 {
                out.push(format!(
                    "process {pid} ({}) is traced by pid {}",
                    info.name, info.tracer
                ));
            }
        }
    }
    if own_pid_ns {
        // As PID 1 of the container, every process in the namespace descends from us.
        // Anything else entered from outside (docker exec / nsenter).
        for (pid, info) in procs {
            if !ours.contains(pid) {
                out.push(format!(
                    "foreign process {pid} ({}) entered the cell",
                    info.name
                ));
            }
        }
    }
    out.sort();
    out
}

#[cfg(target_os = "linux")]
fn read_procs() -> HashMap<u32, ProcInfo> {
    let mut out = HashMap::new();
    let Ok(dir) = std::fs::read_dir("/proc") else {
        return out;
    };
    for entry in dir.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if let Some(info) = read_status(&pid.to_string()) {
            out.insert(pid, info);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn tracer_pid(pid: &str) -> Option<u32> {
    read_status(pid).map(|i| i.tracer)
}

#[cfg(target_os = "linux")]
fn read_status(pid: &str) -> Option<ProcInfo> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    Some(parse_status(&raw))
}

fn parse_status(raw: &str) -> ProcInfo {
    let mut info = ProcInfo::default();
    for line in raw.lines() {
        if let Some(v) = line.strip_prefix("PPid:") {
            info.ppid = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("TracerPid:") {
            info.tracer = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("Name:") {
            info.name = v.trim().to_string();
        }
    }
    info
}

/// Keep a secret out of swap and core dumps (best effort: needs RLIMIT_MEMLOCK headroom).
pub fn lock_secret_memory<T>(value: &T) {
    #[cfg(target_os = "linux")]
    unsafe {
        let ptr = value as *const T as *const libc::c_void;
        let len = std::mem::size_of::<T>();
        let page = libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize;
        let start = (ptr as usize) & !(page - 1);
        let end = (ptr as usize + len).div_ceil(page) * page;
        let span = end - start;
        if libc::mlock(start as *const libc::c_void, span) != 0 {
            warn!("mlock of sealed key failed (raise RLIMIT_MEMLOCK / memlock ulimit)");
        }
        let _ = libc::madvise(start as *mut libc::c_void, span, libc::MADV_DONTDUMP);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = value;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(ppid: u32, tracer: u32, name: &str) -> ProcInfo {
        ProcInfo {
            ppid,
            tracer,
            name: name.into(),
        }
    }

    #[test]
    fn parses_proc_status() {
        let info = parse_status("Name:\tllama-server\nPPid:\t1\nTracerPid:\t42\n");
        assert_eq!(info.ppid, 1);
        assert_eq!(info.tracer, 42);
        assert_eq!(info.name, "llama-server");
    }

    #[test]
    fn clean_tree_has_no_findings() {
        let procs = HashMap::from([
            (1, p(0, 0, "mtrxai-icell")),
            (7, p(1, 0, "llama-server")),
            (9, p(7, 0, "llama-server")),
        ]);
        assert!(findings(1, true, &procs).is_empty());
    }

    #[test]
    fn traced_engine_is_detected() {
        let procs = HashMap::from([(1, p(0, 0, "mtrxai-icell")), (7, p(1, 99, "llama-server"))]);
        let out = findings(1, true, &procs);
        assert_eq!(out.len(), 1);
        assert!(out[0].contains("traced"));
    }

    #[test]
    fn docker_exec_process_is_detected_only_as_pid1() {
        let procs = HashMap::from([(1, p(0, 0, "mtrxai-icell")), (30, p(0, 0, "gdb"))]);
        assert_eq!(findings(1, true, &procs).len(), 1);
        // Not PID 1 (e.g. shared process namespace): foreign processes are not ours to judge.
        assert!(findings(1, false, &procs).is_empty());
    }
}
