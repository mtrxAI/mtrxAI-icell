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

/// Binaries are re-hashed every this many checks (~10 s): hashing is the costly part.
const INTEGRITY_EVERY: u32 = 20;

/// Start the watchdog. Runs until intrusion (enforce: wipe + exit) or forever.
///
/// Besides intrusions it watches the cell's own integrity: the icell and engine binaries on
/// disk must keep the hash they had at startup, the running icell binary must not be
/// unlinked, and the security posture (NoNewPrivs, seccomp, capabilities, read-only root)
/// must not loosen. This is a tripwire for a host tampering with a running cell; the
/// authoritative verdict is the consumer's check of fresh TPM/IMA evidence.
pub fn spawn(mode: GuardMode, keys: Arc<SealedKeys>, engine_bin: String) {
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
            let baseline = {
                let bin = engine_bin.clone();
                Arc::new(
                    tokio::task::spawn_blocking(move || Integrity::capture(&bin))
                        .await
                        .unwrap_or_default(),
                )
            };
            info!(
                files = baseline.files.len(),
                posture = ?baseline.posture,
                "integrity baseline recorded"
            );
            let mut interval = tokio::time::interval(CHECK_INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut reported = HashSet::new();
            let mut tick: u32 = 0;
            loop {
                interval.tick().await;
                tick = tick.wrapping_add(1);
                let hash_files = tick.is_multiple_of(INTEGRITY_EVERY);
                let base = Arc::clone(&baseline);
                let findings = tokio::task::spawn_blocking(move || {
                    let mut out = scan(own_pid_ns);
                    out.extend(base.findings(hash_files));
                    out
                })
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
        let _ = (keys, engine_bin);
        warn!("intrusion guard is only implemented on Linux");
    }
}

/// Security-relevant process state that may only get stricter while the cell runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Posture {
    no_new_privs: Option<u32>,
    seccomp: Option<u32>,
    cap_eff: Option<u64>,
    root_read_only: Option<bool>,
}

impl Posture {
    fn parse(status: &str, mountinfo: &str) -> Self {
        let mut p = Posture::default();
        for line in status.lines() {
            if let Some(v) = line.strip_prefix("NoNewPrivs:") {
                p.no_new_privs = v.trim().parse().ok();
            } else if let Some(v) = line.strip_prefix("Seccomp:") {
                p.seccomp = v.trim().parse().ok();
            } else if let Some(v) = line.strip_prefix("CapEff:") {
                p.cap_eff = u64::from_str_radix(v.trim(), 16).ok();
            }
        }
        // mountinfo: id parent maj:min root mountpoint options ...; the last "/" wins.
        for line in mountinfo.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() > 5 && fields[4] == "/" {
                p.root_read_only = Some(fields[5].split(',').any(|o| o == "ro"));
            }
        }
        p
    }

    fn drift(&self, now: &Posture) -> Vec<String> {
        let mut out = Vec::new();
        if self.no_new_privs == Some(1) && now.no_new_privs != Some(1) {
            out.push("NoNewPrivs was cleared".to_string());
        }
        if let (Some(before), Some(after)) = (self.seccomp, now.seccomp) {
            if after < before {
                out.push(format!("seccomp mode dropped from {before} to {after}"));
            }
        }
        if let (Some(before), Some(after)) = (self.cap_eff, now.cap_eff) {
            if after & !before != 0 {
                out.push(format!("gained capabilities {:#x}", after & !before));
            }
        }
        if self.root_read_only == Some(true) && now.root_read_only == Some(false) {
            out.push("root filesystem was remounted writable".to_string());
        }
        out
    }
}

#[derive(Debug, Default)]
struct Integrity {
    /// (path, SHA-256) of the icell and engine binaries at startup.
    files: Vec<(std::path::PathBuf, [u8; 32])>,
    posture: Posture,
}

impl Integrity {
    #[cfg(target_os = "linux")]
    fn capture(engine_bin: &str) -> Self {
        let mut files = Vec::new();
        if let Some(exe) = self_exe_path() {
            if let Some(h) = hash_file(&exe) {
                files.push((exe, h));
            }
        }
        if !engine_bin.is_empty() {
            let path = std::path::PathBuf::from(engine_bin);
            if let Some(h) = hash_file(&path) {
                files.push((path, h));
            }
        }
        Self {
            files,
            posture: current_posture(),
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn capture(_engine_bin: &str) -> Self {
        Self::default()
    }

    #[cfg(target_os = "linux")]
    fn findings(&self, hash_files: bool) -> Vec<String> {
        let mut out: Vec<String> = self
            .posture
            .drift(&current_posture())
            .into_iter()
            .map(|d| format!("security posture loosened: {d}"))
            .collect();
        if let Ok(link) = std::fs::read_link("/proc/self/exe") {
            if link.to_string_lossy().ends_with(" (deleted)") {
                out.push("the running icell binary was replaced or deleted on disk".into());
            }
        }
        if hash_files {
            for (path, expected) in &self.files {
                match hash_file(path) {
                    Some(h) if h == *expected => {}
                    Some(_) => out.push(format!("{} changed on disk", path.display())),
                    None => out.push(format!("{} is no longer readable", path.display())),
                }
            }
        }
        out
    }

    #[cfg(not(target_os = "linux"))]
    fn findings(&self, _hash_files: bool) -> Vec<String> {
        Vec::new()
    }
}

#[cfg(target_os = "linux")]
fn current_posture() -> Posture {
    Posture::parse(
        &std::fs::read_to_string("/proc/self/status").unwrap_or_default(),
        &std::fs::read_to_string("/proc/self/mountinfo").unwrap_or_default(),
    )
}

#[cfg(target_os = "linux")]
fn self_exe_path() -> Option<std::path::PathBuf> {
    let link = std::fs::read_link("/proc/self/exe").ok()?;
    let s = link.to_string_lossy();
    Some(std::path::PathBuf::from(
        s.strip_suffix(" (deleted)").unwrap_or(&s).to_string(),
    ))
}

fn hash_file(path: &std::path::Path) -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hasher.finalize().into())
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
    fn posture_may_only_tighten() {
        let status = "NoNewPrivs:\t1\nSeccomp:\t2\nCapEff:\t0000000000000000\n";
        let mounts = "21 1 0:20 / / ro,relatime - overlay overlay ro\n";
        let base = Posture::parse(status, mounts);
        assert_eq!(base.no_new_privs, Some(1));
        assert_eq!(base.seccomp, Some(2));
        assert_eq!(base.cap_eff, Some(0));
        assert_eq!(base.root_read_only, Some(true));
        assert!(base.drift(&base).is_empty());

        let loose = Posture::parse(
            "NoNewPrivs:\t0\nSeccomp:\t0\nCapEff:\t0000000000200000\n",
            "21 1 0:20 / / rw,relatime - overlay overlay rw\n",
        );
        assert_eq!(base.drift(&loose).len(), 4);
    }

    #[test]
    fn changed_binary_is_detected() {
        let dir = std::env::temp_dir().join(format!("icell-guard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("llama-server");
        std::fs::write(&bin, b"original").unwrap();
        let base = Integrity {
            files: vec![(bin.clone(), hash_file(&bin).unwrap())],
            posture: Posture::default(),
        };
        assert!(base.findings(true).iter().all(|f| !f.contains("changed")));
        std::fs::write(&bin, b"patched to log prompts").unwrap();
        assert!(base
            .findings(true)
            .iter()
            .any(|f| f.contains("changed on disk")));
        let _ = std::fs::remove_dir_all(dir);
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
