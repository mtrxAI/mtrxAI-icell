//! Process hardening: drop root, keep prompts out of core dumps, block same-uid ptrace.

use anyhow::Result;
#[cfg(unix)]
use anyhow::{bail, Context};
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use tracing::info;

#[cfg(unix)]
const CELL_UID: u32 = 65532;
#[cfg(unix)]
const CELL_GID: u32 = 65532;

/// If started as root: fix ownership of the models volume, then drop to the cell user
/// for good (supplementary groups cleared, gid then uid).
pub fn prepare_models_volume(models_dir: &str) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = models_dir;
        Ok(())
    }

    #[cfg(unix)]
    {
        let uid = unsafe { libc::getuid() };
        let path = Path::new(models_dir);
        if uid == 0 {
            if !path.exists() {
                std::fs::create_dir_all(path)
                    .with_context(|| format!("create models dir {}", path.display()))?;
            }
            chown_recursive(path, CELL_UID, CELL_GID)?;
            drop_privileges()?;
            info!(dir = %models_dir, "prepared models volume ownership and dropped root");
            return Ok(());
        }

        if !path.exists() {
            std::fs::create_dir_all(path)
                .with_context(|| format!("create models dir {}", path.display()))?;
        }
        Ok(())
    }
}

/// Harden the icell process itself (it holds the sealed-E2EE secret and plaintext buffers).
pub fn harden_self() -> Result<()> {
    #[cfg(target_os = "linux")]
    unsafe {
        // No core dumps: a crash must not write prompts or keys to disk.
        let zero = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if libc::setrlimit(libc::RLIMIT_CORE, &zero) != 0 {
            bail!("setrlimit(RLIMIT_CORE, 0) failed");
        }
        // Not dumpable: other processes of the same uid cannot ptrace us or read /proc/self/mem.
        if libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) != 0 {
            bail!("prctl(PR_SET_DUMPABLE, 0) failed");
        }
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
            bail!("prctl(PR_SET_NO_NEW_PRIVS) failed");
        }
    }
    Ok(())
}

/// Hardening applied to the engine child between fork and exec.
pub fn harden_child(cmd: &mut std::process::Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.pre_exec(|| {
                let zero = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                if libc::setrlimit(libc::RLIMIT_CORE, &zero) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // Engine dies with icell; it is never left serving without the proxy in front.
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

#[cfg(unix)]
fn drop_privileges() -> Result<()> {
    unsafe {
        // Clear supplementary groups first, otherwise root's groups survive setuid.
        if libc::setgroups(0, std::ptr::null()) != 0 {
            bail!("setgroups(0) failed");
        }
        if libc::setgid(CELL_GID) != 0 {
            bail!("setgid({CELL_GID}) failed");
        }
        if libc::setuid(CELL_UID) != 0 {
            bail!("setuid({CELL_UID}) failed");
        }
        // Regaining root must be impossible.
        if libc::setuid(0) == 0 {
            bail!("privilege drop is reversible");
        }
    }
    Ok(())
}

#[cfg(unix)]
fn chown_recursive(path: &Path, uid: u32, gid: u32) -> Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    // lchown + symlink_metadata: never follow symlinks planted in the volume.
    let c_path = CString::new(path.as_os_str().as_bytes())?;
    if unsafe { libc::lchown(c_path.as_ptr(), uid, gid) } != 0 {
        bail!("chown failed for {}", path.display());
    }

    let meta = std::fs::symlink_metadata(path)?;
    if meta.is_dir() {
        for entry in std::fs::read_dir(path)? {
            chown_recursive(&entry?.path(), uid, gid)?;
        }
    }
    Ok(())
}
