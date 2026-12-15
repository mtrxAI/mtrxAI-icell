//! Cell-side state for sealed (cell-terminated) E2EE: the X25519 key ring, its rotation,
//! optional TEE evidence for the current key, and a replay cache.
//!
//! The private keys exist only in this process's memory. They are never logged, written to
//! disk, or returned by any route; a restart (or rotation) replaces them.

use crate::attest;
use crate::config::{AttestationMode, Config};
use arc_swap::ArcSwap;
use mtrxai_icell_api::{CellAttestation, CellE2eeInfo, SEALED_PATH};
use mtrxai_sealed::{CellKeyPair, SealedRequest, PROTOCOL};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::{info, warn};

/// Ephemeral consumer keys remembered to refuse replays of a captured envelope.
const REPLAY_CACHE_CAPACITY: usize = 100_000;

struct KeyState {
    current: Arc<CellKeyPair>,
    /// Kept for one rotation period so in-flight consumers with a cached key still work.
    previous: Option<Arc<CellKeyPair>>,
    expires_at: Option<u64>,
    attestation: Option<CellAttestation>,
}

pub struct SealedKeys {
    state: ArcSwap<KeyState>,
    replay: Mutex<ReplayCache>,
}

impl SealedKeys {
    pub async fn new(config: &Config) -> anyhow::Result<Arc<Self>> {
        let first = Self::build_state(config, None).await?;
        let keys = Arc::new(Self {
            state: ArcSwap::from_pointee(first),
            replay: Mutex::new(ReplayCache::default()),
        });

        if config.e2ee_rotate_secs > 0 {
            let rotate = Arc::clone(&keys);
            let config = config.clone();
            tokio::spawn(async move {
                let mut interval =
                    tokio::time::interval(Duration::from_secs(config.e2ee_rotate_secs));
                interval.tick().await;
                loop {
                    interval.tick().await;
                    let previous = Arc::clone(&rotate.state.load().current);
                    match Self::build_state(&config, Some(previous)).await {
                        Ok(next) => {
                            info!(key_id = next.current.key_id(), "rotated sealed E2EE key");
                            rotate.state.store(Arc::new(next));
                        }
                        Err(err) => warn!(error = %err, "sealed E2EE key rotation failed"),
                    }
                }
            });
        }
        Ok(keys)
    }

    async fn build_state(
        config: &Config,
        previous: Option<Arc<CellKeyPair>>,
    ) -> anyhow::Result<KeyState> {
        let current = Arc::new(CellKeyPair::generate());
        crate::guard::lock_secret_memory(current.as_ref());
        let attestation = match config.attestation {
            AttestationMode::None => None,
            AttestationMode::Tsm => {
                let pk = *current.public_key();
                // configfs-tsm is synchronous file I/O against the guest kernel.
                let evidence = tokio::task::spawn_blocking(move || attest::tsm_quote(&pk))
                    .await
                    .map_err(|e| anyhow::anyhow!("attestation task: {e}"))??;
                Some(evidence)
            }
            AttestationMode::Tpm => {
                let pk = *current.public_key();
                let device = config.tpm_device.clone();
                let pcrs = config.tpm_pcrs.clone();
                let evidence =
                    tokio::task::spawn_blocking(move || attest::tpm_quote(&device, &pcrs, &pk))
                        .await
                        .map_err(|e| anyhow::anyhow!("attestation task: {e}"))??;
                Some(evidence)
            }
        };
        let expires_at =
            (config.e2ee_rotate_secs > 0).then(|| unix_now() + config.e2ee_rotate_secs);
        Ok(KeyState {
            current,
            previous,
            expires_at,
            attestation,
        })
    }

    /// Drop every key this process holds (zeroised on drop once no request uses them).
    /// Requests sealed to the old keys can no longer be opened.
    pub fn wipe(&self) {
        let blank = KeyState {
            current: Arc::new(CellKeyPair::generate()),
            previous: None,
            expires_at: Some(0),
            attestation: None,
        };
        self.state.store(Arc::new(blank));
    }

    /// Public description for `/mtrxai/v1/info`.
    pub fn info(&self) -> (CellE2eeInfo, Option<CellAttestation>) {
        let state = self.state.load();
        (
            CellE2eeInfo {
                protocol: PROTOCOL.to_string(),
                public_key: state.current.public_key_b64(),
                key_id: state.current.key_id().to_string(),
                path: SEALED_PATH.trim_start_matches('/').to_string(),
                expires_at: state.expires_at,
            },
            state.attestation.clone(),
        )
    }

    /// Key pair matching an envelope's key id (current or previous).
    pub fn key_for(&self, sealed: &SealedRequest) -> Option<Arc<CellKeyPair>> {
        let state = self.state.load();
        if state.current.key_id() == sealed.key_id {
            return Some(Arc::clone(&state.current));
        }
        state
            .previous
            .as_ref()
            .filter(|k| k.key_id() == sealed.key_id)
            .map(Arc::clone)
    }

    /// Record a consumer ephemeral key. Returns false if it was already seen (replay).
    /// Call only after the envelope authenticated, so garbage cannot fill the cache.
    pub fn check_and_record(&self, epk: &str) -> bool {
        self.replay
            .lock()
            .map(|mut cache| cache.insert(epk))
            .unwrap_or(false)
    }
}

#[derive(Default)]
struct ReplayCache {
    seen: HashSet<String>,
    order: VecDeque<String>,
}

impl ReplayCache {
    fn insert(&mut self, epk: &str) -> bool {
        if self.seen.contains(epk) {
            return false;
        }
        if self.order.len() >= REPLAY_CACHE_CAPACITY {
            if let Some(old) = self.order.pop_front() {
                self.seen.remove(&old);
            }
        }
        self.seen.insert(epk.to_string());
        self.order.push_back(epk.to_string());
        true
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_cache_rejects_duplicates_and_is_bounded() {
        let mut cache = ReplayCache::default();
        assert!(cache.insert("a"));
        assert!(!cache.insert("a"));
        for i in 0..REPLAY_CACHE_CAPACITY {
            cache.insert(&i.to_string());
        }
        assert!(cache.order.len() <= REPLAY_CACHE_CAPACITY);
        assert!(cache.insert("a"), "oldest entries are evicted");
    }
}
