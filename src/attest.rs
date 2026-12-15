//! TEE evidence through the Linux configfs-tsm interface (Intel TDX / AMD SEV-SNP guests,
//! kernel 6.7+). The quote's `report_data` commits to the sealed-E2EE public key, so a
//! verifier that checks the quote (measurement + signature chain) also learns that only
//! this measured cell holds the matching private key.
//!
//! Verification is the consumer's job; icell only produces the evidence.

use anyhow::{bail, Context, Result};
use mtrxai_icell_api::CellAttestation;
use mtrxai_sealed::{attestation_report_data, encode_b64};
use std::path::{Path, PathBuf};

const TSM_REPORT_DIR: &str = "/sys/kernel/config/tsm/report";

pub fn tsm_quote(public_key: &[u8; 32]) -> Result<CellAttestation> {
    tsm_quote_at(Path::new(TSM_REPORT_DIR), public_key)
}

fn tsm_quote_at(base: &Path, public_key: &[u8; 32]) -> Result<CellAttestation> {
    if !base.is_dir() {
        bail!(
            "CELL_ATTESTATION=tsm but {} is missing (needs a TDX/SEV-SNP guest with configfs mounted)",
            base.display()
        );
    }
    let report_data = attestation_report_data(public_key);
    let mut suffix = [0u8; 8];
    getrandom::fill(&mut suffix)
        .map_err(|e| anyhow::anyhow!("randomness for report entry name: {e}"))?;
    let name: String = suffix.iter().map(|b| format!("{b:02x}")).collect();
    let entry: PathBuf = base.join(format!("mtrxai-icell-{name}"));

    std::fs::create_dir(&entry)
        .with_context(|| format!("create tsm report entry {}", entry.display()))?;
    let result = (|| -> Result<CellAttestation> {
        std::fs::write(entry.join("inblob"), report_data).context("write tsm inblob")?;
        let evidence = std::fs::read(entry.join("outblob")).context("read tsm outblob")?;
        if evidence.is_empty() {
            bail!("tsm outblob is empty");
        }
        let provider = std::fs::read_to_string(entry.join("provider"))
            .context("read tsm provider")?
            .trim()
            .to_string();
        Ok(CellAttestation {
            provider,
            evidence: encode_b64(&evidence),
            report_data: encode_b64(&report_data),
        })
    })();
    let _ = std::fs::remove_dir(&entry);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_tsm_is_reported() {
        let err = tsm_quote_at(Path::new("/nonexistent/tsm"), &[1u8; 32]).unwrap_err();
        assert!(err.to_string().contains("CELL_ATTESTATION=tsm"));
    }
}
