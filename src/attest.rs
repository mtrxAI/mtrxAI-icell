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

/// TPM 2.0 quote over measured-boot PCRs with `extraData = SHA-256(report_data)`.
/// Evidence is the JSON-encoded [`mtrxai_tpm::TpmQuote`], base64.
pub fn tpm_quote(device: &str, pcrs: &[u8], public_key: &[u8; 32]) -> Result<CellAttestation> {
    let report_data = attestation_report_data(public_key);
    let mut tpm = mtrxai_tpm::DeviceTransport::open(device).with_context(|| {
        format!("CELL_ATTESTATION=tpm but {device} cannot be opened (map the device into the cell)")
    })?;
    tpm_quote_with(&mut tpm, pcrs, &report_data)
}

fn tpm_quote_with(
    tpm: &mut dyn mtrxai_tpm::Transport,
    pcrs: &[u8],
    report_data: &[u8; 64],
) -> Result<CellAttestation> {
    let quote = mtrxai_tpm::quote(tpm, pcrs, report_data).context("TPM quote")?;
    // Self-check before publishing: a broken quote would just make every consumer refuse us.
    mtrxai_tpm::verify(&quote, report_data).context("TPM quote self-verification")?;
    Ok(CellAttestation {
        provider: mtrxai_tpm::PROVIDER.to_string(),
        evidence: encode_b64(&serde_json::to_vec(&quote)?),
        report_data: encode_b64(report_data),
    })
}

/// Fresh challenge evidence for `POST /mtrxai/v1/attest`: a TPM quote over `pcrs` plus the
/// IMA PCR, bound to the key's report data and the consumer's nonce, with the IMA log.
pub fn tpm_challenge(
    device: &str,
    pcrs: &[u8],
    public_key: &[u8; 32],
    nonce: &[u8],
    ima_log: Option<&str>,
    ima_required: bool,
) -> Result<CellAttestation> {
    let report_data = attestation_report_data(public_key);
    let mut tpm = mtrxai_tpm::DeviceTransport::open(device)
        .with_context(|| format!("open TPM device {device}"))?;
    let ima_path = match ima_log {
        Some(path) if ima_required || Path::new(path).exists() => Some(path.to_string()),
        _ => None,
    };
    tpm_challenge_with(&mut tpm, pcrs, &report_data, nonce, ima_path.as_deref())
}

fn tpm_challenge_with(
    tpm: &mut dyn mtrxai_tpm::Transport,
    pcrs: &[u8],
    report_data: &[u8; 64],
    nonce: &[u8],
    ima_log: Option<&str>,
) -> Result<CellAttestation> {
    let path = ima_log.map(str::to_string);
    let evidence = mtrxai_tpm::challenge::produce(
        tpm,
        pcrs,
        report_data,
        nonce,
        || std::fs::read(path.as_deref().unwrap_or_default()),
        ima_log.is_some(),
    )
    .context("TPM challenge quote")?;
    Ok(CellAttestation {
        provider: mtrxai_tpm::PROVIDER.to_string(),
        evidence: encode_b64(&serde_json::to_vec(&evidence)?),
        report_data: encode_b64(report_data),
    })
}

const TSM_REPORT_DIR: &str = "/sys/kernel/config/tsm/report";

pub fn tsm_quote(public_key: &[u8; 32]) -> Result<CellAttestation> {
    let report_data = attestation_report_data(public_key);
    tsm_quote_at(Path::new(TSM_REPORT_DIR), &report_data, &report_data)
}

/// TEE challenge: `inblob = SHA-512(challenge_data(report_data, nonce))`.
pub fn tsm_challenge(public_key: &[u8; 32], nonce: &[u8]) -> Result<CellAttestation> {
    use sha2::{Digest, Sha512};
    let report_data = attestation_report_data(public_key);
    let inblob: [u8; 64] =
        Sha512::digest(mtrxai_tpm::challenge::challenge_data(&report_data, nonce)).into();
    tsm_quote_at(Path::new(TSM_REPORT_DIR), &inblob, &report_data)
}

fn tsm_quote_at(base: &Path, inblob: &[u8; 64], report_data: &[u8; 64]) -> Result<CellAttestation> {
    if !base.is_dir() {
        bail!(
            "CELL_ATTESTATION=tsm but {} is missing (needs a TDX/SEV-SNP guest with configfs mounted)",
            base.display()
        );
    }
    let mut suffix = [0u8; 8];
    getrandom::fill(&mut suffix)
        .map_err(|e| anyhow::anyhow!("randomness for report entry name: {e}"))?;
    let name: String = suffix.iter().map(|b| format!("{b:02x}")).collect();
    let entry: PathBuf = base.join(format!("mtrxai-icell-{name}"));

    std::fs::create_dir(&entry)
        .with_context(|| format!("create tsm report entry {}", entry.display()))?;
    let result = (|| -> Result<CellAttestation> {
        std::fs::write(entry.join("inblob"), inblob).context("write tsm inblob")?;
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
            report_data: encode_b64(report_data),
        })
    })();
    let _ = std::fs::remove_dir(&entry);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tpm_quote_against_swtpm_when_available() {
        use std::process::{Command, Stdio};
        if Command::new("swtpm").arg("--version").output().is_err() {
            return;
        }
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let dir = std::env::temp_dir().join(format!("icell-swtpm-{port}"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut child = Command::new("swtpm")
            .args([
                "socket",
                "--tpm2",
                "--server",
                &format!("type=tcp,port={port},bindaddr=127.0.0.1"),
                "--ctrl",
                &format!("type=tcp,port={},bindaddr=127.0.0.1", port + 1),
                "--tpmstate",
                &format!("dir={}", dir.display()),
                "--flags",
                "not-need-init,startup-clear",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stream = None;
        for _ in 0..200 {
            if let Ok(s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
                stream = Some(s);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let mut t = mtrxai_tpm::StreamTransport(stream.expect("swtpm listening"));
        let key = mtrxai_sealed::CellKeyPair::generate();
        let report = attestation_report_data(key.public_key());
        let att = tpm_quote_with(&mut t, &[0, 7], &report).unwrap();
        let nonce = [5u8; 32];
        let log_dir = std::env::temp_dir().join(format!("icell-ima-{port}"));
        std::fs::create_dir_all(&log_dir).unwrap();
        let log_path = log_dir.join("ima.bin");
        let mut log = Vec::new();
        for (d, p) in [
            ([1u8; 32], "/usr/local/bin/mtrxai-icell"),
            ([2u8; 32], "/app/llama-server"),
        ] {
            let (raw, td) = mtrxai_tpm::ima::encode_ng_entry(10, &d, p);
            log.extend(raw);
            mtrxai_tpm::pcr_extend(&mut t, 10, &td).unwrap();
        }
        std::fs::write(&log_path, &log).unwrap();
        let challenge =
            tpm_challenge_with(&mut t, &[0, 7], &report, &nonce, log_path.to_str()).unwrap();
        let _ = child.kill();
        let _ = child.wait();

        assert_eq!(att.provider, "tpm2");
        use base64::Engine as _;
        let raw = base64::engine::general_purpose::STANDARD
            .decode(&att.evidence)
            .unwrap();
        let quote: mtrxai_tpm::TpmQuote = serde_json::from_slice(&raw).unwrap();
        let v = mtrxai_tpm::verify(&quote, &report).unwrap();

        let raw = base64::engine::general_purpose::STANDARD
            .decode(&challenge.evidence)
            .unwrap();
        let ev: mtrxai_tpm::challenge::ChallengeEvidence = serde_json::from_slice(&raw).unwrap();
        let policy = mtrxai_tpm::challenge::ChallengePolicy::default();
        let ok = mtrxai_tpm::challenge::verify_challenge(&ev, &report, &nonce, &policy).unwrap();
        assert_eq!(ok.boot_digest, v.pcr_digest);
        assert_eq!(ok.cell_files.len(), 2);
        let _ = std::fs::remove_dir_all(log_dir);
    }

    #[test]
    fn missing_tsm_is_reported() {
        let err = tsm_quote_at(Path::new("/nonexistent/tsm"), &[1u8; 64], &[1u8; 64]).unwrap_err();
        assert!(err.to_string().contains("CELL_ATTESTATION=tsm"));
    }
}
