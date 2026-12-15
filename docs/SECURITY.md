# icell security model

Goal: let a peer host an LLM for strangers **without being able to read their conversations**.

## Who we defend against

| Adversary | Protected? | How |
|-----------|-----------|-----|
| Network attacker between consumer and provider | yes | libp2p Noise / DTLS + sealed E2EE |
| Other peers in the same cluster or swarm | **yes, with sealed E2EE** | the cell key is random per cell, not derived from the room secret |
| The hosting **peer process** (patched or logging) | **yes, with sealed E2EE** | the peer relays `mtrxai-sealed-v1` ciphertext; only the cell holds the key |
| Anyone who can reach `:8443` | yes | admin token required; optional inference token; engine on loopback with a per-boot key |
| A process inside the container's network namespace | yes | engine requires the per-boot key; icell is not dumpable |
| Operator with **root on the host** | **no**, unless the cell runs in a TEE | root can read container memory; only a confidential VM (TDX / SEV-SNP, `CELL_ATTESTATION=tsm`) with a verified quote closes this |
| Operator who swaps the advertised public key | **no**, unless the key comes with verified TEE evidence | the peer serves `/mtrxai/v1/info`; without attestation a hostile host can advertise its own key and man-in-the-middle |

Sealed E2EE removes the peer *process* from the trust base. Removing the peer *operator* needs remote attestation; icell produces the evidence (`attestation.evidence`, whose `report_data` commits to the E2EE key), and consumers must verify it.

## Sealed requests (`mtrxai-sealed-v1`)

Implemented in `mtrxAI-common/mtrxai-sealed` (consumer and cell sides).

1. Consumer reads `GET /mtrxai/v1/info` → `e2ee.public_key`, `e2ee.key_id` (and verifies `attestation` when present).
2. Consumer seals `{method, path, content_type, body, pad}` with X25519 (fresh ephemeral key) + HKDF-SHA256 + ChaCha20-Poly1305 and sends it to `POST /mtrxai/v1/sealed`, relayed by the peer.
3. The cell opens it, checks the route allowlist, calls llama-server on loopback, and streams the answer back as numbered AEAD frames with a final frame (reordering, dropping and truncation are detected).
4. The outer HTTP status is always 200; the real status is inside the sealed head. Only envelope-level errors (`unknown_key` 409, replay 409, malformed 400, too large 413) are visible to the relay.

The peer still sees request/response sizes and timing; consumers can add `pad` to blur request length.

## Hardening in the cell

- **Fail closed:** no `CELL_ADMIN_TOKEN` → no boot (except `INFERENCE_DEV=1`). Tokens shorter than 24 chars or equal to each other are refused.
- **Engine route allowlist:** only inference routes are proxied; `/slots` (shows and saves prompts), `POST /props`, `/metrics`, `/lora-adapters`, `/models/load`, `/cors-proxy`, `/tools`, the web UI and anything unknown return 404. Upgrades are refused.
- **Engine launch:** `--no-webui --no-slots`; `LLAMA_EXTRA_ARGS` accepts performance flags only (refuses `--slot-save-path`, `--log-prompts-dir`, `--log-file`, `--verbose`, `--tools`, `--connect`, `--media-path`, `--host`, …); the child starts from an **empty environment** so `LLAMA_ARG_*` variables cannot re-enable those features; the engine key is passed by env, not argv.
- **Engine isolation:** `LLAMA_HOST` must be loopback; every engine call carries a random per-boot key; client `Authorization`, cookies and browser headers are stripped.
- **Process:** root is used only to chown the models volume (with `lchown`, no symlink following), then dropped for good (supplementary groups cleared). `RLIMIT_CORE=0`, `PR_SET_DUMPABLE=0`, `no_new_privs`; the engine dies with icell (`PDEATHSIG`).
- **Transport:** TLS 1.3 only, in-memory self-signed cert rotated hourly; TLS handshake and header-read timeouts; connection cap; body caps on every route.
- **Model pulls:** strict `owner/name` repo ids, quant/filename validation, size checked before download, at most 2 concurrent pulls, bounded job table.
- **Image:** no shells, setuid bits removed, read-only root, `cap_drop: ALL` (+ CHOWN/SETUID/SETGID for the one-time chown), `no-new-privileges`, core dumps off, loopback-only publish by default.

## Known residual risks

- No TEE → the host operator can read memory. Use a confidential VM and verify the quote.
- Consumers must still verify `attestation` evidence; until they do, a hostile host can swap the advertised key.
- The cell has internet egress for Hugging Face pulls; a compromised engine could exfiltrate. Run pulls in a separate window or behind an egress proxy that only allows `huggingface.co` / `*.hf.co`.
- Multimodal requests may make llama-server fetch remote image URLs (SSRF towards whatever the cell can reach).
- Traffic analysis (sizes, timing) is visible to the relay.
