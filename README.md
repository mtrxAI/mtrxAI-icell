# mtrxAI icell (inference cell)

Sealed LLM runtime (`mtrxai-icell`): a small Rust supervisor that runs **llama.cpp `llama-server`** on loopback inside the container and exposes only HTTPS `:8443`. Production **peer + icell** compose uses this image as the engine behind an attested peer.

**Why a cell (vs a raw engine):** peer binary attestation does not cover the LLM process. Icell keeps the engine on loopback, refuses every engine route that can leak or persist conversations, and terminates **sealed end-to-end encryption** inside the cell so the hosting peer only relays ciphertext. Threat model and limits: [docs/SECURITY.md](docs/SECURITY.md). Attestation background: [mtrxAI-peer/docs/ATTESTATION.md](../mtrxAI-peer/docs/ATTESTATION.md).

## Single distribution

Since 0.5.0 there is one image, `mtrxai/mtrx-icell`, with llama.cpp as the only engine. The Ollama image (`mtrxai/mtrx-icell-ollama`) and the old `mtrxai/mtrx-icell-llamacpp` name are discontinued and no longer published.

### Migrating from the Ollama image

- Replace the image with `mtrxai/mtrx-icell` and drop `INFERENCE_BACKEND`, `OLLAMA_*` and `DELETE_GGUF_AFTER_IMPORT` (icell refuses to start if `INFERENCE_BACKEND` is anything but `llamacpp`).
- Models: Ollama's blob store (`/models/.ollama`) is not reused. Pull GGUF files again through `POST /mtrxai/v1/models/pull` (or copy `.gguf` files into the models volume).
- The peer detects the engine from `/mtrxai/v1/info` (`engine: llamacpp`, `inference_api: openai`) and already translates Ollama-style `/api/chat` traffic to OpenAI for inference-cell servers.
- `LLAMA_API_KEY` is gone: the engine key is generated per boot and never leaves the cell. Use `CELL_INFERENCE_TOKEN` to protect inference routes.

## API surface

| Route | Auth | Notes |
|-------|------|-------|
| `GET /mtrxai/v1/info` | none | engine, version, sealed-E2EE public key (`e2ee`), optional TEE evidence (`attestation`) |
| `POST /mtrxai/v1/sealed` | `CELL_INFERENCE_TOKEN` if set | sealed request (`mtrxai-sealed-v1`), sealed streaming response; optional `X-Mtrxai-Request-Id` |
| `POST /mtrxai/v1/attest` | `CELL_INFERENCE_TOKEN` if set | fresh evidence for a consumer nonce: TPM quote over boot PCRs + IMA PCR 10 and the IMA log (or a TEE report); consumers decide if the cell is trusted |
| `POST /mtrxai/v1/tpm/identity`, `/mtrxai/v1/tpm/activate` | `CELL_INFERENCE_TOKEN` if set | with `CELL_ATTESTATION=tpm`: the TPM's certificate, and the answer to a challenge only that TPM can decrypt. The peer uses them to register the TPM as genuine at the lobby |
| `GET /mtrxai/v1/sealed/usage/{id}` | `CELL_INFERENCE_TOKEN` if set | token counts of a sealed request (read once), for the peer's accounting |
| `/mtrxai/v1/models/{pull,load,unload,delete}` | `CELL_ADMIN_TOKEN` (required) | model management |
| `GET`, `PUT /mtrxai/v1/models/config` | `CELL_ADMIN_TOKEN` (required) | settings of each model, see [Settings for each model](#settings-for-each-model) |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/messages`, `/v1/responses`, `/v1/audio/transcriptions`, `/tokenize`, … | `CELL_INFERENCE_TOKEN` if set | plaintext OpenAI-compatible routes; disable with `ALLOW_PLAINTEXT_INFERENCE=false` |
| `GET /health`, `/v1/models`, `/models`, `/props` | `/health` none, others as above | read-only |

Everything else on llama-server (`/slots`, `POST /props`, `/metrics`, `/lora-adapters`, `/models/load`, `/cors-proxy`, `/tools`, the web UI) answers **404**.

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `CELL_ADMIN_TOKEN` / `CELL_ADMIN_TOKEN_FILE` | — (required) | admin bearer token, ≥ 24 chars |
| `CELL_INFERENCE_TOKEN` / `_FILE` | empty | bearer token for inference routes, ≥ 24 chars, different from the admin token |
| `ALLOW_PLAINTEXT_INFERENCE` | `true` | `false` = only sealed requests are served |
| `E2EE_ROTATE_SECS` | `86400` | sealed key rotation (previous key accepted one more period); `0` = per process |
| `CELL_ATTESTATION` | `none` | `tsm`: TDX / SEV-SNP quote over the E2EE key (configfs-tsm); `tpm`: TPM 2.0 quote over measured-boot PCRs |
| `CELL_TPM_DEVICE` / `CELL_TPM_PCRS` | `/dev/tpmrm0` / `0-7` | TPM device and SHA-256 PCRs for `CELL_ATTESTATION=tpm` |
| `CELL_IMA_LOG` | `/sys/kernel/security/ima/binary_runtime_measurements_sha256` | IMA log sent with `POST /mtrxai/v1/attest` challenges (`off` disables; set explicitly to fail when it is missing) |
| `CELL_GUARD` | `enforce` | intrusion guard: `enforce` wipes the key and stops on a debugger, `docker exec`/`nsenter` or `LD_PRELOAD`; `log`; `off` |
| `LLAMA_EXTRA_ARGS` | empty | defaults for every model, which each model can override. **Performance and sampling flags only** (GPU layers, ctx, threads, batch, flash-attn, KV types, `--cache-ram`, …). llama.cpp's prompt cache is limited to a quarter of the container's memory (8 GiB at most) unless `--cache-ram` is set here |
| `MODELS_MAX` | `4` | models loaded at the same time, vision models included; the one unused for longest makes room. Each request is answered by the model it names, which is loaded when needed. Use `1` when two models do not fit in memory together. `models-max` in the settings file wins over it |
| `MAX_BODY_BYTES` | 32 MiB | request body cap |
| `MAX_CONNECTIONS` | 256 | concurrent TLS connections |
| `MODEL_MAX_BYTES` | 80 GiB | HF pull size cap (checked before download) |
| `HF_TOKEN` / `HF_TOKEN_FILE` | empty | gated Hugging Face models |
| `INFERENCE_DEV` | off | development only: allows a missing admin token and a non-loopback engine |

## Settings for each model

`models.ini` in the models folder has the settings of each model, in the format of llama-server's `--models-preset`. The cell passes them to llama-server's router, which loads the model a request names with its own settings.

```ini
[*]
; for every model
models-max = 1

[Qwen4-35B-A3B-Q4_K_M]
c = 32768
ncmoe = 20
moe-cache-mib = 4096

[gemma-4-12b-it-Q4_K_M]
c = 16384
```

A section is named as the model's file, with or without `.gguf`. Order of precedence: the model's section, `[*]`, `LLAMA_EXTRA_ARGS`, llama.cpp's own default.

The file is never given to the engine as it is. The cell reads it, keeps the options about speed, memory and sampling that this llama.cpp version has, and writes the engine's preset file from them. Lines it leaves out are reported in the log and by the API.

`GET /mtrxai/v1/models/config` returns the settings, the state of each model, the options available and the problems found in the file. `PUT` takes one of:

- `{"model": "x.gguf", "flags": "-c 32768 -ncmoe 20"}` or `{"model": "x.gguf", "settings": {"ctx-size": "32768"}}`: replaces the settings of one model; `"model": "*"` is for all of them;
- `{"models_max": 1}`: restarts the engine;
- `{"file": "..."}`: replaces the whole file.

A change that is not valid, or that the engine refuses, is not kept. A loaded model whose settings changed is unloaded, and its next request loads it again. `POST /mtrxai/v1/models/pull` also takes `flags`, saved before the first load.

## Build

```bash
cargo build --release   # needs ../mtrxAI-common checked out next to this repo
cargo test
```

## Docker

```bash
scripts/build-icell-docker.sh mtrx-icell:local
# GPU:
LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda scripts/build-icell-docker.sh mtrx-icell:cuda
```

See `docker/` for compose (`CELL_ADMIN_TOKEN` is required) and `docker/smoke-test.sh`.

## Release (GitHub Actions)

Tag `vX.Y.Z` or run **Release Container** (`workflow_dispatch`) to build the multi-arch CPU image `mtrxai/mtrx-icell:<version>` and the NVIDIA GPU image `mtrxai/mtrx-icell:<version>-cuda` (amd64). Requires repo secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`. Version comes from the tag, the workflow input, or [`release.toml`](release.toml). CI checks out `mtrxAI-common` at `MTRXAI_COMMON_REF` if set, else the same-named branch, else the PR base branch, else `main`.
