# Sealed inference cell: mtrxai-icell (TLS proxy, sealed E2EE, HF pull) + llama.cpp llama-server.
#
# Single distribution: llama.cpp is the only engine. Build from the mtrxAI org root
# (sibling of mtrxAI-icell/ and mtrxAI-common/):
#   docker build -f mtrxAI-icell/docker/Dockerfile -t mtrxai/mtrx-icell .
#
# GPU (CUDA):
#   docker build -f mtrxAI-icell/docker/Dockerfile \
#     --build-arg LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda -t mtrxai/mtrx-icell:cuda .
#
# For reproducible releases pin LLAMA_IMAGE by digest (…:server@sha256:…).

ARG LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server

# --- Stage 1: build the Rust cell supervisor/proxy ---
FROM rust:1.89-bookworm AS cell-builder
WORKDIR /usr/src/mtrxai

COPY mtrxAI-common/mtrxai-icell-api ./mtrxAI-common/mtrxai-icell-api
COPY mtrxAI-common/mtrxai-auth ./mtrxAI-common/mtrxai-auth
COPY mtrxAI-common/mtrxai-sealed ./mtrxAI-common/mtrxai-sealed
COPY mtrxAI-common/mtrxai-tpm ./mtrxAI-common/mtrxai-tpm
COPY mtrxAI-icell/Cargo.toml mtrxAI-icell/Cargo.lock* ./mtrxAI-icell/
COPY mtrxAI-icell/src ./mtrxAI-icell/src

WORKDIR /usr/src/mtrxai/mtrxAI-icell
RUN cargo build --release --locked

# --- Stage 2: llama.cpp runtime ---
FROM ${LLAMA_IMAGE} AS runtime

USER root

# Strip everything an operator could use to get a foothold inside the cell:
# no package manager caches, no setuid binaries, no shells.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && (getent group celluser >/dev/null 2>&1 || groupadd --system --gid 65532 celluser) \
    && (id -u celluser >/dev/null 2>&1 || useradd --system --uid 65532 --gid 65532 --home-dir /app --shell /usr/sbin/nologin celluser) \
    && find / -xdev -perm /6000 -type f -exec chmod a-s {} + 2>/dev/null || true \
    && rm -f /usr/bin/su /bin/su /usr/bin/sudo /usr/bin/passwd /usr/bin/chsh /usr/bin/chfn /usr/bin/newgrp \
    && rm -f /bin/bash /usr/bin/bash /bin/sh /usr/bin/sh /bin/dash /usr/bin/dash

COPY --from=cell-builder /usr/src/mtrxai/mtrxAI-icell/target/release/mtrxai-icell /usr/local/bin/mtrxai-icell

ENV PATH=/app:/usr/local/bin \
    LD_LIBRARY_PATH=/app \
    LLAMA_SERVER_BIN=/app/llama-server \
    LLAMA_HOST=127.0.0.1 \
    LLAMA_PORT=8080 \
    HTTPS_BIND=0.0.0.0 \
    HTTPS_PORT=8443 \
    MODELS_DIR=/models \
    MODELS_MAX=4 \
    TLS_ROTATE_SECS=3600 \
    TLS_CERT_CN=llama-inference.local \
    AUTO_LOAD_AFTER_PULL=true \
    MODEL_MAX_BYTES=85899345920 \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    XDG_CACHE_HOME=/tmp/.cache

WORKDIR /app
EXPOSE 8443
VOLUME ["/models"]
ENTRYPOINT ["/usr/local/bin/mtrxai-icell"]
