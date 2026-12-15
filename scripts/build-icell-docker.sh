#!/usr/bin/env bash
# Build the mtrxAI inference cell Docker image (single distribution: llama.cpp).
#
# Usage:
#   scripts/build-icell-docker.sh [image-ref]
#
# Args:
#   image-ref  Docker tag (default: mtrx-icell:local)
#
# Env:
#   MTRXAI_VERSION (optional, logged only)
#   LLAMA_IMAGE    (optional base image override, e.g. ghcr.io/ggml-org/llama.cpp:server-cuda)
#
# Build context is the mtrxAI org root (parent of this repo) so path deps on
# mtrxAI-common resolve.

set -euo pipefail

ICELL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORG_ROOT="$(cd "${ICELL_DIR}/.." && pwd)"
IMAGE_REF="${1:-mtrx-icell:local}"
VERSION="${MTRXAI_VERSION:-unknown}"

if [[ $# -gt 1 && "${2}" != "llamacpp" ]]; then
  echo "error: icell ships a single llama.cpp engine; backend '${2}' is no longer supported" >&2
  exit 1
fi

if [[ ! -d "${ORG_ROOT}/mtrxAI-common" ]]; then
  echo "error: expected sibling checkout at ${ORG_ROOT}/mtrxAI-common" >&2
  exit 1
fi

echo "==> Docker build ${IMAGE_REF} (engine=llamacpp version=${VERSION})"
echo "==> context: ${ORG_ROOT}"

BUILD_ARGS=(
  -f "${ICELL_DIR}/docker/Dockerfile"
  -t "${IMAGE_REF}"
)

if [[ -n "${LLAMA_IMAGE:-}" ]]; then
  BUILD_ARGS+=(--build-arg "LLAMA_IMAGE=${LLAMA_IMAGE}")
fi

docker build "${BUILD_ARGS[@]}" "${ORG_ROOT}"

echo "Built ${IMAGE_REF}"
