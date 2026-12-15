#!/usr/bin/env bash
# Smoke test for mtrxai-icell against a running container.
# Usage: ./smoke-test.sh [https://127.0.0.1:8443] [CELL_ADMIN_TOKEN] [CELL_INFERENCE_TOKEN]
set -euo pipefail

BASE_URL="${1:-https://127.0.0.1:8443}"
TOKEN="${2:-}"
INFER_TOKEN="${3:-}"
CURL=(curl -ksS)

AUTH=()
[[ -n "$TOKEN" ]] && AUTH=(-H "Authorization: Bearer ${TOKEN}")
IAUTH=()
[[ -n "$INFER_TOKEN" ]] && IAUTH=(-H "Authorization: Bearer ${INFER_TOKEN}")

echo "==> GET /mtrxai/v1/info"
INFO=$("${CURL[@]}" "${BASE_URL}/mtrxai/v1/info")
echo "$INFO"
for field in '"engine":"llamacpp"' '"protocol":"mtrxai-sealed-v1"'; do
  if [[ "$INFO" != *"$field"* ]]; then
    echo "FAIL: /mtrxai/v1/info is missing ${field}" >&2
    exit 1
  fi
done

echo "==> GET /health"
"${CURL[@]}" "${BASE_URL}/health" | head -c 200
echo

echo "==> GET /v1/models"
"${CURL[@]}" "${IAUTH[@]}" "${BASE_URL}/v1/models" | head -c 200
echo

echo "==> blocked engine routes must be 404"
for route in "GET /slots" "POST /slots/0?action=save" "POST /props" "GET /metrics" "POST /models/load" "GET /"; do
  method="${route%% *}"; path="${route#* }"
  STATUS=$("${CURL[@]}" -o /dev/null -w "%{http_code}" -X "$method" "${IAUTH[@]}" "${BASE_URL}${path}")
  if [[ "$STATUS" != "404" ]]; then
    echo "FAIL: ${method} ${path} returned ${STATUS}, expected 404" >&2
    exit 1
  fi
done

echo "==> POST /mtrxai/v1/models/unload without token must be 401"
STATUS=$("${CURL[@]}" -o /dev/null -w "%{http_code}" -X POST "${BASE_URL}/mtrxai/v1/models/unload")
if [[ "$STATUS" != "401" ]]; then
  echo "FAIL: unauthenticated unload returned ${STATUS}" >&2
  exit 1
fi

if [[ ${#AUTH[@]} -gt 0 ]]; then
  echo "==> POST /mtrxai/v1/models/unload (admin)"
  STATUS=$("${CURL[@]}" -o /dev/null -w "%{http_code}" -X POST "${AUTH[@]}" "${BASE_URL}/mtrxai/v1/models/unload")
  if [[ "$STATUS" != "200" ]]; then
    echo "FAIL: admin unload returned ${STATUS}" >&2
    exit 1
  fi
fi

echo "OK: icell smoke test passed"
