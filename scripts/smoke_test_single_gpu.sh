#!/usr/bin/env bash
# smoke_test_single_gpu.sh — Phase 2 DoD test.
# Loads the local-test model (Ornith-1.0-9B) on a single Vulkan device and
# verifies a chat completion returns a valid response. Run once per device
# (twice each per DoD) to confirm each GPU works independently.
#
# Usage: scripts/smoke_test_single_gpu.sh <Vulkan0|Vulkan1> <port>
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE="${1:?usage: smoke_test_single_gpu.sh <VulkanN> <port>}"
PORT="${2:?usage: smoke_test_single_gpu.sh <VulkanN> <port>}"
MODEL="$REPO_ROOT/models/ornith-1.0-9b-Q5_K_M.gguf"
LOGFILE="$(mktemp)"

if [ ! -f "$MODEL" ]; then
  echo "[FAIL] model not found at $MODEL (run Phase 1 acquisition first)"
  exit 1
fi

echo "== smoke test: $DEVICE on port $PORT =="

llama-server -m "$MODEL" --port "$PORT" -ngl 999 --device "$DEVICE" > "$LOGFILE" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 60); do
  if curl -s "http://127.0.0.1:${PORT}/health" 2>/dev/null | grep -q ok; then
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "[FAIL] server did not become healthy within 60s"
  tail -40 "$LOGFILE"
  exit 1
fi

RESPONSE="$(curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Reply with just the word OK"}],"max_tokens":10}')"

if printf '%s' "$RESPONSE" | grep -q '"choices"'; then
  echo "[PASS] $DEVICE responded with valid JSON chat completion"
  exit 0
else
  echo "[FAIL] no valid choices field in response: $RESPONSE"
  exit 1
fi
