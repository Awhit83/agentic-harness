#!/usr/bin/env bash
# smoke_test_2gpu_split.sh — Phase 3 DoD test.
# Loads the local-test model (Ornith-1.0-9B) split across both local GPUs
# (RX 580 + FirePro W7100) via layer split mode, verifies both GPUs receive
# layers and both show non-trivial VRAM usage during generation.
#
# IMPORTANT: do NOT pass --device Vulkan0,Vulkan1 explicitly — testing showed
# this causes llama.cpp to load the entire model onto Vulkan0 only. Omitting
# --device lets both auto-detected devices participate in the -sm layer split.
#
# Usage: scripts/smoke_test_2gpu_split.sh [port]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8081}"
MODEL="$REPO_ROOT/models/ornith-1.0-9b-Q5_K_M.gguf"
LOGFILE="$(mktemp)"

if [ ! -f "$MODEL" ]; then
  echo "[FAIL] model not found at $MODEL (run Phase 1 acquisition first)"
  exit 1
fi

echo "== smoke test: 2-GPU layer split on port $PORT =="

llama-server -m "$MODEL" --port "$PORT" -ngl 999 -sm layer -ts 1,1 -v > "$LOGFILE" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

# Poll health AND a real completion, since /health can report ok before the
# warmup pass (which can take minutes on a large context) has finished.
READY=0
for _ in $(seq 1 60); do
  if curl -s "http://127.0.0.1:${PORT}/health" 2>/dev/null | grep -q ok; then
    if curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"ping"}],"max_tokens":3}' \
      | grep -q '"choices"'; then
      READY=1
      break
    fi
  fi
  sleep 5
done

if [ "$READY" -ne 1 ]; then
  echo "[FAIL] server did not become healthy/responsive within 300s"
  tail -60 "$LOGFILE"
  exit 1
fi

# Verify layer split across both devices in the startup log.
V0_LAYERS="$(grep -c 'assigned to device Vulkan0' "$LOGFILE" || true)"
V1_LAYERS="$(grep -c 'assigned to device Vulkan1' "$LOGFILE" || true)"

if [ "${V0_LAYERS:-0}" -eq 0 ] || [ "${V1_LAYERS:-0}" -eq 0 ]; then
  echo "[FAIL] layer split did not include both devices (Vulkan0=$V0_LAYERS, Vulkan1=$V1_LAYERS)"
  exit 1
fi
echo "[PASS] layers split across both devices (Vulkan0=$V0_LAYERS layers, Vulkan1=$V1_LAYERS layers)"

RESPONSE="$(curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Reply with just the word OK"}],"max_tokens":10}')"

if printf '%s' "$RESPONSE" | grep -q '"choices"'; then
  echo "[PASS] chat completion returned valid JSON"
else
  echo "[FAIL] no valid choices field in response: $RESPONSE"
  exit 1
fi

# Cross-check both GPUs actually hold nontrivial VRAM (evidence of real split,
# not just log claims). Card indices are hardware-specific to this machine:
# card0 = FirePro W7100 (Vulkan1), card3 = RX 580 (Vulkan0).
V_CARD0="$(cat /sys/class/drm/card0/device/mem_info_vram_used 2>/dev/null || echo 0)"
V_CARD3="$(cat /sys/class/drm/card3/device/mem_info_vram_used 2>/dev/null || echo 0)"
echo "[INFO] VRAM used: card0(FirePro)=${V_CARD0} bytes, card3(RX580)=${V_CARD3} bytes"
if [ "${V_CARD0:-0}" -lt 1000000000 ] || [ "${V_CARD3:-0}" -lt 1000000000 ]; then
  echo "[FAIL] one of the GPUs shows implausibly low VRAM usage for a real split (expected >1GB each)"
  exit 1
fi
echo "[PASS] both GPUs show >1GB VRAM in use"

exit 0
