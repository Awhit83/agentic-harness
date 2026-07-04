#!/usr/bin/env bash
# doctor.sh — Phase 0 environment check for the AI harness.
# Exits 0 only if all REQUIRED checks pass. OPTIONAL checks print info but never fail the run.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAIL=0

pass() { printf '  [PASS] %s\n' "$1"; }
fail() { printf '  [FAIL] %s\n' "$1"; FAIL=1; }
info() { printf '  [INFO] %s\n' "$1"; }

echo "== AI Harness doctor.sh =="

# --- Required: Python 3 ---
if command -v python3 >/dev/null 2>&1; then
  pyver="$(python3 --version 2>&1)"
  pass "python3 found ($pyver)"
else
  fail "python3 not found"
fi

# --- Required: venv exists with pytest installed ---
if [ -x "$REPO_ROOT/.venv/bin/python3" ]; then
  pass "venv present at .venv"
  if "$REPO_ROOT/.venv/bin/python3" -m pytest --version >/dev/null 2>&1; then
    pass "pytest importable in venv"
  else
    fail "pytest not installed in venv (run: .venv/bin/pip install -r requirements.txt)"
  fi
else
  fail "venv missing at .venv (run: python3 -m venv .venv)"
fi

# --- Required: git ---
if command -v git >/dev/null 2>&1; then
  pass "git found"
else
  fail "git not found"
fi

# --- Required: llama-server ---
if command -v llama-server >/dev/null 2>&1; then
  v="$(llama-server --version 2>&1 | head -1)"
  pass "llama-server found ($v)"
else
  fail "llama-server not found on PATH"
fi

# --- Required: Vulkan sees at least 2 GPUs (RX 580 + FirePro W7100) ---
if command -v vulkaninfo >/dev/null 2>&1; then
  gpu_list="$(vulkaninfo --summary 2>/dev/null | grep 'deviceName' || true)"
  gpu_count="$(printf '%s\n' "$gpu_list" | grep -c 'deviceName' || true)"
  if [ "$gpu_count" -ge 2 ]; then
    pass "vulkaninfo detects $gpu_count GPU(s):"
    printf '%s\n' "$gpu_list" | sed 's/^/           /'
  else
    fail "vulkaninfo detected fewer than 2 GPUs (found $gpu_count)"
  fi
else
  fail "vulkaninfo not found (needed for Vulkan backend on AMD GPUs)"
fi

# --- Optional: .env present (only required from Phase 1 onward) ---
if [ -f "$REPO_ROOT/.env" ]; then
  pass ".env present"
else
  info ".env not created yet (cp .env.example .env when ready)"
fi

# --- Optional: home server reachability (only relevant from Phase 4 onward) ---
if [ -f "$REPO_ROOT/.env" ]; then
  # shellcheck disable=SC1090
  set -a; source "$REPO_ROOT/.env"; set +a
fi
if [ -n "${HARNESS_HOME_SERVER_HOST:-}" ]; then
  if timeout 2 bash -c "cat < /dev/null > /dev/tcp/${HARNESS_HOME_SERVER_HOST}/${HARNESS_HOME_SERVER_RPC_PORT:-50052}" 2>/dev/null; then
    pass "home server ${HARNESS_HOME_SERVER_HOST}:${HARNESS_HOME_SERVER_RPC_PORT:-50052} reachable"
  else
    info "home server ${HARNESS_HOME_SERVER_HOST}:${HARNESS_HOME_SERVER_RPC_PORT:-50052} not reachable yet (expected until Phase 4 sets up rpc-server)"
  fi
else
  info "HARNESS_HOME_SERVER_HOST not set yet (expected until Phase 4)"
fi

echo "=========================="
if [ "$FAIL" -eq 0 ]; then
  echo "RESULT: OK (all required checks passed)"
  exit 0
else
  echo "RESULT: FAILED (see [FAIL] lines above)"
  exit 1
fi
