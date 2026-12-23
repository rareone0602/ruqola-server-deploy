#!/usr/bin/env bash
# Stage 3: End-to-end live test suite for `gpuq` CLI <-> `gpuqd.service`.
#
# Runs as a regular (non-root) user — no PyTorch required (uses nvidia-smi + libcuda.so.1
# via Python stdlib ctypes). Cleans up all test jobs on exit.
#
# Usage:
#   bash scripts/03-test-gpuq.sh [--with-notify]
#
# For the root-only systemd confinement + PTY + deadline smoke checks (7/8 without PyTorch):
#   sudo ruqola-admin gpuq smoke --user <test-user> --cards 0,1 \
#     --only identity,cuda,smi,stop,deadline,detached,shell
set -euo pipefail

if [[ "${EUID}" -eq 0 ]]; then
  echo "Run as a regular (non-root) user, not root." >&2
  exit 1
fi

WITH_NOTIFY=0
if [[ "${1:-}" == "--with-notify" ]]; then
  WITH_NOTIFY=1
elif [[ -n "${1:-}" ]]; then
  echo "Usage: bash $0 [--with-notify]" >&2
  exit 2
fi

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
TRACKED_JOBS=()

pass() { printf 'PASS  %s\n' "$1"; PASS_COUNT=$((PASS_COUNT + 1)); }
fail() { printf 'FAIL  %s\n' "$1" >&2; FAIL_COUNT=$((FAIL_COUNT + 1)); }
skip() { printf 'SKIP  %s\n' "$1"; SKIP_COUNT=$((SKIP_COUNT + 1)); }

cleanup() {
  if [[ "${#TRACKED_JOBS[@]}" -gt 0 ]]; then
    gpuq kill "${TRACKED_JOBS[@]}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

wait_for_state() {
  # wait_for_state <job_id> <running|queued|gone> [timeout_s]
  local jid="$1" want="$2" timeout_s="${3:-30}"
  local deadline=$((SECONDS + timeout_s))
  while (( SECONDS < deadline )); do
    local cur
    cur="$(gpuq status --json | python3 -c '
import json, sys
jid = int(sys.argv[1])
d = json.load(sys.stdin)
if any(j["job"] == jid for j in d.get("running", [])):
    print("running")
elif any(j["job"] == jid for j in d.get("queue", [])):
    print("queued")
else:
    print("gone")
' "${jid}")"
    if [[ "${cur}" == "${want}" ]]; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

CUDA_PROBE='
import ctypes, os, pwd, subprocess, sys
want_n = int(sys.argv[1])
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
)
uuids = [line.strip() for line in out.splitlines() if line.strip()]
assert len(uuids) == want_n and len(set(uuids)) == want_n, f"smi uuids={uuids!r} want={want_n}"
lib = ctypes.CDLL("libcuda.so.1")
rc = lib.cuInit(0)
assert rc == 0, f"cuInit failed: {rc}"
cnt = ctypes.c_int(-1)
rc = lib.cuDeviceGetCount(ctypes.byref(cnt))
assert rc == 0 and cnt.value == want_n, f"cuDeviceGetCount rc={rc} cnt={cnt.value} want={want_n}"
print(f"OK n={cnt.value} user={pwd.getpwuid(os.getuid()).pw_name} cwd={os.getcwd()}")
'

printf '==> 1/8 Preflight: gpuq status --json\n'
STATUS_JSON="$(gpuq status --json)"
TOTAL_CARDS="$(python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d.get("ok") is True, d
assert d.get("driver") is True, d
print(len(d["cards"]))
' <<<"${STATUS_JSON}")"
IDLE_ALL="$(python3 -c '
import json, sys
d = json.load(sys.stdin)
idle = (not d.get("running")) and (not d.get("queue")) and all(not c["holders"] for c in d["cards"])
print("1" if idle else "0")
' <<<"${STATUS_JSON}")"
if (( TOTAL_CARDS >= 1 )); then
  pass "preflight: gpuqd online (${TOTAL_CARDS} GPUs, all_idle=${IDLE_ALL})"
else
  fail "preflight: expected >=1 GPUs, got ${TOTAL_CARDS}"
  exit 1
fi

printf '\n==> 2/8 1-GPU attached submit (identity, cwd, env, nvidia-smi, CUDA ctypes)\n'
if OUT="$(GPUQ_TEST_TOKEN="ruqola-ok" gpuq submit --name test-1gpu -- python3 -c "
import os, sys
assert os.environ.get('GPUQ_TEST_TOKEN') == 'ruqola-ok', os.environ.get('GPUQ_TEST_TOKEN')
${CUDA_PROBE}
" 1 2>&1)" && grep -q "OK n=1 user=${USER} cwd=${PWD}" <<<"${OUT}"; then
  pass "1-GPU attached submit (env + cwd + nvidia-smi + libcuda)"
else
  echo "${OUT}" >&2
  fail "1-GPU attached submit"
fi

printf '\n==> 3/8 Non-zero exit code propagation\n'
set +e
gpuq submit --name test-exit -- sh -c 'exit 7' >/dev/null 2>&1
RC=$?
set -e
if [[ "${RC}" -eq 7 ]]; then
  pass "exit code propagation (rc=7)"
else
  fail "exit code propagation (expected 7, got ${RC})"
fi

printf '\n==> 4/8 2-GPU attached submit (-g 2)\n'
if (( TOTAL_CARDS >= 2 )); then
  if OUT="$(gpuq submit -g 2 --name test-2gpu -- python3 -c "${CUDA_PROBE}" 2 2>&1)" \
      && grep -q "OK n=2 user=${USER}" <<<"${OUT}"; then
    pass "2-GPU attached submit (nvidia-smi + libcuda see 2 distinct GPUs)"
  else
    echo "${OUT}" >&2
    fail "2-GPU attached submit"
  fi
else
  skip "2-GPU attached submit (only ${TOTAL_CARDS} GPU present)"
fi

printf '\n==> 5/8 Detached submit + log file (~/gpuq-logs)\n'
DETACH_OUT="$(gpuq submit --detach --name test-detach -- sh -c 'echo DETACHED_MARKER; nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l' 2>&1)"
DETACH_ID="$(sed -nE 's/.*job ([0-9]+).*/\1/p' <<<"${DETACH_OUT}" | head -n 1)"
if [[ -n "${DETACH_ID}" ]]; then
  TRACKED_JOBS+=("${DETACH_ID}")
  LOG_PATH="${HOME}/gpuq-logs/${DETACH_ID}.log"
  if wait_for_state "${DETACH_ID}" gone 30 && [[ -f "${LOG_PATH}" ]] \
      && grep -q "DETACHED_MARKER" "${LOG_PATH}"; then
    pass "detached submit + log (${LOG_PATH})"
  else
    echo "${DETACH_OUT}" >&2
    [[ -f "${LOG_PATH}" ]] && cat "${LOG_PATH}" >&2
    fail "detached submit + log"
  fi
else
  echo "${DETACH_OUT}" >&2
  fail "detached submit: could not parse job id"
fi

printf '\n==> 6/8 Queueing + why + same-user --devices co-scheduling + kill\n'
if [[ "${IDLE_ALL}" -eq 1 ]]; then
  HOLD_OUT="$(gpuq submit -g "${TOTAL_CARDS}" --detach --name test-hold -- sleep 90 2>&1)"
  HOLD_ID="$(sed -nE 's/.*job ([0-9]+).*/\1/p' <<<"${HOLD_OUT}" | head -n 1)"
  TRACKED_JOBS+=("${HOLD_ID}")
  if [[ -n "${HOLD_ID}" ]] && wait_for_state "${HOLD_ID}" running 20; then
    WAIT_OUT="$(gpuq submit -g 1 --detach --name test-wait -- echo SHOULD_NOT_RUN 2>&1)"
    WAIT_ID="$(sed -nE 's/.*job ([0-9]+).*/\1/p' <<<"${WAIT_OUT}" | head -n 1)"
    TRACKED_JOBS+=("${WAIT_ID}")
    if [[ -n "${WAIT_ID}" ]] && wait_for_state "${WAIT_ID}" queued 15; then
      WHY_OUT="$(gpuq why "${WAIT_ID}" 2>&1 || true)"
      if [[ -n "${WHY_OUT}" ]]; then
        pass "queueing + gpuq why (hold=${HOLD_ID}, queued=${WAIT_ID})"
      else
        fail "gpuq why returned empty output"
      fi

      # Same-user --devices 0 skips the queue and co-schedules on our held card 0.
      if JOIN_OUT="$(gpuq submit --devices 0 -m 2 --name test-join -- python3 -c "${CUDA_PROBE}" 1 2>&1)" \
          && grep -q "OK n=1 user=${USER}" <<<"${JOIN_OUT}"; then
        pass "same-user --devices 0 co-scheduling skipped queue"
      else
        echo "${JOIN_OUT}" >&2
        fail "same-user --devices 0 co-scheduling"
      fi

      gpuq kill "${WAIT_ID}" "${HOLD_ID}" >/dev/null
      if wait_for_state "${WAIT_ID}" gone 15 && wait_for_state "${HOLD_ID}" gone 20; then
        pass "gpuq kill cancelled queued job and stopped running holder"
      else
        fail "gpuq kill did not clear jobs in time"
      fi
    else
      echo "${WAIT_OUT}" >&2
      fail "waiter job did not enter queue"
    fi
  else
    echo "${HOLD_OUT}" >&2
    fail "holder job did not start on all ${TOTAL_CARDS} GPUs"
  fi
else
  skip "all-GPU hold/queue/why/--devices test (cards are currently busy)"
fi

printf '\n==> 7/8 Refuse --devices on unheld card\n'
if [[ "${IDLE_ALL}" -eq 1 ]]; then
  if gpuq submit --devices 0 -m 2 --name test-bad-dev -- true >/dev/null 2>&1; then
    fail "expected --devices 0 on unheld card to be refused"
  else
    pass "refused --devices 0 on unheld card"
  fi
else
  skip "refuse --devices check (cards busy)"
fi

printf '\n==> 8/8 Fair-share + ledger history (and optional --notify)\n'
if gpuq share --json | python3 -c '
import json, os, sys
d = json.load(sys.stdin)
assert d.get("ok") is True and d.get("you") == os.environ["USER"], d
' && gpuq history -n 20 --json | python3 -c '
import json, sys
rows = [json.loads(line) for line in sys.stdin if line.strip()]
assert len(rows) >= 1, "expected at least one ledger record"
'; then
  pass "gpuq share --json + gpuq history --json"
else
  fail "gpuq share / history"
fi

if [[ "${WITH_NOTIFY}" -eq 1 ]]; then
  if gpuq submit --notify --name test-notify -- true >/dev/null 2>&1; then
    pass "--notify submit completed (check your inbox if GECOS email is set)"
  else
    fail "--notify submit"
  fi
fi

printf '\n============================================\n'
printf 'Summary: %d PASS, %d FAIL, %d SKIP\n' "${PASS_COUNT}" "${FAIL_COUNT}" "${SKIP_COUNT}"
gpuq status
(( FAIL_COUNT == 0 ))
