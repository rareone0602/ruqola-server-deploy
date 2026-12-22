#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

step() { printf '\n\033[1m── %s ──\033[0m\n' "$1"; }

resolve_bin() {
  local override="$1" name="$2"
  if [[ -n "$override" && -x "$override" ]]; then
    printf '%s\n' "$override"
    return 0
  fi
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/${name}" ]]; then
    printf '%s\n' "${VIRTUAL_ENV}/bin/${name}"
    return 0
  fi
  if [[ -x ".venv/bin/${name}" ]]; then
    printf '%s\n' ".venv/bin/${name}"
    return 0
  fi
  command -v "$name" || true
}

PYTHON="$(resolve_bin "${RUQOLA_PYTHON:-}" python3)"
PYRIGHT="$(resolve_bin "${RUQOLA_PYRIGHT:-}" pyright)"

if [[ -z "$PYTHON" ]]; then
  echo "python3 not found on PATH (override with RUQOLA_PYTHON)" >&2
  exit 1
fi

step "seam gate"
if grep -rniE --include='*.py' \
  '(#|//).*((audit|pass|wave|phase) ?[0-9a-d]? ?(p[0-3]s?|findings?|regressions?)\b|p[0-3] (fix|finding)|(per|after) (review|audit)|as requested)' \
  ruqola tests; then
  echo "seam gate failed: forbidden comment text" >&2
  exit 1
fi
if git ls-files | grep -iE '(wave_[a-z0-9]+|pass[0-9]|phase[0-9][a-z]?|post_deploy|audit_fixes|_g[0-9])[a-z0-9_]*\.(py|ts|sh)$'; then
  echo "seam gate failed: forbidden file name" >&2
  exit 1
fi

if command -v ruff >/dev/null 2>&1; then
  step "ruff"
  ruff check ruqola tests bin
fi

if [[ -n "$PYRIGHT" ]]; then
  step "pyright strict"
  "$PYRIGHT"
else
  echo "pyright not found on PATH (override with RUQOLA_PYRIGHT)" >&2
  exit 1
fi

step "pytest"
"$PYTHON" -m pytest -q

if [[ -f ruqola/gpuq/sim/benchmark.py ]]; then
  step "scheduler benchmark"
  "$PYTHON" -m ruqola.gpuq.sim.benchmark >/dev/null
fi

printf '\n\033[32mAll green.\033[0m\n'
