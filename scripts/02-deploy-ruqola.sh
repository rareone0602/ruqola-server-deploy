#!/usr/bin/env bash
# Stage 2 (post-reboot): Verify GPUs, /home quota, and /scratch mount, then apply
# Ruqola v2 from a repository checkout (or SRC_DIR), set 90G/100G quotas for existing
# human accounts, and run commissioning checks.
#
# Environment overrides:
#   SRC_DIR=/path/to/ruqola        # default: repository root containing this script
#   CONFINEMENT_TEST_USER=<user>   # non-root user for `gpuq confine` (default: $SUDO_USER)
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo bash $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${SRC_DIR:-${REPO_ROOT}}"
CONFINEMENT_TEST_USER="${CONFINEMENT_TEST_USER:-${SUDO_USER:-}}"

if [[ -z "${CONFINEMENT_TEST_USER}" || "${CONFINEMENT_TEST_USER}" == "root" ]]; then
  echo "Set CONFINEMENT_TEST_USER=<non-root-user> (e.g. CONFINEMENT_TEST_USER=alice sudo -E bash $0)." >&2
  exit 1
fi
if ! id -u "${CONFINEMENT_TEST_USER}" >/dev/null 2>&1; then
  echo "Confinement test user does not exist: ${CONFINEMENT_TEST_USER}" >&2
  exit 1
fi
if [[ ! -x "${SRC_DIR}/bin/ruqola-admin" ]]; then
  echo "Missing executable ${SRC_DIR}/bin/ruqola-admin" >&2
  exit 1
fi

step() { printf '\n==> %s\n' "$1"; }

step "1/5 Verify NVIDIA driver, persistence daemon, and NVLink topology"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found. Run scripts/01-host-prep.sh and reboot first." >&2
  exit 1
fi
systemctl start nvidia-persistenced.service || true
nvidia-smi -L
nvidia-smi topo -m

step "2/5 Verify /scratch (rw, relatime) and activate /home usrquota"
if ! mountpoint -q /scratch; then
  echo "/scratch is not mounted. Mount /scratch (or bind-mount /data/scratch -> /scratch) first." >&2
  exit 1
fi
SCRATCH_OPTS="$(findmnt -n -o OPTIONS /scratch)"
echo "/scratch mount options: ${SCRATCH_OPTS}"
if [[ ",${SCRATCH_OPTS}," == *",ro,"* ]]; then
  echo "/scratch is mounted read-only; remount rw before deploy apply." >&2
  exit 1
fi
if [[ ",${SCRATCH_OPTS}," == *",noatime,"* ]]; then
  echo "/scratch is mounted with noatime; relatime is required for 180-day retention." >&2
  exit 1
fi

QUOTA_STATUS="$(quotaon -p /home 2>/dev/null || true)"
if ! grep -qi 'user quota.*is on' <<<"${QUOTA_STATUS}"; then
  [[ -f /home/aquota.user ]] || quotacheck -cum /home
  quotaon -u /home
fi
quotaon -p /home || true

step "3/5 Apply Ruqola v2 release from ${SRC_DIR} and verify idempotency"
"${SRC_DIR}/bin/ruqola-admin" deploy apply --source "${SRC_DIR}"
/usr/local/sbin/ruqola-admin deploy plan --source "${SRC_DIR}"
nvidia-smi --query-gpu=index,name,persistence_mode --format=csv

step "4/5 Apply 90G soft / 100G hard /home quotas to existing human accounts (UID 1000..60000)"
while IFS= read -r user; do
  setquota -u "${user}" 90G 100G 0 0 /home
done < <(awk -F: '$3 >= 1000 && $3 <= 60000 {print $1}' /etc/passwd)
repquota -u -s /home

step "5/5 Run commissioning checks (doctor, confine, dry-run maintenance, quota unit, gpuq status)"
/usr/local/sbin/ruqola-admin deploy doctor
/usr/local/sbin/ruqola-admin gpuq confine --user "${CONFINEMENT_TEST_USER}"
/usr/local/sbin/ruqola-admin scratch cleanup --dry-run
/usr/local/sbin/ruqola-admin quota check --dry-run
systemctl start ruqola-quota-check.service
journalctl -u ruqola-quota-check.service -n 20 --no-pager
/usr/local/bin/gpuq status

cat <<'EOF'

====================================================================
Stage 2 complete — Ruqola v2 is live (report-only outside-GPU mode).

Remaining manual steps:
  1. Configure root-only 0600 SMTP credentials (rotated app password):
       sudo install -m 0600 -o root -g root /opt/ruqola/current/deploy/smtp.toml.example /etc/ruqola/smtp.toml
       sudo vim /etc/ruqola/smtp.toml
       sudo ruqola-admin mail test
  2. Populate GECOS subfield-5 emails for existing accounts so quota,
     scratch 166-day digest, and outside-GPU emails can be delivered:
       sudo usermod -c "Full Name,,,,user@example.edu" <username>
       sudo ruqola-admin user list
  3. Run the non-root CLI acceptance suite:
       bash scripts/03-test-gpuq.sh [--with-notify]
  4. Once a PyTorch venv exists, run the 2-GPU NCCL smoke test:
       sudo ruqola-admin gpuq smoke --user <test-user> --cards 0,1 --python /scratch/users/<test-user>/venvs/<env>/bin/python
  5. Verify cold-boot init (reboot -> deploy doctor -> gpuq smoke).
  6. Run the first live warn-only scratch baseline after GECOS emails + SMTP are set:
       sudo systemctl start ruqola-scratch-cleanup.service
       sudo journalctl -u ruqola-scratch-cleanup.service -n 30 --no-pager
  7. Optional: if users connect via shared NAT/VPN, add ignoreip in /etc/fail2ban/jail.local.
  8. When ready to enforce Rule-4 outside-GPU stopping, write usernames or '*' to:
       /etc/ruqola/enforce-users
====================================================================
EOF
