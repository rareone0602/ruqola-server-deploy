#!/usr/bin/env bash
# Stage 1 (pre-reboot): OS baseline packages, /home usrquota, optional /data -> /scratch
# bind mount, and headless NVIDIA open-kernel driver + package holds on Ubuntu 26.04 LTS.
#
# Environment overrides:
#   NVIDIA_BRANCH=620        # default: 620 (headless open-kernel server driver branch)
#   SKIP_SCRATCH_MOUNT=1     # skip configuring /data and bind-mounting /data/scratch -> /scratch
#   DATA_UUID=<ext4-uuid>    # required when SKIP_SCRATCH_MOUNT=0 (find via `blkid`)
#   SCRATCH_NOEXEC=1         # add noexec to /data mount options (default: 0)
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo bash $0" >&2
  exit 1
fi

NVIDIA_BRANCH="${NVIDIA_BRANCH:-620}"
SKIP_SCRATCH_MOUNT="${SKIP_SCRATCH_MOUNT:-0}"
SCRATCH_NOEXEC="${SCRATCH_NOEXEC:-0}"
DATA_UUID="${DATA_UUID:-}"

if [[ ! "${NVIDIA_BRANCH}" =~ ^[0-9]+$ ]]; then
  echo "Invalid NVIDIA_BRANCH: ${NVIDIA_BRANCH}" >&2
  exit 1
fi

if [[ "${SKIP_SCRATCH_MOUNT}" != "1" && -z "${DATA_UUID}" ]]; then
  echo "Set DATA_UUID=<ext4-uuid> (from blkid) or SKIP_SCRATCH_MOUNT=1." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APT_LIST="${REPO_ROOT}/deploy/apt-packages.txt"

if [[ ! -f "${APT_LIST}" ]]; then
  echo "Missing package list at ${APT_LIST}" >&2
  exit 1
fi

step() { printf '\n==> %s\n' "$1"; }

step "1/4 Install OS baseline packages (${APT_LIST})"
export DEBIAN_FRONTEND=noninteractive
apt-get update
grep -vE '^\s*(#|$)' "${APT_LIST}" | xargs apt-get install -y

if [[ -f /etc/default/quota ]]; then
  sed -i 's/^run_warnquota=.*/run_warnquota=/' /etc/default/quota
fi
systemctl enable --now fail2ban.service

step "2/4 Back up /etc/fstab and enable usrquota on /home"
FSTAB_BAK="/etc/fstab.bak.$(date -u +%Y%m%dT%H%M%SZ)"
cp -a /etc/fstab "${FSTAB_BAK}"
echo "Backed up /etc/fstab -> ${FSTAB_BAK}"

python3 - "${DATA_UUID}" "${SKIP_SCRATCH_MOUNT}" "${SCRATCH_NOEXEC}" <<'PY'
import sys
from pathlib import Path

data_uuid, skip_scratch, noexec = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
fstab = Path("/etc/fstab")
lines = fstab.read_text(encoding="utf-8").splitlines()
out: list[str] = []
home_updated = False
has_data = False
has_scratch = False

for line in lines:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        out.append(line)
        continue
    parts = stripped.split()
    if len(parts) >= 4:
        mp = parts[1]
        if mp == "/home":
            opts = parts[3].split(",")
            if "usrquota" not in opts:
                opts.append("usrquota")
                parts[3] = ",".join(opts)
                line = " ".join(parts)
            home_updated = True
        elif mp == "/data":
            has_data = True
        elif mp == "/scratch":
            has_scratch = True
    out.append(line)

if not home_updated:
    raise SystemExit("ERROR: /home entry not found in /etc/fstab")

if not skip_scratch:
    data_opts = "defaults,relatime,nosuid,nodev,noexec,nofail" if noexec else "defaults,relatime,nosuid,nodev,nofail"
    if not has_data:
        out.append("# Dedicated scratch/data array")
        out.append(f"UUID={data_uuid} /data ext4 {data_opts} 0 2")
    if not has_scratch:
        out.append("/data/scratch /scratch none bind,x-systemd.requires-mounts-for=/data,nofail 0 0")

fstab.write_text("\n".join(out) + "\n", encoding="utf-8")
PY

systemctl daemon-reload

if mount -o remount,usrquota /home; then
  QUOTA_STATUS="$(quotaon -p /home 2>/dev/null || true)"
  if ! grep -qi 'user quota.*is on' <<<"${QUOTA_STATUS}"; then
    [[ -f /home/aquota.user ]] || quotacheck -cum /home
    quotaon -u /home
  fi
  quotaon -p /home || true
else
  echo "Note: /home usrquota remount deferred until reboot (02-deploy-ruqola.sh will activate it)."
fi

step "3/4 Configure /data (rw,relatime) and bind-mount /data/scratch -> /scratch"
if [[ "${SKIP_SCRATCH_MOUNT}" == "1" ]]; then
  echo "SKIP_SCRATCH_MOUNT=1 set; leaving /data and /scratch untouched."
else
  mkdir -p /data
  if [[ ! -e "/dev/disk/by-uuid/${DATA_UUID}" ]]; then
    echo "Expected disk UUID ${DATA_UUID} not found under /dev/disk/by-uuid/" >&2
    exit 1
  fi
  if mountpoint -q /data; then
    DATA_OPTS="$(findmnt -n -o OPTIONS /data)"
    if [[ "${SCRATCH_NOEXEC}" == "1" ]]; then
      mount -o remount,rw,relatime,nosuid,nodev,noexec /data
    elif [[ ",${DATA_OPTS}," == *",ro,"* || ",${DATA_OPTS}," == *",noexec,"* || ",${DATA_OPTS}," == *",noatime,"* ]]; then
      mount -o remount,rw,relatime,nosuid,nodev,exec /data
    fi
  else
    mount /data
  fi
  if [[ ! -d /data/scratch ]]; then
    echo "Expected directory /data/scratch missing after mounting /data" >&2
    exit 1
  fi
  if [[ -L /scratch ]]; then
    echo "Replacing /scratch symlink ($(readlink /scratch)) with bind mount /data/scratch -> /scratch"
    rm /scratch && mkdir -p /scratch && mount /scratch
  else
    mkdir -p /scratch
    if ! mountpoint -q /scratch; then
      mount /scratch
    fi
  fi
  for m in /home /data /scratch; do
    findmnt -o TARGET,SOURCE,FSTYPE,OPTIONS "$m"
  done
fi
findmnt --verify --tab-file /etc/fstab

step "4/4 Install headless NVIDIA ${NVIDIA_BRANCH}-server-open driver + hold kernel/driver packages"
KREL="$(uname -r)"
apt-mark hold linux-generic linux-image-generic linux-headers-generic
apt-get install -y \
  "linux-modules-nvidia-${NVIDIA_BRANCH}-server-open-${KREL}" \
  "linux-modules-nvidia-${NVIDIA_BRANCH}-server-open-generic" \
  "nvidia-headless-no-dkms-${NVIDIA_BRANCH}-server-open" \
  "nvidia-utils-${NVIDIA_BRANCH}-server" \
  nvidia-modprobe

systemctl enable nvidia-persistenced.service || true

HOLD_CANDIDATES=(
  linux-generic
  linux-image-generic
  linux-headers-generic
  "linux-modules-nvidia-${NVIDIA_BRANCH}-server-open-generic"
  "linux-modules-nvidia-${NVIDIA_BRANCH}-server-open-${KREL}"
  "nvidia-headless-no-dkms-${NVIDIA_BRANCH}-server-open"
  "nvidia-utils-${NVIDIA_BRANCH}-server"
  "nvidia-compute-utils-${NVIDIA_BRANCH}-server"
  "libnvidia-compute-${NVIDIA_BRANCH}-server"
  "libnvidia-cfg1-${NVIDIA_BRANCH}-server"
  "nvidia-kernel-common-${NVIDIA_BRANCH}-server"
  "nvidia-kernel-source-${NVIDIA_BRANCH}-server-open"
)
INSTALLED_TO_HOLD=()
for pkg in "${HOLD_CANDIDATES[@]}"; do
  if dpkg-query -W -f='${Status}\n' "${pkg}" 2>/dev/null | grep -q '^install ok installed$'; then
    INSTALLED_TO_HOLD+=("${pkg}")
  fi
done
if [[ "${#INSTALLED_TO_HOLD[@]}" -gt 0 ]]; then
  apt-mark hold "${INSTALLED_TO_HOLD[@]}"
fi

cat <<EOF

====================================================================
Stage 1 complete.
Next steps:
  1. Reboot to replace nouveau with the NVIDIA ${NVIDIA_BRANCH}-server-open driver
     and verify clean /etc/fstab mounts:
       sudo reboot
  2. After reboot, run Stage 2:
       sudo bash ${SCRIPT_DIR}/02-deploy-ruqola.sh
====================================================================
EOF
