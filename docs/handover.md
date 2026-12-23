# Ruqola Operator Handover Guide

Concise day-to-day administration reference for anyone taking over operations of the Ruqola GPU server (Ubuntu 26.04 LTS, 4× NVIDIA H200 NVL, Ruqola v2).

For clean OS provisioning from scratch, see [`docs/day0-rebuild.md`](day0-rebuild.md). For lab user documentation, see [`docs/index.html`](index.html) (published via GitHub Pages).

---

## 1. Host Layout

| Path | Purpose |
|---|---|
| `/opt/ruqola/current` | Symlink to active immutable release under `/opt/ruqola/releases/<rev>` |
| `/usr/local/bin/gpuq` | User GPU queue CLI (`python3 -I` wrapper into `/opt/ruqola/current`) |
| `/usr/local/sbin/ruqola-admin` | Root-only administration CLI |
| `/etc/ruqola/smtp.toml` | Root-only `0600` STARTTLS SMTP config + `admin_email` (string or list) |
| `/etc/ruqola/enforce-users` | Outside-GPU enforcement opt-in (`*` for all users, or whitespace-separated logins; absent = report-only) |
| `/etc/systemd/system/nvidia-persistenced.service.d/ruqola.conf` | Managed drop-in that keeps GPU persistence mode enabled |
| `/etc/profile.d/ruqola.sh` & `/etc/environment` | Managed CUDA/cache environment defaults |
| `/var/lib/gpuq/queue.db` | Root-only SQLite WAL state for `gpuqd` (never copy directly while writing) |
| `/var/lib/gpuq-public/usage-gpuqd.jsonl` | World-readable sanitized job ledger read by `gpuq history` |
| `/var/lib/ruqola/` | Scratch cleanup state (`state.db`), quota alert state, monthly deletion manifests |
| `/var/backups/ruqola/` | Timestamped `deploy apply` backups (with `PROVENANCE`) and offboarded user archives |

All operational constants (48 h runtime cap, 7-day fair-share half-life, 8 h FIFO promotion, 90G/100G `/home` quotas, 180/166-day `/scratch` retention, 90%/95% disk alerts) live in a single source of truth: [`ruqola/policy.py`](../ruqola/policy.py).

---

## 2. Routine Administration

### Health & Status

```bash
sudo ruqola-admin deploy doctor        # 17-point host, mount, quota, unit, SMTP, and GPU check
gpuq status                            # live GPU holders, running jobs, queue, outside GPU use
systemctl list-timers 'ruqola-*'       # verify nightly scratch cleanup & daily quota check timers
sudo ruqola-admin mail test            # verify STARTTLS SMTP delivery to admin_email
```

### Onboarding & Offboarding Users

Always use `ruqola-admin user` so GECOS subfield-5 email, `scratch-users` group membership, `/scratch/users/<user>`, and `/home` quotas (`90G` soft / `100G` hard) stay consistent:

```bash
# Add a user with generated provisional password (forces change on first login):
sudo ruqola-admin user add --single alice --fullname "Alice Smith" --email alice@example.edu --generate-password

# Or add with an SSH public key (password login stays locked):
sudo ruqola-admin user add --single alice --fullname "Alice Smith" --email alice@example.edu --ssh-key "ssh-ed25519 AAAA..."

# List users and verify GECOS subfield-5 emails:
sudo ruqola-admin user list

# Fix or update an existing user's GECOS email:
sudo usermod -c "Alice Smith,,,,alice@example.edu" alice

# Offboard a user (locks account, drains active/queued gpuq jobs, archives data):
sudo ruqola-admin user del --single alice
# For very large accounts whose data will not fit on /var, archive manually first then run:
sudo ruqola-admin user del --single alice --no-backup --yes
```

### Home Quotas & Scratch Cleanup

```bash
sudo repquota -u -s /home                         # check all users' /home usage vs 90G/100G limits
sudo ruqola-admin quota check --dry-run           # preview quota & filesystem alerts
sudo ruqola-admin scratch cleanup --dry-run       # preview 166-day warnings & 180-day deletions
```

Notes:
- `/scratch/datasets/` is permanently exempt from 180-day cleanup.
- Any user without a valid GECOS subfield-5 email is skipped for scratch deletion (never silently deleted without notice).
- After a warning gap > 7 days or immediately after `user add`, the next nightly pass runs warn-only so users always get advance notice.

### Outside-GPU Enforcement (`/etc/ruqola/enforce-users`)

`gpuqd` reads `/etc/ruqola/enforce-users` dynamically on every poll cycle (no restart required):
- **Enforce for all human user-slice logins:** `echo '*' | sudo tee /etc/ruqola/enforce-users`
- **Temporarily drop back to report-only:** `sudo touch /etc/ruqola/report-only` (or remove `/etc/ruqola/enforce-users`)
- **Enforce for specific users only:** write whitespace-separated usernames to `/etc/ruqola/enforce-users` (and ensure `/etc/ruqola/report-only` does not exist).

---

## 3. Deploying Updates & Rollback

### Upgrade Ruqola

```bash
# From a verified checkout of this repository:
./check.sh                                                # run local test/typecheck suite first
sudo ./bin/ruqola-admin deploy plan --source .            # preview exact file/unit changes
sudo ./bin/ruqola-admin deploy apply --source .           # atomically stage release & flip symlink
sudo ruqola-admin deploy doctor                           # verify live state
```

### Rollback

Every `deploy apply` keeps previous releases under `/opt/ruqola/releases/` and archives overwritten host files under `/var/backups/ruqola/deploy/<timestamp>/`. To roll back:

```bash
ls -lt /opt/ruqola/releases/
sudo /opt/ruqola/releases/<prev>/bin/ruqola-admin deploy apply --source /opt/ruqola/releases/<prev>
sudo ruqola-admin deploy doctor
```

---

## 4. Kernel & NVIDIA Driver Maintenance

Kernel and NVIDIA driver packages are pinned with `apt-mark hold` so unattended upgrades cannot disrupt active training jobs or create kernel/module mismatches.

To inspect currently held packages:

```bash
apt-mark showhold
```

When upgrading the kernel or NVIDIA driver (perform only during an idle window with zero running `gpuq` jobs):
1. Check `gpuq status` is empty.
2. Unhold the pinned kernel and NVIDIA packages (`sudo apt-mark unhold ...`).
3. Upgrade and install the matching `linux-modules-nvidia-<branch>-server-open-<krel>` package.
4. Re-hold the kernel and NVIDIA packages (`sudo apt-mark hold ...`).
5. Reboot, then verify:
   ```bash
   sudo ruqola-admin deploy doctor
   nvidia-smi --query-gpu=index,name,persistence_mode --format=csv
   sudo ruqola-admin gpuq confine --user <test-user>
   sudo ruqola-admin gpuq smoke --user <test-user> --cards 0,1 --python <pytorch-python>
   ```

---

## 5. Commissioning & Verification Scripts (`scripts/`)

| Script | Scope | Purpose |
|---|---|---|
| [`scripts/01-host-prep.sh`](../scripts/01-host-prep.sh) | Root, pre-reboot | OS baseline packages, `/home` `usrquota`, optional `/data`→`/scratch` mount, NVIDIA open-kernel driver + package holds |
| [`scripts/02-deploy-ruqola.sh`](../scripts/02-deploy-ruqola.sh) | Root, post-reboot | Verify GPUs/mounts/quotas, run `deploy apply`, set `90G`/`100G` quotas, run `doctor` + `confine` + dry-runs |
| [`scripts/03-test-gpuq.sh`](../scripts/03-test-gpuq.sh) | Non-root user | Live end-to-end `gpuq` CLI acceptance suite (no PyTorch needed; supports `--with-notify`) |
| [`scripts/04-send-credentials.py`](../scripts/04-send-credentials.py) | Root | Dry-run-by-default provisional password & `ssh-copy-id` mailer reading `/root/initial-passwords.txt` |

---

## 6. Troubleshooting Quick Reference

```bash
# Daemon logs and live socket state
sudo journalctl -u gpuqd.service -n 100 --no-pager
gpuq status --json

# Scheduled job logs
sudo journalctl -u ruqola-scratch-cleanup.service -n 60 --no-pager
sudo journalctl -u ruqola-quota-check.service -n 60 --no-pager

# GPU persistence daemon & device nodes
systemctl status nvidia-persistenced.service --no-pager
ls -l /dev/nvidia*

# SSH ban status (if a user is locked out by fail2ban)
sudo fail2ban-client status sshd
sudo fail2ban-client set sshd unbanip <ip>
```
