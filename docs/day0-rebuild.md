# Ruqola Day-0 Rebuild Runbook (Ubuntu 26.04 LTS)

Concise operator runbook for provisioning a clean Ubuntu 26.04 LTS installation on Mjölnir (`wsserver1`: 4× NVIDIA H200 NVL, 256 logical CPUs, 755 GiB RAM) with Ruqola v2.

## Host Design Decisions

- **No Docker:** Do not install Docker or containerd. `gpuqd` isolates every GPU job in a transient systemd service under `gpuq.slice` with `DevicePolicy=closed` and explicit NVIDIA device minors. A host container daemon can bypass GPU confinement and interfere with cgroup management.
- **Deferred `msmtp-mta` decision:** `msmtp`, `msmtp-mta`, and `ssmtp` are intentionally omitted from `deploy/apt-packages.txt`. Ruqola sends all operational emails directly via Python stdlib `smtplib` (STARTTLS) using `/etc/ruqola/smtp.toml`: user notices (queue events, Rule-4 outside-GPU alerts, 166-day scratch digests, home quota reminders) and rate-limited `admin_email` alerts (`gpuqd` dispatch paused >= 5 min, `/`, `/home`, `/var`, or `/scratch` disk >= 90%/95%, scratch cleanup circuit breaker or errors). Installing a system MTA (`msmtp-mta`) is deferred and only needed if non-Ruqola OS utilities (such as `cron` or `unattended-upgrades`) later require `/usr/sbin/sendmail`.
- **Single-source policy & privacy:** All paths, quotas (`90G`/`100G`), disk alert thresholds (`90%`/`95%`), scratch retention (`180`/`166` days with a single-row `last_warn_ok_ts` grace guard in `state.db`), environment variables (`CUDA_HOME`, `/usr/local/cuda/bin` on `PATH`, `OMP_NUM_THREADS=8`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `PYTHONUNBUFFERED=1`, plus per-user scratch cache defaults in `/etc/profile.d/ruqola.sh`), and scheduler limits (`48 h` runtime, `7`-day half-life, `8 h` FIFO promotion) are versioned in `ruqola/policy.py` and rendered by `ruqola-admin deploy apply`. Public command text in `gpuq status` and `/var/lib/gpuq-public/usage-gpuqd.jsonl` is sanitized to executable + script/module name (omitting CLI flags and inline secrets; full `argv` remains private in root-only `/var/lib/gpuq/queue.db`).

---

## 1. OS Baseline Packages

Install the Ubuntu 26.04 LTS baseline defined in `deploy/apt-packages.txt`:

```bash
sudo apt-get update
grep -vE '^\s*(#|$)' deploy/apt-packages.txt | xargs sudo apt-get install -y
```

Confirm `python3 --version` is Python 3.12+ (Ubuntu 26.04 ships Python 3.14) and enable automatic security updates (`unattended-upgrades`) and SSH protection (`fail2ban`). If the lab connects through a shared NAT or VPN, add that egress CIDR/IP to `ignoreip` in `/etc/fail2ban/jail.local` so failed logins from one user do not lock out the whole lab.

---

## 2. NVIDIA Driver, CUDA Toolkit, and Package Hold

1. Install the headless NVIDIA datacenter open-kernel driver, prebuilt kernel module, `nvidia-utils` (`nvidia-smi`), `nvidia-persistenced` (provided by `nvidia-compute-utils`), `nvidia-modprobe` (used by `gpuqd.service` to preload `/dev/nvidia-uvm`), and the CUDA toolkit under `/usr/local/cuda`, then reboot so `nouveau` is replaced:

```bash
sudo apt-get install -y \
  linux-modules-nvidia-620-server-open-generic \
  nvidia-headless-no-dkms-620-server-open \
  nvidia-utils-620-server \
  nvidia-modprobe
sudo reboot
```
2. Start `nvidia-persistenced.service` so GPU device nodes stay initialized before `gpuqd.service` starts (`Wants=nvidia-persistenced.service` and `After=nvidia-persistenced.service`, which keeps Ubuntu 26.04's static `StopWhenUnneeded=true` unit active across cold reboots). Ubuntu 26.04's packaged unit starts with `--no-persistence-mode`; `ruqola-admin deploy apply` in §4 installs `/etc/systemd/system/nvidia-persistenced.service.d/ruqola.conf` to drop `--no-persistence-mode` and restarts the daemon so persistence mode is active:

```bash
sudo systemctl start nvidia-persistenced.service
nvidia-smi
nvidia-smi topo -m   # expect 4x NVIDIA H200 NVL linked via NV6
```

3. Pin the installed NVIDIA driver, kernel module, and CUDA packages so unattended upgrades cannot disrupt active training jobs or mismatch the running kernel (if using prebuilt non-DKMS NVIDIA kernel modules, also hold the kernel meta-package such as `linux-image-generic` / `linux-generic`):

```bash
# Inspect exact installed package names first, then hold them:
dpkg -l | awk '/nvidia|cuda/ {print $2}'
sudo apt-mark hold <nvidia-driver-pkg> <nvidia-dkms-or-kernel-pkg> <cuda-toolkit-pkg>
```

---

## 3. Filesystems, Quotas, and `scratch-users` Group

### 3a. `/scratch` Mount and Directory Tree

Mount the dedicated scratch array at `/scratch` in `/etc/fstab` with `rw,relatime` (or bind-mount `/data/scratch` to `/scratch` if the 14 TB array is mounted at `/data` with `rw,relatime`). **Do not** use `noatime` or `ro`: the 180-day scratch retention policy checks both `atime` and `ctime` and `deploy apply` writes `/scratch/README.txt`.

```bash
findmnt -o TARGET,SOURCE,FSTYPE,OPTIONS /scratch

sudo groupadd -f scratch-users
sudo install -d -m 0755 -o root -g root          /scratch/users
sudo install -d -m 2775 -o root -g scratch-users /scratch/shared
sudo install -d -m 2775 -o root -g scratch-users /scratch/datasets
sudo install -d -m 1777 -o root -g root          /scratch/temp
```

### 3b. `/home` User Quota (`usrquota`)

Enable user quotas on the `/home` filesystem in `/etc/fstab` by adding `usrquota` to the `/home` mount options (or `/` if `/home` is not a separate mount, matching `QuotaPolicy.mount_point` in `ruqola/policy.py`), then activate quotas:

```bash
sudo mount -o remount /home
sudo quotacheck -cum /home
sudo quotaon -u /home
sudo repquota -as
```

Ensure the stock Debian/Ubuntu `warnquota` cron job is disabled (`/etc/default/quota`: leave `run_warnquota=` empty). Ruqola runs `ruqola-quota-check.timer` daily at `08:00` (+ 15 min jitter).

---

## 4. Deploy Ruqola (3-Step Commissioning)

Run these three steps from a verified checkout of the `ruqola` v2 repository (or use the helper scripts in `scripts/01-host-prep.sh`, `scripts/02-deploy-ruqola.sh`, `scripts/03-test-gpuq.sh`, and `scripts/04-send-credentials.py`).

### Step 1 — Apply Release and System Configuration

```bash
sudo ./bin/ruqola-admin deploy apply
```

This atomically:
- Stages an immutable release under `/opt/ruqola/releases/<rev>` and flips `/opt/ruqola/current`.
- Installs `/usr/local/bin/gpuq` and `/usr/local/sbin/ruqola-admin`.
- Renders, enables, and starts `gpuqd.service` (pulling in and ordered after `nvidia-persistenced.service` via `Wants=`/`After=` and `/home` + `/scratch` mounts via `RequiresMountsFor=/home /scratch`), `ruqola-scratch-cleanup.timer`, and `ruqola-quota-check.timer` (along with their oneshot services).
- Installs `/etc/systemd/system/nvidia-persistenced.service.d/ruqola.conf` (removing Ubuntu's `--no-persistence-mode` flag and restarting `nvidia-persistenced.service` if active), `/etc/tmpfiles.d/ruqola.conf`, `/etc/needrestart/conf.d/ruqola.conf` (so Ubuntu `needrestart` never restarts running `gpuq-job-*.service` units during upgrades), `/etc/profile.d/ruqola.sh` (per-user scratch defaults for `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_XET_CACHE`, `TORCH_HOME`, and `PIP_CACHE_DIR` while keeping `HF_HOME` and `uv` cache in `~`), `/scratch/README.txt`, and idempotently merges `/etc/environment` (`CUDA_HOME`, `/usr/local/cuda/bin` on `PATH`, `OMP_NUM_THREADS=8`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `PYTHONUNBUFFERED=1`).
- Retires legacy host scripts and units defined in `RETIRED_HOST_PATTERNS` (archiving overwritten or retired files under `/var/backups/ruqola/deploy/<timestamp>/`).

### Step 2 — Configure Root-Only SMTP Relay (`0600`)

```bash
sudo install -m 0600 -o root -g root deploy/smtp.toml.example /etc/ruqola/smtp.toml
sudo vim /etc/ruqola/smtp.toml
```

Required invariants:
- Ownership `root:root` and permissions `0600` (Ruqola refuses looser permissions).
- Fill in `host`, `port` (`587`, STARTTLS), `username`, rotated app `password`, `from_addr`, and `admin_email` (comma-separated string or TOML array for multiple admins).
- Without `/etc/ruqola/smtp.toml`, mail is cleanly disabled and `ruqola-scratch-cleanup` degrades safely to warn-only without deleting files. On the first live cleanup pass (or after a >7-day warning gap), cleanup also runs warn-only (warning on >180-day files too) and records `last_warn_ok_ts` so deletion begins on the next nightly pass.

### Step 3 — Run Commissioning Checks

Run all four verification gates before admitting lab accounts (create or designate one non-root `<test-user>` account with a PyTorch venv for the 2-GPU NCCL smoke test):

```bash
# 1. Host health: deploy drift, dir modes, root-only 0600 SMTP, /scratch mount (rw, no noatime),
#    /home usrquota, /dev/nvidia-uvm, GPU persistence mode, enabled/active units & timers,
#    sysctls, retired files, and live gpuqd socket
sudo ruqola-admin deploy doctor
nvidia-smi --query-gpu=persistence_mode --format=csv   # expect Enabled on all GPUs

# 2. Live STARTTLS SMTP delivery to admin_email
sudo ruqola-admin mail test

# 3. Hardware GPU confinement check (4 assertions; allocates no VRAM)
sudo ruqola-admin gpuq confine --user <test-user>

# 4. Full 2-GPU acceptance check (identity, CUDA, NVML, NCCL, stop, deadline, detached, PTY)
#    Requires two idle cards and a Python interpreter with PyTorch installed.
sudo ruqola-admin gpuq smoke \
  --user <test-user> \
  --cards 0,1 \
  --python /home/<test-user>/venvs/<env>/bin/python
```

Dry-run maintenance commands and verify the quota oneshot unit pre-onboarding (defer live `ruqola-scratch-cleanup.service` until after lab accounts exist in §5):

```bash
sudo ruqola-admin scratch cleanup --dry-run
sudo ruqola-admin quota check --dry-run
sudo systemctl start ruqola-quota-check.service
sudo journalctl -u ruqola-quota-check.service -n 40 --no-pager
```

Finally, verify cold-boot GPU initialization before admitting users: reboot the server, run `sudo ruqola-admin deploy doctor` (confirms `/dev/nvidia-uvm` was initialized by `gpuqd.service` and GPU persistence mode is `Enabled` on all cards), and then run `sudo ruqola-admin gpuq smoke ...` before any other CUDA use.

### Outside-GPU Enforcement Rollout

Outside-GPU process stopping is **report-only by default** (human user-slice accounts receive at most 1 advisory email per 6 hours after 60 s of continuous outside GPU use). Only after `doctor`, `confine`, and `smoke` pass:
- Remove `/etc/ruqola/report-only` if present.
- Add explicitly enrolled login names (whitespace-separated) to `/etc/ruqola/enforce-users`, or place a single `*` token in `/etc/ruqola/enforce-users` to opt in all human user-slice accounts at once.
- Enrolled user-session processes using a GPU outside `gpuq` are stopped after 60 s of continuous observation (`SIGTERM` + at most 1 notification email per hour, followed by `SIGKILL` after the 10 s grace on the next 30 s pass). Root, numeric-only UIDs, system services, and ambiguous cgroups are never signalled or emailed.

---

## 5. User Onboarding and Offboarding

If `/scratch` was carried over from a previous OS disk, record existing directory UIDs before onboarding (`stat -c '%u %n' /scratch/users/*`). `ruqola-admin user add` automatically reuses an existing `/scratch/users/<name>` UID when unconflicted and skips UIDs already owned by other `/scratch/users/*` or `/home/*` directories.

Provision every lab account with `ruqola-admin user` so GECOS subfield-5 email, groups (`users`, `scratch-users`), home subdirectories (`projects`, `data`, `scripts`, `venvs`), `/scratch/users/<username>`, and home quota (`90G` soft / `100G` hard) are applied consistently. Check `sudo ruqola-admin user --help` for exact subcommand options.

### Authentication Options

- **Provisional password (default):** use `--generate-password`, `--password-stdin`, or a `0600` CSV file (`username,password,fullname,email[,ssh_key]`). `ruqola-admin user add` pipes passwords to `chpasswd` via stdin (never CLI argv) and immediately forces rotation on first login (`chage -d 0`). When using provisional passwords, verify `sudo sshd -T | grep -i passwordauthentication` reports `yes`.
- **SSH public key:** supply `--ssh-key "<pubkey>"` (or a CSV `ssh_key` column) to install `~/.ssh/authorized_keys` (`0700`/`0600`). When created without a password, password login is locked via `passwd -l`.

```bash
# Single account with generated provisional password (forces chage -d 0):
sudo ruqola-admin user add --single alice --fullname "Alice Smith" --email alice@example.edu --generate-password

# Batch onboarding from a root-readable 0600 CSV:
sudo ruqola-admin user add --csv users.csv
```

Never record provisional passwords in git, logs, or shared channels.

Once lab accounts are onboarded, verify the live scratch cleanup oneshot unit inside its systemd sandbox (`ruqola-admin user add` resets `last_warn_ok_ts`, so this pass runs warn-only and deletion waits at least 20 h until the next nightly timer run):

```bash
sudo systemctl start ruqola-scratch-cleanup.service
sudo journalctl -u ruqola-scratch-cleanup.service -n 40 --no-pager
```

### Offboarding

Always remove accounts through `ruqola-admin user del` (rather than raw `userdel`), which persistently drains the user's active and queued `gpuq` jobs over the root-only socket RPC and verifies unit termination before archiving `/home/<user>` and `/scratch/users/<user>` under `/var/backups/ruqola/deleted_users` and deleting the account.

Because `/var` is a separate LV (500 GiB on Mjölnir) while `/scratch` is backed by the 14 TB array, check `du -sh /home/<user> /scratch/users/<user>` and `df -h /var` before offboarding large accounts. Clear replaceable caches under `/scratch/users/<user>/.cache` first; if the user's remaining data will not fit on `/var` (including the 10 GiB reserve), archive it manually to external or temporary storage and remove the account with `--no-backup` (`sudo ruqola-admin user del --single <user> --no-backup --yes`). Backup free space is checked after locking the account and draining active jobs, so a space-check abort leaves the account locked and safe to retry with `--no-backup`.

---

## 6. Quick Recovery Reference

- **Inspect queue daemon logs:** `sudo journalctl -u gpuqd -n 100 --no-pager`
- **Inspect maintenance timers:** `systemctl list-timers 'ruqola-*'`
- **Rollback a release:** each `deploy apply` backs up overwritten configs, replaced releases, and retired files (with `PROVENANCE`) under `/var/backups/ruqola/deploy/<timestamp>/`. To roll back, re-apply a prior release (`sudo /opt/ruqola/releases/<prev>/bin/ruqola-admin deploy apply --source /opt/ruqola/releases/<prev>`) or flip `/opt/ruqola/current` back to `/opt/ruqola/releases/<prev>` and run `sudo systemctl restart gpuqd.service`.
- **SQLite queue state:** `/var/lib/gpuq/queue.db` uses WAL mode; back it up only with the SQLite backup API, never by copying the main file while `gpuqd` is writing.
