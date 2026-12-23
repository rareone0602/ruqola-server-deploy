# Ruqola v2

Unified GPU queue (`gpuq` / `gpuqd`) and Ubuntu 26.04 LTS host administration (`ruqola-admin`) monorepo for the Ruqola GPU server (Mjölnir / `wsserver1`, 4× NVIDIA H200 NVL).

Ruqola runs on **Python 3.12+ standard library only** (`dependencies = []` in `pyproject.toml`), with strict static typing, AST-enforced package layering, deterministic host renderers, and zero external runtime dependencies.

## Architecture

```text
ruqola/
├── policy.py             # Single source of truth for paths, quotas, retention, env, and gpuq limits
├── sysops.py             # flock locking, atomic writes/symlinks, dir_fd removal, HostOps seam
├── mail.py               # Root-only 0600 SMTP+STARTTLS delivery and GECOS subfield-5 lookup
├── render.py             # Deterministic renderers for systemd units, env, profile.d, tmpfiles, /scratch README
├── deploy/               # Atomic release staging, timestamped backups, doctor, and bundler
├── admin/                # Root administration CLI (doctor, mail, scratch, quota, user, gpuq checks)
└── gpuq/
    ├── scheduler/        # Pure decayed fair-share (7-day half-life), 8 h FIFO promotion, EASY backfill
    ├── daemon/           # Single-writer gpuqd (SQLite WAL, SOCK_SEQPACKET, systemd transient units, confine/smoke)
    ├── cli/              # User gpuq CLI (7 subcommands, JSON output, offline ledger reader)
    └── sim/              # Deterministic discrete-event scheduler simulator and benchmark
bin/
├── gpuq                  # Isolated (python3 -I) user CLI launcher -> /usr/local/bin/gpuq
├── gpuqd                 # Isolated (python3 -I) daemon launcher -> /opt/ruqola/current/bin/gpuqd
└── ruqola-admin          # Isolated (python3 -I) root CLI launcher -> /usr/local/sbin/ruqola-admin
deploy/
├── apt-packages.txt      # Ubuntu 26.04 LTS OS baseline package list
└── smtp.toml.example     # Template for root-only 0600 /etc/ruqola/smtp.toml
docs/
├── index.html            # Self-contained static GitHub Pages documentation for lab members
├── .nojekyll             # Serves docs/ directly on GitHub Pages without Jekyll
├── day0-rebuild.md       # Clean Ubuntu 26.04 LTS Day-0 rebuild and commissioning runbook
└── handover.md           # Day-to-day operator administration and handover guide
scripts/
├── 01-host-prep.sh       # Pre-reboot OS packages, /home usrquota, /scratch mount, NVIDIA driver + holds
├── 02-deploy-ruqola.sh   # Post-reboot release apply, quotas, and commissioning checks
├── 03-test-gpuq.sh       # Non-root end-to-end live gpuq CLI verification suite
└── 04-send-credentials.py# Dry-run-by-default provisional account credential mailer
tests/                    # Unit, protocol, recovery, boundary, simulator, and docs HTML checks
```

### Core Operational Policies (`ruqola/policy.py`)

- **GPU queue (`gpuq`):** 48-hour max job runtime (`SIGTERM`, then `SIGKILL` 10 s later; 1-hour warning email), continuous decayed fair-share with a 7-day (168 h) half-life, 8-hour FIFO starvation promotion for users holding no cards (behind existing 2+ GPU promises), exclusive card ownership (co-locate own jobs with `-m GB` or `--devices N`), sanitized public command display in `gpuq status` and `/var/lib/gpuq-public/usage-gpuqd.jsonl` (executable + script/module name only, omitting CLI flags and inline secrets), and hardware GPU confinement via systemd `DevicePolicy=closed` in `gpuq.slice`.
- **Outside GPU use:** Always observed, logged, shown in `gpuq status`, and blocks scheduling on that card; report-only by default (emails human user-slice accounts at most once every 6 h after 60 s of continuous outside use), with optional per-user enrollment or a single `*` wildcard in `/etc/ruqola/enforce-users` (stopped after 60 s: `SIGTERM` + at most 1 email/hour, followed by `SIGKILL` after the 10 s grace on the next 30 s pass).
- **Scratch retention (`/scratch`):** Nightly at `02:00` (+ 30 min jitter); deletes files with 180 days of no read AND no change (`atime` + `ctime`) with bounded top-100 per-owner warning digests at 166 days (~14 days notice). Uses a single-row `last_warn_ok_ts` grace guard in `state.db` (first run or a >7-day warning gap runs warn-only, including >180-day files, and resumes deletion the next night), skips deletion for any user with missing email or failed warning mail, keeps monthly deletion manifests under `/var/lib/ruqola/scratch/`, and permanently exempts `/scratch/datasets/`.
- **Home directory quota (`~`) & disk space:** 90 GiB (`90G`) soft / 100 GiB (`100G`) hard on `/home`; checked daily at `08:00` (+ 15 min jitter) with throttled reminders (72 h normal, 20 h when grace < 24 h), plus filesystem usage alerts to `admin_email` when `/`, `/home`, `/var`, or `/scratch` reaches 90% (20 h cooldown) or 95% urgent (6 h cooldown).
- **Operational admin alerts:** Rate-limited best-effort alerts to `admin_email` (no-op when SMTP is disabled) when `gpuqd` dispatch stays paused >= 5 min (6 h cooldown), `/`, `/home`, `/var`, or `/scratch` disk reaches >= 90%/95%, or scratch cleanup trips its circuit breaker or hits errors.
- **Managed login environment:** `/etc/environment` sets `CUDA_HOME=/usr/local/cuda`, `/usr/local/cuda/bin` on `PATH`, `OMP_NUM_THREADS=8`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and `PYTHONUNBUFFERED=1`. `/etc/profile.d/ruqola.sh` redirects replaceable per-user caches (`HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_XET_CACHE`, `TORCH_HOME`, `PIP_CACHE_DIR`) into personal `0750` `/scratch/users/$USER/.cache/` while keeping `HF_HOME` (tokens/config) and `uv` cache private in `~`; place shared datasets/weights manually in `/scratch/datasets/`.

## CLI Entrypoints

### User CLI: `gpuq`

Installed at `/usr/local/bin/gpuq` (invokes `bin/gpuq`):

| Command | Summary |
|---|---|
| `gpuq submit` | Wait for GPU(s) and execute a command (`-g`, `-m`, `--devices`, `--detach`, `--name`, `--notify`, `--max-share FLOAT`, `--command`). Returns exit code `75` if `--max-share` is reached. |
| `gpuq shell` | Open an interactive shell on allocated GPU(s) (`-g`, `-m`, `--devices`, `--name`). |
| `gpuq status` | Display live GPUs, running jobs, ordered queue, joins, and outside GPU use (`--json` for structured output). |
| `gpuq why <id>` | Explain why a job is waiting and its estimated or promised start time. |
| `gpuq share` | Show recent decayed fair-share card-hours and queue positions (`--user`, `--all`, `--json`). |
| `gpuq history` | Read finished jobs offline from the public ledger (`-n`, `--all`, `--user`, `--events`, `--json`). |
| `gpuq kill` | Stop running job(s) or cancel queued job(s) (`gpuq kill <id>...` or `gpuq kill --mine`). |

### Administrator CLI: `ruqola-admin`

Installed at `/usr/local/sbin/ruqola-admin` (invokes `bin/ruqola-admin`, root-only):

- `ruqola-admin deploy apply` — atomically install a release under `/opt/ruqola/releases/`, flip `/opt/ruqola/current`, render systemd units/configs, back up overwritten files, and retire legacy host files.
- `ruqola-admin deploy doctor` — verify mounts, quotas, units, environment, permissions, and absence of retired legacy host files.
- `ruqola-admin mail test` — verify STARTTLS SMTP delivery using `0600 /etc/ruqola/smtp.toml`.
- `ruqola-admin scratch cleanup [--dry-run]` — execute or dry-run the 180-day scratch retention job.
- `ruqola-admin quota check [--dry-run]` — execute or dry-run daily home quota notifications and `/`, `/home`, `/var`, `/scratch` disk-space alerts (`>= 90%` / `>= 95%`).
- `ruqola-admin user ...` — provision and offboard lab accounts (including `gpuq` drain before deletion).
- `ruqola-admin gpuq confine --user <name>` — root-only CUDA/NVML confinement probe (4 checks, allocates no VRAM).
- `ruqola-admin gpuq smoke --user <name> --cards 0,1 --python <py>` — root-only 2-GPU acceptance suite including NCCL all-reduce.

See [`docs/day0-rebuild.md`](docs/day0-rebuild.md) for the complete Day-0 host setup and commissioning sequence.

## Verification (`./check.sh`)

Run the full local verification suite before merging or deploying:

```bash
./check.sh
```

`./check.sh` executes:
1. Seam gate checks on `ruqola/` and `tests/`
2. `ruff check ruqola tests bin` (when `ruff` is installed)
3. Strict `pyright` typechecking (`pyrightconfig.json`)
4. `pytest -q` (policy, renderers, mail, daemon recovery/protocol/stopper, CLI, simulator, dependency boundaries, and docs HTML validation)
5. Deterministic scheduler benchmark (`python3 -m ruqola.gpuq.sim.benchmark`)

Override the Python or Pyright binaries if needed via `RUQOLA_PYTHON` and `RUQOLA_PYRIGHT`. Hardware checks (`ruqola-admin gpuq confine` and `ruqola-admin gpuq smoke`) require root on a GPU host with idle cards.

## Documentation & GitHub Pages

- **Lab user site (`docs/index.html` + `docs/.nojekyll`):** Pure static, self-contained HTML5 + inline CSS documentation (zero external CDN links or JS frameworks) ready for GitHub Pages from the `/docs` directory. Verified automatically by `tests/test_docs_html.py`.
- **Operator runbook (`docs/day0-rebuild.md`):** Step-by-step clean Ubuntu 26.04 LTS rebuild and commissioning checklist.
- **Operator handover (`docs/handover.md`):** Routine administration, upgrade/rollback, pinned driver maintenance, and troubleshooting guide.
