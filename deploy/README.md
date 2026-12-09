# Linux/VPS deployment

This document describes the supported single-VPS deployment: Ubuntu Server LTS,
a normal Python virtualenv, systemd, SQLite, and a Telegram MTProto session.
Docker is intentionally not used: the application is a single long-lived process
with local state, so systemd already provides restart, logging, and stop control.

## Layout and security model

```
/opt/referral-finder/                 code, root:referral, readable by service
  .venv/                              Python virtualenv
  config/companies.yaml               tracked company catalog
  scripts/backup_db.py                online SQLite backup
  scripts/verify_backup.py            read-only backup verification
  scripts/restore_db.py               safe restore to a separate file
/etc/referral-finder/
  referral.env                        secrets, root:referral 0640
  chats.txt                           real chat list, root:referral 0640
/var/lib/referral-finder/             referral:referral 0700
  messages.db
  referral.session
/var/backups/referral-finder/         referral:referral 0700
  messages-YYYYmmdd-HHMMSS-ffffff.db
```

The service user `referral` has no login shell and no sudo. Code is read-only for
the service. Only `/var/lib/referral-finder` is writable by the application.
The real `.env` file, chat list, session, and database must never be stored in the
Git working tree.

## Prerequisites

- Ubuntu Server LTS 24.04 (Python 3.12; the project requires Python >= 3.11).
- Outbound access to Telegram MTProto, `api.telegram.org`, and
  `api.deepseek.com`.
- A read-only Git deploy key or equivalent for `git clone` / `git fetch`.
- The `dev` optional dependency group exists in `pyproject.toml`; use it only for
  acceptance testing, not as a condition of running production.

Install system packages:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git sqlite3 tzdata ca-certificates
sudo timedatectl set-timezone Europe/Moscow
```

`Europe/Moscow` is used here for operator logs. The digest schedule is fixed in
code to Moscow time and does not depend on the server timezone. Install `tzdata`
so `zoneinfo` has real timezone data.

## Users, directories, and code

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin referral
sudo install -d -o referral -g referral -m 0700 /var/lib/referral-finder
sudo install -d -o referral -g referral -m 0700 /var/backups/referral-finder
sudo install -d -o root -g referral -m 0750 /etc/referral-finder

sudo git clone <REPO_URL> /opt/referral-finder
cd /opt/referral-finder
sudo python3 -m venv .venv
sudo .venv/bin/python -m pip install --upgrade pip
sudo .venv/bin/pip install -e '.[dev]'
sudo chown -R root:referral /opt/referral-finder
sudo chmod -R g+rX,o-rwx /opt/referral-finder
```

Editable installation is recommended because `config.py` and `companies.py`
derive the repository root from the package location. A non-editable
`pip install .` changes that location; if you use it, set explicit absolute
`REFERRAL_FINDER_ENV_FILE`, `TG_CHATS_FILE`, and `TG_COMPANIES_FILE` values.

Run the acceptance tests before starting production:

```bash
cd /opt/referral-finder
sudo .venv/bin/python -m pytest -q
```

The suite is offline and uses temporary databases; it does not contact Telegram
or DeepSeek.

## Configuration

Create the service environment from the example:

```bash
sudo cp deploy/referral-finder.env.example /etc/referral-finder/referral.env
sudo chown root:referral /etc/referral-finder/referral.env
sudo chmod 0640 /etc/referral-finder/referral.env
sudoedit /etc/referral-finder/referral.env
```

Use absolute Linux paths:

```text
TG_SESSION_PATH=/var/lib/referral-finder/referral.session
DB_PATH=/var/lib/referral-finder/messages.db
TG_CHATS_FILE=/etc/referral-finder/chats.txt
TG_COMPANIES_FILE=/opt/referral-finder/config/companies.yaml
```

The systemd unit sets `REFERRAL_FINDER_ENV_FILE=/etc/referral-finder/referral.env`.
This works without an interactive shell: `config.resolve_environment()` loads the
file with python-dotenv before the provider reads `DEEPSEEK_API_KEY` from the
process environment.

Copy the real chat list from the Windows machine (it is git-ignored and is not
present in a fresh server checkout), never the example-only placeholders:

```bash
sudo install -o root -g referral -m 0640 /path/to/chats.txt /etc/referral-finder/chats.txt
```

Do not commit the real `referral.env` or `chats.txt`.

## Moving data from Windows

Stop the Windows application and every other process using the session before
copying anything. Never run Windows and Linux instances against the same Telegram
session at the same time.

Create a consistent SQLite copy with the backup API, not with Explorer/PowerShell
`Copy-Item` of a live database:

```powershell
sqlite3 messages.db ".backup 'messages-export.db'"
```

Then copy `messages-export.db`, the Telethon `.session` file, and the real chat
list to the VPS using `scp`/`rsync` over SSH. Do not copy `.venv`, caches, or the
local diagnostic scripts.

On the VPS:

```bash
sudo install -o referral -g referral -m 0600 /path/to/messages-export.db /var/lib/referral-finder/messages.db
sudo install -o referral -g referral -m 0600 /path/to/referral.session /var/lib/referral-finder/referral.session
sudo -u referral sqlite3 /var/lib/referral-finder/messages.db "PRAGMA quick_check;"
```

If the session is not valid, first login must happen with an interactive terminal
(for example in `tmux`/`screen`). The production service cannot answer a Telegram
login prompt.

## Install and start the systemd service

```bash
sudo cp deploy/referral-finder.service /etc/systemd/system/referral-finder.service
sudo systemctl daemon-reload
sudo systemctl enable --now referral-finder
sudo systemctl status referral-finder
sudo journalctl -u referral-finder -f
```

The unit:

- runs as `referral`;
- starts `/opt/referral-finder/.venv/bin/python -m referral_finder`;
- uses `/run/referral-finder/app.lock` with `flock -n`, preventing two processes
  from sharing the session and database;
- sends the normal systemd `SIGTERM` on stop; the application handles it by
  cancelling the main task, which runs the existing ordered cleanup (workers,
  Telegram disconnect, writer drain, SQLite close);
- waits up to `TimeoutStopSec=180` before the supervisor escalates;
- restarts automatically, with a start-limit to stop a broken configuration from
  looping forever;
- writes only to `/var/lib/referral-finder` and logs to journald.

Do not add an automatic `git pull` to the service. Deploy code changes
deliberately.

## Staging check before production

Use a **separate copy** of the database and a **truly new chat that has no
`ai_bootstrap_state` row**. A staging run with only existing chats does not test
the first-seen bootstrap path.

1. Stop the production service.
2. Create a database copy with `scripts/backup_db.py` into a staging directory,
   or use SQLite `.backup`; never point staging at the live DB.
3. Create `/etc/referral-finder/chats.staging.txt` with one low-volume chat that
   was not previously monitored and is absent from `ai_bootstrap_state`.
4. Confirm it is new (replace `<NEW_CHAT_ID>`; this prints a count, not the chat
   list):

```bash
sqlite3 -readonly /var/lib/referral-finder/staging/messages.db \
  "SELECT COUNT(*) FROM ai_bootstrap_state WHERE chat_id = <NEW_CHAT_ID>;"
```

The result must be `0`. Also confirm there is no checkpoint if you want to test
the bounded initial history scan:

```bash
sqlite3 -readonly /var/lib/referral-finder/staging/messages.db \
  "SELECT COUNT(*) FROM chat_sync_state WHERE chat_id = <NEW_CHAT_ID>;"
```

5. Run staging with `ALERTS_ENABLED=false`, `LLM_ENABLED=true`, and
   `LLM_BOOTSTRAP_ENABLED=true`, using the copied DB and the staging chat file.
   For example, use a transient unit or a separate `referral-finder-staging`
   unit with `REFERRAL_FINDER_ENV_FILE` pointing at a staging env file.
6. Verify:
   - `chat_sync_state` advances for the new chat;
   - `ai_bootstrap_state` is created with status `pending`/`done` and a non-zero
     selected count (if the chat has recent text messages);
   - `message_ai_analysis` gets results for the bootstrap snapshot;
   - no existing checkpoint, bootstrap state, or `attempts` were reset;
   - the production database is unchanged.
7. Stop staging and discard its database. Do not copy the staging DB back over
   production.

Alerts are disabled during staging so historical bootstrap results cannot send a
duplicate burst of notifications. Enable them only for the production run after
the staged behavior is understood.

## Backup and verification

`scripts/backup_db.py` uses `sqlite3.Connection.backup()` and works while the
application is running. It writes a temporary file, checks `PRAGMA quick_check`,
then atomically publishes a unique timestamped backup. Old backups are rotated
only after the new backup passes verification. A failed backup returns non-zero
and does not delete older good copies.

Manual backup and verification:

```bash
sudo -u referral /opt/referral-finder/.venv/bin/python \
  /opt/referral-finder/scripts/backup_db.py \
  --db /var/lib/referral-finder/messages.db \
  --dest /var/backups/referral-finder \
  --keep-daily 14 --keep-weekly 8

sudo -u referral /opt/referral-finder/.venv/bin/python \
  /opt/referral-finder/scripts/verify_backup.py \
  --db /var/backups/referral-finder/<backup-file>.db
```

Verification prints aggregate counts and sync/AI/notification/digest state only.
It never prints message text, usernames, full chat IDs, tokens, or secrets.

A daily timer can run the same command. Example unit and timer (optional; create
them if you want systemd-managed retention):

```ini
# /etc/systemd/system/referral-finder-backup.service
[Unit]
Description=Backup Telegram Referral Finder SQLite

[Service]
Type=oneshot
User=referral
Group=referral
ExecStart=/opt/referral-finder/.venv/bin/python /opt/referral-finder/scripts/backup_db.py --db /var/lib/referral-finder/messages.db --dest /var/backups/referral-finder --keep-daily 14 --keep-weekly 8
UMask=0077
```

```ini
# /etc/systemd/system/referral-finder-backup.timer
[Unit]
Description=Daily Telegram Referral Finder backup

[Timer]
OnCalendar=*-*-* 04:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now referral-finder-backup.timer
sudo systemctl list-timers --all
```

Keep at least one encrypted copy outside the VPS. The database contains message
text and chat metadata, so local backup files are mode `0600` in a `0700`
directory. Do not put backups under `/opt/referral-finder` or in Git.

### Restore drill

Restore to a separate file first; do not overwrite the live database while the
service is running:

```bash
sudo systemctl stop referral-finder
sudo -u referral /opt/referral-finder/.venv/bin/python \
  /opt/referral-finder/scripts/restore_db.py \
  --backup /var/backups/referral-finder/<backup-file>.db \
  --target /var/lib/referral-finder/restore-check.db
sudo -u referral /opt/referral-finder/.venv/bin/python \
  /opt/referral-finder/scripts/verify_backup.py \
  --db /var/lib/referral-finder/restore-check.db
```

`restore_db.py` refuses to overwrite an existing target unless `--overwrite` is
explicitly supplied. After the restored copy verifies, move it into place while
the service is stopped, set `referral:referral`/`0600`, and start the service.
Preserve the damaged database under a different name for investigation.

Run a restore drill periodically, not only after an incident.

## Analytics dashboard

`python -m referral_finder.analytics` builds one self-contained HTML page from a
read-only snapshot of the live database (SQLite backup API into a temporary file,
the same mechanism as the backup script), so it can run while the collector is
writing. The page contains aggregates only: no message text, names, usernames,
links or Telegram ids. Metric definitions and conclusions are in
[`ANALYSIS.md`](../ANALYSIS.md).

Install the unit and timer (hourly rebuild; edit `OnCalendar` for a daily report):

```bash
sudo install -m 0644 /opt/referral-finder/deploy/referral-finder-dashboard.service /etc/systemd/system/
sudo install -m 0644 /opt/referral-finder/deploy/referral-finder-dashboard.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now referral-finder-dashboard.timer
sudo systemctl start referral-finder-dashboard.service     # build once now
sudo journalctl -u referral-finder-dashboard -n 20 --no-pager
```

The page is written atomically to `/var/lib/referral-finder/reports/dashboard.html`.
To look at it, copy it to your computer (`scp vps:/var/lib/referral-finder/reports/dashboard.html .`)
or serve that single file behind HTTP basic auth; do not expose the directory.
Add `--labels /path/labels.csv` to `ExecStart` to show quality on a hand-labelled
sample, and `--show-chat-titles` only if the file never leaves the team.

On Windows the same report is built by `scripts\dashboard.ps1`; schedule it with
`scripts\register_dashboard_task.ps1` (hourly) or
`scripts\register_dashboard_task.ps1 -DailyAt 07:10`.

## Health check and morning summary

`python -m referral_finder.health` runs independently of the main service, so it
also notices when that service is down. Every 15 minutes it reports to the alert
chat when no message was stored for `HEALTH_SILENCE_HOURS` (3 h), the daily LLM
budget is used up, AI analysis is stuck for `HEALTH_AI_STALL_MINUTES` (15 min),
or alerts cannot be delivered; it says so again every 6 h while the problem
lasts and once more when it is resolved. `--summary` sends yesterday's numbers
at 09:00 Moscow time. The owner's test chats (`TEST_CHATS`) are left out.

```bash
for unit in health summary; do
  sudo install -m 0644 /opt/referral-finder/deploy/referral-finder-$unit.service /etc/systemd/system/
  sudo install -m 0644 /opt/referral-finder/deploy/referral-finder-$unit.timer /etc/systemd/system/
done
sudo systemctl daemon-reload
sudo systemctl enable --now referral-finder-health.timer referral-finder-summary.timer
sudo -u referral /opt/referral-finder/.venv/bin/python -m referral_finder.health \
    --db /var/lib/referral-finder/messages.db --dry-run      # see what it would send
```

## Restarts and retention

The main unit never gives up restarting (`StartLimitIntervalSec=0`) and backs
off up to 5 minutes (`RestartSteps`, systemd 254+; older versions use the fixed
`RestartSec`). A lost Telegram connection is handled inside the program, so
systemd only restarts after a crash. Re-install the unit after an upgrade:
`sudo install -m 0644 deploy/referral-finder.service /etc/systemd/system/ && sudo systemctl daemon-reload`.

Messages older than `RETENTION_DAYS` (50) lose their text and author data in the
database automatically. Backups taken earlier still contain it until the
rotation deletes them (14 daily + 8 weekly copies by default, so up to about
8 weeks); lower `--keep-weekly` in the backup unit if that is too long.

## Timezone, digest, and scheduling

- Digest slots are fixed at 15:00 and 23:00 `Europe/Moscow` by
  `llm/digest.py`/`llm/notifications.py`.
- `timedatectl set-timezone Europe/Moscow` affects logs and operator commands,
  not the digest calculation.
- Keep NTP/`systemd-timesyncd` healthy; a large clock jump can delay or catch up a
  digest.
- Failed digest slots are retried before newer slots; delivered items are
  tracked in SQLite.
- Do not reset `alert_digest_state`, `message_notifications.attempts`,
  `chat_sync_state`, or `ai_bootstrap_state` to "fix" scheduling.

## Known limitations

1. **History reconciliation runs only at startup.** `TelegramRunner.start()`
   performs the bounded reconciliation and then the process waits for updates.
   Telethon reconnects automatically, but a long-running process does not
   periodically re-run the history scan. This is a known limitation; this
   deployment does not add automatic restarts to hide it.
2. Alerts and digest delivery are at-least-once: a crash after a successful Bot
   API call but before the local `sent` marker can duplicate a notification.
   Pending markers and delivered item IDs prevent most loss/duplication, but not
   every crash window.
3. `message_notifications.attempts` has a finite retry cap; do not reset it during
   deployment.
4. AI/provider failures and alert initialization failures are logged but do not
   stop Telegram collection. Monitor the journal for `AI worker skipped`,
   `History sync failed`, and `Alert digest delivery failed`.
5. SQLite migrations are additive but there is no downgrade path. Back up before
   upgrading code and do not run an older code revision against a migrated DB.
6. The first bootstrap of a new chat can send historical `referral_request`
   alerts when alerts are enabled. Staging uses alerts off for this reason.
7. Only one process may use a session. The systemd `flock` enforces this for the
   service; do not run manual copies against the same session.

## Upgrades

```bash
cd /opt/referral-finder
sudo git fetch --prune
sudo git pull --ff-only
sudo .venv/bin/pip install -e .
sudo .venv/bin/python -m pytest -q
sudo systemctl restart referral-finder
```

Pin production to a known commit/tag. The service never pulls automatically.
Keep a backup made before the upgrade and verify it before restarting.

## Security checklist

- `referral.env` is `root:referral 0640`; session and DB are `referral:referral
  0600`; directories are `0700`.
- `deploy/referral-finder.env.example` contains placeholders only.
- `.gitignore` excludes `.env`, session, database, WAL/SHM files, and local backup
  directories.
- Logs are in journald; the application masks the API hash, session path, and
  DeepSeek key, and notification errors avoid the bot token.
- Backups are outside `/opt/referral-finder`, mode `0600`; off-host copies are
  encrypted.
- Do not back up the Telegram session with the database unless the backup medium
  is encrypted. The session grants full account access.
