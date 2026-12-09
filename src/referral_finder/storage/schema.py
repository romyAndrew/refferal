"""Table definitions and schema checks for the SQLite database."""

from __future__ import annotations

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    chat_id             INTEGER NOT NULL,
    message_id          INTEGER NOT NULL,
    date_utc            INTEGER NOT NULL,
    received_at_utc     INTEGER NOT NULL,
    text                TEXT,
    sender_id           INTEGER,
    topic_id            INTEGER,
    topic_title         TEXT,
    sender_username     TEXT,
    sender_first_name   TEXT,
    sender_last_name    TEXT,
    sender_display_name TEXT,
    message_url         TEXT,
    is_protected        INTEGER,
    sender_kind         TEXT,
    chat_title          TEXT,
    chat_username       TEXT,
    purged_at_utc       INTEGER,
    text_purged         INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (chat_id, message_id)
)
"""

# Rows not yet anonymised by the retention job, by message date (partial index:
# it shrinks as old rows are purged, so each purge batch is an index range).
_UNPURGED_INDEX = """
CREATE INDEX IF NOT EXISTS idx_messages_unpurged_date
ON messages (date_utc) WHERE purged_at_utc IS NULL
"""

# Columns added after the initial schema. Existing databases are migrated with
# ALTER TABLE ADD COLUMN (no data loss, primary key unchanged).
_MIGRATION_COLUMNS = (
    ("topic_id", "INTEGER"),
    ("topic_title", "TEXT"),
    ("sender_username", "TEXT"),
    ("sender_first_name", "TEXT"),
    ("sender_last_name", "TEXT"),
    ("sender_display_name", "TEXT"),
    ("message_url", "TEXT"),
    ("is_protected", "INTEGER"),
    ("sender_kind", "TEXT"),
    ("chat_title", "TEXT"),
    ("chat_username", "TEXT"),
    # Retention (see referral_finder.retention): when the row was anonymised
    # and whether it had text before that.
    ("purged_at_utc", "INTEGER"),
    ("text_purged", "INTEGER NOT NULL DEFAULT 0"),
)

# Classifier results live in their own table so the source message/text is never
# duplicated or modified. One row per (message, classifier_version): a new
# version is written alongside older ones, and re-processing a version is
# idempotent. The CHECK mirrors classifier.RULE_CATEGORIES:
# company_contact_search is LLM-only and belongs in message_ai_analysis, not here.
_CLASSIFICATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS message_classifications (
    chat_id            INTEGER NOT NULL,
    message_id         INTEGER NOT NULL,
    classifier_version TEXT    NOT NULL,
    category           TEXT    NOT NULL CHECK (category IN
        ('referral_request','job_interest','referral_offer',
         'recruitment_offer','irrelevant','uncertain')),
    score              REAL    NOT NULL DEFAULT 0,
    matched_rules      TEXT    NOT NULL DEFAULT '[]',
    classified_at_utc  INTEGER NOT NULL,
    PRIMARY KEY (chat_id, message_id, classifier_version),
    FOREIGN KEY (chat_id, message_id) REFERENCES messages(chat_id, message_id)
)
"""

_CLASSIFICATION_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_class_version_category "
    "ON message_classifications(classifier_version, category)"
)

# AI (LLM) analysis results, stored separately from the source message. One row
# per (message, provider, model, prompt_version): a new model/prompt revision is
# written alongside older ones, and re-running a revision is idempotent. The
# source `messages` table is never modified by this feature.
_AI_SCHEMA = """
CREATE TABLE IF NOT EXISTS message_ai_analysis (
    chat_id            INTEGER NOT NULL,
    message_id         INTEGER NOT NULL,
    provider           TEXT    NOT NULL,
    model              TEXT    NOT NULL,
    prompt_version     TEXT    NOT NULL,
    prompt_hash        TEXT    NOT NULL,
    status             TEXT    NOT NULL,
    relevant           INTEGER,
    category           TEXT,
    confidence         REAL,
    explanation        TEXT,
    error              TEXT,
    analyzed_at_utc    INTEGER NOT NULL,
    attempts           INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (chat_id, message_id, provider, model, prompt_version),
    FOREIGN KEY (chat_id, message_id) REFERENCES messages(chat_id, message_id)
)
"""

# Columns added after the initial AI schema (existing DBs are migrated in place
# with ALTER TABLE ADD COLUMN; no data loss, primary key unchanged).
_AI_MIGRATION_COLUMNS = (("attempts", "INTEGER NOT NULL DEFAULT 0"),)

_AI_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_ai_model_category "
    "ON message_ai_analysis(provider, model, prompt_version, category)"
)

# Prefilter decisions, stored separately from the AI result and from the source
# message. Keyed by (chat_id, message_id, prefilter_version) so bumping
# PREFILTER_VERSION re-checks every message while a decision stays idempotent
# for a given version. ``matched=0`` lets the AI selection skip rejected
# messages instead of re-reading them every cycle (no starvation).
_PREFILTER_SCHEMA = """
CREATE TABLE IF NOT EXISTS message_prefilter (
    chat_id            INTEGER NOT NULL,
    message_id         INTEGER NOT NULL,
    prefilter_version  TEXT    NOT NULL,
    matched            INTEGER NOT NULL,
    matched_rules      TEXT    NOT NULL DEFAULT '[]',
    checked_at_utc     INTEGER NOT NULL,
    PRIMARY KEY (chat_id, message_id, prefilter_version),
    FOREIGN KEY (chat_id, message_id) REFERENCES messages(chat_id, message_id)
)
"""

_PREFILTER_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_prefilter_version_matched "
    "ON message_prefilter(prefilter_version, matched)"
)

# Outbound alert status, stored separately from analysis and source messages.
# The primary key makes a successful alert idempotent across restarts and
# analysis re-runs for the same message/category.
_NOTIFICATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS message_notifications (
    chat_id        INTEGER NOT NULL,
    message_id     INTEGER NOT NULL,
    category       TEXT    NOT NULL,
    status         TEXT    NOT NULL,
    attempts       INTEGER NOT NULL DEFAULT 0,
    error          TEXT,
    created_at_utc INTEGER NOT NULL,
    updated_at_utc INTEGER NOT NULL,
    sent_at_utc    INTEGER,
    PRIMARY KEY (chat_id, message_id, category),
    FOREIGN KEY (chat_id, message_id) REFERENCES messages(chat_id, message_id)
)
"""

# Fixed-slot digest state/membership. Activation time is stored once so enabling
# digests never sweeps old analyses; delivered message ids and slot ids are
# durable and exclude already-delivered results from later digests.
_ALERT_DIGEST_STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_digest_state (
    id                INTEGER PRIMARY KEY CHECK (id = 1),
    activated_at_utc  INTEGER NOT NULL,
    next_due_at_utc   INTEGER NOT NULL,
    last_sent_at_utc  INTEGER,
    last_slot_id      TEXT,
    last_slot_end_utc INTEGER,
    last_error        TEXT,
    updated_at_utc    INTEGER NOT NULL
)
"""

_ALERT_DIGEST_STATE_MIGRATION_COLUMNS = (
    ("last_slot_id", "TEXT"),
    ("last_slot_end_utc", "INTEGER"),
)

_ALERT_DIGEST_SLOT_SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_digest_slot (
    slot_id          TEXT PRIMARY KEY,
    slot_end_utc     INTEGER NOT NULL,
    period_start_utc INTEGER NOT NULL,
    period_end_utc   INTEGER NOT NULL,
    status           TEXT    NOT NULL,
    error            TEXT,
    sent_at_utc      INTEGER,
    updated_at_utc   INTEGER NOT NULL
)
"""

_ALERT_DIGEST_ITEM_SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_digest_item (
    chat_id     INTEGER NOT NULL,
    message_id  INTEGER NOT NULL,
    category    TEXT    NOT NULL,
    sent_at_utc INTEGER NOT NULL,
    PRIMARY KEY (chat_id, message_id),
    FOREIGN KEY (chat_id, message_id) REFERENCES messages(chat_id, message_id)
)
"""

# Per-chat history reconciliation checkpoint. ``last_message_id`` is the newest
# message ID whose entire history range has been fully examined (and its text
# messages persisted or deliberately skipped). It is separate from the
# ``messages`` table on purpose: ``MAX(message_id)`` cannot be used as a
# checkpoint because it would hide gaps in the stored history.
_SYNC_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sync_state (
    chat_id         INTEGER PRIMARY KEY,
    last_message_id INTEGER NOT NULL,
    updated_at_utc  INTEGER NOT NULL
)
"""

# --- bootstrap state (first-seen chats) ----------------------------------
# One row per configured chat: the fixed initial snapshot (up to the bootstrap
# limit) and the per-chat steady high-water mark. Messages with
# ``message_id > steady_after_message_id`` are the steady stream; older messages
# (including history beyond the snapshot window) are never auto-analysed.
# ``steady_after_message_id`` is NOT NULL and is 0 for a chat that has no
# messages yet, so any future message (id >= 1) is correctly treated as steady
# instead of being excluded by a NULL comparison.
_BOOTSTRAP_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_bootstrap_state (
    chat_id                 INTEGER PRIMARY KEY,
    status                  TEXT    NOT NULL,
    available_count         INTEGER NOT NULL,
    selected_count          INTEGER NOT NULL,
    steady_after_message_id INTEGER NOT NULL,
    created_at_utc          INTEGER NOT NULL,
    updated_at_utc          INTEGER NOT NULL
)
"""

# The fixed snapshot membership: exactly the messages chosen at snapshot time,
# so a restart reuses the same selection instead of re-picking a different one.
_BOOTSTRAP_ITEM_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_bootstrap_item (
    chat_id      INTEGER NOT NULL,
    message_id   INTEGER NOT NULL,
    added_at_utc INTEGER NOT NULL,
    PRIMARY KEY (chat_id, message_id),
    FOREIGN KEY (chat_id, message_id) REFERENCES messages(chat_id, message_id)
)
"""

_BOOTSTRAP_ITEM_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_bootstrap_item_chat "
    "ON ai_bootstrap_item(chat_id, message_id)"
)

# --- daily API request budget --------------------------------------------
# One row per UTC day; ``used`` counts every outgoing HTTP attempt (including
# retries). Reserved atomically with a single upsert so concurrent callers can
# never exceed ``limit``.
_API_BUDGET_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_request_budget (
    day_utc        TEXT    PRIMARY KEY,
    used           INTEGER NOT NULL,
    updated_at_utc INTEGER NOT NULL
)
"""

# Tables/columns the report needs. Validation is read-only (sqlite_master and
# PRAGMA table_info only): a read-only report must never create or migrate
# anything, even on an old or unrelated database.
_REPORT_REQUIRED_SCHEMA = {
    "ai_bootstrap_state": (
        "chat_id",
        "status",
        "available_count",
        "selected_count",
        "steady_after_message_id",
        "created_at_utc",
        "updated_at_utc",
    ),
    "ai_bootstrap_item": ("chat_id", "message_id"),
    "message_ai_analysis": (
        "chat_id",
        "message_id",
        "provider",
        "model",
        "prompt_version",
        "status",
        "category",
        "attempts",
    ),
    "api_request_budget": ("day_utc", "used"),
}


class IncompatibleSchemaError(RuntimeError):
    """Raised when a read-only consumer finds an unusable database schema."""
