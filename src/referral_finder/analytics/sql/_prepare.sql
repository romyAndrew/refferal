-- Run once per snapshot before the other queries (queries.py does this).
-- Materialises the per-message views every report needs, with indexes, on the
-- private snapshot copy. TEMP objects disappear with the connection.
--   :offset  seconds added to UTC timestamps to get the reporting day
--            (Moscow = 10800). Telegram timestamps are Unix seconds in UTC.

-- Chats left out of every report: the owner's own test chats (TEST_CHATS).
-- Python fills it before this script runs; by hand it simply stays empty.
CREATE TEMP TABLE IF NOT EXISTS excluded_chats (chat_id INTEGER PRIMARY KEY);

-- Every stored message except the test chats: totals and freshness use this,
-- so test messages cannot make collection look alive.
CREATE TEMP VIEW real_messages AS
SELECT * FROM messages
WHERE chat_id NOT IN (SELECT chat_id FROM excluded_chats);

-- One row per text message with its reporting day/hour and origin. Messages
-- anonymised by the retention job (text_purged = 1) still count: only their
-- text and author were removed.
CREATE TEMP TABLE text_messages AS
SELECT m.chat_id, m.message_id, m.date_utc, m.received_at_utc, m.sender_id,
       m.sender_kind,
       date(m.date_utc + :offset, 'unixepoch') AS day,
       CAST(strftime('%H', m.date_utc + :offset, 'unixepoch') AS INTEGER) AS hour,
       (b.chat_id IS NOT NULL) AS is_bootstrap
FROM messages AS m
LEFT JOIN ai_bootstrap_item AS b
    ON b.chat_id = m.chat_id AND b.message_id = m.message_id
WHERE (m.text IS NOT NULL OR m.text_purged = 1)
  AND m.chat_id NOT IN (SELECT chat_id FROM excluded_chats);

CREATE UNIQUE INDEX temp.tm_key ON text_messages (chat_id, message_id);

-- The AI outcome that counts for a message: a successful ('ok') analysis wins
-- over failures; among equals the newest one. Several rows per message exist
-- when the prompt, model or search criteria changed.
CREATE TEMP TABLE latest_ai AS
SELECT chat_id, message_id, status, relevant, category, confidence, analyzed_at_utc
FROM (
    SELECT a.chat_id, a.message_id, a.status, a.relevant, a.category,
           a.confidence, a.analyzed_at_utc,
           ROW_NUMBER() OVER (
               PARTITION BY a.chat_id, a.message_id
               ORDER BY (a.status = 'ok') DESC, a.analyzed_at_utc DESC,
                        a.provider, a.model, a.prompt_version
           ) AS rn
    FROM message_ai_analysis AS a
)
WHERE rn = 1;

CREATE UNIQUE INDEX temp.ai_key ON latest_ai (chat_id, message_id);

-- The newest prefilter decision per message.
CREATE TEMP TABLE latest_pf AS
SELECT chat_id, message_id, matched, matched_rules
FROM (
    SELECT p.chat_id, p.message_id, p.matched, p.matched_rules,
           ROW_NUMBER() OVER (
               PARTITION BY p.chat_id, p.message_id
               ORDER BY p.checked_at_utc DESC, p.prefilter_version DESC
           ) AS rn
    FROM message_prefilter AS p
)
WHERE rn = 1;

CREATE UNIQUE INDEX temp.pf_key ON latest_pf (chat_id, message_id);

-- Urgent Telegram alerts (only referral requests are alerted).
CREATE TEMP VIEW lead_alert AS
SELECT chat_id, message_id, status, attempts, sent_at_utc
FROM message_notifications
WHERE category = 'referral_request';
