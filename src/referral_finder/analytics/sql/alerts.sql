-- One row per urgent alert. Latencies are in seconds:
--   reaction   = alert sent - message written (what the customer feels)
--   processing = alert sent - message stored by the collector (our pipeline)
-- Bootstrap (historical) messages are flagged so they can be excluded from
-- latency statistics: they are old by design.
SELECT
    t.day,
    n.status,
    n.attempts,
    t.is_bootstrap,
    CASE WHEN n.status = 'sent' THEN n.sent_at_utc - t.date_utc END        AS reaction_s,
    CASE WHEN n.status = 'sent' THEN n.sent_at_utc - t.received_at_utc END AS processing_s
FROM lead_alert AS n
JOIN text_messages AS t ON t.chat_id = n.chat_id AND t.message_id = n.message_id
ORDER BY t.day
