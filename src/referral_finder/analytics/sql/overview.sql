-- Freshness and totals for the health strip (one row). Test chats are left
-- out everywhere (real_messages / excluded_chats).
SELECT
    (SELECT COUNT(*) FROM real_messages)                             AS messages_total,
    (SELECT COUNT(*) FROM text_messages)                             AS text_messages_total,
    (SELECT COUNT(DISTINCT chat_id) FROM text_messages)              AS chats_total,
    (SELECT COUNT(*) FROM excluded_chats)                            AS excluded_test_chats,
    (SELECT COUNT(*) FROM real_messages WHERE purged_at_utc IS NOT NULL) AS anonymised_total,
    (SELECT MIN(date_utc) FROM real_messages)                        AS first_message_utc,
    (SELECT MAX(date_utc) FROM real_messages)                        AS last_message_utc,
    (SELECT MAX(received_at_utc) FROM real_messages)                 AS last_received_utc,
    (SELECT MAX(analyzed_at_utc) FROM message_ai_analysis
      WHERE chat_id NOT IN (SELECT chat_id FROM excluded_chats))     AS last_analyzed_utc,
    (SELECT MAX(sent_at_utc) FROM message_notifications
      WHERE chat_id NOT IN (SELECT chat_id FROM excluded_chats))     AS last_alert_utc,
    (SELECT COUNT(*) FROM message_classifications
      WHERE chat_id NOT IN (SELECT chat_id FROM excluded_chats))     AS rule_results_total
