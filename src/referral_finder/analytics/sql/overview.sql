-- Freshness and totals for the health strip (one row).
SELECT
    (SELECT COUNT(*) FROM messages)                                  AS messages_total,
    (SELECT COUNT(*) FROM text_messages)                             AS text_messages_total,
    (SELECT COUNT(DISTINCT chat_id) FROM text_messages)              AS chats_total,
    (SELECT COUNT(*) FROM excluded_chats)                            AS excluded_test_chats,
    (SELECT COUNT(*) FROM messages WHERE purged_at_utc IS NOT NULL)  AS anonymised_total,
    (SELECT MIN(date_utc) FROM messages)                             AS first_message_utc,
    (SELECT MAX(date_utc) FROM messages)                             AS last_message_utc,
    (SELECT MAX(received_at_utc) FROM messages)                      AS last_received_utc,
    (SELECT MAX(analyzed_at_utc) FROM message_ai_analysis)           AS last_analyzed_utc,
    (SELECT MAX(sent_at_utc) FROM message_notifications)             AS last_alert_utc,
    (SELECT COUNT(*) FROM message_classifications)                   AS rule_results_total
