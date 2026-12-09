-- Daily funnel by the message's own date (reporting timezone).
-- Every step is a subset of the previous one:
--   messages -> sent_to_ai -> relevant -> leads -> alerts_sent
-- prefilter_* are reported separately because the bootstrap snapshot is
-- analysed without the prefilter. "x IS y" is used instead of "x = y" so that
-- rows without an AI result / prefilter decision count as 0, never NULL.
SELECT
    t.day,
    COUNT(*)                                                    AS messages,
    SUM(p.chat_id IS NOT NULL)                                  AS prefilter_checked,
    SUM(p.matched IS 1)                                         AS prefilter_passed,
    SUM(a.chat_id IS NOT NULL)                                  AS sent_to_ai,
    SUM(a.status IS 'ok')                                       AS ai_ok,
    SUM(a.status IS 'error' OR a.status IS 'invalid')           AS ai_failed,
    SUM(a.status IS 'ok' AND a.relevant IS 1)                   AS relevant,
    SUM(a.status IS 'ok' AND a.relevant IS 1
        AND a.category IS 'referral_request')                   AS leads,
    SUM(a.status IS 'ok' AND a.relevant IS 1
        AND a.category IS 'referral_inquiry')                   AS digest_items,
    SUM(n.status IS 'sent')                                     AS alerts_sent,
    SUM(n.status IS 'failed')                                   AS alerts_failed,
    SUM(n.status IS 'pending')                                  AS alerts_pending,
    -- legacy: repeat-author merging was removed; old rows keep this status
    SUM(n.status IS 'suppressed')                               AS alerts_suppressed,
    SUM(t.is_bootstrap)                                         AS bootstrap_messages
FROM text_messages AS t
LEFT JOIN latest_ai  AS a ON a.chat_id = t.chat_id AND a.message_id = t.message_id
LEFT JOIN latest_pf  AS p ON p.chat_id = t.chat_id AND p.message_id = t.message_id
LEFT JOIN lead_alert AS n ON n.chat_id = t.chat_id AND n.message_id = t.message_id
GROUP BY t.day
ORDER BY t.day
