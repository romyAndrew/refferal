-- Per chat and day. Chat ids never leave Python: they are replaced by stable
-- anonymous labels (or, on request, by chat titles) before rendering.
SELECT
    t.day,
    t.chat_id,
    COUNT(*)                                         AS messages,
    SUM(p.matched IS 1)                              AS prefilter_passed,
    SUM(a.status IS 'ok')                            AS ai_ok,
    SUM(a.status IS 'ok' AND a.relevant IS 1)        AS relevant,
    SUM(a.status IS 'ok' AND a.relevant IS 1
        AND a.category IS 'referral_request')        AS leads
FROM text_messages AS t
LEFT JOIN latest_ai AS a ON a.chat_id = t.chat_id AND a.message_id = t.message_id
LEFT JOIN latest_pf AS p ON p.chat_id = t.chat_id AND p.message_id = t.message_id
GROUP BY t.day, t.chat_id
ORDER BY t.day, t.chat_id
