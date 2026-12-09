-- Messages and leads per day and hour of the reporting timezone.
SELECT
    t.day,
    t.hour,
    COUNT(*) AS messages,
    SUM(a.status IS 'ok' AND a.relevant IS 1
        AND a.category IS 'referral_request') AS leads
FROM text_messages AS t
LEFT JOIN latest_ai AS a ON a.chat_id = t.chat_id AND a.message_id = t.message_id
GROUP BY t.day, t.hour
ORDER BY t.day, t.hour
