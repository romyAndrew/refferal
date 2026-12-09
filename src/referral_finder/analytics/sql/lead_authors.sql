-- Who asks for referral links: sender ids are mapped to anonymous indexes in
-- Python, so only "same author / different author" survives.
SELECT t.day, t.sender_id, t.sender_kind
FROM text_messages AS t
JOIN latest_ai AS a ON a.chat_id = t.chat_id AND a.message_id = t.message_id
WHERE a.status = 'ok' AND a.relevant = 1 AND a.category = 'referral_request'
ORDER BY t.date_utc
