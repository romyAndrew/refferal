-- AI categories per day (successful analyses only, latest per message).
SELECT t.day, a.category, COUNT(*) AS n
FROM text_messages AS t
JOIN latest_ai AS a ON a.chat_id = t.chat_id AND a.message_id = t.message_id
WHERE a.status = 'ok'
GROUP BY t.day, a.category
ORDER BY t.day, a.category
