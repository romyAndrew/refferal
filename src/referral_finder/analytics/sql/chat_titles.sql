-- Latest known title per chat (used only with --show-chat-titles).
SELECT chat_id, MAX(chat_title) AS chat_title
FROM messages
WHERE chat_title IS NOT NULL
GROUP BY chat_id
