-- Rule-based baseline vs AI, per day, for the newest classifier version that
-- has results. Only messages with both a rule result and a successful AI
-- analysis are compared.
WITH version AS (
    SELECT classifier_version
    FROM message_classifications
    ORDER BY classified_at_utc DESC
    LIMIT 1
)
SELECT
    t.day,
    c.category  AS rule_category,
    a.category  AS ai_category,
    COUNT(*)    AS n
FROM latest_ai AS a
JOIN text_messages AS t
    ON t.chat_id = a.chat_id AND t.message_id = a.message_id
JOIN message_classifications AS c
    ON c.chat_id = a.chat_id AND c.message_id = a.message_id
   AND c.classifier_version = (SELECT classifier_version FROM version)
WHERE a.status = 'ok'
GROUP BY t.day, c.category, a.category
ORDER BY t.day
