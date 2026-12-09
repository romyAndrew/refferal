-- Outgoing LLM HTTP attempts per UTC day (retries included).
-- The counter does not know the chat, so requests made for test-chat messages
-- are estimated from their analysis attempts and subtracted:
--   used        requests for real chats (charts, requests per lead)
--   used_total  the raw counter (compared with the daily limit, which test
--               requests use up too)
WITH test_requests AS (
    SELECT date(analyzed_at_utc, 'unixepoch') AS day_utc,
           SUM(MAX(attempts, 1)) AS n
    FROM message_ai_analysis
    WHERE chat_id IN (SELECT chat_id FROM excluded_chats)
    GROUP BY 1
)
SELECT b.day_utc                          AS day,
       MAX(b.used - COALESCE(t.n, 0), 0)  AS used,
       b.used                             AS used_total
FROM api_request_budget AS b
LEFT JOIN test_requests AS t ON t.day_utc = b.day_utc
ORDER BY b.day_utc
