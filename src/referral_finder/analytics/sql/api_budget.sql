-- Outgoing LLM HTTP attempts per UTC day (retries included).
SELECT day_utc AS day, used
FROM api_request_budget
ORDER BY day_utc
