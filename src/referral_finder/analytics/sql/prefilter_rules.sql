-- How each prefilter rule performs against the AI verdict.
-- A message that passed through several rules counts once for each rule.
-- "relevant" / "leads" use the AI result as a silver label: they show how much
-- useful traffic each rule lets through, not ground truth.
SELECT
    t.day,
    r.value                                           AS rule_id,
    COUNT(*)                                          AS passed,
    SUM(a.status IS 'ok')                             AS ai_ok,
    SUM(a.status IS 'ok' AND a.relevant IS 1)         AS relevant,
    SUM(a.status IS 'ok' AND a.relevant IS 1
        AND a.category IS 'referral_request')         AS leads
FROM latest_pf AS p
JOIN text_messages AS t ON t.chat_id = p.chat_id AND t.message_id = p.message_id
JOIN json_each(p.matched_rules) AS r
LEFT JOIN latest_ai AS a ON a.chat_id = p.chat_id AND a.message_id = p.message_id
WHERE p.matched = 1
GROUP BY t.day, r.value
ORDER BY t.day, r.value
