"""Rule-based classification results."""

from __future__ import annotations

from ..classifier import CANDIDATE_CATEGORIES as _CANDIDATE_CATEGORIES
from ..classifier import RULE_CATEGORIES as _RULE_CATEGORIES

from .common import (
    _INT64_MIN,
)


_INSERT_CLASSIFICATION = """
INSERT INTO message_classifications (
    chat_id, message_id, classifier_version, category, score,
    matched_rules, classified_at_utc
)
VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(chat_id, message_id, classifier_version) DO NOTHING
"""

_SELECT_UNCLASSIFIED = """
SELECT m.chat_id, m.message_id, m.text
FROM messages m
LEFT JOIN message_classifications c
    ON c.chat_id = m.chat_id
   AND c.message_id = m.message_id
   AND c.classifier_version = ?
WHERE m.text IS NOT NULL
  AND c.chat_id IS NULL
  AND (m.chat_id, m.message_id) > (?, ?)
ORDER BY m.chat_id, m.message_id
LIMIT ?
"""

_COUNT_UNCLASSIFIED = """
SELECT COUNT(*)
FROM messages m
LEFT JOIN message_classifications c
    ON c.chat_id = m.chat_id
   AND c.message_id = m.message_id
   AND c.classifier_version = ?
WHERE m.text IS NOT NULL AND c.chat_id IS NULL
"""

_SELECT_CANDIDATES = """
SELECT m.chat_id, m.message_id, m.date_utc, m.sender_id, c.category, c.score
FROM message_classifications c
JOIN messages m
    ON m.chat_id = c.chat_id AND m.message_id = c.message_id
WHERE c.classifier_version = ?
  AND c.category IN ({placeholders})
ORDER BY m.date_utc, m.chat_id, m.message_id
LIMIT ?
"""


class ClassificationsMixin:
    """Rule-based classification results.

    Mixed into :class:`MessageStore`; uses its ``self._conn``.
    """

    # --- classifier results ------------------------------------------------

    def save_classifications(self, rows) -> int:
        """Persist classifier results (idempotent per ``classifier_version``).

        Each row is ``(chat_id, message_id, classifier_version, category, score,
        matched_rules_json, classified_at_utc)``. Returns the number of new rows
        written; existing (chat_id, message_id, version) rows are left as is.
        Categories outside :data:`classifier.RULE_CATEGORIES` (including the
        LLM-only ``company_contact_search``) raise ``ValueError`` before any
        SQLite write, so they cannot trigger an unhandled IntegrityError.
        """
        rows = list(rows)
        if not rows:
            return 0
        allowed = set(_RULE_CATEGORIES)
        for row in rows:
            category = row[3]
            if category not in allowed:
                raise ValueError(
                    f"category {category!r} is not allowed for "
                    "rule-based classifications"
                )
        before = self._conn.total_changes
        self._conn.executemany(_INSERT_CLASSIFICATION, rows)
        self._conn.commit()
        return int(self._conn.total_changes - before)

    def get_classification(self, chat_id, message_id, version):
        """Return a stored classification as a dict, or ``None``."""
        row = self._conn.execute(
            "SELECT category, score, matched_rules, classified_at_utc "
            "FROM message_classifications "
            "WHERE chat_id = ? AND message_id = ? AND classifier_version = ?",
            (int(chat_id), int(message_id), version),
        ).fetchone()
        if row is None:
            return None
        return {
            "category": row[0],
            "score": float(row[1]),
            "matched_rules": row[2],
            "classified_at_utc": int(row[3]),
        }

    def count_unclassified(self, version) -> int:
        """Number of text messages that have no result for ``version``."""
        return int(
            self._conn.execute(_COUNT_UNCLASSIFIED, (version,)).fetchone()[0]
        )

    def iter_unclassified(self, version, batch_size: int = 500):
        """Yield batches of ``(chat_id, message_id, text)`` needing ``version``.

        Keyset-paginated by ``(chat_id, message_id)`` so classification can be
        committed per batch and resumed after interruption without re-reading
        already-classified rows.
        """
        last_chat = _INT64_MIN
        last_message = _INT64_MIN
        while True:
            rows = self._conn.execute(
                _SELECT_UNCLASSIFIED,
                (version, last_chat, last_message, int(batch_size)),
            ).fetchall()
            if not rows:
                return
            yield [(int(r[0]), int(r[1]), r[2]) for r in rows]
            last_chat = int(rows[-1][0])
            last_message = int(rows[-1][1])
            if len(rows) < batch_size:
                return

    def iter_candidates(self, version, categories=None, limit=None):
        """Yield candidate messages of ``version`` for the given categories.

        Defaults to the candidate categories (``referral_request``,
        ``job_interest``). Yields ``(chat_id, message_id, date_utc, sender_id,
        category, score)``. The version is passed explicitly (no SQL view with a
        dangling parameter).
        """
        cats = tuple(categories) if categories is not None else _CANDIDATE_CATEGORIES
        if not cats:
            return
        placeholders = ",".join("?" for _ in cats)
        sql = _SELECT_CANDIDATES.format(placeholders=placeholders)
        params = [version, *cats, -1 if limit is None else int(limit)]
        for row in self._conn.execute(sql, params):
            yield (int(row[0]), int(row[1]), int(row[2]), row[3], row[4], float(row[5]))
