"""Classification quality on a hand-labelled sample, with confidence intervals.

Reads the CSV contract of ``evaluation/score_predictions.py``
(``sample_id,text_redacted,gold_category,predicted_category,gold_relevant,
predicted_relevant,notes``) and returns numbers only: message text is read
to validate the row but never returned, so it can never reach the dashboard.

Small samples are the norm here (a few hundred rows, a handful of referral
requests), so every precision/recall comes with a Wilson 95% interval: a
recall of 3/4 is "somewhere between 30% and 95%", and the dashboard says so.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..classifier import CATEGORIES

Z_95 = 1.959963984540054

_REQUIRED = ("sample_id", "gold_category", "predicted_category")


class LabelsError(ValueError):
    """The labels file does not match the expected contract."""


def wilson_interval(successes: int, total: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion; ``(0, 0)`` when n=0."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _ratio(successes: int, total: int) -> Dict:
    low, high = wilson_interval(successes, total)
    return {
        "k": successes,
        "n": total,
        "value": (successes / total) if total else None,
        "low": low if total else None,
        "high": high if total else None,
    }


def _parse_bool(value: str) -> Optional[bool]:
    value = (value or "").strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    return None


def load_labels(path: Path) -> List[Tuple[str, str, Optional[bool], Optional[bool]]]:
    """Return ``(gold, predicted, gold_relevant, predicted_relevant)`` rows."""
    rows = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = tuple(field.strip() for field in (reader.fieldnames or ()))
        missing = [field for field in _REQUIRED if field not in fields]
        if missing:
            raise LabelsError("labels CSV must contain: " + ", ".join(_REQUIRED))
        for record in reader:
            record = {
                (key or "").strip(): (value or "") for key, value in record.items()
            }
            gold = record.get("gold_category", "").strip()
            predicted = record.get("predicted_category", "").strip()
            if not gold and not predicted:
                continue
            if gold not in CATEGORIES or predicted not in CATEGORIES:
                raise LabelsError(f"unknown category on line {reader.line_num}")
            rows.append(
                (
                    gold,
                    predicted,
                    _parse_bool(record.get("gold_relevant", "")),
                    _parse_bool(record.get("predicted_relevant", "")),
                )
            )
    return rows


def evaluate_labels(rows) -> Optional[Dict]:
    """Per-category precision/recall with intervals, plus a confusion matrix."""
    rows = list(rows)
    if not rows:
        return None
    observed = [
        category
        for category in CATEGORIES
        if any(gold == category or predicted == category for gold, predicted, _, _ in rows)
    ]
    per_class = []
    for category in observed:
        tp = sum(1 for gold, predicted, _, _ in rows if gold == category and predicted == category)
        predicted_n = sum(1 for _, predicted, _, _ in rows if predicted == category)
        gold_n = sum(1 for gold, _, _, _ in rows if gold == category)
        precision = _ratio(tp, predicted_n)
        recall = _ratio(tp, gold_n)
        f1 = None
        if precision["value"] and recall["value"]:
            f1 = 2 * precision["value"] * recall["value"] / (
                precision["value"] + recall["value"]
            )
        per_class.append(
            {
                "category": category,
                "support": gold_n,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    confusion = {}
    for gold, predicted, _, _ in rows:
        confusion[(gold, predicted)] = confusion.get((gold, predicted), 0) + 1

    relevance_rows = [
        (gold_rel, pred_rel)
        for _, _, gold_rel, pred_rel in rows
        if gold_rel is not None and pred_rel is not None
    ]
    relevance = None
    if relevance_rows:
        tp = sum(1 for g, p in relevance_rows if g and p)
        fp = sum(1 for g, p in relevance_rows if not g and p)
        fn = sum(1 for g, p in relevance_rows if g and not p)
        relevance = {
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "scored": len(relevance_rows),
        }

    correct = sum(1 for gold, predicted, _, _ in rows if gold == predicted)
    return {
        "total": len(rows),
        "accuracy": _ratio(correct, len(rows)),
        "classes": per_class,
        "confusion": [
            {"gold": gold, "predicted": predicted, "n": n}
            for (gold, predicted), n in sorted(confusion.items())
        ],
        "relevance": relevance,
    }
