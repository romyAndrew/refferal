#!/usr/bin/env python3
"""Score manually labelled category and relevance predictions from a CSV."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from referral_finder.classifier import CATEGORIES


CSV_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "predicted_category",
    "gold_relevant",
    "predicted_relevant",
    "notes",
)
REQUIRED_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "predicted_category",
)
CATEGORY_FIELDS: Tuple[str, ...] = ("gold_category", "predicted_category")
RELEVANCE_FIELDS: Tuple[str, ...] = ("gold_relevant", "predicted_relevant")
DEFAULT_CSV = _REPO_ROOT / "evaluation" / "labels_template.csv"


class EvaluationError(ValueError):
    """Raised when the labels file does not match the expected contract."""


class NoDataError(EvaluationError):
    """Raised when the labels file contains no data rows."""


@dataclass(frozen=True)
class LabeledRow:
    line_number: int
    sample_id: str
    text_redacted: str
    gold_category: str
    predicted_category: str
    gold_relevant: Optional[bool]
    predicted_relevant: Optional[bool]
    notes: str


@dataclass(frozen=True)
class CategoryScore:
    category: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class RelevanceScore:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    scored_rows: int

    @property
    def support(self) -> int:
        """Number of positive gold labels among the scored rows."""
        return self.true_positives + self.false_negatives


@dataclass(frozen=True)
class Evaluation:
    total: int
    correct: int
    accuracy: float
    category_scores: Tuple[CategoryScore, ...]
    macro_f1: float
    macro_classes: int
    confusion: Dict[Tuple[str, str], int]
    relevance: Optional[RelevanceScore]
    relevance_scored: int


def _parse_binary(value: str, field: str, line_number: int) -> Optional[bool]:
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise EvaluationError(
        f"line {line_number}: {field} must be 'true' or 'false', got {value!r}"
    )


def load_rows(path: Path) -> Tuple[LabeledRow, ...]:
    try:
        handle = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from exc

    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise EvaluationError(f"{path}: CSV header is missing")

        fieldnames = tuple(reader.fieldnames)
        if fieldnames != CSV_FIELDS:
            expected = ",".join(CSV_FIELDS)
            actual = ",".join(fieldnames)
            raise EvaluationError(
                f"{path}: unexpected CSV header; expected {expected!r}, got {actual!r}"
            )

        rows = []
        seen_ids: Dict[str, int] = {}
        for record in reader:
            line_number = reader.line_num
            if None in record:
                raise EvaluationError(
                    f"{path}:{line_number}: CSV row has more fields than the header"
                )

            values = {
                field: (record.get(field) or "").strip() for field in CSV_FIELDS
            }
            if not any(values.values()):
                continue

            for field in REQUIRED_FIELDS:
                if not values[field]:
                    raise EvaluationError(
                        f"{path}:{line_number}: required field {field!r} is empty"
                    )

            sample_id = values["sample_id"]
            if sample_id in seen_ids:
                raise EvaluationError(
                    f"{path}:{line_number}: duplicate sample_id {sample_id!r} "
                    f"(first seen on line {seen_ids[sample_id]})"
                )
            seen_ids[sample_id] = line_number

            for field in CATEGORY_FIELDS:
                if values[field] not in CATEGORIES:
                    allowed = ", ".join(CATEGORIES)
                    raise EvaluationError(
                        f"{path}:{line_number}: invalid {field} {values[field]!r}; "
                        f"allowed values: {allowed}"
                    )

            rows.append(
                LabeledRow(
                    line_number=line_number,
                    sample_id=sample_id,
                    text_redacted=values["text_redacted"],
                    gold_category=values["gold_category"],
                    predicted_category=values["predicted_category"],
                    gold_relevant=_parse_binary(
                        values["gold_relevant"], "gold_relevant", line_number
                    ),
                    predicted_relevant=_parse_binary(
                        values["predicted_relevant"], "predicted_relevant", line_number
                    ),
                    notes=values["notes"],
                )
            )

    if not rows:
        raise NoDataError(
            f"{path}: no labeled examples found; fill the template with at least one row"
        )
    return tuple(rows)


def _relevance_score(rows: Sequence[LabeledRow]) -> Optional[RelevanceScore]:
    complete = [
        row
        for row in rows
        if row.gold_relevant is not None and row.predicted_relevant is not None
    ]
    if not complete:
        return None

    true_positives = sum(
        row.gold_relevant is True and row.predicted_relevant is True for row in complete
    )
    false_positives = sum(
        row.gold_relevant is False and row.predicted_relevant is True
        for row in complete
    )
    false_negatives = sum(
        row.gold_relevant is True and row.predicted_relevant is False
        for row in complete
    )

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return RelevanceScore(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        scored_rows=len(complete),
    )


def evaluate(rows: Sequence[LabeledRow]) -> Evaluation:
    total = len(rows)
    if total == 0:
        raise NoDataError("no labeled examples found")

    gold_counts = {category: 0 for category in CATEGORIES}
    predicted_counts = {category: 0 for category in CATEGORIES}
    true_positives = {category: 0 for category in CATEGORIES}
    confusion = {
        (gold, predicted): 0 for gold in CATEGORIES for predicted in CATEGORIES
    }

    correct = 0
    for row in rows:
        gold = row.gold_category
        predicted = row.predicted_category
        gold_counts[gold] += 1
        predicted_counts[predicted] += 1
        confusion[(gold, predicted)] += 1
        if gold == predicted:
            correct += 1
            true_positives[gold] += 1

    category_scores = []
    f1_by_category = {}
    for category in CATEGORIES:
        tp = true_positives[category]
        support = gold_counts[category]
        predicted = predicted_counts[category]
        false_positives = predicted - tp
        false_negatives = support - tp

        precision = tp / (tp + false_positives) if tp + false_positives else 0.0
        recall = tp / (tp + false_negatives) if tp + false_negatives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        f1_by_category[category] = f1
        category_scores.append(
            CategoryScore(
                category=category,
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
            )
        )

    observed = [
        category
        for category in CATEGORIES
        if gold_counts[category] > 0 or predicted_counts[category] > 0
    ]
    macro_f1 = (
        sum(f1_by_category[category] for category in observed) / len(observed)
        if observed
        else 0.0
    )

    return Evaluation(
        total=total,
        correct=correct,
        accuracy=correct / total,
        category_scores=tuple(category_scores),
        macro_f1=macro_f1,
        macro_classes=len(observed),
        confusion=confusion,
        relevance=_relevance_score(rows),
        relevance_scored=sum(
            row.gold_relevant is not None and row.predicted_relevant is not None
            for row in rows
        ),
    )


def format_report(result: Evaluation) -> str:
    label_width = max(len(category) for category in CATEGORIES) + 2
    lines = [
        f"Evaluated examples: {result.total}",
        f"Category accuracy: {result.accuracy:.4f} "
        f"({result.correct}/{result.total})",
        "",
        "Category metrics:",
        f"{'category':<{label_width}} {'precision':>10} {'recall':>8} "
        f"{'f1':>8} {'support':>8}",
    ]
    for score in result.category_scores:
        lines.append(
            f"{score.category:<{label_width}} {score.precision:>10.4f} "
            f"{score.recall:>8.4f} {score.f1:>8.4f} {score.support:>8d}"
        )

    lines.extend(
        [
            "",
            "Macro-F1 (observed classes in gold or predicted): "
            f"{result.macro_f1:.4f} over {result.macro_classes} classes",
            "",
            "Confusion matrix (rows = gold, columns = predicted):",
        ]
    )

    matrix_label = "gold \\ predicted"
    row_label_width = max(
        len(matrix_label), max(len(category) for category in CATEGORIES)
    )
    column_widths = [
        max(
            len(predicted),
            max(
                len(str(result.confusion[(gold, predicted)]))
                for gold in CATEGORIES
            ),
        )
        for predicted in CATEGORIES
    ]
    lines.append(
        f"{matrix_label:<{row_label_width}} | "
        + " | ".join(
            f"{category:<{width}}"
            for category, width in zip(CATEGORIES, column_widths)
        )
    )
    lines.append(
        "-+-".join(
            ["-" * row_label_width]
            + ["-" * width for width in column_widths]
        )
    )
    for gold in CATEGORIES:
        cells = " | ".join(
            f"{result.confusion[(gold, predicted)]:>{width}d}"
            for predicted, width in zip(CATEGORIES, column_widths)
        )
        lines.append(f"{gold:<{row_label_width}} | {cells}")

    lines.append("")
    if result.relevance is None:
        lines.append(
            "Relevance metrics: skipped "
            f"(relevance_scored={result.relevance_scored}/{result.total}); "
            "no rows have both gold_relevant and predicted_relevant."
        )
    else:
        relevance = result.relevance
        lines.append(
            "Relevance metrics (positive=true): "
            f"relevance_scored={relevance.scored_rows}/{result.total}"
        )
        if relevance.scored_rows < result.total:
            lines.append(
                "Relevance rows excluded (incomplete labels): "
                f"{result.total - relevance.scored_rows}"
            )
        lines.append(
            f"{'label':<{label_width}} {'precision':>10} {'recall':>8} "
            f"{'f1':>8} {'support':>8}"
        )
        lines.append(
            f"{'relevant':<{label_width}} {relevance.precision:>10.4f} "
            f"{relevance.recall:>8.4f} {relevance.f1:>8.4f} "
            f"{relevance.support:>8d}"
        )

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score offline classification predictions from a labelled CSV."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(DEFAULT_CSV),
        help="path to the labelled CSV (default: evaluation/labels_template.csv)",
    )
    args = parser.parse_args(argv)

    try:
        rows = load_rows(Path(args.csv_path))
        result = evaluate(rows)
    except NoDataError as exc:
        print(f"No labeled data: {exc}", file=sys.stderr)
        return 2
    except EvaluationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError, csv.Error) as exc:
        print(f"Error: cannot read {args.csv_path}: {exc}", file=sys.stderr)
        return 1

    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
