#!/usr/bin/env python3
"""Compare the previous and current prefilter rules on stored predictions.

The script is fully offline: it reads a predictions CSV written earlier by the
evaluation pipeline, applies both rule sets locally, and prints aggregate counts
plus sample ids. It never prints message text, never calls Telegram/API/LLM, and
never writes to the input CSV.

The "previous" rule set is the current rule set minus the rules introduced by
the latest prefilter extension (``ADDED_RULE_IDS``). The catalog-assisted person
search is applied to both versions because it is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from referral_finder.classifier import normalize
from referral_finder.companies import CompanyCatalogError, load_default_catalog
from referral_finder.prefilter import RULES, prefilter

PREDICTIONS_FILENAME = "recent_predictions.csv"
REQUIRED_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "predicted_category",
)
FOCUS_CATEGORIES: Tuple[str, ...] = (
    "job_interest",
    "referral_request",
    "recruitment_offer",
)

# Rule ids added by the latest prefilter version. The previous version is the
# current rules with these removed; everything else is identical.
ADDED_RULE_IDS = frozenset({"prefilter.company_work"})


class ComparisonError(ValueError):
    """Raised when the predictions file does not match the expected contract."""


@dataclass(frozen=True)
class PredictionRow:
    sample_id: str
    text_redacted: str
    predicted_category: str


@dataclass(frozen=True)
class VersionStats:
    matched: int
    category_matched: Mapping[str, int]


@dataclass(frozen=True)
class Comparison:
    total: int
    old: VersionStats
    new: VersionStats
    category_totals: Mapping[str, int]
    only_new_ids: Tuple[str, ...]
    only_old_ids: Tuple[str, ...]

    @property
    def added(self) -> int:
        return self.new.matched - self.old.matched


def default_predictions_path(environ: Optional[Mapping[str, str]] = None) -> Path:
    env = os.environ if environ is None else environ
    local_app_data = (env.get("LOCALAPPDATA") or "").strip()
    base = (
        Path(local_app_data)
        if local_app_data
        else Path.home() / "AppData" / "Local"
    )
    return base / "referral_finder" / "evaluation" / PREDICTIONS_FILENAME


def load_predictions(path: Path) -> Tuple[PredictionRow, ...]:
    """Read only the columns needed for the comparison; never modify the file."""
    if not path.is_file():
        raise ComparisonError(f"predictions CSV does not exist: {path}")

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ComparisonError("predictions CSV header is missing")

            raw_fields = tuple(reader.fieldnames)
            fields = tuple(field.strip() for field in raw_fields)
            if len(set(fields)) != len(fields):
                raise ComparisonError(
                    "predictions CSV has duplicate column names"
                )

            missing = [
                field for field in REQUIRED_FIELDS if field not in fields
            ]
            if missing:
                raise ComparisonError(
                    "predictions CSV must contain columns: "
                    + ", ".join(REQUIRED_FIELDS)
                )

            rows = []
            seen = set()
            for record in reader:
                if None in record:
                    raise ComparisonError(
                        f"predictions CSV line {reader.line_num} has extra fields"
                    )
                values = {
                    field: (record.get(raw_field) or "")
                    for field, raw_field in zip(fields, raw_fields)
                }
                if not any(value.strip() for value in values.values()):
                    continue

                sample_id = values["sample_id"].strip()
                text_redacted = values["text_redacted"]
                category = values["predicted_category"].strip()
                if not sample_id:
                    raise ComparisonError(
                        f"predictions CSV line {reader.line_num}: "
                        "sample_id is empty"
                    )
                if not text_redacted.strip():
                    raise ComparisonError(
                        f"predictions CSV line {reader.line_num}: "
                        "text_redacted is empty"
                    )
                if sample_id in seen:
                    raise ComparisonError(
                        f"predictions CSV line {reader.line_num}: "
                        "duplicate sample_id"
                    )

                seen.add(sample_id)
                rows.append(
                    PredictionRow(sample_id, text_redacted, category)
                )
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ComparisonError(f"cannot read predictions CSV: {exc}") from exc

    if not rows:
        raise ComparisonError("predictions CSV has no data rows")
    return tuple(rows)


def old_prefilter_matched(text: str, catalog=None) -> bool:
    """Apply the previous rule set (current rules without ``ADDED_RULE_IDS``)."""
    normalized = normalize(text)
    if not normalized:
        return False

    matched_ids = [
        rule.id
        for rule in RULES
        if rule.id not in ADDED_RULE_IDS and rule.pattern.search(normalized)
    ]
    if not matched_ids and catalog is not None:
        if catalog.has_person_search(normalized):
            matched_ids.append("prefilter.company_alias_person")
    return bool(matched_ids)


def compare_predictions(rows: Sequence[PredictionRow], catalog=None) -> Comparison:
    old_category = {category: 0 for category in FOCUS_CATEGORIES}
    new_category = {category: 0 for category in FOCUS_CATEGORIES}
    category_totals = {category: 0 for category in FOCUS_CATEGORIES}
    old_matched = 0
    new_matched = 0
    only_new = []
    only_old = []

    for row in rows:
        old_match = old_prefilter_matched(row.text_redacted, catalog)
        new_match = prefilter(row.text_redacted, catalog).matched

        if old_match:
            old_matched += 1
        if new_match:
            new_matched += 1

        category = row.predicted_category
        if category in category_totals:
            category_totals[category] += 1
            if old_match:
                old_category[category] += 1
            if new_match:
                new_category[category] += 1

        if new_match and not old_match:
            only_new.append(row.sample_id)
        elif old_match and not new_match:
            only_old.append(row.sample_id)

    return Comparison(
        total=len(rows),
        old=VersionStats(old_matched, old_category),
        new=VersionStats(new_matched, new_category),
        category_totals=category_totals,
        only_new_ids=tuple(only_new),
        only_old_ids=tuple(only_old),
    )


def print_summary(result: Comparison) -> None:
    print(f"Total messages: {result.total}")
    print(f"Old prefilter matched: {result.old.matched}")
    print(f"New prefilter matched: {result.new.matched}")
    print(f"Additional messages matched by new: {result.added}")
    if result.only_old_ids:
        print(
            "Messages matched only by old ("
            f"{len(result.only_old_ids)}): "
            + ", ".join(result.only_old_ids)
        )
    print("Category coverage:")
    for category in FOCUS_CATEGORIES:
        print(
            f"  {category}: old={result.old.category_matched[category]}, "
            f"new={result.new.category_matched[category]}, "
            f"total={result.category_totals[category]}"
        )
    print("IDs matched only by new prefilter:")
    if result.only_new_ids:
        for sample_id in result.only_new_ids:
            print(f"  {sample_id}")
    else:
        print("  (none)")


def build_parser(default_input: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare old and new prefilter rules offline on a predictions CSV. "
            "No message text is printed and no external service is called."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help=(
            "predictions CSV to read (default: "
            "%LOCALAPPDATA%\\referral_finder\\evaluation\\recent_predictions.csv)"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser(default_predictions_path())
    args = parser.parse_args(argv)
    input_path = args.input.expanduser()

    try:
        rows = load_predictions(input_path)
        catalog = load_default_catalog()
    except (ComparisonError, CompanyCatalogError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    result = compare_predictions(rows, catalog)
    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
