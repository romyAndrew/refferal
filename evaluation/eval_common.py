"""Helpers shared by the offline evaluation scripts.

Each ``evaluation/*.py`` script keeps its own command line and file contract;
only the identical plumbing lives here: the error type, CSV reading/writing,
resumable prediction files and argument parsing. Nothing in this module talks
to Telegram, the network or an LLM, and no message text is ever logged.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from referral_finder.classifier import CATEGORIES  # noqa: E402
from referral_finder.llm.schema import expected_relevant  # noqa: E402


class EvaluationError(ValueError):
    """A safe, user-facing evaluation error (never contains message text)."""


@dataclass(frozen=True)
class Prediction:
    category: str
    relevant: Optional[bool]


def default_output_dir(environ: Optional[Mapping[str, str]] = None) -> Path:
    """Evaluation files live outside the repository (``%LOCALAPPDATA%`` or home)."""
    env = os.environ if environ is None else environ
    local_app_data = env.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home()
    return base / "referral_finder" / "evaluation"


def positive_int(value: str) -> int:
    """``argparse`` type for a strictly positive integer."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_relevant(value: str, line_number: int) -> Optional[bool]:
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise EvaluationError(
        f"predictions file line {line_number}: predicted_relevant must be "
        "true, false, or empty"
    )


def format_relevant(value: Optional[bool]) -> str:
    if value is None:
        return ""
    return "true" if value else "false"


def read_input_rows(path: Path, required_fields: Sequence[str]) -> List[Dict[str, str]]:
    """Read a ``sample_id,text_redacted,...`` CSV; blank lines are skipped."""
    if not path.is_file():
        raise EvaluationError("input CSV does not exist")

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationError("input CSV header is missing")

            raw_fields = tuple(reader.fieldnames)
            fields = tuple(field.strip() for field in raw_fields)
            if len(set(fields)) != len(fields):
                raise EvaluationError("input CSV has duplicate column names")

            if any(field not in fields for field in required_fields):
                raise EvaluationError(
                    "input CSV must contain columns: " + ", ".join(required_fields)
                )

            rows: List[Dict[str, str]] = []
            for record in reader:
                if None in record:
                    raise EvaluationError(
                        f"input CSV line {reader.line_num} has extra fields"
                    )
                values = {
                    field: (record.get(raw_field) or "")
                    for field, raw_field in zip(fields, raw_fields)
                }
                if not any(value.strip() for value in values.values()):
                    continue
                if not values["sample_id"].strip():
                    raise EvaluationError(
                        f"input CSV line {reader.line_num}: sample_id is empty"
                    )
                if not values["text_redacted"].strip():
                    raise EvaluationError(
                        f"input CSV line {reader.line_num}: "
                        "text_redacted is empty"
                    )
                rows.append(values)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EvaluationError(f"cannot read input CSV: {exc}") from exc

    return rows


def load_existing_predictions(
    path: Path, header_fields: Sequence[str]
) -> Dict[str, Prediction]:
    """Read successful predictions of an earlier run so a rerun can skip them."""
    if not path.is_file():
        return {}

    header_fields = tuple(header_fields)
    predictions: Dict[str, Prediction] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationError("predictions file header is missing")
            fields = tuple(field.strip() for field in reader.fieldnames)
            if fields != header_fields:
                raise EvaluationError(
                    "predictions file header must be: " + ",".join(header_fields)
                )
            for record in reader:
                if None in record:
                    raise EvaluationError(
                        f"predictions file line {reader.line_num} has extra fields"
                    )
                sample_id = (record.get("sample_id") or "").strip()
                category = (record.get("predicted_category") or "").strip()
                if not sample_id or not category:
                    raise EvaluationError(
                        f"predictions file line {reader.line_num} is incomplete"
                    )
                if sample_id in predictions:
                    raise EvaluationError(
                        f"predictions file line {reader.line_num}: "
                        "duplicate sample_id"
                    )
                if category not in CATEGORIES:
                    raise EvaluationError(
                        f"predictions file line {reader.line_num}: "
                        "unknown predicted_category"
                    )
                relevant = parse_relevant(
                    record.get("predicted_relevant") or "", reader.line_num
                )
                if relevant != expected_relevant(category):
                    raise EvaluationError(
                        f"predictions file line {reader.line_num}: "
                        "predicted_relevant is inconsistent with category"
                    )
                predictions[sample_id] = Prediction(category, relevant)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EvaluationError(f"cannot read predictions file: {exc}") from exc

    return predictions


def write_csv_atomic(
    path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, str]]
) -> None:
    """Write a CSV through a temporary file so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    os.close(descriptor)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(fieldnames),
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(temp_path), str(path))
    except BaseException:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise
