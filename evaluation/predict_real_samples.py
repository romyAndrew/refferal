#!/usr/bin/env python3
"""Run the production classifier on the annotated real-message sample.

The script is inert without ``--live``. In live mode it sends only the scrubbed
message text to the production provider, using the configured search criteria,
prompt, response schema, and validation path. Gold labels and annotation notes
are kept locally and are never passed to the model.

Outputs (next to ``--output``):

* ``real_predictions.csv`` - exactly the columns accepted by
  ``evaluation/score_predictions.py``; only successfully predicted rows;
* ``real_predictions_status.csv`` - ``sample_id,status,error_type`` for every
  row in the selected input window;
* ``real_api_budget.db`` - an evaluation-only daily API-attempt budget, separate
  from the synthetic evaluation budget and the application database.

Successful predictions are persisted after every row, so a rerun resumes safely.
Only sample ids present in the current input window are considered; stale rows
from an older run are removed from the outputs.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_EVAL_DIR = _REPO_ROOT / "evaluation"
for _path in (_SRC_DIR, _EVAL_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from referral_finder.classifier import CATEGORIES
from referral_finder.llm.base import (
    LLMBudgetExceededError,
    LLMConfigError,
    LLMError,
    LLMRequest,
)
from referral_finder.llm.budget import ApiRequestBudget
from referral_finder.llm.factory import provider_from_config
from referral_finder.llm.schema import (
    ValidationError,
    expected_relevant,
    validate_analysis,
)
from referral_finder.scrubbing import scrub
from referral_finder.storage import MessageStore

from predict_synthetic_samples import (
    EvaluationError,
    Prediction,
    _evaluation_config,
    _format_relevant,
    _parse_relevant,
    _write_csv_atomic,
    default_output_dir,
)

logger = logging.getLogger(__name__)

INPUT_REQUIRED_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "gold_relevant",
    "annotation_notes",
)

# Exactly the contract read by evaluation/score_predictions.py.
SCORE_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "predicted_category",
    "gold_relevant",
    "predicted_relevant",
    "notes",
)
STATUS_FIELDS: Tuple[str, ...] = ("sample_id", "status", "error_type")

INPUT_FILENAME = "real_annotation_sample_annotated.csv"
OUTPUT_FILENAME = "real_predictions.csv"
BUDGET_FILENAME = "real_api_budget.db"
DEFAULT_BUDGET_LIMIT = 200

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_PENDING = "pending"


@dataclass(frozen=True)
class RealSample:
    sample_id: str
    text_redacted: str
    gold_category: str
    gold_relevant: str
    annotation_notes: str


@dataclass(frozen=True)
class RunResult:
    total: int
    successful: int
    failed: int
    pending: int
    attempts: int
    output_path: Path
    status_path: Path

    @property
    def complete(self) -> bool:
        return self.successful == self.total


def default_input_path() -> Path:
    return default_output_dir() / INPUT_FILENAME


def default_output_path() -> Path:
    return default_output_dir() / OUTPUT_FILENAME


def status_path_for(output_path: Path) -> Path:
    return output_path.with_name(output_path.stem + "_status.csv")


def _read_input_rows(path: Path) -> List[Dict[str, str]]:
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

            missing = [
                field
                for field in INPUT_REQUIRED_FIELDS
                if field not in fields
            ]
            if missing:
                raise EvaluationError(
                    "input CSV must contain columns: "
                    + ", ".join(INPUT_REQUIRED_FIELDS)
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


def _parse_gold_relevant(value: str, line_number: int) -> str:
    normalized = value.strip().lower()
    if normalized not in ("true", "false"):
        raise EvaluationError(
            f"input CSV line {line_number}: gold_relevant must be 'true' or "
            "'false'"
        )
    return normalized


def load_samples(path: Path) -> Tuple[RealSample, ...]:
    """Validate every input row before any provider or API call is made."""
    if not path.is_file():
        raise EvaluationError("input CSV does not exist")

    rows = _read_input_rows(path)
    if not rows:
        raise EvaluationError("input CSV has no data rows")

    samples: List[RealSample] = []
    seen: Dict[str, int] = {}
    for line_number, values in enumerate(rows, start=2):
        sample_id = values["sample_id"].strip()
        if sample_id in seen:
            raise EvaluationError(
                f"duplicate sample_id on line {line_number} "
                f"(first seen on line {seen[sample_id]})"
            )
        seen[sample_id] = line_number

        gold_category = values["gold_category"].strip()
        if gold_category not in CATEGORIES:
            raise EvaluationError(
                f"input CSV line {line_number}: invalid gold_category "
                f"{gold_category!r}; allowed values: " + ", ".join(CATEGORIES)
            )
        gold_relevant = _parse_gold_relevant(
            values["gold_relevant"], line_number
        )

        samples.append(
            RealSample(
                sample_id=sample_id,
                text_redacted=values["text_redacted"],
                gold_category=gold_category,
                gold_relevant=gold_relevant,
                annotation_notes=values["annotation_notes"].strip(),
            )
        )
    return tuple(samples)


def load_existing_predictions(path: Path) -> Dict[str, Prediction]:
    """Read successful predictions from a previous run, if the file exists."""
    if not path.is_file():
        return {}

    predictions: Dict[str, Prediction] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationError("predictions file header is missing")
            fields = tuple(field.strip() for field in reader.fieldnames)
            if fields != SCORE_FIELDS:
                raise EvaluationError(
                    "predictions file header must be: " + ",".join(SCORE_FIELDS)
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
                relevant = _parse_relevant(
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


def _write_outputs(
    output_path: Path,
    status_path: Path,
    samples: Sequence[RealSample],
    predictions: Mapping[str, Prediction],
    statuses: Mapping[str, Tuple[str, str]],
) -> None:
    score_rows = []
    status_rows = []
    for sample in samples:
        prediction = predictions.get(sample.sample_id)
        if prediction is not None:
            score_rows.append(
                {
                    "sample_id": sample.sample_id,
                    "text_redacted": sample.text_redacted,
                    "gold_category": sample.gold_category,
                    "predicted_category": prediction.category,
                    "gold_relevant": sample.gold_relevant,
                    "predicted_relevant": _format_relevant(
                        prediction.relevant
                    ),
                    "notes": sample.annotation_notes,
                }
            )

        status, error_type = statuses.get(
            sample.sample_id, (STATUS_PENDING, "")
        )
        status_rows.append(
            {
                "sample_id": sample.sample_id,
                "status": status,
                "error_type": error_type,
            }
        )

    _write_csv_atomic(output_path, SCORE_FIELDS, score_rows)
    _write_csv_atomic(status_path, STATUS_FIELDS, status_rows)


async def _predict_pending(
    provider,
    samples: Sequence[RealSample],
    predictions: Dict[str, Prediction],
    statuses: Dict[str, Tuple[str, str]],
    *,
    criteria: str,
    output_path: Path,
    status_path: Path,
) -> None:
    for sample in samples:
        if sample.sample_id in predictions:
            continue

        scrubbed = scrub(sample.text_redacted)
        try:
            result = await provider.analyze(
                LLMRequest(text=scrubbed.text, criteria=criteria)
            )
        except (LLMBudgetExceededError, LLMConfigError) as exc:
            statuses[sample.sample_id] = (STATUS_PENDING, type(exc).__name__)
            logger.debug("prediction stopped (%s)", type(exc).__name__)
            _write_outputs(
                output_path, status_path, samples, predictions, statuses
            )
            break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - one row must not abort the run
            statuses[sample.sample_id] = (STATUS_FAILED, type(exc).__name__)
            logger.debug("prediction failed (%s)", type(exc).__name__)
            _write_outputs(
                output_path, status_path, samples, predictions, statuses
            )
            continue

        try:
            validated = validate_analysis(
                {
                    "category": result.category,
                    "relevant": result.relevant,
                    "confidence": result.confidence,
                    "explanation": result.explanation,
                }
            )
        except ValidationError as exc:
            statuses[sample.sample_id] = (STATUS_FAILED, type(exc).__name__)
            logger.debug("prediction failed (ValidationError)")
            _write_outputs(
                output_path, status_path, samples, predictions, statuses
            )
            continue

        predictions[sample.sample_id] = Prediction(
            validated.category, validated.relevant
        )
        statuses[sample.sample_id] = (STATUS_OK, "")
        _write_outputs(
            output_path, status_path, samples, predictions, statuses
        )


def run_file(
    input_path: Path,
    output_path: Optional[Path] = None,
    *,
    live: bool = False,
    limit: Optional[int] = None,
    budget_limit: int = DEFAULT_BUDGET_LIMIT,
    criteria: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
    provider=None,
    transport=None,
    store=None,
    clock=None,
) -> RunResult:
    """Validate inputs, classify the selected window, and write result files."""
    if not live:
        raise EvaluationError("refusing to run without --live")
    if not isinstance(budget_limit, int) or isinstance(budget_limit, bool):
        raise EvaluationError("budget limit must be a positive integer")
    if budget_limit < 1:
        raise EvaluationError("budget limit must be a positive integer")
    if limit is not None and (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise EvaluationError("limit must be a positive integer")

    env = os.environ if environ is None else environ
    all_samples = load_samples(Path(input_path))
    samples = (
        all_samples[:limit] if limit is not None else all_samples
    )
    selected_ids = {sample.sample_id for sample in samples}

    target = (
        Path(output_path).expanduser()
        if output_path is not None
        else default_output_path()
    )
    status_path = status_path_for(target)

    existing = load_existing_predictions(target)
    predictions: Dict[str, Prediction] = {
        sample_id: prediction
        for sample_id, prediction in existing.items()
        if sample_id in selected_ids
    }
    statuses: Dict[str, Tuple[str, str]] = {
        sample.sample_id: (STATUS_PENDING, "") for sample in samples
    }
    for sample_id in predictions:
        statuses[sample_id] = (STATUS_OK, "")

    config = None
    if provider is None:
        config = _evaluation_config(env, budget_limit)
        criteria = config.llm_criteria
    elif criteria is None:
        # Offline injection without a full Config: mirror the production
        # LLM_CRITERIA setting, which is empty by default.
        criteria = (env.get("LLM_CRITERIA") or "").strip()

    owned_store = False
    if store is None and config is not None:
        store = MessageStore(target.parent / BUDGET_FILENAME)
        owned_store = True

    try:
        if provider is None:
            provider = provider_from_config(
                config,
                store=store,
                transport=transport,
                environ=env,
                clock=clock,
            )

        day = (
            ApiRequestBudget(store, budget_limit, clock=clock).day()
            if store is not None
            else None
        )
        before = store.api_requests_used(day) if store is not None else 0

        _write_outputs(
            target, status_path, samples, predictions, statuses
        )
        asyncio.run(
            _predict_pending(
                provider,
                samples,
                predictions,
                statuses,
                criteria=criteria,
                output_path=target,
                status_path=status_path,
            )
        )

        after = store.api_requests_used(day) if store is not None else before
        attempts = max(0, after - before)
        _write_outputs(
            target, status_path, samples, predictions, statuses
        )

        successful = sum(
            sample.sample_id in predictions for sample in samples
        )
        failed = sum(
            status == STATUS_FAILED for status, _ in statuses.values()
        )
        pending = len(samples) - successful - failed
        return RunResult(
            total=len(samples),
            successful=successful,
            failed=failed,
            pending=pending,
            attempts=attempts,
            output_path=target,
            status_path=status_path,
        )
    finally:
        if owned_store and store is not None:
            store.close()


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the production classifier on the annotated real-message "
            "sample. Requires explicit --live before any API call. Gold labels "
            "are never sent to the model."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="required explicit opt-in before any HTTP request can be made",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "annotated CSV (default: "
            "%LOCALAPPDATA%\\referral_finder\\evaluation"
            "\\real_annotation_sample_annotated.csv)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "scorer-ready predictions CSV (default: "
            "%LOCALAPPDATA%\\referral_finder\\evaluation\\real_predictions.csv)"
        ),
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="process only the first N input rows (for a small trial run)",
    )
    parser.add_argument(
        "--budget-limit",
        type=_positive_int,
        default=DEFAULT_BUDGET_LIMIT,
        help="maximum HTTP attempts per UTC day for this evaluation",
    )
    return parser


def print_summary(result: RunResult) -> None:
    print(f"Input examples: {result.total}")
    print(f"Successful predictions: {result.successful}")
    print(f"Failed predictions: {result.failed}")
    print(f"Pending predictions: {result.pending}")
    print(f"HTTP attempts used: {result.attempts}")
    print(f"Predictions CSV: {result.output_path}")
    print(f"Status CSV: {result.status_path}")
    print(f"Status: {'ok' if result.complete else 'incomplete'}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.live:
        print(
            "Error: refusing to run without --live; no API requests were made.",
            file=sys.stderr,
        )
        return 2

    input_path = (
        args.input.expanduser()
        if args.input is not None
        else default_input_path()
    )
    output_path = (
        args.output.expanduser()
        if args.output is not None
        else default_output_path()
    )

    try:
        result = run_file(
            input_path,
            output_path,
            live=True,
            limit=args.limit,
            budget_limit=args.budget_limit,
            environ=os.environ,
        )
    except (EvaluationError, LLMConfigError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (OSError, UnicodeError, csv.Error) as exc:
        print(
            f"Error: cannot read or write evaluation files: {exc}",
            file=sys.stderr,
        )
        return 2

    print_summary(result)
    return 0 if result.complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
