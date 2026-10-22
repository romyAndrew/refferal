#!/usr/bin/env python3
"""Batch-classify the collected recent Telegram messages.

The script is inert without ``--live``. In live mode it sends only the scrubbed
message text to the production provider, using the configured search criteria,
prompt, response schema, and validation path. There are no gold labels in this
data set, so nothing except ``text_redacted`` can reach the model.

Outputs (all in the selected output directory):

* ``recent_predictions.csv`` - every successful prediction;
* ``recent_predictions_status.csv`` - per-row ``ok``/``failed``/``pending``;
* ``recent_lead_candidates.csv`` - lead categories or any relevant prediction;
* ``recent_uncertain.csv`` - predictions with category ``uncertain``.

The evaluation budget is the existing ``real_api_budget.db`` in the same
directory, so earlier live evaluation requests are counted. Retries are
disabled. Successful rows are persisted after every prediction, and a rerun
resumes them while ignoring stale ids from an older input file.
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

INPUT_REQUIRED_FIELDS: Tuple[str, ...] = ("sample_id", "text_redacted")

PREDICTION_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "predicted_category",
    "predicted_relevant",
    "notes",
)
STATUS_FIELDS: Tuple[str, ...] = ("sample_id", "status", "error_type")

INPUT_FILENAME = "recent_messages.csv"
PREDICTIONS_FILENAME = "recent_predictions.csv"
STATUS_FILENAME = "recent_predictions_status.csv"
LEADS_FILENAME = "recent_lead_candidates.csv"
UNCERTAIN_FILENAME = "recent_uncertain.csv"
BUDGET_FILENAME = "real_api_budget.db"
DEFAULT_BUDGET_LIMIT = 1000

LEAD_CATEGORIES = frozenset(
    {
        "referral_request",
        "job_interest",
        "referral_offer",
        "recruitment_offer",
        "company_contact_search",
    }
)

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_PENDING = "pending"


@dataclass(frozen=True)
class RecentSample:
    sample_id: str
    text_redacted: str


@dataclass(frozen=True)
class OutputPaths:
    predictions: Path
    status: Path
    leads: Path
    uncertain: Path


@dataclass(frozen=True)
class RunResult:
    total: int
    successful: int
    failed: int
    pending: int
    attempts: int
    category_counts: Mapping[str, int]
    paths: OutputPaths

    @property
    def complete(self) -> bool:
        return self.successful == self.total


def default_input_path() -> Path:
    return default_output_dir() / INPUT_FILENAME


def output_paths(output_dir: Path) -> OutputPaths:
    return OutputPaths(
        predictions=output_dir / PREDICTIONS_FILENAME,
        status=output_dir / STATUS_FILENAME,
        leads=output_dir / LEADS_FILENAME,
        uncertain=output_dir / UNCERTAIN_FILENAME,
    )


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


def load_samples(path: Path) -> Tuple[RecentSample, ...]:
    """Validate the input before any provider or paid API call is created."""
    if not path.is_file():
        raise EvaluationError("input CSV does not exist")

    rows = _read_input_rows(path)
    if not rows:
        raise EvaluationError("input CSV has no data rows")

    samples: List[RecentSample] = []
    seen: Dict[str, int] = {}
    for line_number, values in enumerate(rows, start=2):
        sample_id = values["sample_id"].strip()
        if sample_id in seen:
            raise EvaluationError(
                f"duplicate sample_id on line {line_number} "
                f"(first seen on line {seen[sample_id]})"
            )
        seen[sample_id] = line_number
        samples.append(
            RecentSample(
                sample_id=sample_id,
                text_redacted=values["text_redacted"],
            )
        )
    return tuple(samples)


def load_existing_predictions(path: Path) -> Dict[str, Prediction]:
    """Read successful predictions persisted by an earlier run."""
    if not path.is_file():
        return {}

    predictions: Dict[str, Prediction] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationError("predictions file header is missing")
            fields = tuple(field.strip() for field in reader.fieldnames)
            if fields != PREDICTION_FIELDS:
                raise EvaluationError(
                    "predictions file header must be: "
                    + ",".join(PREDICTION_FIELDS)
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


def is_lead_candidate(category: str, relevant: Optional[bool]) -> bool:
    """Lead categories always qualify; any relevant category qualifies too."""
    return category in LEAD_CATEGORIES or relevant is True


def _prediction_row(
    sample: RecentSample, prediction: Prediction
) -> Dict[str, str]:
    return {
        "sample_id": sample.sample_id,
        "text_redacted": sample.text_redacted,
        "predicted_category": prediction.category,
        "predicted_relevant": _format_relevant(prediction.relevant),
        "notes": "",
    }


def _write_outputs(
    paths: OutputPaths,
    samples: Sequence[RecentSample],
    predictions: Mapping[str, Prediction],
    statuses: Mapping[str, Tuple[str, str]],
) -> None:
    prediction_rows = []
    lead_rows = []
    uncertain_rows = []
    status_rows = []

    for sample in samples:
        prediction = predictions.get(sample.sample_id)
        if prediction is not None:
            row = _prediction_row(sample, prediction)
            prediction_rows.append(row)
            if is_lead_candidate(prediction.category, prediction.relevant):
                lead_rows.append(row)
            if prediction.category == "uncertain":
                uncertain_rows.append(row)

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

    _write_csv_atomic(paths.predictions, PREDICTION_FIELDS, prediction_rows)
    _write_csv_atomic(paths.status, STATUS_FIELDS, status_rows)
    _write_csv_atomic(paths.leads, PREDICTION_FIELDS, lead_rows)
    _write_csv_atomic(paths.uncertain, PREDICTION_FIELDS, uncertain_rows)


async def _predict_pending(
    provider,
    samples: Sequence[RecentSample],
    predictions: Dict[str, Prediction],
    statuses: Dict[str, Tuple[str, str]],
    *,
    criteria: str,
    paths: OutputPaths,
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
            _write_outputs(paths, samples, predictions, statuses)
            break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - one row must not abort the run
            statuses[sample.sample_id] = (STATUS_FAILED, type(exc).__name__)
            logger.debug("prediction failed (%s)", type(exc).__name__)
            _write_outputs(paths, samples, predictions, statuses)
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
        except ValidationError:
            statuses[sample.sample_id] = (
                STATUS_FAILED,
                "ValidationError",
            )
            logger.debug("prediction failed (ValidationError)")
            _write_outputs(paths, samples, predictions, statuses)
            continue

        predictions[sample.sample_id] = Prediction(
            validated.category, validated.relevant
        )
        statuses[sample.sample_id] = (STATUS_OK, "")
        _write_outputs(paths, samples, predictions, statuses)


def run_file(
    input_path: Path,
    output_dir: Optional[Path] = None,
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

    target_dir = (
        Path(output_dir).expanduser()
        if output_dir is not None
        else default_output_dir(env)
    )
    paths = output_paths(target_dir)

    existing = load_existing_predictions(paths.predictions)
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
        criteria = (env.get("LLM_CRITERIA") or "").strip()

    owned_store = False
    if store is None and config is not None:
        store = MessageStore(target_dir / BUDGET_FILENAME)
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

        _write_outputs(paths, samples, predictions, statuses)
        asyncio.run(
            _predict_pending(
                provider,
                samples,
                predictions,
                statuses,
                criteria=criteria,
                paths=paths,
            )
        )

        after = store.api_requests_used(day) if store is not None else before
        attempts = max(0, after - before)
        _write_outputs(paths, samples, predictions, statuses)

        successful = sum(
            sample.sample_id in predictions for sample in samples
        )
        failed = sum(
            status == STATUS_FAILED for status, _ in statuses.values()
        )
        pending = len(samples) - successful - failed
        category_counts = {category: 0 for category in CATEGORIES}
        for sample in samples:
            prediction = predictions.get(sample.sample_id)
            if prediction is not None:
                category_counts[prediction.category] += 1

        return RunResult(
            total=len(samples),
            successful=successful,
            failed=failed,
            pending=pending,
            attempts=attempts,
            category_counts=category_counts,
            paths=paths,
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
            "Batch-classify recently collected Telegram messages with the "
            "production classifier. Requires explicit --live. No message text "
            "is printed."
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
            "input CSV with sample_id and text_redacted (default: "
            "%LOCALAPPDATA%\\referral_finder\\evaluation\\recent_messages.csv)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "output directory for the four result CSVs and the evaluation "
            "budget (default: %LOCALAPPDATA%\\referral_finder\\evaluation)"
        ),
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="process only the first N input rows",
    )
    parser.add_argument(
        "--budget-limit",
        type=_positive_int,
        default=DEFAULT_BUDGET_LIMIT,
        help="maximum HTTP attempts per UTC day for this evaluation",
    )
    return parser


def print_summary(result: RunResult) -> None:
    print(f"Successful predictions: {result.successful}")
    print(f"Failed predictions: {result.failed}")
    print(f"Pending predictions: {result.pending}")
    print(f"HTTP attempts used: {result.attempts}")
    print("Category counts:")
    for category in CATEGORIES:
        print(f"  {category}: {result.category_counts.get(category, 0)}")
    print(f"Predictions CSV: {result.paths.predictions}")
    print(f"Status CSV: {result.paths.status}")
    print(f"Lead candidates CSV: {result.paths.leads}")
    print(f"Uncertain CSV: {result.paths.uncertain}")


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

    try:
        result = run_file(
            input_path,
            args.output.expanduser() if args.output is not None else None,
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
