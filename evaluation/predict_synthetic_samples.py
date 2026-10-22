#!/usr/bin/env python3
"""Run the production DeepSeek classifier on the synthetic gold-label set.

The script is intentionally inert without ``--live``. In live mode it reads only
``sample_id`` and ``text_redacted`` from the input CSV, builds the same prompt and
provider stack as the application, and writes two local result files:

* ``synthetic_predictions_key.csv`` (``sample_id,predicted_category,
  predicted_relevant``);
* ``synthetic_labeled_predictions.csv`` (predictions joined locally with the
  gold fields from the input CSV).

Gold labels are read only **after** a prediction is received and are never sent
to the provider. Successful predictions are persisted after every row, so a
partial run can be resumed without paying for the same rows twice.

The evaluation request budget lives in its own SQLite database inside the
evaluation output directory (``synthetic_api_budget.db``). It is isolated from
the application database and from the application's API budget; it is limited to
``--budget-limit`` HTTP attempts per UTC day and persists between runs. Retries
are disabled for evaluation, so each synthetic row costs at most one attempt.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from referral_finder.classifier import CATEGORIES
from referral_finder.config import ConfigError, load_config
from referral_finder.llm.base import (
    LLMBudgetExceededError,
    LLMConfigError,
    LLMError,
    LLMRequest,
)
from referral_finder.llm.budget import ApiRequestBudget
from referral_finder.llm.factory import DEEPSEEK_API_KEY_ENV, provider_from_config
from referral_finder.llm.schema import (
    ValidationError,
    expected_relevant,
    validate_analysis,
)
from referral_finder.storage import MessageStore

logger = logging.getLogger(__name__)

INPUT_REQUIRED_FIELDS: Tuple[str, ...] = ("sample_id", "text_redacted")
KEY_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "predicted_category",
    "predicted_relevant",
)
LABELED_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "predicted_category",
    "gold_relevant",
    "predicted_relevant",
    "notes",
)

KEY_FILENAME = "synthetic_predictions_key.csv"
LABELED_FILENAME = "synthetic_labeled_predictions.csv"
BUDGET_FILENAME = "synthetic_api_budget.db"
DEFAULT_BUDGET_LIMIT = 12

# The evaluation only needs LLM settings, so Telegram variables are supplied as
# placeholders. ``load_config`` otherwise validates the LLM values exactly as
# the application does. The chats path deliberately does not exist, so no chat
# or session file is ever read.
_TELEGRAM_PLACEHOLDERS = {
    "TG_API_ID": "1",
    "TG_API_HASH": "evaluation-placeholder",
    "TG_SESSION_PATH": "__evaluation_no_session__",
}
_NO_CHATS_PATH = (
    Path(tempfile.gettempdir())
    / "__referral_finder_evaluation_no_chats__"
    / "chats.txt"
)


class EvaluationError(ValueError):
    """A safe, user-facing evaluation error (never contains message text)."""


@dataclass(frozen=True)
class Sample:
    sample_id: str
    text_redacted: str
    gold_category: str
    gold_relevant: str
    notes: str


@dataclass(frozen=True)
class Prediction:
    category: str
    relevant: Optional[bool]


@dataclass(frozen=True)
class RunResult:
    total: int
    successful: int
    failed: int
    attempts: int
    key_path: Path
    labeled_path: Path

    @property
    def complete(self) -> bool:
        return self.successful == self.total


def default_output_dir(environ: Optional[Mapping[str, str]] = None) -> Path:
    env = os.environ if environ is None else environ
    local_app_data = env.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home()
    return base / "referral_finder" / "evaluation"


def _detect_delimiter(first_line: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(first_line, delimiters=",;\t")
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_csv(path: Path) -> Tuple[Tuple[str, ...], List[Dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            first_line = handle.readline()
            if not first_line:
                raise EvaluationError("input CSV is empty")
            delimiter = _detect_delimiter(first_line)
            handle.seek(0)
            reader = csv.DictReader(handle, delimiter=delimiter)
            if reader.fieldnames is None:
                raise EvaluationError("input CSV header is missing")

            raw_fields = tuple(reader.fieldnames)
            fields = tuple(field.strip() for field in raw_fields)
            if len(set(fields)) != len(fields):
                raise EvaluationError("input CSV has duplicate column names")

            missing = [field for field in INPUT_REQUIRED_FIELDS if field not in fields]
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
                        f"input CSV line {reader.line_num}: text_redacted is empty"
                    )
                rows.append(values)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EvaluationError(f"cannot read input CSV: {exc}") from exc

    return fields, rows


def load_samples(path: Path) -> Tuple[Sample, ...]:
    """Validate the synthetic CSV and return only the fields needed locally."""
    if not path.is_file():
        raise EvaluationError("input CSV does not exist")

    _fields, rows = _read_csv(path)
    if not rows:
        raise EvaluationError("input CSV has no data rows")

    samples: List[Sample] = []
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
            Sample(
                sample_id=sample_id,
                text_redacted=values["text_redacted"],
                gold_category=values.get("gold_category", "").strip(),
                gold_relevant=values.get("gold_relevant", "").strip(),
                notes=values.get("notes", "").strip(),
            )
        )
    return tuple(samples)


def _parse_relevant(value: str, line_number: int) -> Optional[bool]:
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


def load_existing_predictions(path: Path) -> Dict[str, Prediction]:
    """Read already-paid predictions so a rerun can skip them."""
    if not path.is_file():
        return {}

    predictions: Dict[str, Prediction] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationError("predictions file header is missing")
            fields = tuple(field.strip() for field in reader.fieldnames)
            if fields != KEY_FIELDS:
                raise EvaluationError(
                    "predictions file header must be: " + ",".join(KEY_FIELDS)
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


def _format_relevant(value: Optional[bool]) -> str:
    if value is None:
        return ""
    return "true" if value else "false"


def _write_csv_atomic(
    path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, str]]
) -> None:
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


def _write_outputs(
    key_path: Path,
    labeled_path: Path,
    samples: Sequence[Sample],
    predictions: Mapping[str, Prediction],
) -> None:
    key_rows = []
    labeled_rows = []
    for sample in samples:
        prediction = predictions.get(sample.sample_id)
        if prediction is None:
            continue
        key_rows.append(
            {
                "sample_id": sample.sample_id,
                "predicted_category": prediction.category,
                "predicted_relevant": _format_relevant(prediction.relevant),
            }
        )
        labeled_rows.append(
            {
                "sample_id": sample.sample_id,
                "text_redacted": sample.text_redacted,
                "gold_category": sample.gold_category,
                "predicted_category": prediction.category,
                "gold_relevant": sample.gold_relevant,
                "predicted_relevant": _format_relevant(prediction.relevant),
                "notes": sample.notes,
            }
        )
    _write_csv_atomic(key_path, KEY_FIELDS, key_rows)
    _write_csv_atomic(labeled_path, LABELED_FIELDS, labeled_rows)


def _evaluation_config(
    environ: Mapping[str, str], budget_limit: int
):
    merged = dict(environ)
    merged.update(_TELEGRAM_PLACEHOLDERS)
    try:
        config = load_config(merged, chats_file=_NO_CHATS_PATH)
    except ConfigError as exc:
        raise EvaluationError(f"invalid LLM configuration: {exc}") from exc

    if not config.llm_enabled:
        raise EvaluationError(
            "LLM_ENABLED=true is required for the live evaluation"
        )
    if (config.llm_provider or "").strip().lower() != "deepseek":
        raise EvaluationError(
            "LLM_PROVIDER must be 'deepseek' for the live evaluation"
        )
    if not (config.llm_model or "").strip():
        raise EvaluationError("LLM_MODEL must not be empty")
    if not (config.llm_base_url or "").strip():
        raise EvaluationError("LLM_BASE_URL must not be empty")
    if not (environ.get(DEEPSEEK_API_KEY_ENV) or "").strip():
        raise EvaluationError(f"{DEEPSEEK_API_KEY_ENV} is not set")

    # Evaluation never retries: one row must cost at most one HTTP attempt.
    return replace(
        config,
        llm_max_retries=0,
        llm_max_api_requests_per_day=budget_limit,
    )


def _prepare_samples(
    samples: Sequence[Sample], seed: Optional[int]
) -> List[Sample]:
    ordered = list(samples)
    if seed is not None:
        random.Random(seed).shuffle(ordered)
    return ordered


async def _predict_pending(
    provider,
    samples: Sequence[Sample],
    predictions: Dict[str, Prediction],
    *,
    key_path: Path,
    labeled_path: Path,
) -> None:
    for sample in samples:
        if sample.sample_id in predictions:
            continue
        try:
            result = await provider.analyze(
                LLMRequest(text=sample.text_redacted, criteria="")
            )
        except LLMBudgetExceededError:
            logger.debug("prediction stopped: evaluation budget exhausted")
            break
        except LLMConfigError:
            logger.debug("prediction stopped (LLMConfigError)")
            break
        except LLMError as exc:
            logger.debug("prediction failed (%s)", type(exc).__name__)
            continue

        # Reuse the production schema validation even for injected providers.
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
            logger.debug("prediction failed (ValidationError)")
            continue
        predictions[sample.sample_id] = Prediction(
            validated.category, validated.relevant
        )
        _write_outputs(key_path, labeled_path, samples, predictions)


def run_file(
    input_path: Path,
    output_dir: Optional[Path] = None,
    *,
    live: bool = False,
    budget_limit: int = DEFAULT_BUDGET_LIMIT,
    seed: Optional[int] = None,
    environ: Optional[Mapping[str, str]] = None,
    provider=None,
    transport=None,
    store=None,
    clock=None,
) -> RunResult:
    """Validate inputs, obtain predictions, and write the two result files.

    ``provider``/``transport``/``store`` exist for offline tests. In normal live
    use they are omitted and the production factory builds a ``DeepSeekProvider``
    with a budget-backed evaluation store.
    """
    if not live:
        raise EvaluationError("refusing to run without --live")
    if not isinstance(budget_limit, int) or isinstance(budget_limit, bool):
        raise EvaluationError("budget limit must be a positive integer")
    if budget_limit < 1:
        raise EvaluationError("budget limit must be a positive integer")

    env = os.environ if environ is None else environ
    samples = load_samples(Path(input_path))
    target_dir = Path(output_dir) if output_dir is not None else default_output_dir(env)
    key_path = target_dir / KEY_FILENAME
    labeled_path = target_dir / LABELED_FILENAME

    existing = load_existing_predictions(key_path)
    sample_ids = {sample.sample_id for sample in samples}
    predictions: Dict[str, Prediction] = {
        sample_id: prediction
        for sample_id, prediction in existing.items()
        if sample_id in sample_ids
    }

    config = None
    if provider is None:
        config = _evaluation_config(env, budget_limit)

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

        day = ApiRequestBudget(
            store, budget_limit, clock=clock
        ).day() if store is not None else None
        before = store.api_requests_used(day) if store is not None else 0

        _write_outputs(key_path, labeled_path, samples, predictions)
        pending = _prepare_samples(samples, seed)
        asyncio.run(
            _predict_pending(
                provider,
                pending,
                predictions,
                key_path=key_path,
                labeled_path=labeled_path,
            )
        )

        after = store.api_requests_used(day) if store is not None else before
        attempts = max(0, after - before)
        _write_outputs(key_path, labeled_path, samples, predictions)

        successful = sum(
            sample.sample_id in predictions for sample in samples
        )
        return RunResult(
            total=len(samples),
            successful=successful,
            failed=len(samples) - successful,
            attempts=attempts,
            key_path=key_path,
            labeled_path=labeled_path,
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
            "Run the production DeepSeek classifier on synthetic gold-labelled "
            "messages. The evaluation API budget is stored in a separate SQLite "
            "database inside the output directory and does not count against the "
            "application budget."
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
        required=True,
        help="synthetic CSV containing at least sample_id and text_redacted",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "directory for result files and the isolated evaluation budget "
            "database (default: %LOCALAPPDATA%\\referral_finder\\evaluation)"
        ),
    )
    parser.add_argument(
        "--budget-limit",
        type=_positive_int,
        default=DEFAULT_BUDGET_LIMIT,
        help="maximum HTTP attempts per UTC day for this isolated evaluation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional seed for a reproducible processing order",
    )
    return parser


def print_summary(result: RunResult) -> None:
    print(f"Input examples: {result.total}")
    print(f"Successful predictions: {result.successful}")
    print(f"Failed predictions: {result.failed}")
    print(f"HTTP attempts used: {result.attempts}")
    print(f"Predictions key: {result.key_path}")
    print(f"Labeled predictions: {result.labeled_path}")
    if not result.complete:
        print(
            f"Incomplete: {result.failed} example(s) have no prediction; "
            "rerun the same command to resume."
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.live:
        print(
            "Error: refusing to run without --live; no HTTP requests were made.",
            file=sys.stderr,
        )
        return 2

    try:
        result = run_file(
            Path(args.input).expanduser(),
            Path(args.output_dir).expanduser() if args.output_dir else None,
            live=True,
            budget_limit=args.budget_limit,
            seed=args.seed,
            environ=os.environ,
        )
    except (EvaluationError, LLMConfigError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (OSError, UnicodeError, csv.Error) as exc:
        print(f"Error: cannot read or write evaluation files: {exc}", file=sys.stderr)
        return 2

    print_summary(result)
    return 0 if result.complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
