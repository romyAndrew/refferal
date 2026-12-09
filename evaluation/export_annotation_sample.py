#!/usr/bin/env python3
"""Export a read-only annotation sample from stored AI analyses.

The export never runs classification, Telegram or network requests. It reads an
existing SQLite database strictly through ``mode=ro`` and writes two separate
CSV files:

* ``annotation_batch.csv`` for manual gold labels (no model predictions);
* ``predictions_key.csv`` for the saved model answers.

Privacy warning: automatic redaction covers URLs/Telegram links, e-mail
addresses, phone numbers and ``@username`` mentions, but it is conservative and
**not exhaustive**. Manually review every exported text and additionally
anonymize names and any other personal information before labelling.

Only synthetic ids (``S001``, ``S002``, ...) are written. Source chat/message
ids are never exported and no reverse mapping is stored. The default output
directory is outside the repository, under
``%LOCALAPPDATA%\\referral_finder\\evaluation``.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from eval_common import positive_int as _positive_int  # noqa: E402

from referral_finder.classifier import CATEGORIES
from referral_finder.config import resolve_environment
from referral_finder.selftest_chats import SelfTestChats


ANNOTATION_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "gold_relevant",
    "notes",
)
PREDICTION_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "predicted_category",
    "predicted_relevant",
)
ANNOTATION_FILENAME = "annotation_batch.csv"
PREDICTION_FILENAME = "predictions_key.csv"
DEFAULT_LIMIT = 50
STATUS_OK = "ok"

_REQUIRED_SCHEMA = {
    "messages": ("chat_id", "message_id", "text"),
    "message_ai_analysis": (
        "chat_id",
        "message_id",
        "provider",
        "model",
        "prompt_version",
        "status",
        "category",
        "relevant",
    ),
}

_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_TELEGRAM_LINK = re.compile(
    r"(?i)\b(?:t\.me|telegram\.me|telegram\.dog|tg://)\S*"
)
_EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_USERNAME = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
_DIGITS = re.compile(r"\D")


class ExportError(RuntimeError):
    """Raised when the sample cannot be exported."""


class IncompatibleSchemaError(ExportError):
    """Raised when the database does not contain the required schema."""


class NoDataError(ExportError):
    """Raised when no exportable successful analyses are available."""

    def __init__(self, available: int, matching: int, reason: str) -> None:
        super().__init__(reason)
        self.available = available
        self.matching = matching
        self.reason = reason


class AmbiguousVersionError(ExportError):
    """Raised when filters still match more than one analysis version."""

    def __init__(self, available: int, matching: int, combinations: int) -> None:
        super().__init__("multiple analysis versions match the filters")
        self.available = available
        self.matching = matching
        self.combinations = combinations


@dataclass(frozen=True)
class ExportSummary:
    available_analyses: int
    matching_analyses: int
    exported: int
    empty_relevance: int
    prompt_version: str
    annotation_path: Path
    predictions_path: Path


def default_output_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "referral_finder" / "evaluation"
    return Path.home() / ".local" / "share" / "referral_finder" / "evaluation"


def _redact_phone(match: "re.Match[str]") -> str:
    digits = _DIGITS.sub("", match.group(0))
    if 10 <= len(digits) <= 15:
        return "[PHONE]"
    return match.group(0)


def redact_text(text: str) -> str:
    """Conservatively redact common direct-contact data from ``text``."""
    redacted = _URL.sub("[URL]", text)
    redacted = _TELEGRAM_LINK.sub("[URL]", redacted)
    redacted = _EMAIL.sub("[EMAIL]", redacted)
    redacted = _PHONE.sub(_redact_phone, redacted)
    redacted = _USERNAME.sub("[USERNAME]", redacted)
    return redacted


def _connect_read_only(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise ExportError(f"database does not exist: {db_path}")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise ExportError(f"cannot open database read-only: {exc}") from exc
    try:
        connection.execute("PRAGMA query_only = ON")
    except Exception:
        connection.close()
        raise
    return connection


def _validate_schema(connection: sqlite3.Connection) -> None:
    for table, required_columns in _REQUIRED_SCHEMA.items():
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        if exists is None:
            raise IncompatibleSchemaError(
                f"required table is missing: {table}"
            )
        existing = {
            row[1]
            for row in connection.execute(f"PRAGMA table_info({table})")
        }
        missing = [
            column for column in required_columns if column not in existing
        ]
        if missing:
            raise IncompatibleSchemaError(
                f"table {table} is missing required column(s): "
                + ", ".join(missing)
            )


def _matching_where(
    provider: Optional[str],
    model: Optional[str],
    prompt_version: Optional[str],
) -> Tuple[str, List[str]]:
    clauses = ["a.status = ?"]
    parameters: List[str] = [STATUS_OK]
    if provider is not None:
        clauses.append("a.provider = ?")
        parameters.append(provider)
    if model is not None:
        clauses.append("a.model = ?")
        parameters.append(model)
    if prompt_version is not None:
        clauses.append("a.prompt_version = ?")
        parameters.append(prompt_version)
    return " AND ".join(clauses), parameters


def _count_ok_analyses(connection: sqlite3.Connection) -> int:
    row = connection.execute(
        "SELECT COUNT(*) FROM message_ai_analysis WHERE status = ?",
        (STATUS_OK,),
    ).fetchone()
    return int(row[0])


def _count_matching(
    connection: sqlite3.Connection, where: str, parameters: Sequence[str]
) -> int:
    row = connection.execute(
        f"SELECT COUNT(*) FROM message_ai_analysis a WHERE {where}",
        parameters,
    ).fetchone()
    return int(row[0])


def _analysis_combinations(
    connection: sqlite3.Connection, where: str, parameters: Sequence[str]
) -> List[Tuple[str, str, str, int]]:
    rows = connection.execute(
        "SELECT a.provider, a.model, a.prompt_version, COUNT(*) "
        "FROM message_ai_analysis a "
        f"WHERE {where} "
        "GROUP BY a.provider, a.model, a.prompt_version "
        "ORDER BY a.provider, a.model, a.prompt_version",
        parameters,
    ).fetchall()
    return [
        (str(row[0]), str(row[1]), str(row[2]), int(row[3]))
        for row in rows
    ]


def _select_messages(
    connection: sqlite3.Connection,
    where: str,
    parameters: Sequence[str],
    provider: str,
    model: str,
    prompt_version: str,
) -> List[Tuple[int, int, str, Optional[int], str]]:
    category_placeholders = ",".join("?" for _ in CATEGORIES)
    sql = (
        "SELECT a.chat_id, a.message_id, a.category, a.relevant, m.text "
        "FROM message_ai_analysis a "
        "JOIN messages m "
        "  ON m.chat_id = a.chat_id AND m.message_id = a.message_id "
        f"WHERE {where} "
        "  AND a.provider = ? AND a.model = ? AND a.prompt_version = ? "
        f"  AND a.category IN ({category_placeholders}) "
        "  AND m.text IS NOT NULL AND TRIM(m.text) <> '' "
        "ORDER BY a.chat_id, a.message_id"
    )
    query_parameters = (
        list(parameters)
        + [provider, model, prompt_version]
        + list(CATEGORIES)
    )
    rows = connection.execute(sql, query_parameters).fetchall()

    seen = set()
    unique: List[Tuple[int, int, str, Optional[int], str]] = []
    for chat_id, message_id, category, relevant, text in rows:
        key = (int(chat_id), int(message_id))
        if key in seen:
            continue
        seen.add(key)
        unique.append(
            (int(chat_id), int(message_id), str(category), relevant, str(text))
        )
    return unique


def _format_relevant(value: Optional[int]) -> str:
    if value is None:
        return ""
    if value == 1:
        return "true"
    if value == 0:
        return "false"
    raise ExportError("stored relevance value is not binary")


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def export_sample(
    db_path: Path,
    output_dir: Path,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    prompt_version: Optional[str] = None,
    limit: int = DEFAULT_LIMIT,
    seed: int = 0,
    test_chats: Optional[SelfTestChats] = None,
) -> ExportSummary:
    if limit <= 0:
        raise ExportError("limit must be a positive integer")

    with closing(_connect_read_only(db_path)) as connection:
        _validate_schema(connection)
        available = _count_ok_analyses(connection)
        where, parameters = _matching_where(provider, model, prompt_version)
        matching = _count_matching(connection, where, parameters)
        combinations = _analysis_combinations(connection, where, parameters)

        if not combinations:
            reason = (
                "no successful analyses are available"
                if available == 0
                else "no successful analyses match the requested filters"
            )
            raise NoDataError(available, matching, reason)
        if len(combinations) > 1:
            raise AmbiguousVersionError(
                available, matching, len(combinations)
            )

        selected_provider, selected_model, selected_version, _ = combinations[0]
        messages = _select_messages(
            connection,
            where,
            parameters,
            selected_provider,
            selected_model,
            selected_version,
        )
        # The owner's test chats (TEST_CHATS) are not real traffic.
        if test_chats is None:
            test_chats = SelfTestChats.parse(None)
        excluded = set(test_chats.chat_ids_in(connection))
        messages = [m for m in messages if m[0] not in excluded]

    if not messages:
        raise NoDataError(
            available,
            matching,
            "no messages with non-empty text and a valid category "
            "are available for the selected analysis version",
        )

    rng = random.Random(seed)
    rng.shuffle(messages)
    sample = messages[:limit]

    annotation_rows = []
    prediction_rows = []
    empty_relevance = 0
    for index, (_, _, category, relevant, text) in enumerate(sample, start=1):
        sample_id = f"S{index:03d}"
        predicted_relevant = _format_relevant(relevant)
        if not predicted_relevant:
            empty_relevance += 1
        annotation_rows.append(
            {
                "sample_id": sample_id,
                "text_redacted": redact_text(text),
                "gold_category": "",
                "gold_relevant": "",
                "notes": "",
            }
        )
        prediction_rows.append(
            {
                "sample_id": sample_id,
                "predicted_category": category,
                "predicted_relevant": predicted_relevant,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = output_dir / ANNOTATION_FILENAME
    predictions_path = output_dir / PREDICTION_FILENAME
    _write_csv(annotation_path, ANNOTATION_FIELDS, annotation_rows)
    _write_csv(predictions_path, PREDICTION_FIELDS, prediction_rows)

    return ExportSummary(
        available_analyses=available,
        matching_analyses=matching,
        exported=len(sample),
        empty_relevance=empty_relevance,
        prompt_version=selected_version,
        annotation_path=annotation_path,
        predictions_path=predictions_path,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a read-only annotation sample from stored successful AI "
            "analyses. The database is opened with SQLite mode=ro."
        ),
        epilog=(
            "Privacy: automatic redaction is conservative but not exhaustive. "
            "Manually review every text and additionally anonymize names and "
            "other personal data before labelling. Output defaults to "
            "%%LOCALAPPDATA%%\\referral_finder\\evaluation."
        ),
    )
    parser.add_argument(
        "--db",
        required=True,
        help="path to an existing SQLite database (opened read-only)",
    )
    parser.add_argument(
        "--provider",
        help="only use analyses from this provider",
    )
    parser.add_argument(
        "--model",
        help="only use analyses from this model",
    )
    parser.add_argument(
        "--prompt-version",
        help="only use analyses with this effective prompt version",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=DEFAULT_LIMIT,
        help=f"maximum number of examples to export (default: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for reproducible sampling (default: 0)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "output directory (default: "
            "%%LOCALAPPDATA%%\\referral_finder\\evaluation)"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    output_dir = args.output_dir or default_output_dir()

    try:
        summary = export_sample(
            Path(args.db),
            output_dir,
            provider=args.provider,
            model=args.model,
            prompt_version=args.prompt_version,
            limit=args.limit,
            seed=args.seed,
            test_chats=SelfTestChats.from_env(resolve_environment()),
        )
    except NoDataError as exc:
        print(f"Successful analyses available: {exc.available}")
        print(f"Analyses matching filters: {exc.matching}")
        print(f"No exportable data: {exc.reason}", file=sys.stderr)
        return 2
    except AmbiguousVersionError as exc:
        print(f"Successful analyses available: {exc.available}")
        print(f"Analyses matching filters: {exc.matching}")
        print(
            "Distinct analysis versions matching filters: "
            f"{exc.combinations}"
        )
        print(
            "No export: multiple analysis versions match; specify "
            "--provider, --model and --prompt-version.",
            file=sys.stderr,
        )
        return 1
    except IncompatibleSchemaError as exc:
        print(f"Error: incompatible schema: {exc}", file=sys.stderr)
        return 1
    except (ExportError, sqlite3.Error, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Successful analyses available: {summary.available_analyses}")
    print(f"Analyses matching filters: {summary.matching_analyses}")
    print(f"Analysis version: {summary.prompt_version}")
    print(f"Exported examples: {summary.exported}")
    if summary.empty_relevance:
        print(
            "Predictions with empty relevance: "
            f"{summary.empty_relevance}"
        )
    print(f"Annotation CSV: {summary.annotation_path}")
    print(f"Predictions CSV: {summary.predictions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
