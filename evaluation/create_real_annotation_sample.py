#!/usr/bin/env python3
"""Create a reproducible random annotation sample from collected messages.

Input is the CSV produced by ``evaluation/collect_recent_messages.py`` with the
columns ``sample_id,text_redacted``. The script selects unique messages without
replacement, adds empty manual-annotation columns, and writes a new CSV.

It uses only the Python standard library. It never connects to Telegram, calls
an API or LLM, opens the application database, or modifies the input CSV. Message
texts are never printed to the console.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

DEFAULT_SIZE = 150
DEFAULT_SEED = 20261019
INPUT_FILENAME = "recent_messages.csv"
OUTPUT_FILENAME = "real_annotation_sample.csv"

INPUT_FIELDS: Tuple[str, ...] = ("sample_id", "text_redacted")
OUTPUT_FIELDS: Tuple[str, ...] = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "gold_relevant",
    "annotation_notes",
)


class SampleError(RuntimeError):
    """Raised when the annotation sample cannot be created."""


@dataclass(frozen=True)
class SampleSummary:
    """Result of a successful sampling run."""

    input_rows: int
    selected: int
    seed: int
    output_path: Path


def default_evaluation_dir() -> Path:
    """Return the default evaluation directory outside the repository."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "referral_finder" / "evaluation"
    return Path.home() / ".local" / "share" / "referral_finder" / "evaluation"


def default_input_path() -> Path:
    return default_evaluation_dir() / INPUT_FILENAME


def default_output_path() -> Path:
    return default_evaluation_dir() / OUTPUT_FILENAME


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _read_input_rows(path: Path):
    if not path.is_file():
        raise SampleError(f"input CSV does not exist: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or ()
        missing = [
            column for column in INPUT_FIELDS if column not in fieldnames
        ]
        if missing:
            raise SampleError(
                "input CSV is missing required column(s): "
                + ", ".join(missing)
            )

        rows = []
        seen_ids = set()
        for row in reader:
            sample_id = row.get("sample_id")
            text = row.get("text_redacted")
            if sample_id is None or text is None:
                raise SampleError(
                    "input CSV contains a row without sample_id or text_redacted"
                )
            sample_id = str(sample_id)
            if sample_id in seen_ids:
                raise SampleError(
                    f"input CSV contains duplicate sample_id: {sample_id}"
                )
            seen_ids.add(sample_id)
            rows.append(
                {
                    "sample_id": sample_id,
                    "text_redacted": str(text),
                }
            )
    return rows


def _write_output(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=OUTPUT_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "text_redacted": row["text_redacted"],
                    "gold_category": "",
                    "gold_relevant": "",
                    "annotation_notes": "",
                }
            )


def create_sample(
    input_path: Path,
    output_path: Path,
    *,
    size: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
) -> SampleSummary:
    """Sample ``size`` unique input rows and write the annotation CSV."""
    input_path = Path(input_path).expanduser()
    output_path = Path(output_path).expanduser()

    if size <= 0:
        raise SampleError("sample size must be a positive integer")
    if input_path.resolve() == output_path.resolve():
        raise SampleError("input and output paths must be different")

    rows = _read_input_rows(input_path)
    if len(rows) < size:
        raise SampleError(
            f"requested {size} messages but the input contains only "
            f"{len(rows)}"
        )

    selected = random.Random(seed).sample(rows, size)
    _write_output(output_path, selected)

    return SampleSummary(
        input_rows=len(rows),
        selected=len(selected),
        seed=seed,
        output_path=output_path,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a reproducible random annotation sample from a collected "
            "messages CSV. Message texts are never printed."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "input CSV (default: "
            "%LOCALAPPDATA%\\referral_finder\\evaluation\\recent_messages.csv)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "output CSV (default: "
            "%LOCALAPPDATA%\\referral_finder\\evaluation"
            "\\real_annotation_sample.csv)"
        ),
    )
    parser.add_argument(
        "--size",
        type=_positive_int,
        default=DEFAULT_SIZE,
        help=f"number of unique messages to sample (default: {DEFAULT_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"random seed for reproducibility (default: {DEFAULT_SEED})",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    input_path = args.input if args.input is not None else default_input_path()
    output_path = (
        args.output if args.output is not None else default_output_path()
    )

    try:
        summary = create_sample(
            input_path,
            output_path,
            size=args.size,
            seed=args.seed,
        )
    except (SampleError, OSError, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Input rows: {summary.input_rows}")
    print(f"Selected messages: {summary.selected}")
    print(f"Seed: {summary.seed}")
    print(f"CSV: {summary.output_path}")
    print("Status: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
