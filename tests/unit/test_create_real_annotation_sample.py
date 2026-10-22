"""Unit tests for creating a real annotation sample.

All tests use temporary CSV files. No network, Telegram, API, LLM, or
application database is touched.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "evaluation" / "create_real_annotation_sample.py"


def _load_sample_module():
    spec = importlib.util.spec_from_file_location(
        "evaluation_create_real_annotation_sample", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            "cannot load evaluation/create_real_annotation_sample.py"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sample = _load_sample_module()


def _write_input(path, rows, fieldnames=("sample_id", "text_redacted")):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def _make_rows(count):
    return [
        {
            "sample_id": f"HIST{index:06d}",
            "text_redacted": f"message text {index}",
        }
        for index in range(1, count + 1)
    ]


def _read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def test_same_seed_produces_identical_output(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", _make_rows(300))
    before = input_path.read_bytes()
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    sample.create_sample(input_path, first, size=150, seed=12345)
    sample.create_sample(input_path, second, size=150, seed=12345)

    assert first.read_bytes() == second.read_bytes()
    assert input_path.read_bytes() == before


def test_sample_has_unique_ids_from_input(tmp_path):
    rows = _make_rows(300)
    input_path = _write_input(tmp_path / "input.csv", rows)
    output_path = tmp_path / "output.csv"

    summary = sample.create_sample(
        input_path, output_path, size=150, seed=20261019
    )

    fieldnames, selected = _read_rows(output_path)
    selected_ids = [row["sample_id"] for row in selected]
    input_ids = {row["sample_id"] for row in rows}

    assert summary.selected == 150
    assert len(selected) == 150
    assert len(set(selected_ids)) == 150
    assert set(selected_ids) <= input_ids
    assert fieldnames == list(sample.OUTPUT_FIELDS)


def test_output_columns_are_ready_for_manual_annotation(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", _make_rows(10))
    output_path = tmp_path / "output.csv"

    sample.create_sample(input_path, output_path, size=5, seed=1)

    _, selected = _read_rows(output_path)
    assert len(selected) == 5
    for row in selected:
        assert row["gold_category"] == ""
        assert row["gold_relevant"] == ""
        assert row["annotation_notes"] == ""
        assert row["sample_id"]
        assert row["text_redacted"]


def test_too_few_input_rows_fails_without_output(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", _make_rows(10))
    output_path = tmp_path / "output.csv"

    with pytest.raises(sample.SampleError) as excinfo:
        sample.create_sample(input_path, output_path, size=150, seed=1)

    assert "only 10" in str(excinfo.value)
    assert not output_path.exists()


def test_missing_input_file_fails_without_output(tmp_path):
    input_path = tmp_path / "does_not_exist.csv"
    output_path = tmp_path / "output.csv"

    with pytest.raises(sample.SampleError) as excinfo:
        sample.create_sample(input_path, output_path, size=1, seed=1)

    assert "does not exist" in str(excinfo.value)
    assert not output_path.exists()


@pytest.mark.parametrize(
    "fieldnames,row,missing",
    [
        (
            ("sample_id",),
            {"sample_id": "HIST000001"},
            "text_redacted",
        ),
        (
            ("text_redacted",),
            {"text_redacted": "some text"},
            "sample_id",
        ),
    ],
)
def test_missing_required_column_fails_without_output(
    tmp_path, fieldnames, row, missing
):
    input_path = _write_input(
        tmp_path / "input.csv", [row], fieldnames=fieldnames
    )
    output_path = tmp_path / "output.csv"

    with pytest.raises(sample.SampleError) as excinfo:
        sample.create_sample(input_path, output_path, size=1, seed=1)

    assert missing in str(excinfo.value)
    assert not output_path.exists()


def test_parser_uses_required_defaults():
    args = sample._build_parser().parse_args([])

    assert args.size == 150
    assert args.seed == 20261019
    assert args.input is None
    assert args.output is None


def test_main_does_not_print_message_text(tmp_path, capsys):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            {
                "sample_id": "HIST000001",
                "text_redacted": "SECRET_MESSAGE_TEXT",
            },
            {
                "sample_id": "HIST000002",
                "text_redacted": "ANOTHER_SECRET_TEXT",
            },
        ],
    )
    output_path = tmp_path / "output.csv"

    exit_code = sample.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--size",
            "2",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "SECRET_MESSAGE_TEXT" not in captured.out
    assert "SECRET_MESSAGE_TEXT" not in captured.err
    assert "ANOTHER_SECRET_TEXT" not in captured.out
    assert "ANOTHER_SECRET_TEXT" not in captured.err
    assert output_path.is_file()
