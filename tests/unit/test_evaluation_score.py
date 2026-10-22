from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "evaluation" / "score_predictions.py"
FIELDS = [
    "sample_id",
    "text_redacted",
    "gold_category",
    "predicted_category",
    "gold_relevant",
    "predicted_relevant",
    "notes",
]


def _load_score_module():
    spec = importlib.util.spec_from_file_location("evaluation_score_predictions", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load evaluation/score_predictions.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


score = _load_score_module()


def _row(
    sample_id,
    gold_category,
    predicted_category,
    gold_relevant="",
    predicted_relevant="",
    text_redacted="redacted",
    notes="",
):
    return {
        "sample_id": sample_id,
        "text_redacted": text_redacted,
        "gold_category": gold_category,
        "predicted_category": predicted_category,
        "gold_relevant": gold_relevant,
        "predicted_relevant": predicted_relevant,
        "notes": notes,
    }


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_evaluate_category_metrics(tmp_path):
    path = _write_csv(
        tmp_path / "labels.csv",
        [
            _row("1", "referral_request", "referral_request", "true", "true"),
            _row("2", "job_interest", "referral_request", "true", "true"),
            _row("3", "irrelevant", "irrelevant", "false", "false"),
            _row("4", "referral_request", "job_interest", "true", "false"),
        ],
    )

    result = score.evaluate(score.load_rows(path))
    by_category = {item.category: item for item in result.category_scores}

    assert result.total == 4
    assert result.correct == 2
    assert result.accuracy == pytest.approx(0.5)

    assert by_category["referral_request"].precision == pytest.approx(0.5)
    assert by_category["referral_request"].recall == pytest.approx(0.5)
    assert by_category["referral_request"].f1 == pytest.approx(0.5)
    assert by_category["referral_request"].support == 2

    assert by_category["job_interest"].precision == pytest.approx(0.0)
    assert by_category["job_interest"].recall == pytest.approx(0.0)
    assert by_category["job_interest"].f1 == pytest.approx(0.0)

    assert by_category["irrelevant"].precision == pytest.approx(1.0)
    assert by_category["irrelevant"].recall == pytest.approx(1.0)
    assert by_category["irrelevant"].f1 == pytest.approx(1.0)

    assert result.macro_classes == 3
    assert result.macro_f1 == pytest.approx(0.5)
    assert result.confusion[("referral_request", "referral_request")] == 1
    assert result.confusion[("job_interest", "referral_request")] == 1
    assert result.confusion[("referral_request", "job_interest")] == 1
    assert result.confusion[("irrelevant", "irrelevant")] == 1


def test_invalid_category_is_rejected(tmp_path, capsys):
    path = _write_csv(
        tmp_path / "labels.csv",
        [_row("1", "referral_req", "referral_request")],
    )

    assert score.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert "invalid gold_category" in captured.err
    assert captured.out == ""


def test_duplicate_sample_id_is_rejected(tmp_path, capsys):
    path = _write_csv(
        tmp_path / "labels.csv",
        [
            _row("same", "referral_request", "referral_request"),
            _row("same", "job_interest", "job_interest"),
        ],
    )

    assert score.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert "duplicate sample_id 'same'" in captured.err


@pytest.mark.parametrize(
    "field",
    ["sample_id", "text_redacted", "gold_category", "predicted_category"],
)
def test_missing_required_field_is_rejected(tmp_path, capsys, field):
    row = _row("1", "referral_request", "referral_request")
    row[field] = ""
    path = _write_csv(tmp_path / "labels.csv", [row])

    assert score.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert f"required field {field!r} is empty" in captured.err


def test_empty_template_is_not_zero_accuracy(tmp_path, capsys):
    path = _write_csv(tmp_path / "labels.csv", [])

    assert score.main([str(path)]) == 2
    captured = capsys.readouterr()
    assert "No labeled data" in captured.err
    assert "accuracy" not in captured.out.lower()


def test_invalid_relevance_value_is_rejected(tmp_path, capsys):
    path = _write_csv(
        tmp_path / "labels.csv",
        [_row("1", "referral_request", "referral_request", "yes", "true")],
    )

    assert score.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert "gold_relevant must be 'true' or 'false'" in captured.err


def test_relevance_metrics_report_partial_coverage(tmp_path, capsys):
    path = _write_csv(
        tmp_path / "labels.csv",
        [
            _row("1", "job_interest", "job_interest", "true", "true"),
            _row("2", "job_interest", "irrelevant", "true", "false"),
            _row("3", "irrelevant", "job_interest", "false", "true"),
            _row("4", "irrelevant", "irrelevant", "false", ""),
        ],
    )

    result = score.evaluate(score.load_rows(path))
    assert result.relevance is not None
    assert result.relevance.scored_rows == 3
    assert result.relevance.support == 2
    assert result.relevance.precision == pytest.approx(0.5)
    assert result.relevance.recall == pytest.approx(0.5)
    assert result.relevance.f1 == pytest.approx(0.5)

    assert score.main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "relevance_scored=3/4" in captured.out
    assert "Relevance rows excluded (incomplete labels): 1" in captured.out


def test_relevance_support_counts_positive_gold_labels_only(tmp_path, capsys):
    path = _write_csv(
        tmp_path / "labels.csv",
        [
            _row("1", "job_interest", "job_interest", "true", "true"),
            _row("2", "job_interest", "irrelevant", "true", "false"),
            _row("3", "irrelevant", "job_interest", "false", "true"),
            _row("4", "irrelevant", "irrelevant", "false", "false"),
            _row("5", "job_interest", "job_interest", "true", ""),
            _row("6", "irrelevant", "irrelevant", "", "false"),
        ],
    )

    result = score.evaluate(score.load_rows(path))
    assert result.relevance is not None
    assert result.relevance.scored_rows == 4
    assert result.relevance.support == 2
    assert result.relevance.true_positives == 1
    assert result.relevance.false_positives == 1
    assert result.relevance.false_negatives == 1
    assert result.relevance.precision == pytest.approx(0.5)
    assert result.relevance.recall == pytest.approx(0.5)
    assert result.relevance.f1 == pytest.approx(0.5)

    assert score.main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "relevance_scored=4/6" in captured.out
    assert "Relevance rows excluded (incomplete labels): 2" in captured.out
    relevance_row = next(
        line
        for line in captured.out.splitlines()
        if line.split()[:1] == ["relevant"]
    )
    assert relevance_row.split()[-1] == "2"


def test_relevance_metrics_report_zero_coverage(tmp_path, capsys):
    path = _write_csv(
        tmp_path / "labels.csv",
        [
            _row("1", "referral_request", "referral_request", "true", ""),
            _row("2", "job_interest", "job_interest", "", "false"),
        ],
    )

    result = score.evaluate(score.load_rows(path))
    assert result.relevance is None
    assert result.relevance_scored == 0

    assert score.main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "relevance_scored=0/2" in captured.out


def test_confusion_matrix_is_readable_with_all_categories(tmp_path):
    rows = [
        _row(f"multi-{index}", "referral_request", "job_interest")
        for index in range(10)
    ]
    rows.extend(
        [
            _row("zero", "irrelevant", "irrelevant"),
            _row("other", "uncertain", "referral_request"),
        ]
    )
    path = _write_csv(tmp_path / "labels.csv", rows)

    result = score.evaluate(score.load_rows(path))
    report_lines = score.format_report(result).splitlines()
    header_index = next(
        index
        for index, line in enumerate(report_lines)
        if line.startswith("gold \\ predicted")
    )
    header_cells = report_lines[header_index].split(" | ")
    assert header_cells[0].strip() == "gold \\ predicted"
    assert [cell.strip() for cell in header_cells[1:]] == list(
        score.CATEGORIES
    )

    matrix_lines = [
        line
        for line in report_lines[header_index + 1 :]
        if " | " in line
    ][: len(score.CATEGORIES)]
    assert len(matrix_lines) == len(score.CATEGORIES)

    parsed = {}
    for line in matrix_lines:
        cells = line.split(" | ")
        assert len(cells) == len(score.CATEGORIES) + 1
        gold = cells[0].strip()
        assert gold in score.CATEGORIES
        parsed[gold] = [int(cell.strip()) for cell in cells[1:]]

    assert list(parsed) == list(score.CATEGORIES)
    for gold in score.CATEGORIES:
        assert parsed[gold] == [
            result.confusion[(gold, predicted)]
            for predicted in score.CATEGORIES
        ]

    job_interest_index = score.CATEGORIES.index("job_interest")
    assert parsed["referral_request"][job_interest_index] == 10
    assert 0 in parsed["referral_request"]
