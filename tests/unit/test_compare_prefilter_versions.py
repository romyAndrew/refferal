"""Offline tests for evaluation/compare_prefilter_versions.py.

The script reads a local CSV only; no Telegram, API, LLM or application database
is involved.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "evaluation" / "compare_prefilter_versions.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "evaluation_compare_prefilter_versions", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            "cannot load evaluation/compare_prefilter_versions.py"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compare = _load_module()

FIELDS = ("sample_id", "text_redacted", "predicted_category", "predicted_relevant", "notes")


def _write_predictions(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(sample_id, text, category):
    return {
        "sample_id": sample_id,
        "text_redacted": text,
        "predicted_category": category,
        "predicted_relevant": "false",
        "notes": "",
    }


def test_comparison_counts_old_new_and_only_new_ids(tmp_path):
    rows = [
        _row("A", "Ищу подработку курьером", "job_interest"),
        _row(
            "B",
            "Кто-то в Пятерочке работает? Как там? Тяжёлых заказов много?",
            "job_interest",
        ),
        _row("C", "Кто в Купере работал?", "job_interest"),
        _row("D", "В Еде кто-нибудь работает?", "referral_request"),
        _row("E", "В Пятерочке норм работать?", "recruitment_offer"),
        _row("F", "Купил продукты в Пятерочке", "irrelevant"),
        _row("G", "Есть вакансии в доставке рядом с домом", "recruitment_offer"),
    ]
    path = _write_predictions(tmp_path / "recent_predictions.csv", rows)

    result = compare.compare_predictions(compare.load_predictions(path))

    assert result.total == 7
    assert result.old.matched == 2
    assert result.new.matched == 6
    assert result.added == 4
    assert result.only_new_ids == ("B", "C", "D", "E")
    assert result.only_old_ids == ()
    assert result.old.category_matched == {
        "job_interest": 1,
        "referral_request": 0,
        "recruitment_offer": 1,
    }
    assert result.new.category_matched == {
        "job_interest": 3,
        "referral_request": 1,
        "recruitment_offer": 2,
    }
    assert result.category_totals == {
        "job_interest": 3,
        "referral_request": 1,
        "recruitment_offer": 2,
    }


def test_main_prints_ids_but_not_message_text_and_keeps_csv(tmp_path, capsys):
    path = _write_predictions(
        tmp_path / "recent_predictions.csv",
        [
            _row("ONLY_NEW", "Кто-то в Пятерочке работает?", "job_interest"),
            _row("BARE", "Пятерочка рядом с домом", "irrelevant"),
        ],
    )
    before = path.read_bytes()

    exit_code = compare.main(["--input", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert path.read_bytes() == before
    assert "ONLY_NEW" in captured.out
    assert "BARE" not in captured.out
    assert "Пятерочке" not in captured.out
    assert "Пятерочке" not in captured.err
    assert "Additional messages matched by new: 1" in captured.out
    assert "job_interest: old=0, new=1, total=1" in captured.out


def test_missing_file_is_a_clean_error(tmp_path, capsys):
    missing = tmp_path / "missing.csv"

    exit_code = compare.main(["--input", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "does not exist" in captured.err
    assert captured.out == ""
