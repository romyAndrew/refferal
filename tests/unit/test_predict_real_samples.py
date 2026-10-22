"""Offline tests for evaluation/predict_real_samples.py.

All providers and HTTP transports are fakes. No real network call, API key, or
application database is used.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "evaluation" / "predict_real_samples.py"
EVAL_DIR = ROOT / "evaluation"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "evaluation_predict_real_samples", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load evaluation/predict_real_samples.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


predict = _load_module()

from referral_finder.llm.base import LLMResponseError
from referral_finder.llm.budget import utc_day
from referral_finder.llm.deepseek import HttpResponse
from referral_finder.llm.schema import (
    AnalysisResult,
    expected_relevant,
)
from referral_finder.storage import MessageStore
import predict_synthetic_samples as synthetic

INPUT_FIELDS = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "gold_relevant",
    "annotation_notes",
)


def _write_input(path, rows, fieldnames=INPUT_FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(sample_id, text, category="job_interest", notes=""):
    relevant = expected_relevant(category)
    return {
        "sample_id": sample_id,
        "text_redacted": text,
        "gold_category": category,
        "gold_relevant": "true" if relevant else "false",
        "annotation_notes": notes,
    }


def _read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


class FakeProvider:
    def __init__(self, category_by_text=None, fail_texts=()):
        self.requests = []
        self.category_by_text = dict(category_by_text or {})
        self.fail_texts = set(fail_texts)

    async def analyze(self, request):
        self.requests.append(request)
        if request.text in self.fail_texts:
            raise LLMResponseError("provider failure")
        category = self.category_by_text.get(request.text, "job_interest")
        return AnalysisResult(
            category=category,
            relevant=expected_relevant(category),
            confidence=0.9,
            explanation="test",
        )


def _valid_body(category="job_interest"):
    content = json.dumps(
        {
            "category": category,
            "relevant": expected_relevant(category),
            "confidence": 0.9,
            "explanation": "test",
        }
    )
    return json.dumps(
        {"choices": [{"message": {"content": content}}]}
    ).encode("utf-8")


class FakeTransport:
    def __init__(self, *, fail_on_call=None):
        self.requests = []
        self.fail_on_call = fail_on_call

    async def send(self, request):
        self.requests.append(request)
        if self.fail_on_call == len(self.requests):
            return HttpResponse(400, b"{}")
        return HttpResponse(200, _valid_body())


def _live_env(**overrides):
    env = {
        "LLM_ENABLED": "true",
        "LLM_PROVIDER": "deepseek",
        "LLM_MODEL": "deepseek-flash",
        "DEEPSEEK_API_KEY": "test-key-not-real",
        "LLM_MAX_API_REQUESTS_PER_DAY": "100",
        "LLM_CRITERIA": "production search criteria",
    }
    env.update(overrides)
    return env


# --- gold isolation ------------------------------------------------------


def test_gold_fields_and_notes_are_not_passed_to_provider(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row(
                "s1",
                "text-one",
                category="referral_request",
                notes="GOLD-NOTE-SECRET-XYZ",
            ),
            _row("s2", "text-two", category="irrelevant"),
        ],
    )
    provider = FakeProvider()

    result = predict.run_file(
        input_path,
        tmp_path / "out" / "preds.csv",
        live=True,
        environ={"LLM_CRITERIA": "production search criteria"},
        provider=provider,
    )

    assert result.complete
    assert [request.text for request in provider.requests] == [
        "text-one",
        "text-two",
    ]
    assert all(
        request.criteria == "production search criteria"
        for request in provider.requests
    )
    joined = " ".join(
        request.text + " " + request.criteria for request in provider.requests
    )
    assert "GOLD-NOTE-SECRET-XYZ" not in joined
    assert "referral_request" not in joined
    assert "irrelevant" not in joined


def test_provider_receives_scrubbed_text(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "write https://secret.example now")],
    )
    provider = FakeProvider()

    predict.run_file(
        input_path,
        tmp_path / "out" / "preds.csv",
        live=True,
        environ={},
        provider=provider,
    )

    assert provider.requests[0].text == "write [url] now"


# --- live gate and validation before spend -------------------------------


def test_live_flag_is_required(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text")])
    provider = FakeProvider()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(input_path, tmp_path / "out.csv", provider=provider)

    assert provider.requests == []
    assert (
        predict.main(["--input", str(input_path), "--output", str(tmp_path / "o.csv")])
        == 2
    )


def test_missing_key_blocks_before_http(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text")])
    transport = FakeTransport()
    env = _live_env()
    env.pop("DEEPSEEK_API_KEY")
    output = tmp_path / "out" / "preds.csv"

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            input_path,
            output,
            live=True,
            environ=env,
            transport=transport,
        )

    assert transport.requests == []
    assert not output.exists()


def test_disabled_llm_blocks_before_http(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text")])
    transport = FakeTransport()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            input_path,
            tmp_path / "out" / "preds.csv",
            live=True,
            environ=_live_env(LLM_ENABLED="false"),
            transport=transport,
        )

    assert transport.requests == []


def test_invalid_gold_category_blocks_before_provider(tmp_path):
    row = _row("s1", "text")
    row["gold_category"] = "not_a_real_category"
    input_path = _write_input(tmp_path / "input.csv", [row])
    provider = FakeProvider()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            input_path,
            tmp_path / "out" / "preds.csv",
            live=True,
            environ={},
            provider=provider,
        )

    assert provider.requests == []


def test_invalid_gold_relevant_blocks_before_provider(tmp_path):
    row = _row("s1", "text")
    row["gold_relevant"] = "yes"
    input_path = _write_input(tmp_path / "input.csv", [row])
    provider = FakeProvider()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            input_path,
            tmp_path / "out" / "preds.csv",
            live=True,
            environ={},
            provider=provider,
        )

    assert provider.requests == []


def test_missing_required_columns_blocks_before_provider(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [{"sample_id": "s1", "text_redacted": "text"}],
        fieldnames=("sample_id", "text_redacted"),
    )
    provider = FakeProvider()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            input_path,
            tmp_path / "out" / "preds.csv",
            live=True,
            environ={},
            provider=provider,
        )

    assert provider.requests == []


# --- output contract -----------------------------------------------------


def test_output_is_scorer_compatible_and_keeps_input_order(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s3", "text-c", category="referral_request", notes="note-c"),
            _row("s1", "text-a", category="job_interest", notes="note-a"),
            _row("s2", "text-b", category="irrelevant", notes="note-b"),
        ],
    )
    provider = FakeProvider(
        {
            "text-a": "job_interest",
            "text-b": "irrelevant",
            "text-c": "referral_request",
        }
    )
    output = tmp_path / "out" / "preds.csv"

    predict.run_file(
        input_path,
        output,
        live=True,
        environ={},
        provider=provider,
    )

    fieldnames, rows = _read_rows(output)
    assert fieldnames == list(predict.SCORE_FIELDS)
    assert [row["sample_id"] for row in rows] == ["s3", "s1", "s2"]
    assert rows[0]["gold_category"] == "referral_request"
    assert rows[0]["gold_relevant"] == "true"
    assert rows[0]["notes"] == "note-c"
    assert rows[0]["predicted_category"] == "referral_request"
    assert rows[2]["predicted_relevant"] == "false"

    status_fields, status_rows = _read_rows(predict.status_path_for(output))
    assert status_fields == list(predict.STATUS_FIELDS)
    assert [row["sample_id"] for row in status_rows] == ["s3", "s1", "s2"]
    assert all(row["status"] == "ok" for row in status_rows)


def test_limit_processes_only_the_first_input_rows(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row(f"s{i}", f"text-{i}") for i in range(1, 6)],
    )
    provider = FakeProvider()
    output = tmp_path / "out" / "preds.csv"

    predict.run_file(
        input_path,
        output,
        live=True,
        limit=2,
        environ={},
        provider=provider,
    )

    assert [request.text for request in provider.requests] == [
        "text-1",
        "text-2",
    ]
    _, rows = _read_rows(output)
    assert [row["sample_id"] for row in rows] == ["s1", "s2"]


def test_resume_uses_only_current_ids_and_drops_stale_rows(tmp_path):
    first_input = _write_input(
        tmp_path / "first.csv",
        [_row("s1", "text-1"), _row("s2", "text-2"), _row("s3", "text-3")],
    )
    output = tmp_path / "out" / "preds.csv"
    first_provider = FakeProvider()
    predict.run_file(
        first_input,
        output,
        live=True,
        environ={},
        provider=first_provider,
    )
    assert len(first_provider.requests) == 3

    second_input = _write_input(
        tmp_path / "second.csv",
        [_row("s2", "text-2"), _row("s4", "text-4")],
    )
    second_provider = FakeProvider()
    predict.run_file(
        second_input,
        output,
        live=True,
        environ={},
        provider=second_provider,
    )

    assert [request.text for request in second_provider.requests] == ["text-4"]
    _, rows = _read_rows(output)
    assert [row["sample_id"] for row in rows] == ["s2", "s4"]
    _, status_rows = _read_rows(predict.status_path_for(output))
    assert [row["sample_id"] for row in status_rows] == ["s2", "s4"]
    assert all(row["status"] == "ok" for row in status_rows)


# --- failures and safety -------------------------------------------------


def test_provider_error_marks_status_without_retry(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s1", "text-one"),
            _row("s2", "text-two"),
            _row("s3", "text-three"),
        ],
    )
    provider = FakeProvider(fail_texts={"text-two"})
    output = tmp_path / "out" / "preds.csv"

    result = predict.run_file(
        input_path,
        output,
        live=True,
        environ={},
        provider=provider,
    )

    assert not result.complete
    assert result.successful == 2
    assert result.failed == 1
    assert result.pending == 0
    assert len(provider.requests) == 3
    _, rows = _read_rows(output)
    assert [row["sample_id"] for row in rows] == ["s1", "s3"]
    _, status_rows = _read_rows(predict.status_path_for(output))
    by_id = {row["sample_id"]: row for row in status_rows}
    assert by_id["s1"]["status"] == "ok"
    assert by_id["s2"]["status"] == "failed"
    assert by_id["s2"]["error_type"] == "LLMResponseError"
    assert by_id["s3"]["status"] == "ok"


def test_console_and_logs_contain_no_text_gold_or_key(
    tmp_path, capsys, caplog
):
    secret_text = "RAW-MESSAGE-TEXT-SECRET-XYZ"
    secret_note = "GOLD-NOTE-SECRET-XYZ"
    secret_key = "test-key-not-real"
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s1", secret_text, notes=secret_note),
            _row("s2", "second-raw-text", category="referral_request"),
        ],
    )
    transport = FakeTransport(fail_on_call=2)
    caplog.set_level(logging.DEBUG)

    result = predict.run_file(
        input_path,
        tmp_path / "out" / "preds.csv",
        live=True,
        environ=_live_env(DEEPSEEK_API_KEY=secret_key),
        transport=transport,
    )
    predict.print_summary(result)

    captured = capsys.readouterr()
    combined = captured.out + captured.err + caplog.text
    assert not result.complete
    assert secret_text not in combined
    assert secret_note not in combined
    assert secret_key not in combined
    assert "Successful predictions: 1" in captured.out
    assert "Failed predictions: 1" in captured.out
    assert "Status: incomplete" in captured.out


def test_budget_file_is_separate_from_synthetic_evaluation():
    assert predict.BUDGET_FILENAME != synthetic.BUDGET_FILENAME


def test_isolated_budget_records_attempts(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "text-one"), _row("s2", "text-two")],
    )
    store = MessageStore(tmp_path / "out" / predict.BUDGET_FILENAME)
    clock = lambda: 1_700_000_000
    day = utc_day(clock())
    transport = FakeTransport()

    try:
        result = predict.run_file(
            input_path,
            tmp_path / "out" / "preds.csv",
            live=True,
            budget_limit=5,
            environ=_live_env(),
            transport=transport,
            store=store,
            clock=clock,
        )
        assert result.attempts == 2
        assert store.api_requests_used(day) == 2
    finally:
        store.close()
