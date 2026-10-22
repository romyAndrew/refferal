"""Offline tests for evaluation/predict_recent_messages.py.

All providers and HTTP transports are fakes. No network, Telegram, API key, or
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
SCRIPT = ROOT / "evaluation" / "predict_recent_messages.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "evaluation_predict_recent_messages", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            "cannot load evaluation/predict_recent_messages.py"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


predict = _load_module()

from referral_finder.llm.base import LLMResponseError
from referral_finder.llm.budget import utc_day
from referral_finder.llm.deepseek import HttpResponse
from referral_finder.llm.schema import AnalysisResult, expected_relevant
from referral_finder.storage import MessageStore
import predict_synthetic_samples as synthetic

INPUT_FIELDS = ("sample_id", "text_redacted")


def _write_input(path, rows, fieldnames=INPUT_FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(fieldnames), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(sample_id, text):
    return {"sample_id": sample_id, "text_redacted": text}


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
    def __init__(self):
        self.requests = []

    async def send(self, request):
        self.requests.append(request)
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


# --- live gate and input validation --------------------------------------


def test_live_flag_is_required(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text")])
    provider = FakeProvider()
    output_dir = tmp_path / "out"

    with pytest.raises(predict.EvaluationError):
        predict.run_file(input_path, output_dir, provider=provider)

    assert provider.requests == []
    assert not output_dir.exists()
    assert (
        predict.main(
            ["--input", str(input_path), "--output", str(output_dir)]
        )
        == 2
    )


def test_missing_input_file_blocks_before_provider(tmp_path):
    provider = FakeProvider()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            tmp_path / "missing.csv",
            tmp_path / "out",
            live=True,
            environ={},
            provider=provider,
        )

    assert provider.requests == []


def test_missing_columns_blocks_before_provider(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [{"sample_id": "s1"}],
        fieldnames=("sample_id",),
    )
    provider = FakeProvider()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            environ={},
            provider=provider,
        )

    assert provider.requests == []


def test_duplicate_sample_id_blocks_before_provider(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "one"), _row("s1", "two")],
    )
    provider = FakeProvider()

    with pytest.raises(predict.EvaluationError):
        predict.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            environ={},
            provider=provider,
        )

    assert provider.requests == []


def test_empty_sample_id_or_text_blocks_before_provider(tmp_path):
    provider = FakeProvider()
    cases = [
        ([_row(" ", "text")], "empty sample id"),
        ([_row("s1", "   ")], "empty text"),
    ]
    for index, (rows, _label) in enumerate(cases):
        input_path = _write_input(tmp_path / f"input-{index}.csv", rows)
        with pytest.raises(predict.EvaluationError):
            predict.run_file(
                input_path,
                tmp_path / f"out-{index}",
                live=True,
                environ={},
                provider=provider,
            )

    assert provider.requests == []


# --- production path -----------------------------------------------------


def test_uses_production_criteria_and_scrubs_text(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "write https://secret.example now")],
    )
    provider = FakeProvider()

    predict.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        environ={"LLM_CRITERIA": "production search criteria"},
        provider=provider,
    )

    assert len(provider.requests) == 1
    assert provider.requests[0].text == "write [url] now"
    assert provider.requests[0].criteria == "production search criteria"


def test_live_configuration_supplies_criteria(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text")])
    transport = FakeTransport()

    predict.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        environ=_live_env(LLM_CRITERIA="configured criteria"),
        transport=transport,
    )

    payload = json.loads(transport.requests[0].body.decode("utf-8"))
    user_message = payload["messages"][1]["content"]
    assert "configured criteria" in user_message
    assert "text" in user_message


# --- result files --------------------------------------------------------


def test_outputs_predictions_leads_and_uncertain(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s1", "text-1"),
            _row("s2", "text-2"),
            _row("s3", "text-3"),
            _row("s4", "text-4"),
            _row("s5", "text-5"),
            _row("s6", "text-6"),
            _row("s7", "text-7"),
        ],
    )
    provider = FakeProvider(
        {
            "text-1": "referral_request",
            "text-2": "job_interest",
            "text-3": "irrelevant",
            "text-4": "uncertain",
            "text-5": "referral_offer",
            "text-6": "company_contact_search",
            "text-7": "recruitment_offer",
        }
    )
    output_dir = tmp_path / "out"

    result = predict.run_file(
        input_path,
        output_dir,
        live=True,
        environ={},
        provider=provider,
    )

    paths = predict.output_paths(output_dir)
    fields, predictions = _read_rows(paths.predictions)
    assert fields == list(predict.PREDICTION_FIELDS)
    assert [row["sample_id"] for row in predictions] == [
        f"s{i}" for i in range(1, 8)
    ]
    assert all(
        row["text_redacted"] == f"text-{row['sample_id'][1:]}"
        for row in predictions
    )
    assert result.successful == 7

    _, leads = _read_rows(paths.leads)
    assert [row["sample_id"] for row in leads] == [
        "s1",
        "s2",
        "s5",
        "s6",
        "s7",
    ]

    _, uncertain = _read_rows(paths.uncertain)
    assert [row["sample_id"] for row in uncertain] == ["s4"]

    _, statuses = _read_rows(paths.status)
    assert [row["sample_id"] for row in statuses] == [
        f"s{i}" for i in range(1, 8)
    ]
    assert all(row["status"] == "ok" for row in statuses)


def test_job_interest_is_a_candidate_even_when_relevant_is_false():
    assert predict.is_lead_candidate("job_interest", False) is True
    assert predict.is_lead_candidate("job_interest", None) is True
    assert predict.is_lead_candidate("referral_request", True) is True
    assert predict.is_lead_candidate("irrelevant", True) is True
    assert predict.is_lead_candidate("irrelevant", False) is False
    assert predict.is_lead_candidate("uncertain", None) is False


def test_limit_processes_only_the_first_input_rows(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row(f"s{i}", f"text-{i}") for i in range(1, 6)],
    )
    provider = FakeProvider()
    output_dir = tmp_path / "out"

    predict.run_file(
        input_path,
        output_dir,
        live=True,
        limit=2,
        environ={},
        provider=provider,
    )

    assert [request.text for request in provider.requests] == [
        "text-1",
        "text-2",
    ]
    paths = predict.output_paths(output_dir)
    _, predictions = _read_rows(paths.predictions)
    assert [row["sample_id"] for row in predictions] == ["s1", "s2"]
    _, statuses = _read_rows(paths.status)
    assert [row["sample_id"] for row in statuses] == ["s1", "s2"]


# --- resumption and failure handling -------------------------------------


def test_resume_skips_successes_and_drops_stale_rows(tmp_path):
    first_input = _write_input(
        tmp_path / "first.csv",
        [_row("s1", "text-1"), _row("s2", "text-2"), _row("s3", "text-3")],
    )
    output_dir = tmp_path / "out"
    first_provider = FakeProvider()
    predict.run_file(
        first_input,
        output_dir,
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
        output_dir,
        live=True,
        environ={},
        provider=second_provider,
    )

    assert [request.text for request in second_provider.requests] == ["text-4"]
    paths = predict.output_paths(output_dir)
    _, predictions = _read_rows(paths.predictions)
    assert [row["sample_id"] for row in predictions] == ["s2", "s4"]
    _, leads = _read_rows(paths.leads)
    assert [row["sample_id"] for row in leads] == ["s2", "s4"]
    _, statuses = _read_rows(paths.status)
    assert [row["sample_id"] for row in statuses] == ["s2", "s4"]
    assert all(row["status"] == "ok" for row in statuses)


def test_provider_failure_is_recorded_without_retry(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s1", "text-one"),
            _row("s2", "text-two"),
            _row("s3", "text-three"),
        ],
    )
    provider = FakeProvider(fail_texts={"text-two"})
    output_dir = tmp_path / "out"

    result = predict.run_file(
        input_path,
        output_dir,
        live=True,
        environ={},
        provider=provider,
    )

    assert result.successful == 2
    assert result.failed == 1
    assert result.pending == 0
    assert len(provider.requests) == 3

    paths = predict.output_paths(output_dir)
    _, predictions = _read_rows(paths.predictions)
    assert [row["sample_id"] for row in predictions] == ["s1", "s3"]
    _, statuses = _read_rows(paths.status)
    by_id = {row["sample_id"]: row for row in statuses}
    assert by_id["s2"]["status"] == "failed"
    assert by_id["s2"]["error_type"] == "LLMResponseError"


# --- budget --------------------------------------------------------------


def test_budget_reuses_existing_real_budget_database(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "text-one"), _row("s2", "text-two")],
    )
    output_dir = tmp_path / "out"
    store = MessageStore(output_dir / predict.BUDGET_FILENAME)
    clock = lambda: 1_700_000_000
    day = utc_day(clock())

    try:
        for _ in range(20):
            assert store.reserve_api_request(day, 1000, clock())

        result = predict.run_file(
            input_path,
            output_dir,
            live=True,
            budget_limit=1000,
            environ=_live_env(),
            transport=FakeTransport(),
            store=store,
            clock=clock,
        )

        assert result.attempts == 2
        assert store.api_requests_used(day) == 22
    finally:
        store.close()

    assert predict.BUDGET_FILENAME == "real_api_budget.db"
    assert predict.BUDGET_FILENAME != synthetic.BUDGET_FILENAME


def test_budget_exhaustion_stops_safely(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "text-one"), _row("s2", "text-two")],
    )
    output_dir = tmp_path / "out"
    store = MessageStore(output_dir / predict.BUDGET_FILENAME)
    clock = lambda: 1_700_000_000
    transport = FakeTransport()

    try:
        result = predict.run_file(
            input_path,
            output_dir,
            live=True,
            budget_limit=1,
            environ=_live_env(),
            transport=transport,
            store=store,
            clock=clock,
        )
    finally:
        store.close()

    assert result.successful == 1
    assert result.failed == 0
    assert result.pending == 1
    assert result.attempts == 1
    assert len(transport.requests) == 1

    _, statuses = _read_rows(predict.output_paths(output_dir).status)
    by_id = {row["sample_id"]: row for row in statuses}
    assert by_id["s1"]["status"] == "ok"
    assert by_id["s2"]["status"] == "pending"
    assert by_id["s2"]["error_type"] == "LLMBudgetExceededError"


def test_console_and_logs_do_not_contain_message_text(
    tmp_path, capsys, caplog
):
    secret_text = "RAW-MESSAGE-TEXT-SECRET-XYZ"
    input_path = _write_input(
        tmp_path / "input.csv", [_row("s1", secret_text)]
    )
    caplog.set_level(logging.DEBUG)

    result = predict.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        environ=_live_env(),
        transport=FakeTransport(),
    )
    predict.print_summary(result)

    captured = capsys.readouterr()
    combined = captured.out + captured.err + caplog.text
    assert secret_text not in combined
    assert "Successful predictions: 1" in captured.out
    assert "HTTP attempts used: 1" in captured.out
    assert "Predictions CSV:" in captured.out
