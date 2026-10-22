"""Offline tests for evaluation/predict_synthetic_samples.py.

Every HTTP interaction is a fake transport; no real network calls are made.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path

import pytest

_EVAL_DIR = Path(__file__).resolve().parents[2] / "evaluation"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import predict_synthetic_samples as psp

from referral_finder.llm.base import LLMRequest, LLMResponseError
from referral_finder.llm.budget import utc_day
from referral_finder.llm.deepseek import HttpResponse
from referral_finder.llm.schema import AnalysisResult, expected_relevant
from referral_finder.storage import MessageStore

INPUT_FIELDS = (
    "sample_id",
    "text_redacted",
    "gold_category",
    "gold_relevant",
    "notes",
)


def _write_input(
    path: Path,
    rows,
    *,
    delimiter: str = ",",
    fieldnames=INPUT_FIELDS,
) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            delimiter=delimiter,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(sample_id: str, text: str, category: str = "job_interest", notes: str = ""):
    return {
        "sample_id": sample_id,
        "text_redacted": text,
        "gold_category": category,
        "gold_relevant": "true" if category != "irrelevant" else "false",
        "notes": notes,
    }


def _read_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_header(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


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


def _valid_body(category: str = "job_interest") -> bytes:
    relevant = expected_relevant(category)
    content = json.dumps(
        {
            "category": category,
            "relevant": relevant,
            "confidence": 0.9,
            "explanation": "test",
        }
    )
    return json.dumps(
        {"choices": [{"message": {"content": content}}]}
    ).encode("utf-8")


class FakeTransport:
    def __init__(self, *, status: int = 200, on_send=None):
        self.requests = []
        self.status = status
        self.on_send = on_send

    async def send(self, request):
        self.requests.append(request)
        if self.on_send is not None:
            self.on_send(request)
        if self.status != 200:
            return HttpResponse(self.status, b"{}")
        return HttpResponse(200, _valid_body())


class FlakyTransport:
    def __init__(self, fail_on_call: int):
        self.fail_on_call = fail_on_call
        self.calls = 0

    async def send(self, request):
        self.calls += 1
        if self.calls == self.fail_on_call:
            return HttpResponse(400, b"{}")
        return HttpResponse(200, _valid_body())


def _live_env(**overrides):
    env = {
        "LLM_ENABLED": "true",
        "LLM_PROVIDER": "deepseek",
        "LLM_MODEL": "deepseek-flash",
        "DEEPSEEK_API_KEY": "test-key-not-real",
        "LLM_MAX_API_REQUESTS_PER_DAY": "100",
    }
    env.update(overrides)
    return env


def test_gold_fields_are_not_passed_to_provider(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s1", "text-one", notes="GOLD-NOTE-SECRET"),
            _row("s2", "text-two", category="referral_request"),
        ],
    )
    provider = FakeProvider()

    result = psp.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        environ={},
        provider=provider,
    )

    assert result.complete
    assert [request.text for request in provider.requests] == [
        "text-one",
        "text-two",
    ]
    assert all(request.criteria == "" for request in provider.requests)
    assert provider.requests[0] == LLMRequest(text="text-one", criteria="")
    assert "GOLD-NOTE-SECRET" not in " ".join(
        request.text for request in provider.requests
    )


def test_predictions_are_matched_by_sample_id(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s3", "text-c"),
            _row("s1", "text-a"),
            _row("s2", "text-b"),
        ],
    )
    provider = FakeProvider(
        {
            "text-a": "job_interest",
            "text-b": "irrelevant",
            "text-c": "referral_request",
        }
    )

    result = psp.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        seed=7,
        environ={},
        provider=provider,
    )

    assert result.successful == 3
    rows = _read_rows(tmp_path / "out" / psp.KEY_FILENAME)
    by_id = {row["sample_id"]: row for row in rows}
    assert by_id["s1"]["predicted_category"] == "job_interest"
    assert by_id["s2"]["predicted_category"] == "irrelevant"
    assert by_id["s2"]["predicted_relevant"] == "false"
    assert by_id["s3"]["predicted_category"] == "referral_request"
    assert by_id["s3"]["predicted_relevant"] == "true"


def test_output_headers_match_the_contract(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text-one")])

    psp.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        environ={},
        provider=FakeProvider(),
    )

    assert _read_header(tmp_path / "out" / psp.KEY_FILENAME) == list(psp.KEY_FIELDS)
    assert _read_header(tmp_path / "out" / psp.LABELED_FILENAME) == list(
        psp.LABELED_FIELDS
    )


def test_duplicate_sample_id_blocks_before_http(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "text-one"), _row("s1", "text-two")],
    )
    transport = FakeTransport()

    with pytest.raises(psp.EvaluationError):
        psp.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            environ=_live_env(),
            transport=transport,
        )

    assert transport.requests == []


def test_wrong_schema_blocks_before_http(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [{"sample_id": "s1", "message": "text-one"}],
        fieldnames=("sample_id", "message"),
    )
    transport = FakeTransport()

    with pytest.raises(psp.EvaluationError):
        psp.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            environ=_live_env(),
            transport=transport,
        )

    assert transport.requests == []


def test_missing_key_blocks_before_http(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text-one")])
    transport = FakeTransport()
    env = _live_env()
    env.pop("DEEPSEEK_API_KEY")

    with pytest.raises(psp.EvaluationError):
        psp.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            environ=env,
            transport=transport,
        )

    assert transport.requests == []


def test_disabled_llm_blocks_before_http(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text-one")])
    transport = FakeTransport()

    with pytest.raises(psp.EvaluationError):
        psp.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            environ=_live_env(LLM_ENABLED="false"),
            transport=transport,
        )

    assert transport.requests == []


def test_budget_is_reserved_before_each_http_attempt(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "text-one"), _row("s2", "text-two")],
    )
    store = MessageStore(tmp_path / "budget.db")
    clock = lambda: 1_700_000_000
    day = utc_day(clock())
    used_during_send = []
    transport = FakeTransport(
        on_send=lambda request: used_during_send.append(
            store.api_requests_used(day)
        )
    )

    try:
        result = psp.run_file(
            input_path,
            tmp_path / "out",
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

    assert used_during_send == [1, 2]


def test_rerun_does_not_pay_for_saved_predictions(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "text-one"), _row("s2", "text-two")],
    )
    store = MessageStore(tmp_path / "budget.db")
    clock = lambda: 1_700_000_000
    day = utc_day(clock())

    try:
        first_transport = FakeTransport()
        first = psp.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            budget_limit=5,
            environ=_live_env(),
            transport=first_transport,
            store=store,
            clock=clock,
        )
        assert first.complete
        assert len(first_transport.requests) == 2

        second_transport = FakeTransport()
        second = psp.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            budget_limit=5,
            environ=_live_env(),
            transport=second_transport,
            store=store,
            clock=clock,
        )
        assert second.complete
        assert second.attempts == 0
        assert second_transport.requests == []
        assert store.api_requests_used(day) == 2
    finally:
        store.close()


def test_stdout_and_logs_never_contain_text_or_gold_labels(tmp_path, capsys, caplog):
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
    transport = FlakyTransport(fail_on_call=2)
    caplog.set_level(logging.DEBUG)

    result = psp.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        budget_limit=5,
        environ=_live_env(DEEPSEEK_API_KEY=secret_key),
        transport=transport,
    )
    psp.print_summary(result)

    captured = capsys.readouterr()
    combined = captured.out + captured.err + caplog.text
    assert not result.complete
    assert secret_text not in combined
    assert secret_note not in combined
    assert secret_key not in combined
    assert "Successful predictions: 1" in captured.out
    assert "Failed predictions: 1" in captured.out
    assert "Incomplete:" in captured.out


def test_provider_errors_keep_successful_predictions(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [
            _row("s1", "text-one"),
            _row("s2", "text-two"),
            _row("s3", "text-three"),
        ],
    )
    provider = FakeProvider(fail_texts={"text-two"})

    result = psp.run_file(
        input_path,
        tmp_path / "out",
        live=True,
        environ={},
        provider=provider,
    )

    assert not result.complete
    assert result.successful == 2
    assert result.failed == 1
    rows = _read_rows(tmp_path / "out" / psp.KEY_FILENAME)
    assert {row["sample_id"] for row in rows} == {"s1", "s3"}


def test_budget_exhaustion_stops_without_extra_http_calls(tmp_path):
    input_path = _write_input(
        tmp_path / "input.csv",
        [_row("s1", "text-one"), _row("s2", "text-two")],
    )
    store = MessageStore(tmp_path / "budget.db")
    clock = lambda: 1_700_000_000
    transport = FakeTransport()

    try:
        result = psp.run_file(
            input_path,
            tmp_path / "out",
            live=True,
            budget_limit=1,
            environ=_live_env(),
            transport=transport,
            store=store,
            clock=clock,
        )
        assert store.api_requests_used(utc_day(clock())) == 1
    finally:
        store.close()

    assert result.successful == 1
    assert result.failed == 1
    assert result.attempts == 1
    assert len(transport.requests) == 1


def test_live_flag_is_required(tmp_path):
    input_path = _write_input(tmp_path / "input.csv", [_row("s1", "text-one")])
    provider = FakeProvider()

    with pytest.raises(psp.EvaluationError):
        psp.run_file(input_path, tmp_path / "out", provider=provider)

    assert provider.requests == []
    assert psp.main(["--input", str(input_path)]) == 2
