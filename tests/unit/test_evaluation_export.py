from __future__ import annotations

import csv
import importlib.util
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "evaluation" / "export_annotation_sample.py"

SCHEMA = """
CREATE TABLE messages (
    chat_id    INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    text       TEXT,
    PRIMARY KEY (chat_id, message_id)
);
CREATE TABLE message_ai_analysis (
    chat_id        INTEGER NOT NULL,
    message_id     INTEGER NOT NULL,
    provider       TEXT    NOT NULL,
    model          TEXT    NOT NULL,
    prompt_version TEXT    NOT NULL,
    status         TEXT    NOT NULL,
    relevant       INTEGER,
    category       TEXT,
    PRIMARY KEY (chat_id, message_id, provider, model, prompt_version)
);
"""


def _load_export_module():
    spec = importlib.util.spec_from_file_location(
        "evaluation_export_annotation_sample", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load evaluation/export_annotation_sample.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


export = _load_export_module()


def _analysis(
    chat_id,
    message_id,
    category,
    relevant,
    *,
    provider="fake",
    model="synthetic",
    prompt_version="v1",
    status="ok",
):
    return (
        chat_id,
        message_id,
        provider,
        model,
        prompt_version,
        status,
        relevant,
        category,
    )


def _create_db(path, messages, analyses):
    connection = sqlite3.connect(str(path))
    try:
        connection.executescript(SCHEMA)
        connection.executemany(
            "INSERT INTO messages (chat_id, message_id, text) VALUES (?, ?, ?)",
            messages,
        )
        connection.executemany(
            "INSERT INTO message_ai_analysis ("
            "chat_id, message_id, provider, model, prompt_version, status, "
            "relevant, category"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            analyses,
        )
        connection.commit()
    finally:
        connection.close()
    return path


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _run(tmp_path, db_path, output_dir, *extra):
    return export.main(
        [
            "--db",
            str(db_path),
            "--output-dir",
            str(output_dir),
            *extra,
        ]
    )


def _snapshot(path):
    uri = path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        schema = tuple(
            connection.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "ORDER BY type, name"
            )
        )
        messages = tuple(
            connection.execute(
                "SELECT chat_id, message_id, text FROM messages "
                "ORDER BY chat_id, message_id"
            )
        )
        analyses = tuple(
            connection.execute(
                "SELECT chat_id, message_id, provider, model, prompt_version, "
                "status, relevant, category FROM message_ai_analysis "
                "ORDER BY chat_id, message_id, provider, model, prompt_version"
            )
        )
    finally:
        connection.close()
    return path.read_bytes(), schema, messages, analyses


def test_creates_two_csvs_with_matching_sample_ids(tmp_path):
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, "hello"), (1, 2, "world")],
        [
            _analysis(1, 1, "referral_request", 1),
            _analysis(1, 2, "irrelevant", 0),
        ],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 0

    annotation = _read_csv(output_dir / "annotation_batch.csv")
    predictions = _read_csv(output_dir / "predictions_key.csv")

    annotation_ids = [row["sample_id"] for row in annotation]
    prediction_ids = [row["sample_id"] for row in predictions]
    assert annotation_ids == prediction_ids == ["S001", "S002"]

    assert list(annotation[0]) == [
        "sample_id",
        "text_redacted",
        "gold_category",
        "gold_relevant",
        "notes",
    ]
    assert list(predictions[0]) == [
        "sample_id",
        "predicted_category",
        "predicted_relevant",
    ]
    assert all(row["gold_category"] == "" for row in annotation)
    assert all(row["gold_relevant"] == "" for row in annotation)
    assert all(row["notes"] == "" for row in annotation)
    assert {row["predicted_category"] for row in predictions} == {
        "referral_request",
        "irrelevant",
    }
    assert {row["predicted_relevant"] for row in predictions} == {
        "true",
        "false",
    }


def test_output_files_do_not_contain_source_telegram_ids(tmp_path):
    chat_id = 987654321
    message_id = 123456789
    db = _create_db(
        tmp_path / "messages.db",
        [(chat_id, message_id, "synthetic body")],
        [_analysis(chat_id, message_id, "job_interest", 1)],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 0

    annotation_text = (output_dir / "annotation_batch.csv").read_text(
        encoding="utf-8"
    )
    prediction_text = (output_dir / "predictions_key.csv").read_text(
        encoding="utf-8"
    )
    combined = annotation_text + prediction_text
    assert str(chat_id) not in combined
    assert str(message_id) not in combined


def test_redacts_urls_usernames_phones_and_email(tmp_path):
    text = (
        "call +7 (999) 123-45-67, mail user@example.com, "
        "see https://example.com/path and t.me/secret_channel, "
        "ask @secret_user"
    )
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, text)],
        [_analysis(1, 1, "irrelevant", 0)],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 0

    redacted = _read_csv(output_dir / "annotation_batch.csv")[0][
        "text_redacted"
    ]
    assert "[PHONE]" in redacted
    assert "[EMAIL]" in redacted
    assert "[URL]" in redacted
    assert "[USERNAME]" in redacted
    assert "999" not in redacted
    assert "user@example.com" not in redacted
    assert "example.com" not in redacted
    assert "secret_user" not in redacted
    assert "secret_channel" not in redacted


def test_stdout_does_not_contain_message_text(tmp_path, capsys):
    secret = "UNIQUE_SECRET_MESSAGE_BODY"
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, secret)],
        [_analysis(1, 1, "referral_request", 1)],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 0

    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    assert "Exported examples: 1" in captured.out


def test_multiple_versions_of_one_message_are_not_duplicated(tmp_path):
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, "one source message")],
        [
            _analysis(1, 1, "referral_request", 1, prompt_version="v1"),
            _analysis(1, 1, "job_interest", 1, prompt_version="v2"),
        ],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir, "--prompt-version", "v1") == 0

    annotation = _read_csv(output_dir / "annotation_batch.csv")
    predictions = _read_csv(output_dir / "predictions_key.csv")
    assert len(annotation) == 1
    assert len(predictions) == 1
    assert predictions[0]["predicted_category"] == "referral_request"


def test_ambiguous_versions_are_rejected_without_mixing(tmp_path, capsys):
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, "one source message")],
        [
            _analysis(1, 1, "referral_request", 1, prompt_version="v1"),
            _analysis(1, 1, "job_interest", 1, prompt_version="v2"),
        ],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 1
    assert not (output_dir / "annotation_batch.csv").exists()
    assert not (output_dir / "predictions_key.csv").exists()
    captured = capsys.readouterr()
    assert "Distinct analysis versions matching filters: 2" in captured.out


def test_filter_by_prompt_version(tmp_path):
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, "alpha"), (1, 2, "beta")],
        [
            _analysis(1, 1, "referral_request", 1, prompt_version="v1"),
            _analysis(1, 2, "irrelevant", 0, prompt_version="v2"),
        ],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir, "--prompt-version", "v1") == 0

    annotation = _read_csv(output_dir / "annotation_batch.csv")
    predictions = _read_csv(output_dir / "predictions_key.csv")
    assert len(annotation) == 1
    assert annotation[0]["text_redacted"] == "alpha"
    assert predictions[0]["predicted_category"] == "referral_request"


def test_limit_and_same_seed_are_reproducible(tmp_path, capsys):
    messages = [(1, index, f"message-{index}") for index in range(5)]
    analyses = [
        _analysis(1, index, "referral_request", 1)
        for index in range(5)
    ]
    db = _create_db(tmp_path / "messages.db", messages, analyses)
    first = tmp_path / "first"
    second = tmp_path / "second"

    assert _run(tmp_path, db, first, "--limit", "3", "--seed", "123") == 0
    assert _run(tmp_path, db, second, "--limit", "3", "--seed", "123") == 0

    assert (first / "annotation_batch.csv").read_bytes() == (
        second / "annotation_batch.csv"
    ).read_bytes()
    assert (first / "predictions_key.csv").read_bytes() == (
        second / "predictions_key.csv"
    ).read_bytes()
    assert len(_read_csv(first / "annotation_batch.csv")) == 3

    third = tmp_path / "third"
    assert _run(tmp_path, db, third, "--limit", "10", "--seed", "123") == 0
    assert len(_read_csv(third / "annotation_batch.csv")) == 5
    captured = capsys.readouterr()
    assert "Exported examples: 5" in captured.out


def test_no_successful_analyses_returns_nonzero_and_writes_nothing(
    tmp_path, capsys
):
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, "first"), (1, 2, "second")],
        [
            _analysis(1, 1, None, None, status="error"),
            _analysis(1, 2, None, None, status="refused"),
        ],
    )
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 2
    assert not (output_dir / "annotation_batch.csv").exists()
    assert not (output_dir / "predictions_key.csv").exists()
    captured = capsys.readouterr()
    assert "Successful analyses available: 0" in captured.out


def test_incompatible_schema_is_rejected(tmp_path, capsys):
    db = tmp_path / "messages.db"
    connection = sqlite3.connect(str(db))
    try:
        connection.execute(
            "CREATE TABLE messages ("
            "chat_id INTEGER, message_id INTEGER, text TEXT)"
        )
        connection.commit()
    finally:
        connection.close()
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 1
    assert not (output_dir / "annotation_batch.csv").exists()
    captured = capsys.readouterr()
    assert "incompatible schema" in captured.err
    assert "message_ai_analysis" in captured.err


def test_database_structure_and_data_are_unchanged(tmp_path):
    db = _create_db(
        tmp_path / "messages.db",
        [(1, 1, "hello")],
        [_analysis(1, 1, "referral_request", 1)],
    )
    before = _snapshot(db)
    output_dir = tmp_path / "export"

    assert _run(tmp_path, db, output_dir) == 0
    assert _snapshot(db) == before


def test_default_output_dir_uses_local_app_data(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert export.default_output_dir() == (
        tmp_path / "referral_finder" / "evaluation"
    )


def test_test_chat_messages_are_never_offered_for_labelling(tmp_path):
    from referral_finder.selftest_chats import SelfTestChats

    messages = [(1, 1, "real-1"), (1, 2, "real-2"), (2, 1, "owner-test")]
    analyses = [_analysis(c, m, "referral_request", 1) for c, m, _ in messages]
    db = _create_db(tmp_path / "messages.db", messages, analyses)
    summary = export.export_sample(
        db, tmp_path / "out", test_chats=SelfTestChats.parse("2")
    )
    assert summary.exported == 2
    texts = [row["text_redacted"] for row in _read_csv(tmp_path / "out" / "annotation_batch.csv")]
    assert sorted(texts) == ["real-1", "real-2"]
