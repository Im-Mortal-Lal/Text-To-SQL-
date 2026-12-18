import json

from text2sql.generate_openai import openai_available
from text2sql.report import render
from text2sql.train_qlora import _warmup_steps


def test_hosted_baseline_is_blocked_without_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    ok, reason = openai_available(None)
    assert not ok
    assert "OPENAI_API_KEY" in reason
    ok_local, _ = openai_available("http://127.0.0.1:8000/v1")
    assert ok_local


def test_warmup_ratio_becomes_steps_for_the_default_batch():
    steps = _warmup_steps(
        7000,
        {
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "num_train_epochs": 1,
            "warmup_ratio": 0.03,
        },
    )
    assert steps == 13


def test_report_says_not_measured_when_a_file_failed(tmp_path):
    (tmp_path / "hosted.json").write_text(
        json.dumps(
            {
                "measured": False,
                "metric": "execution_accuracy",
                "reason": "OPENAI_API_KEY is not set",
                "date_utc": "2026-12-16T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    table = render(tmp_path)
    assert "not yet measured" in table
    assert "OPENAI_API_KEY" in table
    assert "52%" not in table
    assert "71%" not in table
