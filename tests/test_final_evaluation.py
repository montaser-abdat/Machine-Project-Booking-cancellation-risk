"""The one-time lock, exercised in a temporary folder. These tests never read 2017 rows."""
import json

import pytest

from src import final_evaluation as fe


def test_lock_is_created_once(tmp_path):
    lock = tmp_path / "EVALUATION_LOCK.json"
    fe.create_lock(lock, {"model_sha256": "abc"})
    assert json.loads(lock.read_text())["status"] == "started"
    with pytest.raises(fe.AlreadyEvaluated):
        fe.create_lock(lock, {"model_sha256": "abc"})


def test_command_refuses_without_explicit_confirmation(monkeypatch):
    monkeypatch.setattr(fe, "load_sealed_test", lambda: pytest.fail("test data must not be read"))
    with pytest.raises(SystemExit):
        fe.main([])


def test_existing_lock_blocks_before_any_test_row_is_read(monkeypatch, tmp_path):
    lock = tmp_path / "EVALUATION_LOCK.json"
    lock.write_text("{}")
    monkeypatch.setattr(fe, "LOCK", lock)
    monkeypatch.setattr(fe, "verify_frozen_model", lambda: ({"model_sha256": "x"}, None))
    monkeypatch.setattr(fe, "load_sealed_test", lambda: pytest.fail("test data must not be read"))
    with pytest.raises(fe.AlreadyEvaluated):
        fe.main(["--confirm-one-time-evaluation"])


def test_changed_model_file_is_rejected(tmp_path):
    model = tmp_path / "model.joblib"
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        fe.check_fingerprint(model, "0" * 64)
