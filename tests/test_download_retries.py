"""Regressions for nflverse download robustness.

The 2026-11-30 odds refresh failed because a nflverse release file arrived
truncated ("must end with PAR1 or PARE"). ``download_data.py`` was run with
``|| true``, so the pipeline continued with a partial feature table and then
crashed on a model feature-count mismatch. Downloads now retry, and the player
trainer refuses to publish from a narrower feature table.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import download_data as dd  # noqa: E402


def test_with_retries_recovers_from_a_transient_failure(monkeypatch):
    monkeypatch.setattr(dd.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def fetch():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("truncated parquet")
        return "ok"

    assert dd.with_retries("stats", fetch, attempts=4, delay=0) == "ok"
    assert calls["n"] == 3


def test_with_retries_raises_after_exhausting_attempts(monkeypatch):
    monkeypatch.setattr(dd.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def fetch():
        calls["n"] += 1
        raise ValueError("still truncated")

    with pytest.raises(RuntimeError):
        dd.with_retries("stats", fetch, attempts=3, delay=0)
    assert calls["n"] == 3


def test_optional_swallows_a_persistent_failure(monkeypatch):
    monkeypatch.setattr(dd.time, "sleep", lambda *_: None)
    assert dd.optional("nextgen", lambda: (_ for _ in ()).throw(ValueError("n/a"))) is None
