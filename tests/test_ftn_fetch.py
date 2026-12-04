"""Regression test for the FTN multi-season download merge."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl

import src.ingest as ingest


def test_fetch_ftn_charting_merges_mixed_timezone_metadata(monkeypatch):
    """2025 uses UTC while 2026 uses Etc/UTC; the merge must not drop 2026."""

    def fake(seasons=None):
        season = seasons[0] if isinstance(seasons, list) else seasons
        tz = "Etc/UTC" if season == 2026 else "UTC"
        return pl.DataFrame(
            {
                "season": [season],
                "week": [1],
                "date_pulled": [datetime(2026, 1, 1, tzinfo=ZoneInfo(tz))],
                "read_thrown": ["1"],
            }
        )

    monkeypatch.setattr(ingest, "load_ftn_charting", fake)
    monkeypatch.setattr(ingest, "FTN_CHARTING_AVAILABLE", True)

    out = ingest.fetch_ftn_charting(season=[2025, 2026])

    assert out.height == 2
    assert sorted(out["season"].to_list()) == [2025, 2026]
    assert out.schema["date_pulled"] == pl.Datetime("us", "UTC")
