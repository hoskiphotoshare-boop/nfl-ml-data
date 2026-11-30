"""Regressions for the game-card injury context.

Found 2026-11-30: ``build_game_context.injury_rows`` sorted ascending with
``nulls_last=True`` before keeping the last row per player, so a duplicate row
with a null ``date_modified`` could beat the dated row and publish a stale
status on the game card.
"""

from __future__ import annotations

import os
import sys

import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import build_game_context as bgc  # noqa: E402


def test_injury_rows_prefers_the_dated_duplicate(monkeypatch, tmp_path):
    path = os.path.join(str(tmp_path), "injuries_latest.parquet")
    pl.DataFrame(
        {
            "season": [2026, 2026],
            "week": [12, 12],
            "gsis_id": ["00-0000001", "00-0000001"],
            "full_name": ["Test Player", "Test Player"],
            "team": ["BUF", "BUF"],
            "position": ["WR", "WR"],
            "report_status": ["Out", "Questionable"],
            "practice_status": [None, None],
            "report_primary_injury": ["Hamstring", "Hamstring"],
            "practice_primary_injury": [None, None],
            "date_modified": [None, "2026-11-28T12:00:00Z"],
        }
    ).write_parquet(path)
    monkeypatch.setattr(bgc, "INJURIES", path)

    rows = bgc.injury_rows(2026, 12)

    assert len(rows["BUF"]) == 1
    assert rows["BUF"][0]["status"] == "Questionable"
    assert rows["BUF"][0]["report_status"] == "Questionable"
