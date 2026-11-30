"""Regressions for retired players appearing on the live player board.

Found 2026-11-30: Tom Brady (last NFL snap 2022) was projected for CAR@TB in
week 12 of 2026. Two independent holes caused it:

* ``latest_per_player`` took the last row per player across *all* seasons, so a
  player who retired years ago still produced a projection from his final
  season's stats;
* ``apply_roster_status`` read ``data/rosters_weekly_history.parquet`` first and
  took the whole-history ``.last()`` status, so Brady's 2022 ``ACT`` row won and
  he was kept because he had no current-season row to invalidate it.

39 of the 250 published players had no appearance in the current season.
"""

from __future__ import annotations

import os
import sys

import polars as pl
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import train_player_models as tpm  # noqa: E402


def _player_rows():
    return pl.DataFrame(
        {
            "player_id": ["retired", "retired", "active", "active"],
            "player_name": ["T.Brady", "T.Brady", "B.Mayfield", "B.Mayfield"],
            "season": [2022, 2022, 2026, 2026],
            "week": [18, 19, 10, 11],
            "team": ["TB", "TB", "TB", "TB"],
            "position": ["QB", "QB", "QB", "QB"],
            "fantasy_points": [7.4, 20.0, 19.1, 11.1],
        }
    )


def test_latest_per_player_drops_players_without_a_current_season_row():
    latest = tpm.latest_per_player(_player_rows(), "player_id", 2026)

    assert latest["player_id"].to_list() == ["active"]
    # The surviving row is the most recent appearance, not the first.
    assert latest["week"][0] == 11
    assert latest["fantasy_points"][0] == 11.1


def test_latest_per_player_keeps_everyone_when_season_is_unknown():
    latest = tpm.latest_per_player(_player_rows(), "player_id", None)

    assert sorted(latest["player_id"].to_list()) == ["active", "retired"]


def test_latest_per_player_keeps_a_rostered_player_without_a_2026_snap():
    """A player activated in week 12 has no current-season row yet."""
    latest = tpm.latest_per_player(
        _player_rows(), "player_id", 2026, keep_ids={"retired"}
    )

    assert sorted(latest["player_id"].to_list()) == ["active", "retired"]


def _write_rosters(directory: str, rows: dict[str, list[tuple[int, str]]]):
    os.makedirs(os.path.join(directory, "data"), exist_ok=True)
    records = []
    for gsis_id, entries in rows.items():
        for week, status in entries:
            records.append(
                {"season": 2026, "week": week, "gsis_id": gsis_id, "status": status}
            )
    pl.DataFrame(records).write_parquet(
        os.path.join(directory, "data", "rosters_weekly_latest.parquet")
    )


def _records(*player_ids: str):
    return [{"player_id": pid, "name": pid} for pid in player_ids]


def test_roster_filter_drops_players_with_no_current_roster_row(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tpm, "upcoming_week", lambda: (2026, 12))
    _write_rosters(
        str(tmp_path),
        {
            "active": [(1, "ACT"), (12, "ACT")],
            "cut": [(1, "ACT"), (12, "CUT")],
            "reserve": [(12, "RES")],
        },
    )

    kept = tpm.apply_roster_status(_records("active", "cut", "reserve", "retired"))

    assert [r["player_id"] for r in kept] == ["active"]
    assert kept[0]["roster_status"] == "ACT"


def test_roster_filter_uses_the_status_entering_the_predicted_week(
    monkeypatch, tmp_path
):
    """A later roster file must not leak a status from a future week."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tpm, "upcoming_week", lambda: (2026, 12))
    _write_rosters(
        str(tmp_path),
        {"player": [(12, "ACT"), (13, "CUT")]},
    )

    kept = tpm.apply_roster_status(_records("player"))

    assert [r["player_id"] for r in kept] == ["player"]
    assert kept[0]["roster_status"] == "ACT"


def test_roster_filter_keeps_records_when_the_snapshot_is_unusable(
    monkeypatch, tmp_path
):
    """A broken roster file must not empty the board silently."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tpm, "upcoming_week", lambda: (2026, 12))
    os.makedirs(os.path.join(str(tmp_path), "data"), exist_ok=True)
    pl.DataFrame({"gsis_id": ["x"], "status": ["ACT"]}).write_parquet(
        os.path.join(str(tmp_path), "data", "rosters_weekly_latest.parquet")
    )

    kept = tpm.apply_roster_status(_records("x", "y"))

    assert [r["player_id"] for r in kept] == ["x", "y"]


def test_injury_adjustment_uses_the_week_each_player_is_projected_for(
    monkeypatch, tmp_path
):
    """A week-12 injury report must not discount a week-13 projection.

    On Monday of week 12 the board already points most teams at week 13. The
    old code collapsed the injury table to the max week and applied it to
    every record, so players ruled out of a game that had already been played
    were zeroed and healthy players were discounted.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tpm, "upcoming_week", lambda: (2026, 12))
    os.makedirs(os.path.join(str(tmp_path), "data"), exist_ok=True)
    pl.DataFrame(
        {
            "season": [2026, 2026],
            "week": [12, 12],
            "gsis_id": ["out_this_week", "questionable_this_week"],
            "report_status": ["Out", "Questionable"],
            "practice_status": [None, None],
        }
    ).write_parquet(os.path.join(str(tmp_path), "data", "injuries_latest.parquet"))

    records = [
        {"player_id": "out_this_week", "week": 12, "projected_fantasy_points": 10.0},
        {"player_id": "questionable_this_week", "week": 12, "projected_fantasy_points": 10.0},
        {"player_id": "out_this_week", "week": 13, "projected_fantasy_points": 10.0},
        {"player_id": "no_report_this_week", "week": 13, "projected_fantasy_points": 10.0},
    ]

    adjusted = tpm.apply_injury_adjustments(records)
    by_week = {(r["player_id"], r["week"]): r for r in adjusted}

    assert by_week[("out_this_week", 12)]["projected_fantasy_points"] == 0.0
    assert by_week[("questionable_this_week", 12)]["projected_fantasy_points"] == 7.5
    # Same player, next week: no report exists yet, so the projection stands.
    assert by_week[("out_this_week", 13)]["projected_fantasy_points"] == 10.0
    assert "injury_status" not in by_week[("out_this_week", 13)]
    assert by_week[("no_report_this_week", 13)]["projected_fantasy_points"] == 10.0


def test_kickoff_utc_converts_eastern_schedule_time():
    kickoff = tpm._kickoff_utc("2026-11-30", "20:15")
    assert kickoff.isoformat() == "2026-12-01T01:15:00+00:00"


def test_inference_rolling_includes_the_most_recent_game():
    """The next-game features must not skip the player's last completed game."""
    df = pl.DataFrame(
        {
            "player_id": ["p"] * 5,
            "season": [2026] * 5,
            "week": [1, 2, 3, 4, 5],
            "fantasy_points": [0.0, 0.0, 0.0, 16.8, 10.0],
        }
    )
    # The stored week-5 row is pre-game: it averages weeks 1-4.
    rolling, _ = tpm.build_rolling(df)
    assert rolling.filter(pl.col("week") == 5)["roll_fantasy_points"][0] == pytest.approx(4.2)

    infer = tpm.inference_rolling(df, "player_id")["p"]
    # The next game averages weeks 2-5, so the 16.8-point game counts.
    assert infer["roll_fantasy_points"] == pytest.approx(6.7)
    assert infer["_last_fantasy_points"] == pytest.approx(10.0)
