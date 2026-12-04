"""Tests for the gated audit fixes (availability + team context)."""

from __future__ import annotations

import os
import sys

import polars as pl
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import train_player_models as t  # noqa: E402


def _frame(weeks, team_weeks, appear_weeks, *, rusher=True):
    """One team's games over ``team_weeks``; the player appears in ``appear_weeks``."""
    rows = []
    for week in appear_weeks:
        rows.append(
            {
                "player_id": "p",
                "season": 2026,
                "week": week,
                "team": "AAA",
                "position": "RB",
                "attempts": 0,
                "carries": 10 if rusher else 0,
                "passing_epa": 0.0,
                "rushing_epa": 1.0,
                "fantasy_points": float(week),
            }
        )
    df = pl.DataFrame(rows)
    # Add the team's other games (bye weeks are simply absent) so the team-game
    # table knows when the team played.
    filler = pl.DataFrame(
        [
            {
                "player_id": f"other-{week}",
                "season": 2026,
                "week": week,
                "team": "AAA",
                "position": "WR",
                "attempts": 0,
                "carries": 0,
                "passing_epa": 0.0,
                "rushing_epa": 0.0,
                "fantasy_points": 0.0,
            }
            for week in team_weeks
            if week not in appear_weeks
        ]
    )
    return pl.concat([df, filler]) if filler.height else df


def test_bye_is_not_counted_as_a_missed_game(monkeypatch):
    monkeypatch.setenv("PLAYER_AUDIT_FIXES", "1")
    # Team plays weeks 1, 2, 4, 5. The player misses week 4 only; week 3 is a bye.
    df = _frame([1, 2, 4, 5], [1, 2, 4, 5], [1, 2, 5])
    rolling, _ = t.build_rolling(df)
    row = rolling.filter((pl.col("player_id") == "p") & (pl.col("week") == 5)).row(0, named=True)
    assert row["missed_team_games_prev"] == 1
    assert row["ret_from_miss"] == 1
    assert row["weeks_since_last_game"] == 3


def test_team_context_ignores_the_current_game(monkeypatch):
    monkeypatch.setenv("PLAYER_AUDIT_FIXES", "1")
    df = _frame([1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4])
    base, _ = t.build_rolling(df)
    base_row = base.filter(pl.col("week") == 4).row(0, named=True)

    # Corrupt the current (week-4) game only; its features must not move.
    tampered = df.with_columns(
        pl.when(pl.col("week") == 4)
        .then(pl.col("carries") + 100)
        .otherwise(pl.col("carries"))
        .alias("carries")
    )
    out, _ = t.build_rolling(tampered)
    out_row = out.filter(pl.col("week") == 4).row(0, named=True)
    for col in t.TEAM_CONTEXT_COLS:
        assert out_row[col] == base_row[col]


def test_training_and_serving_features_match(monkeypatch):
    monkeypatch.setenv("PLAYER_AUDIT_FIXES", "1")
    df = _frame([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 5])
    rolling, _ = t.build_rolling(df)
    train_row = rolling.filter(
        (pl.col("player_id") == "p") & (pl.col("week") == 5)
    ).row(0, named=True)

    # Serving for week 5 sees only the completed games (weeks 1-4).
    infer = t.inference_rolling(
        df.filter(pl.col("week") < 5), "player_id", {"AAA": 5}
    )["p"]
    for col in t.NEW_FEATURE_COLS:
        assert train_row[col] == infer[col], col


def test_audit_features_are_on_by_default(monkeypatch):
    monkeypatch.delenv("PLAYER_AUDIT_FIXES", raising=False)
    df = _frame([1, 2, 3], [1, 2, 3], [1, 2, 3])
    rolling, _ = t.build_rolling(df)
    assert "ret_from_miss" in rolling.columns
    assert "team_points_roll4" in rolling.columns
    assert all(c in t.feature_cols(rolling) for c in t.NEW_FEATURE_COLS)


def test_audit_features_can_be_disabled(monkeypatch):
    monkeypatch.setenv("PLAYER_AUDIT_FIXES", "0")
    df = _frame([1, 2, 3], [1, 2, 3], [1, 2, 3])
    rolling, _ = t.build_rolling(df)
    assert "ret_from_miss" not in rolling.columns
    assert "team_points_roll4" not in rolling.columns
    assert not any(c in t.feature_cols(rolling) for c in t.NEW_FEATURE_COLS)


def test_k_position_masks_new_features():
    df = pl.DataFrame({"ret_from_miss": [1], "team_points_roll4": [20.0]})
    masked = t.masked_new_features(df, "K")
    assert masked["ret_from_miss"][0] == 0.0
    assert masked["team_points_roll4"][0] == 0.0
    assert t.masked_new_features(df, "QB")["ret_from_miss"][0] == 1
