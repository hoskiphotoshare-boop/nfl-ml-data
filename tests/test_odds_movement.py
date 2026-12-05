import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from odds_movement import movement_map, summarize_snapshots


def _event(total, spread, home_ml, kickoff="2026-01-01T18:00:00Z"):
    return {
        "home_team": "Buffalo Bills",
        "away_team": "Kansas City Chiefs",
        "commence_time": kickoff,
        "total": total,
        "home_spread": spread,
        "away_spread": -spread if spread is not None else None,
        "home_moneyline": home_ml,
        "away_moneyline": 2.0,
    }


def _stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def test_post_kickoff_snapshot_is_ignored():
    snapshots = [
        (_stamp("2026-01-01T12:00:00Z"), [_event(45.0, -3.0, 1.8)]),
        (_stamp("2026-01-01T17:30:00Z"), [_event(44.0, -2.5, 1.9)]),
        (_stamp("2026-01-01T18:00:00Z"), [_event(50.0, -6.0, 1.4)]),
    ]
    rows = summarize_snapshots(snapshots)
    assert len(rows) == 1
    row = rows[0]
    assert row["latest_total"] == 44.0
    assert row["total_move"] == -1.0
    assert row["latest_home_spread"] == -2.5
    assert row["closing_is_true"] is True


def test_closing_is_false_when_last_snapshot_is_old():
    snapshots = [
        (_stamp("2026-01-01T12:00:00Z"), [_event(45.0, -3.0, 1.8)]),
        (_stamp("2026-01-01T15:00:00Z"), [_event(44.0, -2.5, 1.9)]),
    ]
    row = summarize_snapshots(snapshots)[0]
    assert row["closing_is_true"] is False
    assert row["close_total"] == 44.0


def test_movement_map_and_aliases():
    snapshots = [
        (_stamp("2026-01-01T12:00:00Z"), [_event(45.0, -3.0, 1.8)]),
        (_stamp("2026-01-01T17:30:00Z"), [_event(46.0, -4.0, 1.7)]),
    ]
    row = summarize_snapshots(snapshots)[0]
    assert row["first_spread"] == -3.0
    assert row["latest_spread"] == -4.0
    assert row["spread_move"] == -1.0
    assert row["first_total"] == 45.0
    assert row["ml_move"] is not None
    mapped = movement_map([row])
    assert ("Buffalo Bills", "Kansas City Chiefs", "2026-01-01T18:00:00Z") in mapped


def test_missing_kickoff_is_skipped_because_it_cannot_be_verified_pregame():
    event = _event(45.0, -3.0, 1.8, kickoff="")
    snapshots = [(_stamp("2026-01-01T12:00:00Z"), [event])]
    assert summarize_snapshots(snapshots) == []
