import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from build_movement_ledger import build, entry_from_comparison, summarize
from evaluate_movement_ledger import log_loss, mae, summarize as evaluate


def _comparison():
    return {
        "game_id": "2026_13_BUF_KC",
        "season": 2026,
        "week": 13,
        "commence_time": "2026-12-06T18:00:00Z",
        "home_team": "BUF",
        "away_team": "KC",
        "model_home_win_prob_pure": 0.60,
        "model_home_win_prob": 0.58,
        "market_home_win_prob": 0.55,
        "model_total_pure": 48.0,
        "model_total": 47.5,
        "market_total": 46.5,
        "model_spread_pure": -3.0,
        "model_spread": -2.5,
        "market_spread": -2.0,
        "edge": 0.05,
        "best_market": "ml",
        "best_edge": 0.05,
        "market_adjustment": {
            "applied": True,
            "mode": "coherent",
            "ml_move": 0.04,
            "total_move": 1.5,
            "spread_move": 1.0,
            "w_ml": 0.2,
            "w_total": 0.15,
            "w_spread": 0.15,
            "w_prob": 0.2,
            "odds_age_hours": 1.0,
        },
    }


def test_entry_captures_pure_final_and_clv():
    entry = entry_from_comparison(
        _comparison(),
        "2026-12-05T12:00:00+00:00",
        {"closing_ml_prob": 0.57, "closing_total": 47.0, "closing_spread": -2.5},
    )
    assert entry["model_prob_pure"] == 0.60
    assert entry["model_prob_final"] == 0.58
    assert entry["clv_prob"] == 0.02
    assert entry["clv_total"] == 0.5
    assert entry["clv_spread"] == -0.5


def test_build_keeps_first_capture_and_grades_once():
    existing = {"entries": {}}
    build(existing, [_comparison()], {}, "2026-12-05T12:00:00+00:00")
    build(existing, [_comparison()], {}, "2026-12-05T18:00:00+00:00")
    entry = existing["entries"]["2026_13_BUF_KC"]
    assert entry["first_captured_at"] == "2026-12-05T12:00:00+00:00"
    assert entry["captured_at"] == "2026-12-05T18:00:00+00:00"
    build(
        existing,
        [_comparison()],
        {"2026_13_BUF_KC": {"home_score": 24, "away_score": 20}},
        "2026-12-07T00:00:00+00:00",
    )
    assert existing["entries"]["2026_13_BUF_KC"]["graded"] is True
    assert existing["entries"]["2026_13_BUF_KC"]["actual_home_win"] == 1


def test_finished_game_grades_after_leaving_upcoming_board():
    """A played game leaves market_comparison.json; its score must still land."""
    existing = {"entries": {}}
    build(existing, [_comparison()], {}, "2026-12-05T12:00:00+00:00")
    assert existing["entries"]["2026_13_BUF_KC"]["graded"] is False

    build(
        existing,
        [],  # game has kicked off and is no longer on the upcoming board
        {"2026_13_BUF_KC": {"home_score": 24, "away_score": 20}},
        "2026-12-07T00:00:00+00:00",
    )
    entry = existing["entries"]["2026_13_BUF_KC"]
    assert entry["graded"] is True
    assert entry["actual_total"] == 44
    assert entry["actual_margin"] == 4
    # Grading must not overwrite the pre-kickoff capture.
    assert entry["captured_at"] == "2026-12-05T12:00:00+00:00"


def test_summary_and_evaluation_metrics():
    existing = {"entries": {}}
    build(
        existing,
        [_comparison()],
        {"2026_13_BUF_KC": {"home_score": 24, "away_score": 20}},
        "2026-12-07T00:00:00+00:00",
    )
    summary = summarize(existing["entries"])
    assert summary["games"] == 1
    assert summary["graded"] == 1
    report = evaluate(list(existing["entries"].values()))
    assert report["ml"]["log_loss_pure"] is not None
    # actual total 44 vs pure 48, final 47.5
    assert report["total"]["mae_pure"] == 4.0
    # actual margin 4 vs pure spread -3
    assert report["spread"]["mae_pure"] == 7.0


def test_metric_helpers_ignore_missing_values():
    rows = [
        {"actual_home_win": 1, "model_prob_pure": 0.6, "actual_total": 44},
    ]
    assert log_loss(rows, "model_prob_pure") is not None
    assert mae(rows, "model_total_pure", "actual_total") is None


def test_closing_lookup_maps_abbreviations_to_full_names():
    from build_movement_ledger import closing_for

    row = {"home_team": "BUF", "away_team": "KC", "commence_time": "2026-12-06T18:00:00Z"}
    names = {"BUF": "Buffalo Bills", "KC": "Kansas City Chiefs"}
    closing = {
        ("Buffalo Bills", "Kansas City Chiefs", "2026-12-06T18:00:00Z"): {
            "closing_total": 47.0
        }
    }
    assert closing_for(row, closing, names)["closing_total"] == 47.0
    assert closing_for({**row, "home_team": "KC", "away_team": "BUF"}, closing, names) is None
