import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from backtest_public_splits import (
    american_prob,
    american_profit,
    moneyline_bets,
    parse_game,
    spread_bets,
    spread_result,
    summarize_bets,
    total_result,
)


def _row(team_id, odds, bets, money, value=None, side=None):
    row = {
        "team_id": team_id,
        "odds": odds,
        "bet_info": {
            "tickets": {"percent": bets},
            "money": {"percent": money},
        },
    }
    if value is not None:
        row["value"] = value
    if side is not None:
        row["side"] = side
    return row


def _game(home_bets, home_money, away_bets, away_money, home_win=1, num_bets=1000):
    return {
        "game_id": "g",
        "season": 2026,
        "week": 13,
        "num_bets": num_bets,
        "home_win": home_win,
        "home_score": 24,
        "away_score": 20,
        "ml": {
            "home_odds": -110,
            "away_odds": -110,
            "home_bets": home_bets,
            "home_money": home_money,
            "away_bets": away_bets,
            "away_money": away_money,
        },
        "spread": {
            "home_line": -3.0,
            "home_odds": -110,
            "home_bets": home_bets,
            "home_money": home_money,
            "away_line": 3.0,
            "away_odds": -110,
            "away_bets": away_bets,
            "away_money": away_money,
        },
        "total": {
            "line": 44.5,
            "over_odds": -110,
            "under_odds": -110,
            "over_bets": home_bets,
            "over_money": home_money,
            "under_bets": away_bets,
            "under_money": away_money,
        },
    }


def test_american_odds_helpers():
    assert round(american_prob(-110), 4) == 0.5238
    assert round(american_prob(130), 4) == 0.4348
    assert american_profit(-110, True) == 100 / 110
    assert american_profit(130, True) == 1.3
    assert american_profit(-110, False) == -1.0


def test_spread_and_total_grading_include_push():
    assert spread_result(24, -3, 20) == "win"
    assert spread_result(22, -3, 20) == "loss"
    assert spread_result(23, -3, 20) == "push"
    assert total_result(45, 44.5, "over") == "win"
    assert total_result(44.5, 44.5, "over") == "push"
    assert total_result(40, 44.5, "over") == "loss"


def test_summarize_bets_roi_and_ci():
    bets = [
        {"result": "win", "profit": 1.0},
        {"result": "loss", "profit": -1.0},
        {"result": "push", "profit": 0.0},
    ]
    summary = summarize_bets(bets)
    assert summary["n"] == 3
    assert summary["wins"] == 1 and summary["losses"] == 1 and summary["pushes"] == 1
    assert summary["win_rate"] == 0.5
    assert summary["profit"] == 0.0
    assert summary["roi"] == 0.0


def test_moneyline_bets_take_the_positive_gap_side():
    # Home has 60% of tickets but 70% of money -> +10pp; away is -10pp.
    bets = moneyline_bets([_game(60, 70, 40, 30)], 10)
    assert len(bets) == 1
    assert bets[0]["side"] == "home"
    assert bets[0]["result"] == "win"

    # Below the threshold, no bet.
    assert moneyline_bets([_game(55, 60, 45, 40)], 10) == []

    # Low ticket volume is ignored even with a huge gap.
    assert moneyline_bets([_game(60, 80, 40, 20, num_bets=100)], 10) == []


def test_spread_bets_can_take_the_away_side():
    game = _game(40, 30, 60, 70)
    game["home_win"] = 0
    game["home_score"] = 20
    game["away_score"] = 24
    bets = spread_bets([game], 10)
    assert len(bets) == 1
    assert bets[0]["side"] == "away"


def test_parse_game_handles_spread_line_and_scores():
    raw = {
        "id": 1,
        "status": "complete",
        "season": 2026,
        "week": 13,
        "start_time": "2026-12-06T18:00:00Z",
        "home_team_id": 2,
        "away_team_id": 1,
        "num_bets": 5000,
        "boxscore": {"total_home_points": 24, "total_away_points": 20},
        "markets": {
            "15": {
                "event": {
                    "moneyline": [
                        _row(2, -150, 60, 70),
                        _row(1, 130, 40, 30),
                    ],
                    "spread": [
                        _row(2, -110, 55, 65, value=-3.0),
                        _row(1, -110, 45, 35, value=3.0),
                    ],
                    "total": [
                        _row(2, -110, 50, 60, value=44.5, side="over"),
                        _row(1, -110, 50, 40, value=44.5, side="under"),
                    ],
                }
            }
        },
    }
    game = parse_game(raw)
    assert game is not None
    assert game["home_score"] == 24 and game["away_score"] == 20
    assert game["ml"]["home_bets"] == 60
    assert game["ml"]["home_money"] == 70
    assert game["spread"]["home_line"] == -3.0
    assert game["spread"]["away_line"] == 3.0
    assert game["total"]["line"] == 44.5
    assert game["total"]["over_money"] == 60
