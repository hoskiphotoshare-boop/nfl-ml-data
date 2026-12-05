import sys, os, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from market_adjust import movement_weight, blend_toward, derive_spread_from_prob


def test_weight_no_movement():
    assert movement_weight(None, 0.03) == 0.0
    assert movement_weight(0.01, 0.03) == 0.0


def test_weight_thresholds():
    # 1x threshold -> 15%
    assert abs(movement_weight(0.03, 0.03) - 0.15) < 1e-9
    # 2x threshold -> 30%
    assert abs(movement_weight(0.06, 0.03) - 0.30) < 1e-9
    # 3x capped at 30%
    assert abs(movement_weight(0.09, 0.03) - 0.30) < 1e-9


def test_total_weight_threshold():
    assert movement_weight(1.0, 1.4) == 0.0
    assert abs(movement_weight(1.4, 1.4) - 0.15) < 1e-9
    assert abs(movement_weight(2.8, 1.4) - 0.30) < 1e-9


def test_blend():
    assert blend_toward(10.0, 20.0, 0.15) == (0.85 * 10 + 0.15 * 20)


def test_derive_spread_consistent():
    s = derive_spread_from_prob(0.5, 13.5)
    assert abs(s) < 1e-9


def _write_market(tmp_path, monkeypatch, movement):
    import market_adjust

    monkeypatch.chdir(tmp_path)
    (tmp_path / "market").mkdir()
    (tmp_path / "market" / "odds_latest.json").write_text(
        json.dumps(
            [
                {
                    "home_team": "BUF",
                    "away_team": "KC",
                    "commence_time": "2026-12-06T18:00:00Z",
                    "market_home_win_prob": 0.50,
                    "home_spread": -2.0,
                    "away_spread": 2.0,
                    "total": 45.0,
                }
            ]
        )
    )
    (tmp_path / "market" / "odds_meta.json").write_text(
        json.dumps({"fetched_at": "2026-12-04T12:00:00Z"})
    )
    monkeypatch.setattr(market_adjust, "team_name_map", lambda: {"BUF": "BUF", "KC": "KC"})
    monkeypatch.setattr(market_adjust, "pregame_history", lambda: movement)
    return market_adjust


def _game():
    return {
        "home_team": "BUF",
        "away_team": "KC",
        "gameday": "2026-12-06",
        "commence_time": "2026-12-06T18:00:00Z",
        "home_win_prob": 0.60,
        "away_win_prob": 0.40,
        "total": 47.0,
        "spread": -3.0,
    }


def test_coherent_spread_move_does_not_rewrite_probability(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    movement = {
        ("BUF", "KC", "2026-12-06T18:00:00Z"): {
            "ml_move": 0.0,
            "total_move": 0.0,
            "spread_move": 1.2,
        }
    }
    market_adjust = _write_market(tmp_path, monkeypatch, movement)
    game = _game()
    market_adjust.apply_market_adjustment(
        [game], datetime(2026, 12, 4, 18, tzinfo=timezone.utc)
    )
    # A spread move changes the spread, not the win probability.
    assert game["home_win_prob"] == 0.60
    assert game["away_win_prob"] == 0.40
    assert game["spread"] != -3.0
    assert game["market_adjustment"]["mode"] == "coherent"
    assert game["market_adjustment"]["w_prob"] == 0.0


def test_coherent_probability_move_keeps_complement(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    movement = {
        ("BUF", "KC", "2026-12-06T18:00:00Z"): {
            "ml_move": 0.05,
            "total_move": 0.0,
            "spread_move": 0.0,
        }
    }
    market_adjust = _write_market(tmp_path, monkeypatch, movement)
    game = _game()
    market_adjust.apply_market_adjustment(
        [game], datetime(2026, 12, 4, 18, tzinfo=timezone.utc)
    )
    assert abs(game["home_win_prob"] + game["away_win_prob"] - 1.0) < 1e-9
    assert game["home_win_prob"] < 0.60
