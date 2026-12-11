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


def _write_market(tmp_path, monkeypatch, movement, home_spread=-2.0, market_prob=0.50):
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
                    "market_home_win_prob": market_prob,
                    "home_spread": home_spread,
                    "away_spread": -home_spread,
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


def _game(home_prob=0.60, spread=None):
    # Coherent defaults: a 60% home team is a home margin of about +3.4 points.
    if spread is None:
        spread = 3.4 if home_prob >= 0.5 else -3.4
    return {
        "home_team": "BUF",
        "away_team": "KC",
        "gameday": "2026-12-06",
        "commence_time": "2026-12-06T18:00:00Z",
        "home_win_prob": home_prob,
        "away_win_prob": 1.0 - home_prob,
        "total": 47.0,
        "spread": spread,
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
    assert game["spread"] != 3.4
    assert game["market_adjustment"]["mode"] == "coherent"
    assert game["market_adjustment"]["w_prob"] == 0.0


def test_spread_blend_moves_toward_the_market_margin(tmp_path, monkeypatch):
    """The book quotes the home handicap with the opposite sign to the model.

    BUF is a 60% home team (+3.4 margin); the book has BUF at -2.0 (home
    favoured by 2).  The blended margin must land between 2.0 and 3.4, i.e.
    toward the book, never past zero or through it.
    """
    from datetime import datetime, timezone

    movement = {
        ("BUF", "KC", "2026-12-06T18:00:00Z"): {
            "ml_move": 0.0,
            "total_move": 0.0,
            "spread_move": 1.2,
        }
    }
    market_adjust = _write_market(tmp_path, monkeypatch, movement, home_spread=-2.0)
    game = _game()
    market_adjust.apply_market_adjustment(
        [game], datetime(2026, 12, 4, 18, tzinfo=timezone.utc)
    )
    assert 2.0 < game["spread"] < 3.4
    # 20% weight at a 1.2-point move.
    assert abs(game["spread"] - (0.8 * 3.4 + 0.2 * 2.0)) < 0.06


def test_spread_blend_never_flips_against_the_books_side(tmp_path, monkeypatch):
    """Model says home underdog, book says home favourite: follow the book.

    This is the ATL/CLE shape that exposed the inversion: a 48% home team
    showed up as a 1.1-point home favourite.  With the sign converted the
    blended home margin must be positive, not negative.
    """
    from datetime import datetime, timezone

    movement = {
        ("BUF", "KC", "2026-12-06T18:00:00Z"): {
            "ml_move": 0.0,
            "total_move": 0.0,
            "spread_move": 1.5,
        }
    }
    market_adjust = _write_market(
        tmp_path, monkeypatch, movement, home_spread=-3.0, market_prob=0.62
    )
    game = _game(home_prob=0.484, spread=-0.5)
    market_adjust.apply_market_adjustment(
        [game], datetime(2026, 12, 4, 18, tzinfo=timezone.utc)
    )
    # 25% weight at a 1.5-point move; margin must be positive (home favourite).
    assert abs(game["spread"] - (0.75 * -0.5 + 0.25 * 3.0)) < 0.06
    assert game["spread"] > 0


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
