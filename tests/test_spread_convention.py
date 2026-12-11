"""Board-level guard for the spread sign convention.

The odds feed stores a team's handicap point (negative = home favoured) while
``model_spread`` is a home margin (positive = home favoured).  The two used to
be blended raw, which pulled the published spread toward the wrong side of zero
and produced cards like a 52% home team shown as a 1.1-point underdog.

These tests rebuild a small board through ``apply_market_adjustment`` and assert
the published spread equals the blend of the model margin and the *converted*
book margin.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from datetime import datetime, timezone  # noqa: E402


BOARD = [
    # (away, home, pure home margin, book home handicap, spread move)
    ("KC", "BUF", 3.4, -2.0, 1.2),   # model and book both favour the home team
    ("CLE", "ATL", -0.5, 3.0, 1.5),  # model favours away, book favours away
    ("NE", "MIN", 1.5, 4.5, 2.0),    # model favours home, book favours away
    ("CAR", "NO", 12.0, -5.5, 1.0),  # model far more bullish than the book
    ("SF", "LA", 3.7, -6.0, 1.5),    # book far more bullish than the model
]


@pytest.fixture
def market(tmp_path, monkeypatch):
    import market_adjust

    monkeypatch.chdir(tmp_path)
    (tmp_path / "market").mkdir()
    odds = []
    for away, home, _, book, _ in BOARD:
        odds.append(
            {
                "home_team": home,
                "away_team": away,
                "commence_time": "2026-12-06T18:00:00Z",
                "market_home_win_prob": 0.5,
                "home_spread": book,
                "away_spread": -book,
                "total": 45.0,
            }
        )
    (tmp_path / "market" / "odds_latest.json").write_text(json.dumps(odds))
    (tmp_path / "market" / "odds_meta.json").write_text(
        json.dumps({"fetched_at": "2026-12-04T12:00:00Z"})
    )
    movements = {
        (home, away, "2026-12-06T18:00:00Z"): {
            "ml_move": 0.0,
            "total_move": 0.0,
            "spread_move": move,
        }
        for away, home, _, _, move in BOARD
    }
    names = {team: team for entry in BOARD for team in entry[:2]}
    monkeypatch.setattr(market_adjust, "team_name_map", lambda: names)
    monkeypatch.setattr(market_adjust, "pregame_history", lambda: movements)
    return market_adjust


def _games():
    return [
        {
            "home_team": home,
            "away_team": away,
            "gameday": "2026-12-06",
            "commence_time": "2026-12-06T18:00:00Z",
            "home_win_prob": 0.5,
            "away_win_prob": 0.5,
            "total": 47.0,
            "spread": pure,
        }
        for away, home, pure, _, _ in BOARD
    ]


def test_published_spread_is_model_toward_converted_book_margin(market):
    games = _games()
    market.apply_market_adjustment(
        games, datetime(2026, 12, 4, 18, tzinfo=timezone.utc)
    )
    for game, (_, _, pure, book, move) in zip(games, BOARD):
        weight = market.movement_weight(move, market.MOVEMENT_SPREAD)
        expected = (1.0 - weight) * pure + weight * (-book)
        assert abs(game["spread"] - expected) < 0.06, game["home_team"]
        # The raw book number must still be stored as quoted for CLV.
        assert game["market_spread"] == book


def test_both_signals_agree_so_the_blend_cannot_disagree(market):
    """When model and book favour the same side, the blend must stay on it."""
    games = _games()
    market.apply_market_adjustment(
        games, datetime(2026, 12, 4, 18, tzinfo=timezone.utc)
    )
    for game, (_, _, pure, book, _) in zip(games, BOARD):
        model_side = 1 if pure > 0 else -1
        book_side = 1 if (-book) > 0 else -1
        if model_side == book_side:
            assert (game["spread"] > 0) == (model_side > 0), game["home_team"]


def test_disagreeing_signals_land_on_the_market_side_of_the_model(market):
    """A book that contradicts the model must move the spread, not invert it."""
    games = _games()
    market.apply_market_adjustment(
        games, datetime(2026, 12, 4, 18, tzinfo=timezone.utc)
    )
    for game, (_, _, pure, book, _) in zip(games, BOARD):
        market_margin = -book
        if (pure > 0) != (market_margin > 0):
            # The blend sits strictly between the two inputs and is closer to
            # the market than the pure model was.
            assert abs(game["spread"] - market_margin) < abs(pure - market_margin)


def test_committed_ledger_has_no_inverted_final_spreads():
    """The stored ledger must satisfy the blend identity on every entry.

    The ledger keeps its first capture, so a row written before the sign fix
    would keep the inverted spread forever and quietly pollute the spread MAE.
    """
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports", "movement_ledger.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as handle:
        ledger = json.load(handle)
    offenders = []
    for entry in (ledger.get("entries") or {}).values():
        adjustment = entry.get("adjustment") or {}
        weight = adjustment.get("w_spread")
        pure = entry.get("model_spread_pure")
        book = entry.get("market_spread")
        final = entry.get("model_spread_final")
        if not adjustment.get("applied") or not weight:
            continue
        if pure is None or book is None or final is None:
            continue
        expected = (1.0 - float(weight)) * float(pure) + float(weight) * (-float(book))
        if abs(float(final) - expected) > 0.06:
            offenders.append(entry.get("game_id"))
    assert not offenders, f"inverted final spread in ledger: {offenders}"
