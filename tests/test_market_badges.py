"""Guards for the "Market moved" badge.

The card promises two things: a moved line can still show its edge, but it
cannot become the game's call.  These tests drive the real comparison with a
fixture odds event whose total moved against the model's Over, so the promise
is checked against the code that publishes `best_market`.
"""

from __future__ import annotations

import datetime
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))


# Always a few days out, so the future-kickoff filter never expires the fixture.
KICKOFF = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=3)).strftime(
    "%Y-%m-%dT18:00:00Z"
)
GAMEDAY = KICKOFF[:10]

GAME = {
    "game_id": "2026_14_A_B",
    "season": 2026,
    "week": 14,
    "home_team": "BUF",
    "away_team": "KC",
    "gameday": GAMEDAY,
    "gametime": "13:00",
    "commence_time": KICKOFF,
    # Home is a strong favourite: the ML and spread picks will be the home team.
    "home_win_prob": 0.80,
    "model_home_win_prob": 0.80,
    "spread": 10.4,
    "model_spread": 10.4,
    # Model likes the Over. 50.5 against a 45.0 line is a strong but realistic
    # Over, and 5.5 points stays under the 7-point disagreement gate, so the
    # Total is the biggest edge unless something blocks it.
    "total": 50.5,
    "model_total": 50.5,
    "roof": "outdoors",
    "temp": 62.0,
    "wind": 4.0,
    "gust": 8.0,
    "precip": 10.0,
    "snow": 0.0,
    "weather_severity": {"severe": False, "reasons": [], "indoor": False, "wet": False, "wet_reasons": []},
    "weather_missing": False,
}

EVENT = {
    # The Odds API returns full team names; the comparison maps abbreviations
    # to these before indexing.
    "home_team": "Fixture Home",
    "away_team": "Fixture Away",
    "commence_time": KICKOFF,
    "market_home_win_prob": 0.78,
    "home_spread": -9.0,
    "away_spread": 9.0,
    "total": 45.0,
    "best_home_ml": {"price": 1.25, "bookmaker": "test"},
    "best_away_ml": {"price": 4.2, "bookmaker": "test"},
    "best_home_spread": {"price": 1.91, "bookmaker": "test", "point": -9.0},
    "best_away_spread": {"price": 1.91, "bookmaker": "test", "point": 9.0},
    "best_over": {"price": 1.91, "bookmaker": "test", "point": 45.0},
    "best_under": {"price": 1.91, "bookmaker": "test", "point": 45.0},
}

# Total fell 2.5 points: beyond the 1.4 guard, so it moved against the Over.
MOVEMENT = {
    "home_team": "Fixture Home",
    "away_team": "Fixture Away",
    "commence_time": KICKOFF,
    "open_total": 47.5,
    "latest_total": 45.0,
    "close_total": 45.0,
    "total_move": -2.5,
    "open_home_spread": -9.0,
    "latest_home_spread": -9.0,
    "spread_move": 0.0,
    "ml_move": 0.0,
}


def _write(monkeypatch, tmp_path, game, movement):
    import compare_market

    root = tmp_path.resolve()
    (root / "predictions").mkdir()
    (root / "market").mkdir()
    (root / "reports").mkdir()
    (root / "predictions" / "upcoming_games.json").write_text(json.dumps([game]))
    (root / "market" / "odds_latest.json").write_text(json.dumps([EVENT]))
    (root / "market" / "odds_meta.json").write_text(
        json.dumps({"fetched_at": "2026-12-11T00:00:00Z"})
    )
    monkeypatch.chdir(root)
    names = {"BUF": "Fixture Home", "KC": "Fixture Away"}
    movements = (
        {("Fixture Home", "Fixture Away", KICKOFF): movement}
        if movement is not None
        else {}
    )
    monkeypatch.setattr(compare_market, "team_name_map", lambda: names)
    monkeypatch.setattr(compare_market, "pregame_history", lambda: movements)
    compare_market.main()
    return json.loads((root / "reports" / "market_comparison.json").read_text())["games"][0]


def _run(monkeypatch, tmp_path, movement):
    return _write(monkeypatch, tmp_path, GAME, movement)


def test_moved_market_keeps_its_edge_but_cannot_be_the_call(monkeypatch, tmp_path):
    game = _run(monkeypatch, tmp_path, MOVEMENT)
    total = game["markets"]["total"]
    assert total["movement"]["against"] is True
    assert total["actionable_edge"] > 0, "a moved line still shows its edge"
    assert game["moved_not_callable"] == ["total"]
    assert game["best_market"] != "total", "a moved market must not become the call"


def test_moved_top_market_falls_back_to_a_clean_market(monkeypatch, tmp_path):
    """A moved line blocks that market, not the whole game.

    2026-15 SF@LAC: the Under moved, LAC ML +7.3pp was untouched, and the
    game went uncallable. The board lost 4 calls that way in one week.
    """
    game = _run(monkeypatch, tmp_path, MOVEMENT)
    assert game["moved_top_market"] == "total", "the blocked market is recorded"
    assert game["best_market"] is not None, "a clean market must still be callable"
    assert game["best_market"] != "total"
    assert game["markets"][game["best_market"]]["movement"]["against"] is False


def test_every_market_moved_leaves_no_call(monkeypatch, tmp_path):
    """When all three markets moved, there is nothing clean left to call."""
    everything = {**MOVEMENT, "ml_move": -0.06, "spread_move": 3.0}
    game = _run(monkeypatch, tmp_path, everything)
    assert all(
        market["movement"]["against"] for market in game["markets"].values()
    ), "fixture must move every market against the model"
    assert game["best_market"] is None
    assert game["moved_top_market"] is not None


def test_unmoved_market_is_still_callable(monkeypatch, tmp_path):
    still = {**MOVEMENT, "latest_total": 47.5, "total_move": 0.0}
    game = _run(monkeypatch, tmp_path, still)
    total = game["markets"]["total"]
    assert total["movement"]["against"] is False
    # A strong Over is capped at 10% for presentation, but nothing suppresses it.
    assert total["edge"] > 0
    assert total["actionable_edge"] == min(total["edge"], 0.10) > 0
    assert total["edge_suppressed"] is None
    # The same edge wins the call once the line stops moving.
    assert game["best_market"] == "total"
    assert game["moved_not_callable"] == []


def test_suppressed_edges_lists_the_blocked_total(monkeypatch, tmp_path):
    """Only the blocked Over belongs in suppressed_edges.

    ML and spread carry the game's weather verdict too, but those markets are
    not suppressed; listing them overstated the count.
    """
    severe = {
        **GAME,
        "wind": 26.0,
        "weather_severity": {
            "severe": True,
            "reasons": ["wind 26 mph"],
            "indoor": False,
            "wet": False,
            "wet_reasons": [],
        },
    }
    game = _write(monkeypatch, tmp_path, severe, None)
    assert game["markets"]["total"]["edge_suppressed"] == "severe_weather"
    assert game["markets"]["total"]["weather_severity"]["severe"] is True
    assert game["markets"]["ml"]["weather_severity"]["severe"] is True
    assert game["suppressed_edges"] == ["total"]
    assert game["best_market"] != "total"
