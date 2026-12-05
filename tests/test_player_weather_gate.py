import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

import adjust_player_weather as apw


def _setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "meta.json").write_text("{}")


def test_disabled_restores_previous_base(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    players = [
        {
            "name": "QB One",
            "position": "QB",
            "projected_fantasy_points": 10.0,
            "weather_adjustment": {
                "applied": True,
                "base": {"projected_fantasy_points": 9.0},
            },
        }
    ]
    (tmp_path / "predictions" / "players_week.json").write_text(json.dumps(players))
    monkeypatch.setattr(apw, "ENABLED", False)
    apw.main()
    out = json.loads((tmp_path / "predictions" / "players_week.json").read_text())
    assert out[0]["projected_fantasy_points"] == 9.0
    assert out[0]["weather_adjustment"]["applied"] is False
    assert out[0]["weather_adjustment"]["disabled"] is True


def test_kicker_is_not_multiplied_twice(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    upcoming = [
        {
            "home_team": "BUF",
            "away_team": "KC",
            "stat_projection": {
                "pass_ratio": 0.9,
                "rush_ratio": 0.95,
                "fg_ratio": 0.8,
            },
        }
    ]
    players = [
        {
            "name": "K One",
            "position": "K",
            "team": "BUF",
            "projected_fg": 2.0,
            "projected_fantasy_points": 8.0,
        },
        {
            "name": "QB One",
            "position": "QB",
            "team": "BUF",
            "projected_pass_yards": 300.0,
            "projected_pass_tds": 2.0,
            "projected_fantasy_points": 20.0,
        },
    ]
    (tmp_path / "predictions" / "upcoming_games.json").write_text(json.dumps(upcoming))
    (tmp_path / "predictions" / "players_week.json").write_text(json.dumps(players))
    monkeypatch.setattr(apw, "ENABLED", True)
    apw.main()
    out = json.loads((tmp_path / "predictions" / "players_week.json").read_text())
    kicker = next(p for p in out if p["position"] == "K")
    qb = next(p for p in out if p["position"] == "QB")
    # The FG model already prices weather; the multiplier must not touch K.
    assert kicker["projected_fg"] == 2.0
    assert kicker["projected_fantasy_points"] == 8.0
    assert kicker["weather_adjustment"]["applied"] is False
    # Non-kickers still receive the gated multiplier when it is enabled.
    assert qb["weather_adjustment"]["applied"] is True
    assert qb["projected_pass_yards"] == 270.0
