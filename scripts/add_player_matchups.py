#!/usr/bin/env python3
"""Attach this week's opponent/matchup to each player projection.

Reads ``predictions/upcoming_games.json`` (written by ``predict_upcoming.py``)
and ``predictions/players_week.json`` and adds ``opponent``, ``matchup``,
``home_away``, ``gameday``, ``gametime`` and ``espn_id`` so the frontend can show
a fantasy-style matchup column and join live ESPN stat lines.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone


def load(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def espn_id_map() -> dict[str, str]:
    """Map GSIS player ids to ESPN athlete ids from the latest roster snapshot."""
    try:
        import polars as pl
    except Exception:
        return {}
    for path in ("data/players_latest.parquet", "data/rosters_weekly_latest.parquet"):
        if not os.path.exists(path):
            continue
        try:
            frame = pl.read_parquet(path).select(["gsis_id", "espn_id"])
        except Exception:
            continue
        mapping = {}
        for row in frame.iter_rows(named=True):
            gsis, espn = row.get("gsis_id"), row.get("espn_id")
            if gsis and espn:
                mapping[str(gsis)] = str(espn)
        return mapping
    return {}


def main() -> None:
    games = load("predictions/upcoming_games.json", [])
    players = load("predictions/players_week.json", [])
    if not games or not players:
        print("Missing games or player projections; skipping matchup enrichment.")
        return

    ids = espn_id_map()

    weeks = sorted({g.get("week") for g in games if g.get("week") is not None})
    current_week = weeks[0] if weeks else None

    # Each player is projected for his team's *next* unplayed game, not just
    # the earliest remaining week. On a Monday night 15 of 16 games are final;
    # restricting to the earliest week left 233 of 250 players with no
    # opponent at all. Sorting by week and taking the first hit per team keeps
    # the board useful through the week boundary while tonight's game still
    # resolves to its own week.
    by_team: dict[str, dict] = {}
    for g in sorted(
        games,
        key=lambda game: (
            game.get("week") or 99,
            str(game.get("gameday") or ""),
            str(game.get("gametime") or ""),
        ),
    ):
        home, away = g.get("home_team"), g.get("away_team")
        if not home or not away:
            continue
        common = {
            "game_id": g.get("game_id"),
            "week": g.get("week"),
            "gameday": g.get("gameday"),
            "gametime": g.get("gametime"),
            "stadium": g.get("stadium"),
        }
        for team, opponent, home_away in (
            (home, away, "home"),
            (away, home, "away"),
        ):
            if team in by_team:
                continue
            by_team[team] = {
                **common,
                "opponent": opponent,
                "home_away": home_away,
                "matchup": f"vs {opponent}" if home_away == "home" else f"@ {opponent}",
            }

    enriched = 0
    for p in players:
        p["espn_id"] = ids.get(str(p.get("player_id")))
        info = by_team.get(p.get("team"))
        if not info:
            p["opponent"] = None
            p["matchup"] = None
            continue
        p["opponent"] = info["opponent"]
        p["matchup"] = info["matchup"]
        p["home_away"] = info["home_away"]
        p["week"] = info["week"]
        p["game_id"] = info["game_id"]
        p["gameday"] = info["gameday"]
        p["gametime"] = info["gametime"]
        enriched += 1

    # The board is labelled with the week most players are projected for.
    counts: dict[int, int] = {}
    for p in players:
        week = p.get("week")
        if week is not None and p.get("game_id"):
            counts[week] = counts.get(week, 0) + 1
    board_week = max(counts, key=counts.get) if counts else current_week

    with open("predictions/players_week.json", "w", encoding="utf-8") as f:
        json.dump(players, f, indent=2)

    # meta.week stays the game week written by predict_upcoming (the earliest
    # unplayed slate, e.g. 12 on Monday night); the player board can point at
    # the following week for teams whose game is already final.
    existing_meta = load("predictions/meta.json", {}) or {}
    game_week = existing_meta.get("week")
    if game_week is None:
        game_week = current_week
    with open("predictions/meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "games": len(games),
                "season": existing_meta.get("season") or games[0].get("season"),
                "week": game_week,
                "player_week": board_week,
                "player_weeks": counts,
                "players": len(players),
            },
            f,
            indent=2,
        )

    print(
        f"Added matchups to {enriched}/{len(players)} players "
        f"(games week {game_week}; player week {board_week}; weeks {sorted(counts)})"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Matchup enrichment error: {exc}")
