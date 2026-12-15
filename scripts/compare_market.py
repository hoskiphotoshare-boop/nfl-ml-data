#!/usr/bin/env python3
"""Compare model predictions with market odds.

Reads ``predictions/upcoming_games.json`` (falling back to
``predictions/games_week.json``) and ``market/odds_latest.json`` and writes
``reports/market_comparison.json`` with per-game edges and summary statistics.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone

try:
    from weather_policy import is_severe, severity as weather_severity
    from odds_movement import load_snapshots, movement_map, summarize_snapshots
except Exception:  # pragma: no cover - direct script execution
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from weather_policy import is_severe, severity as weather_severity
    from odds_movement import load_snapshots, movement_map, summarize_snapshots

try:
    from nflreadpy import load_teams
    TEAMS_AVAILABLE = True
except Exception:  # pragma: no cover
    TEAMS_AVAILABLE = False

# Normal approximation used to turn line differences into cover probabilities.
# NFL margins have a standard deviation of roughly two touchdowns.
SIGMA = 13.5
SPREAD_SIGMA = 13.5
TOTAL_SIGMA = 13.5
try:
    import joblib

    _score_bundle = joblib.load("models/score_models.joblib")
    SPREAD_SIGMA = float(_score_bundle.get("sigma_margin", 13.5))
    TOTAL_SIGMA = float(_score_bundle.get("sigma_total", 13.5))
except Exception:
    pass


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# The Odds API returns full team names. Keep a static fallback so the
# comparison works in a bare Python environment (e.g. the odds workflow).
FALLBACK_TEAM_NAMES = {
    "ARI": "Arizona Cardinals",
    "ATL": "Atlanta Falcons",
    "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers",
    "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals",
    "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos",
    "DET": "Detroit Lions",
    "GB": "Green Bay Packers",
    "HOU": "Houston Texans",
    "IND": "Indianapolis Colts",
    "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams",
    "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders",
    "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings",
    "NE": "New England Patriots",
    "NO": "New Orleans Saints",
    "NYG": "New York Giants",
    "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders",
}


def team_name_map() -> dict[str, str]:
    names = dict(FALLBACK_TEAM_NAMES)
    if not TEAMS_AVAILABLE:
        return names
    try:
        teams = load_teams()
        for row in teams.iter_rows(named=True):
            abbr = row.get("team_abbr")
            name = row.get("team_name")
            if abbr and name:
                names[abbr] = name
    except Exception as exc:  # pragma: no cover
        print(f"Could not load team names from nflreadpy, using fallback: {exc}")
    return names


MOVEMENT_TOTAL = 1.4
MOVEMENT_SPREAD = 0.9
MOVEMENT_ML = 0.03


def implied_prob(price) -> float | None:
    try:
        value = float(price)
    except (TypeError, ValueError):
        return None
    return 1.0 / value if value > 1 else None


def pregame_history() -> dict[tuple, dict]:
    """Opening/latest pre-kickoff snapshots, keyed by game.

    Delegates to the canonical movement reader so post-kickoff prices and the
    closing definition cannot drift between consumers.
    """
    return movement_map(summarize_snapshots(load_snapshots()))


def weather_severe(game: dict) -> bool:
    """Extreme conditions where a model over total is not actionable."""
    return bool(is_severe(game))


def movement_for_event(
    movements: dict, home: str, away: str, commence: str | None
) -> dict | None:
    """Match movement to the exact game, not just the team pair."""
    if not commence:
        return None
    return movements.get((home, away, commence)) or movements.get(
        (away, home, commence)
    )


def home_margin_edge(model_spread, market_spread):
    """Model minus market home margin, in points.

    ``model_spread`` is a home margin (positive = home favoured). The book's
    home spread is the opposite sign (negative = home favoured), so it must be
    negated before subtracting.
    """
    if model_spread is None or market_spread is None:
        return None
    return float(model_spread) - (-float(market_spread))


def movement_for(movement: dict | None, market: str, side: str) -> dict | None:
    """Return the movement and whether it moved against this pick."""
    if not movement:
        return None
    against = False
    reason = None
    if market == "total":
        move = movement.get("total_move")
        if move is not None:
            if side == "over" and move <= -MOVEMENT_TOTAL:
                against, reason = True, f"total fell {abs(move):.1f}"
            elif side == "under" and move >= MOVEMENT_TOTAL:
                against, reason = True, f"total rose {move:.1f}"
    elif market == "ml":
        move = movement.get("ml_move")
        if move is not None:
            if side == "home" and move <= -MOVEMENT_ML:
                against, reason = True, f"home price drifted {abs(move) * 100:.1f} pp"
            elif side == "away" and move >= MOVEMENT_ML:
                against, reason = True, f"away price drifted {move * 100:.1f} pp"
    elif market == "spread":
        move = movement.get("spread_move")
        if move is not None:
            if side == "home" and move >= MOVEMENT_SPREAD:
                against, reason = True, f"home line moved {move:+.1f}"
            elif side == "away" and move <= -MOVEMENT_SPREAD:
                against, reason = True, f"away line moved {move:+.1f}"
    return {**movement, "against": against, "reason": reason}


def event_date(event):
    try:
        return datetime.fromisoformat(
            event["commence_time"].replace("Z", "+00:00")
        ).date()
    except Exception:
        return None


def game_date(game):
    try:
        if game.get("gameday"):
            return datetime.strptime(game["gameday"], "%Y-%m-%d").date()
    except Exception:
        pass
    return None


def choose_event(candidates, game):
    if not candidates:
        return None
    gd = game_date(game)
    if gd is None:
        return candidates[0]
    best = None
    best_diff = None
    for ev in candidates:
        ed = event_date(ev)
        if ed is None:
            continue
        diff = abs((ed - gd).days)
        if best_diff is None or diff < best_diff:
            best = ev
            best_diff = diff
    if best is None:
        return candidates[0]
    if best_diff is not None and best_diff > 2:
        return None
    return best


def is_blend_conflict(blend_diff, model_prob) -> bool:
    """Strength blend favours the opponent while the final home prob is high."""
    try:
        return blend_diff is not None and float(blend_diff) < -1.5 and float(model_prob) >= 0.60
    except (TypeError, ValueError):
        return False


def main() -> None:
    predictions = load_json("predictions/upcoming_games.json") or load_json(
        "predictions/games_week.json"
    )
    odds = load_json("market/odds_latest.json")
    if predictions is None:
        print("No predictions found; skipping market comparison.")
        return
    if not odds:
        print("No odds found; skipping market comparison.")
        return

    names = team_name_map()
    now = datetime.now(timezone.utc)
    movements = pregame_history()
    explanations = load_json("reports/model_explanations.json") or {}
    blend_diff = {}
    for explained in (explanations.get("match") or {}).get("games", []):
        for driver in explained.get("drivers", []):
            if driver.get("feature") == "blend_diff_diff" and driver.get("value") is not None:
                blend_diff[explained.get("game_id")] = float(driver["value"])
    # Index odds by (home_full, away_full) -> list of events.
    odds_index = {}
    for event in odds:
        key = (event.get("home_team"), event.get("away_team"))
        odds_index.setdefault(key, []).append(event)

    comparisons = []
    for game in predictions:
        home_abbr = game.get("home_team")
        away_abbr = game.get("away_team")
        home_full = names.get(home_abbr, home_abbr)
        away_full = names.get(away_abbr, away_abbr)

        candidates = list(odds_index.get((home_full, away_full), [])) + list(
            odds_index.get((away_full, home_full), [])
        )
        event = choose_event(candidates, game)
        if event is None:
            continue
        # A started game is no longer a pregame edge. This also keeps live
        # in-game lines out of the call ledger and the game cards.
        try:
            kickoff = datetime.fromisoformat(
                str(event.get("commence_time", "")).replace("Z", "+00:00")
            )
            if kickoff <= now:
                continue
        except Exception:
            pass

        model_prob = game.get("home_win_prob")
        market_prob = event.get("market_home_win_prob")
        if model_prob is None or market_prob is None:
            continue

        reversed_event = (
            event.get("home_team") == away_full
            and event.get("away_team") == home_full
        )
        if reversed_event:
            market_prob = 1.0 - market_prob
            market_spread = event.get("away_spread")
            market_total = event.get("total")
        else:
            market_spread = event.get("home_spread")
            market_total = event.get("total")

        best_home_ml = event.get("best_home_ml")
        best_away_ml = event.get("best_away_ml")
        best_home_spread = event.get("best_home_spread")
        best_away_spread = event.get("best_away_spread")
        if reversed_event:
            best_home_ml, best_away_ml = best_away_ml, best_home_ml
            best_home_spread, best_away_spread = best_away_spread, best_home_spread

        edge = float(model_prob) - float(market_prob)

        ev_home = None
        ev_away = None
        if best_home_ml and best_home_ml.get("price"):
            ev_home = (float(model_prob) * float(best_home_ml["price"]) - 1.0) * 100.0
        if best_away_ml and best_away_ml.get("price"):
            ev_away = (
                (1.0 - float(model_prob)) * float(best_away_ml["price"]) - 1.0
            ) * 100.0
        ev_values = [v for v in (ev_home, ev_away) if v is not None]
        best_ev = max(ev_values) if ev_values else None
        best_ev_side = None
        if best_ev is not None:
            best_ev_side = "home" if ev_home == best_ev else "away"

        spread_edge = home_margin_edge(game.get("spread"), market_spread)

        total_edge = None
        if game.get("total") is not None and market_total is not None:
            total_edge = float(game["total"]) - float(market_total)

        # ---- per-market model edges -------------------------------------
        # Every edge is expressed as a probability advantage so ML, spread
        # and total are directly comparable.
        model_spread = float(game["spread"]) if game.get("spread") is not None else None
        model_total = float(game["total"]) if game.get("total") is not None else None
        markets: dict[str, dict] = {}

        if float(model_prob) >= float(market_prob):
            ml_side, ml_team = "home", home_abbr
            ml_model, ml_market = float(model_prob), float(market_prob)
            ml_price = (best_home_ml or {}).get("price")
            ml_book = (best_home_ml or {}).get("bookmaker")
        else:
            ml_side, ml_team = "away", away_abbr
            ml_model, ml_market = 1.0 - float(model_prob), 1.0 - float(market_prob)
            ml_price = (best_away_ml or {}).get("price")
            ml_book = (best_away_ml or {}).get("bookmaker")
        markets["ml"] = {
            "side": ml_side,
            "team": ml_team,
            "line": None,
            "model_prob": round(ml_model, 4),
            "market_prob": round(ml_market, 4),
            "edge": round(ml_model - ml_market, 4),
            "price": ml_price,
            "bookmaker": ml_book,
        }

        if model_spread is not None:
            spread_candidates = []
            if best_home_spread and best_home_spread.get("point") is not None:
                line = float(best_home_spread["point"])
                cover = normal_cdf((model_spread + line) / SPREAD_SIGMA)
                spread_candidates.append(
                    {
                        "side": "home",
                        "team": home_abbr,
                        "line": line,
                        "model_prob": round(cover, 4),
                        "market_prob": 0.5,
                        "edge": round(cover - 0.5, 4),
                        "price": best_home_spread.get("price"),
                        "bookmaker": best_home_spread.get("bookmaker"),
                    }
                )
            if best_away_spread and best_away_spread.get("point") is not None:
                line = float(best_away_spread["point"])
                cover = normal_cdf((-model_spread + line) / SPREAD_SIGMA)
                spread_candidates.append(
                    {
                        "side": "away",
                        "team": away_abbr,
                        "line": line,
                        "model_prob": round(cover, 4),
                        "market_prob": 0.5,
                        "edge": round(cover - 0.5, 4),
                        "price": best_away_spread.get("price"),
                        "bookmaker": best_away_spread.get("bookmaker"),
                    }
                )
            if spread_candidates:
                markets["spread"] = max(spread_candidates, key=lambda m: m["edge"])

        if model_total is not None:
            total_candidates = []
            best_over = event.get("best_over")
            best_under = event.get("best_under")
            if best_over and best_over.get("point") is not None:
                line = float(best_over["point"])
                over = normal_cdf((model_total - line) / TOTAL_SIGMA)
                total_candidates.append(
                    {
                        "side": "over",
                        "team": "Over",
                        "line": line,
                        "model_prob": round(over, 4),
                        "market_prob": 0.5,
                        "edge": round(over - 0.5, 4),
                        "price": best_over.get("price"),
                        "bookmaker": best_over.get("bookmaker"),
                    }
                )
            if best_under and best_under.get("point") is not None:
                line = float(best_under["point"])
                under = normal_cdf((line - model_total) / TOTAL_SIGMA)
                total_candidates.append(
                    {
                        "side": "under",
                        "team": "Under",
                        "line": line,
                        "model_prob": round(under, 4),
                        "market_prob": 0.5,
                        "edge": round(under - 0.5, 4),
                        "price": best_under.get("price"),
                        "bookmaker": best_under.get("bookmaker"),
                    }
                )
            if total_candidates:
                markets["total"] = max(total_candidates, key=lambda m: m["edge"])

        movement = movement_for_event(
            movements, home_full, away_full, event.get("commence_time")
        )
        severity_info = weather_severity(game)
        severe_weather = bool(severity_info.get("severe"))
        for key, market in markets.items():
            movement_entry = movement_for(movement, key, market.get("side"))
            market["movement"] = movement_entry
            market["weather_severity"] = severity_info
            weather_risk = bool(
                severe_weather and key == "total" and market.get("side") == "over"
            )
            market["weather_risk"] = weather_risk
            if key == "total":
                edge_val = market.get("edge")
                suppressed = False
                mt = game.get("total")
                if mt is not None and market_total is not None:
                    try:
                        if abs(float(mt) - float(market_total)) > 7.0:
                            suppressed = True
                    except (TypeError, ValueError):
                        suppressed = False
                if weather_risk:
                    # A severe-weather over is not actionable even when the
                    # model still shows an edge.  Keep the edge visible for
                    # diagnostics, but never let it become the best market.
                    market["actionable_edge"] = 0.0
                    market["edge_suppressed"] = "severe_weather"
                    market["edge_capped"] = False
                elif suppressed:
                    market["actionable_edge"] = 0.0
                    market["edge_suppressed"] = "total_disagreement"
                    market["edge_capped"] = False
                else:
                    if edge_val is not None and edge_val > 0.10:
                        market["actionable_edge"] = 0.10
                        market["edge_capped"] = True
                    else:
                        market["actionable_edge"] = edge_val
                        market["edge_capped"] = False
                    market["edge_suppressed"] = None
            else:
                market["actionable_edge"] = market.get("edge")
                market["edge_suppressed"] = None
                market["edge_capped"] = False
            price = market.get("price")
            market["ev"] = (
                round((float(market["model_prob"]) * float(price) - 1.0) * 100.0, 2)
                if price
                else None
            )

        best_market = None
        moved_top_market = None
        if markets:
            ranked = sorted(
                markets,
                key=lambda key: markets[key].get("actionable_edge", -1),
                reverse=True,
            )
            top = ranked[0]
            if (markets[top].get("actionable_edge") or 0) <= 0:
                best_market = None
            # A line that moved against the model side is not a clean entry:
            # the edge is still shown, but it cannot become the game's call.
            # Stake already taken before the move is untouched (see
            # update_calls.py), which keeps the graded record honest.
            elif (markets[top].get("movement") or {}).get("against"):
                # The game is not blanked, though. Blanking it meant a moved
                # total erased an untouched ML edge (2026-15 SF@LAC: the Under
                # moved, LAC ML +7.3pp was clean), which took the callable
                # board from 24/30 to 9/16 in one week. Fall back to the best
                # market that has not moved.
                moved_top_market = top
                best_market = next(
                    (
                        key
                        for key in ranked[1:]
                        if (markets[key].get("actionable_edge") or 0) > 0
                        and not (markets[key].get("movement") or {}).get("against")
                    ),
                    None,
                )
            else:
                best_market = top
        best_edge = markets[best_market]["actionable_edge"] if best_market else None
        market_evs = [
            m["ev"]
            for m in markets.values()
            if m.get("ev") is not None
            and (m.get("actionable_edge") or 0) > 0
            and not (m.get("movement") or {}).get("against")
        ]
        best_market_ev = max(market_evs) if market_evs else None

        # Flag any market where the model and the price disagree by 20+ points,
        # so large spread/total edges are not presented as clean picks either.
        market_edges = [
            (key, abs(m.get("edge", 0)))
            for key, m in markets.items()
            if m.get("edge") is not None
        ]
        outlier_market = max(market_edges, key=lambda item: item[1])[0] if market_edges else None
        outlier_edge = max((value for _, value in market_edges), default=0.0)
        outlier = bool(market_edges) and outlier_edge >= 0.20

        comparisons.append(
            {
                "game_id": game.get("game_id"),
                "season": game.get("season"),
                "week": game.get("week"),
                "commence_time": event.get("commence_time"),
                "home_team": home_abbr,
                "away_team": away_abbr,
                "model_home_win_prob": round(float(model_prob), 4),
                "market_home_win_prob": round(float(market_prob), 4),
                "edge": round(edge, 4),
                "abs_edge": round(abs(edge), 4),
                "ev_home_ml": round(ev_home, 3) if ev_home is not None else None,
                "ev_away_ml": round(ev_away, 3) if ev_away is not None else None,
                "best_ev": round(best_ev, 3) if best_ev is not None else None,
                "best_ev_side": best_ev_side,
                "best_market_ev": round(best_market_ev, 2) if best_market_ev is not None else None,
                "markets": markets,
                "best_market": best_market,
                "best_edge": best_edge,
                "moved_top_market": moved_top_market,
                "market_movement": movement,
                "movement_against_any": any(
                    bool((entry.get("movement") or {}).get("against"))
                    for entry in markets.values()
                ),
                "weather_risk": bool(
                    severe_weather
                    and any(entry.get("weather_risk") for entry in markets.values())
                ),
                "suppressed_edges": [
                    key
                    for key, entry in markets.items()
                    if (entry.get("movement") or {}).get("against")
                    or entry.get("weather_severity", {}).get("severe")
                    and entry.get("side") == "over"
                ],
                "moved_not_callable": sorted(
                    key
                    for key, entry in markets.items()
                    if (entry.get("movement") or {}).get("against")
                    and (entry.get("actionable_edge") or 0) > 0
                ),
                "outlier": outlier,
                "outlier_edge": round(outlier_edge, 4),
                "outlier_market": outlier_market,
                "best_team": markets[best_market]["team"] if best_market else None,
                "blend_diff": blend_diff.get(game.get("game_id")),
                "blend_conflict": is_blend_conflict(
                    blend_diff.get(game.get("game_id")), model_prob
                ),
                "model_spread": game.get("spread"),
                "market_spread": market_spread,
                "spread_edge": round(spread_edge, 2) if spread_edge is not None else None,
                "model_total": game.get("total"),
                "market_total": market_total,
                "model_home_win_prob_pure": game.get("model_home_win_prob"),
                "model_spread_pure": game.get("model_spread"),
                "model_total_pure": game.get("model_total"),
                "market_adjustment": game.get("market_adjustment"),
                "total_edge": round(total_edge, 2) if total_edge is not None else None,
                "best_home_ml": best_home_ml,
                "best_away_ml": best_away_ml,
                "best_home_spread": best_home_spread,
                "best_away_spread": best_away_spread,
                "best_over": event.get("best_over"),
                "best_under": event.get("best_under"),
            }
        )

    if not comparisons:
        print("No matching games between model and market.")
        return

    edges = [c["edge"] for c in comparisons]
    abs_edges = [c["abs_edge"] for c in comparisons]
    best_edges = [c["best_edge"] for c in comparisons if c.get("best_edge") is not None]
    summary = {
        "games_compared": len(comparisons),
        "mean_edge": round(statistics.mean(edges), 4),
        "mean_abs_edge": round(statistics.mean(abs_edges), 4),
        "max_abs_edge": round(max(abs_edges), 4),
        "mean_best_edge": round(statistics.mean(best_edges), 4) if best_edges else None,
        "max_best_edge": round(max(best_edges), 4) if best_edges else None,
        "strong_edges": sum(1 for e in best_edges if e >= 0.05),
        "blend_conflicts": sum(1 for c in comparisons if c.get("blend_conflict")),
        "movement_flags": sum(1 for c in comparisons if c.get("movement_against_any")),
        "weather_flags": sum(1 for c in comparisons if c.get("weather_risk")),
        "edge_suppressed_total_disagreement": sum(
            1 for c in comparisons
            for m in (c.get("markets", {}) or {}).values()
            if m.get("edge_suppressed") == "total_disagreement"
        ),
        "edge_suppressed_severe_weather": sum(
            1 for c in comparisons
            for m in (c.get("markets", {}) or {}).values()
            if m.get("edge_suppressed") == "severe_weather"
        ),
        "edge_capped": sum(
            1 for c in comparisons
            for m in (c.get("markets", {}) or {}).values()
            if m.get("edge_capped")
        ),
        "suppressed_edges": sum(len(c.get("suppressed_edges", [])) for c in comparisons),
        "moved_not_callable": sum(
            len(c.get("moved_not_callable", [])) for c in comparisons
        ),
        "moved_top_market": sum(
            1 for c in comparisons if c.get("moved_top_market")
        ),
        "moved_top_market_fell_back": sum(
            1
            for c in comparisons
            if c.get("moved_top_market") and c.get("best_market")
        ),
        "best_market_counts": {
            key: sum(1 for c in comparisons if c.get("best_market") == key)
            for key in ("ml", "spread", "total")
        },
    }

    odds_meta = {}
    if os.path.exists("market/odds_meta.json"):
        try:
            with open("market/odds_meta.json", encoding="utf-8") as f:
                odds_meta = json.load(f)
        except Exception:
            odds_meta = {}

    total_edges = []
    over_count = 0
    under_count = 0
    for c in comparisons:
        t = (c.get("markets", {}) or {}).get("total", {})
        edge = t.get("edge")
        if edge is not None:
            total_edges.append(float(edge))
            side = t.get("side")
            if side == "over":
                over_count += 1
            elif side == "under":
                under_count += 1
    total_calibration = {
        "n": len(total_edges),
        "over": over_count,
        "under": under_count,
        "mean_edge": round(statistics.mean(total_edges), 4) if total_edges else None,
        "mean_total_minus_market": round(
            statistics.mean([float(c.get("total_edge") or 0) for c in comparisons]), 2
        ) if comparisons else None,
    }

    report = {
        "summary": summary,
        "total_calibration": total_calibration,
        "odds_fetched_at": odds_meta.get("fetched_at"),
        "odds_events": odds_meta.get("events"),
        "odds_requests_remaining": odds_meta.get("requests_remaining"),
        "games": comparisons,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/market_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"Market comparison: {summary['games_compared']} games, "
        f"mean edge {summary['mean_edge']:+.3f}, "
        f"mean abs edge {summary['mean_abs_edge']:.3f}, "
        f"max abs edge {summary['max_abs_edge']:.3f}"
    )
    print("Wrote reports/market_comparison.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Market comparison error: {exc}")
    sys.exit(0)