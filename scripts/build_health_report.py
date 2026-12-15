#!/usr/bin/env python3
"""Build ``reports/model_health.json`` for the admin diagnostics page."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone


def load(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def main() -> None:
    market = load("reports/market_comparison.json", {})
    backtest = load("reports/backtest.json", {})
    futures = load("reports/futures_comparison.json", {})
    movement = load("reports/line_movement.json", {})
    movement_ledger = load("reports/movement_ledger.json", {})
    player_weather = load("reports/player_weather_gate.json", {})
    weather_total_gate = load("reports/weather_total_gate.json", {})
    playoff = load("reports/playoff_backtest.json", {})
    player_backtest = load("reports/player_backtest.json", {})
    calls = load("reports/calls_scoreboard.json", {})
    calls_history = load("predictions/calls_history.json", [])
    picks = load("predictions/game_picks.json", {})
    players = load("predictions/players_week.json", [])
    upcoming = load("predictions/upcoming_games.json", [])
    platt = load("models/platt.json", {})
    odds_meta = load("market/odds_meta.json", {})
    futures_meta = load("market/futures_meta.json", {})

    market_summary = market.get("summary", {})
    outliers = [g for g in market.get("games", []) if g.get("outlier")]
    futures_summary = futures.get("summary", {})

    def parse(value):
        if not value:
            return None
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except Exception:
            return None

    now = datetime.now(timezone.utc)
    fetched = parse(market.get("odds_fetched_at"))
    market_started = [
        game.get("game_id")
        for game in market.get("games", [])
        if fetched and parse(game.get("commence_time")) and parse(game.get("commence_time")) <= fetched
    ]
    open_calls_past = [
        call.get("call_id")
        for call in calls_history
        if isinstance(call, dict)
        and call.get("status") == "open"
        and parse(call.get("kickoff"))
        and parse(call.get("kickoff")).timestamp() + 6 * 3600 < now.timestamp()
    ]
    pick_games = picks.get("games", []) if isinstance(picks, dict) else []
    final_ungraded = [
        game.get("game_id")
        for game in pick_games
        if game.get("final") and not isinstance(game.get("grades"), dict)
    ]
    final_no_source = [
        game.get("game_id")
        for game in pick_games
        if game.get("final") and not game.get("final_source")
    ]

    sigma = {}
    if os.path.exists("models/score_models.joblib"):
        try:
            import joblib

            bundle = joblib.load("models/score_models.joblib")
            sigma = {
                "margin": bundle.get("sigma_margin"),
                "total": bundle.get("sigma_total"),
            }
        except Exception:
            sigma = {}

    injuries = {"seasons": [], "latest_week": None}
    for path in ("data/injuries_latest.parquet", "data/injuries_history.parquet"):
        if not os.path.exists(path):
            continue
        try:
            import polars as pl

            frame = pl.read_parquet(path)
            latest_season = int(frame["season"].max())
            latest_week = (
                int(frame.filter(pl.col("season") == latest_season)["week"].max())
                if frame.height
                else None
            )
            injuries = {
                "seasons": sorted(frame["season"].unique().to_list()),
                "latest_season": latest_season,
                "latest_week": latest_week,
                "rows": frame.height,
            }
            break
        except Exception:
            pass

    momentum_report = load("reports/momentum_live_gate.json", {}) or {}
    momentum_result = next(
        iter((momentum_report.get("results") or {}).values()), None
    )
    momentum = None
    if momentum_result:
        pooled = momentum_result.get("pooled") or {}
        te = (
            (momentum_result.get("by_season_position") or {})
            .get("2026", {})
            .get("TE", {})
        )
        momentum = {
            "enabled": os.path.exists("models/momentum_models.joblib"),
            "pooled_mae_base": (pooled.get("baseline") or {}).get("mae"),
            "pooled_mae_momentum": (pooled.get("momentum") or {}).get("mae"),
            "te_2026_base": (te.get("baseline") or {}).get("mae"),
            "te_2026_momentum": (te.get("momentum") or {}).get("mae"),
            "players_with_delta": sum(
                1
                for player in players
                if abs(player.get("momentum_delta") or 0) > 0.005
            ),
            "players": len(players),
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "match_backtest": backtest.get("pooled", {}),
        "calibration": {
            "enabled": platt.get("enabled"),
            "a": platt.get("a"),
            "b": platt.get("b"),
            "raw_log_loss": platt.get("raw_log_loss"),
            "calibrated_log_loss": platt.get("calibrated_log_loss"),
            "n": platt.get("n"),
        },
        "market": {
            "games": market_summary.get("games_compared"),
            "outliers": len(outliers),
            "outlier_games": [g.get("game_id") for g in outliers],
            "mean_abs_edge": market_summary.get("mean_abs_edge"),
            "max_abs_edge": market_summary.get("max_abs_edge"),
            "blend_conflicts": market_summary.get("blend_conflicts"),
            "moved_not_callable": market_summary.get("moved_not_callable"),
            "moved_top_market": market_summary.get("moved_top_market"),
            "moved_top_market_fell_back": market_summary.get(
                "moved_top_market_fell_back"
            ),
        },
        "futures": {
            "mean_abs_edge": futures_summary.get("mean_abs_edge"),
            "max_abs_edge": futures_summary.get("max_abs_edge"),
            "teams_matched": futures_summary.get("teams_matched"),
        },
        "calls": {
            "graded": calls.get("graded"),
            "open": calls.get("open"),
            "void": calls.get("void"),
            "wins": calls.get("wins"),
            "losses": calls.get("losses"),
            "pushes": calls.get("pushes"),
            "win_rate": calls.get("win_rate"),
            "roi": calls.get("roi"),
            "profit": calls.get("profit"),
            "mean_edge_delta": calls.get("mean_edge_delta"),
            "open_calls_moved_against": calls.get("open_calls_moved_against"),
            "by_market": calls.get("by_market", {}),
            "by_edge": calls.get("by_edge", {}),
        },
        "score_models": sigma,
        "playoff_backtest": playoff.get("pooled", {}),
        "player_intervals": {
            group: {
                "coverage_80": metrics.get("coverage_80"),
                "coverage_80_adj": metrics.get("coverage_80_adj"),
                "mae": metrics.get("mae"),
            }
            for group, metrics in player_backtest.items()
            if metrics
        },
        "players": {
            "count": len(players),
            "with_ranges": sum(
                1 for player in players if player.get("floor_fantasy_points") is not None
            ),
            "active": sum(
                1 for player in players if player.get("roster_status") == "ACT"
            ),
        },
        "momentum": momentum,
        "momentum_monitor": {
            **load("reports/momentum_live_monitor.json", {}).get("all", {}),
            "tracked": load("reports/momentum_live_monitor.json", {}).get(
                "ledger_entries"
            ),
            "added": load("reports/momentum_live_monitor.json", {}).get("added"),
        },
        "player_weather": {
            "enabled": any(
                (player.get("weather_adjustment") or {}).get("applied")
                for player in players
            ),
            "gate_passed": (player_weather.get("gate") or {}).get("passed"),
            "rows": player_weather.get("rows"),
            "applied": player_weather.get("applied"),
            "pooled_delta_mae": (player_weather.get("pooled") or {}).get("delta_mae"),
            "by_position": {
                group: values.get("delta_mae")
                for group, values in (player_weather.get("by_position") or {}).items()
            },
        },
        "weather_total_gate": {
            "gate_passed": (weather_total_gate.get("gate") or {}).get("passed"),
            "pooled_gain": weather_total_gate.get("pooled_gain"),
            "season_deltas": weather_total_gate.get("season_deltas"),
        },
        "weather": {
            "games_with_forecast": sum(
                1 for game in upcoming if game.get("temp") is not None
            ),
            "games_missing": sum(
                1 for game in upcoming if game.get("weather_missing") is True
            ),
            "games_severe": sum(
                1
                for game in upcoming
                if (game.get("weather_severity") or {}).get("severe")
            ),
            "games_wet_only": sum(
                1
                for game in upcoming
                if (game.get("weather_severity") or {}).get("wet")
                and not (game.get("weather_severity") or {}).get("severe")
            ),
            "games": len(upcoming),
        },
        "injuries": injuries,
        "odds": {
            "fetched_at": odds_meta.get("fetched_at"),
            "events": odds_meta.get("events"),
            "credits": odds_meta.get("credits"),
            "requests_used": odds_meta.get("requests_used"),
            "requests_remaining": odds_meta.get("requests_remaining"),
            "month": odds_meta.get("month"),
            "monthly_budget": odds_meta.get("monthly_budget"),
            "next_reset": odds_meta.get("next_reset"),
            "phase": odds_meta.get("phase"),
        },
        "futures_api": {
            "fetched_at": futures_meta.get("fetched_at"),
            "teams": futures_meta.get("teams"),
            "credits": futures_meta.get("credits"),
            "requests_used": futures_meta.get("requests_used"),
            "requests_remaining": futures_meta.get("requests_remaining"),
        },
        "line_movement": {
            "snapshots": len(movement.get("snapshots", [])),
            "games": movement.get("games"),
            "summary": movement.get("summary", {}),
        },
        "movement_evaluation": load("reports/movement_evaluation.json", {}),
        "movement_ledger": movement_ledger.get("summary", {}),
        "participation": load("reports/participation_status.json", {}),
        "integrity": {
            "market_started": market_started,
            "open_calls_past_kickoff_6h": open_calls_past,
            "final_picks_ungraded": final_ungraded,
            "final_picks_missing_source": final_no_source,
            "blend_conflicts": market_summary.get("blend_conflicts", 0),
        },
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/model_health.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"Model health: {len(outliers)} outliers, "
        f"calibration enabled={payload['calibration']['enabled']}, "
        f"injury weeks through {injuries.get('latest_week')}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Health report error: {exc}")
