#!/usr/bin/env python3
"""Summarise line movement from stored odds snapshots.

Reads every ``market/history/*.json`` snapshot, builds an opening-to-latest
series per game and writes ``reports/market_backtest.json``.  The canonical
reader in ``odds_movement`` enforces pre-kickoff-only prices.
"""

from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odds_movement import load_snapshots, summarize_snapshots  # noqa: E402

HISTORY_GLOB = "market/history/*.json"


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def movement(first, last, key):
    a, b = num(first.get(key)), num(last.get(key))
    if a is None or b is None:
        return None
    return round(b - a, 2)


def main() -> None:
    rows = summarize_snapshots(load_snapshots(HISTORY_GLOB))
    movements = [
        {
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "commence_time": row["commence_time"],
            "snapshots": row["snapshots"],
            "first_snapshot": row["opening_seen_at"],
            "last_snapshot": row["latest_seen_at"],
            "opening_spread": row["open_home_spread"],
            "latest_spread": row["latest_home_spread"],
            "opening_total": row["open_total"],
            "latest_total": row["latest_total"],
            "opening_home_ml": row["open_home_ml"],
            "latest_home_ml": row["latest_home_ml"],
            "spread_move": row["spread_move"],
            "total_move": row["total_move"],
            "home_ml_move": row["home_ml_move"],
            "closing_is_true": row["closing_is_true"],
        }
        for row in rows
    ]
    movements.sort(
        key=lambda r: abs(r["spread_move"]) if r["spread_move"] is not None else -1,
        reverse=True,
    )

    spread_moves = [abs(m["spread_move"]) for m in movements if m["spread_move"] is not None]
    total_moves = [abs(m["total_move"]) for m in movements if m["total_move"] is not None]
    live_games = [m for m in movements if m["snapshots"] >= 2]
    payload = {
        "snapshots": [row["opening_seen_at"] for row in rows],
        "games": len(movements),
        "games_with_history": len(live_games),
        "summary": {
            "games_with_history": len(live_games),
            "mean_abs_spread_move": round(statistics.mean(spread_moves), 3)
            if spread_moves
            else None,
            "max_abs_spread_move": round(max(spread_moves), 3) if spread_moves else None,
            "mean_abs_total_move": round(statistics.mean(total_moves), 3)
            if total_moves
            else None,
            "max_abs_total_move": round(max(total_moves), 3) if total_moves else None,
            "closing_snapshots": sum(1 for m in movements if m.get("closing_is_true")),
        },
        "movements": movements,
    }
    write(payload)


def write(payload: dict) -> None:
    os.makedirs("reports", exist_ok=True)
    with open("reports/market_backtest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    summary = payload.get("summary", {})
    print(
        f"Market backtest: {payload.get('games', 0)} games across "
        f"{len(payload.get('snapshots', []))} snapshots; wrote reports/market_backtest.json"
    )
    if summary.get("mean_abs_spread_move") is not None:
        print(
            f"  mean |spread move| {summary['mean_abs_spread_move']}, "
            f"mean |total move| {summary.get('mean_abs_total_move')}"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Market backtest error: {exc}")
