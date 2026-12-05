#!/usr/bin/env python3
"""Summarise opening-to-latest line movement from stored snapshots."""

from __future__ import annotations

import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odds_movement import load_snapshots, summarize_snapshots  # noqa: E402

OUTPUT = "reports/line_movement.json"


def main() -> None:
    rows = summarize_snapshots(load_snapshots())
    snapshot_files = sorted(glob.glob("market/history/*.json"))
    games = [
        {
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "commence_time": row["commence_time"],
            "snapshots": row["snapshots"],
            "first_spread": row["first_spread"],
            "latest_spread": row["latest_spread"],
            "first_total": row["first_total"],
            "latest_total": row["latest_total"],
            "first_home_ml": row["first_home_ml"],
            "latest_home_ml": row["latest_home_ml"],
            "spread_move": row["spread_move"],
            "total_move": row["total_move"],
            "home_ml_move": row["home_ml_move"],
            "ml_move": row["ml_move"],
            "closing_home_ml": row["close_home_ml"],
            "closing_total": row["close_total"],
            "closing_spread": row["close_home_spread"],
            "closing_ml_prob": row["close_ml_prob"],
            "closing_is_true": row["closing_is_true"],
            "opening_phase": row.get("opening_phase"),
            "closing_phase": row.get("closing_phase"),
        }
        for row in rows
    ]

    spread_moves = [abs(g["spread_move"]) for g in games if g.get("spread_move") is not None]
    total_moves = [abs(g["total_move"]) for g in games if g.get("total_move") is not None]
    payload = {
        "snapshots": [os.path.basename(path) for path in snapshot_files],
        "games": len(games),
        "summary": {
            "games_with_movement": len(games),
            "mean_abs_spread_move": round(statistics.mean(spread_moves), 3)
            if spread_moves
            else None,
            "max_abs_spread_move": round(max(spread_moves), 3) if spread_moves else None,
            "mean_abs_total_move": round(statistics.mean(total_moves), 3)
            if total_moves
            else None,
            "max_abs_total_move": round(max(total_moves), 3) if total_moves else None,
            "closing_snapshots": sum(1 for g in games if g.get("closing_is_true")),
        },
        "games_detail": games,
    }
    os.makedirs("reports", exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"Line movement: {len(games)} games with ≥2 snapshots; "
        f"mean |spread| {payload['summary']['mean_abs_spread_move']}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Line movement error: {exc}")
