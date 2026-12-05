#!/usr/bin/env python3
"""Report whether the latest season's participation table is available.

nflverse publishes ``pbp_participation`` after the season's charting catches
up. Until the 2026 release lands, the raw route/pass-play columns are null and
the model must fall back to the prior season. This script is a guard: it never
fails the pipeline, it only records the coverage for the admin.
"""

from __future__ import annotations

import json
import os

import polars as pl

STATE = "features/player_state_features.parquet"
OUTPUT = "reports/participation_status.json"
COLUMNS = ("pass_play_participation", "route_participation", "routes")


def main() -> None:
    payload: dict = {"available": False, "columns": {}, "note": ""}
    if not os.path.exists(STATE):
        payload["note"] = "player_state_features.parquet is missing"
    else:
        frame = pl.read_parquet(STATE)
        season = int(frame["season"].max()) if "season" in frame.columns else None
        payload["season"] = season
        if season is not None:
            latest = frame.filter(pl.col("season") == season)
            for column in COLUMNS:
                if column not in latest.columns:
                    payload["columns"][column] = {"non_null": 0, "rows": latest.height}
                    continue
                non_null = int(latest[column].is_not_null().sum())
                payload["columns"][column] = {
                    "non_null": non_null,
                    "rows": latest.height,
                    "coverage": round(non_null / latest.height, 4) if latest.height else 0.0,
                }
            payload["available"] = any(
                value["non_null"] > 0 for value in payload["columns"].values()
            )
            if not payload["available"]:
                payload["note"] = (
                    f"nflverse participation is not published for {season}; "
                    "raw route/pass-play columns are null and the feature build "
                    "falls back to prior-season values."
                )
    os.makedirs("reports", exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(
        f"Participation: {'available' if payload['available'] else 'unavailable'}"
        f" for {payload.get('season', '—')} -> {OUTPUT}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Participation check error: {exc}")
