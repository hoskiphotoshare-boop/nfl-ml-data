#!/usr/bin/env python3
"""Walk-forward check of signed (two-sided) player interval calibration.

Production currently takes ``max(pooled 0.82, current 0.80)``, which can only
widen an interval. Positions whose raw 80% range already over-covers therefore
stay too wide (TE ~88%). This script measures, out of fold, whether a signed
offset can hit the nominal 80% without dropping below 78% in any position.

Scoring seasons for 2024-2026 use only earlier seasons for the offset, so the
coverage numbers are honest walk-forward results.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_player_models import (
    _adaptive_conformity_offset,
    _fit_quantile,
    audit_fixes_enabled,
    build_rolling,
    feature_cols,
    load_player_features,
    masked_new_features,
)

OUTPUT = "reports/interval_calibration.json"
GROUPS = {
    "QB": ["QB"],
    "RB": ["RB", "FB"],
    "WR": ["WR"],
    "TE": ["TE"],
    "K": ["K"],
}
PERCENTILES = (0.78, 0.80, 0.82)
SEASONS = (2024, 2025, 2026)


def group_data(rolling: pl.DataFrame, group: str, positions: list[str]) -> pl.DataFrame:
    data = rolling.filter(
        pl.col("position").is_in(positions)
        & (pl.col("games_played") >= 1)
        & pl.col("roll_fantasy_points").is_not_null()
    )
    if audit_fixes_enabled():
        data = masked_new_features(data, group)
    return data


def evaluate_season(data: pl.DataFrame, season: int) -> dict | None:
    cols = feature_cols(data)
    train = data.filter(pl.col("season") < season)
    test = data.filter(pl.col("season") == season)
    if train.height < 50 or test.height < 10 or not cols:
        return None
    X_train = train.select(cols).to_numpy()
    y_train = train["fantasy_points"].to_numpy()
    X_test = test.select(cols).to_numpy()
    y_test = test["fantasy_points"].to_numpy()

    q10 = _fit_quantile(X_train, y_train, 0.1)
    q90 = _fit_quantile(X_train, y_train, 0.9)
    q10_pred = q10.predict(X_test)
    q90_pred = q90.predict(X_test)
    raw_coverage = float(np.mean((y_test >= q10_pred) & (y_test <= q90_pred)))
    raw_width = float(np.mean(q90_pred - q10_pred))
    conformity = np.maximum(q10_pred - y_test, y_test - q90_pred)

    prior = [s for s in sorted(int(x) for x in data["season"].unique().to_list()) if s < season][-2:]
    candidates = {}
    for pct in PERCENTILES:
        pooled = _adaptive_conformity_offset(data, cols, prior, pct)
        candidates[f"pooled_{pct:.2f}"] = pooled
    candidates["current_season_0.80"] = float(np.quantile(conformity, 0.80))
    candidates["production_max"] = max(
        candidates["pooled_0.82"], candidates["current_season_0.80"]
    )

    rows = {}
    for name, offset in candidates.items():
        coverage = float(
            np.mean((y_test >= (q10_pred - offset)) & (y_test <= (q90_pred + offset)))
        )
        width = float(np.mean((q90_pred + offset) - (q10_pred - offset)))
        rows[name] = {
            "offset": round(float(offset), 3),
            "coverage": round(coverage, 4),
            "width": round(width, 3),
        }

    return {
        "season": season,
        "n": int(test.height),
        "raw_coverage": round(raw_coverage, 4),
        "raw_width": round(raw_width, 3),
        "candidates": rows,
    }


def summarize(rows: list[dict], key: str) -> dict:
    if not rows:
        return {}
    coverage = [row["candidates"][key]["coverage"] for row in rows]
    width = [row["candidates"][key]["width"] for row in rows]
    return {
        "mean_coverage": round(float(np.mean(coverage)), 4),
        "worst_coverage": round(float(min(coverage)), 4),
        "mean_width": round(float(np.mean(width)), 3),
    }


def run() -> dict:
    rolling, _ = build_rolling(load_player_features())
    report = {}
    for group, positions in GROUPS.items():
        data = group_data(rolling, group, positions)
        season_rows = []
        for season in SEASONS:
            row = evaluate_season(data, season)
            if row:
                season_rows.append(row)
        if not season_rows:
            continue
        keys = list(season_rows[0]["candidates"])
        report[group] = {
            "seasons": season_rows,
            "summary": {key: summarize(season_rows, key) for key in keys},
            "raw": {
                "mean_coverage": round(
                    float(np.mean([r["raw_coverage"] for r in season_rows])), 4
                ),
                "mean_width": round(
                    float(np.mean([r["raw_width"] for r in season_rows])), 3
                ),
            },
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Walk-forward: each season's offset uses only earlier seasons. "
            "Width is in fantasy points; lower is sharper."
        ),
        "groups": report,
    }


def main() -> None:
    result = run()
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    for group, values in result["groups"].items():
        print(f"\n{group} raw coverage {values['raw']['mean_coverage']:.3f} "
              f"width {values['raw']['mean_width']:.2f}")
        for key, summary in values["summary"].items():
            print(
                f"  {key:20s} coverage {summary['mean_coverage']:.3f} "
                f"(worst {summary['worst_coverage']:.3f}) "
                f"width {summary['mean_width']:.2f}"
            )


if __name__ == "__main__":
    main()
