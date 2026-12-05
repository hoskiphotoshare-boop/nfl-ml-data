#!/usr/bin/env python3
"""Narrow gate for total-model weather *training* source.

The component-wide forecast gate fails, so this gate isolates the only place
where the forecast archive is deployable: the direct total model's ``wx_*``
features.  Both candidate models are evaluated on the **forecast** feature
set, because that is what inference serves.  The gate is intentionally
strict: pooled MAE must improve by at least 0.05 and no season may worsen by
more than 0.05.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

import train_models as tm
from weather_features import WEATHER_FEATURES, attach_weather

FEATURES_PATH = "features/match_features.parquet"
OUTPUT = "reports/weather_total_gate.json"
SEASONS = (2024, 2025, 2026)
MIN_POOLED_GAIN = 0.05
MAX_SEASON_REGRESSION = 0.05


def _frame(source: str) -> pl.DataFrame:
    base = pl.read_parquet(FEATURES_PATH)
    base = base.drop([c for c in WEATHER_FEATURES if c in base.columns])
    return attach_weather(base, source=source)


def _arrays(frame: pl.DataFrame, features: list[str]) -> tuple:
    played = frame.filter(
        pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
        & (pl.col("season") >= 2022)
    )
    X = played.select(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in features]
    ).to_numpy()
    y = (played["home_score"] + played["away_score"]).to_numpy().astype(float)
    seasons = played["season"].to_numpy()
    return X, y, seasons


def evaluate() -> dict:
    base = pl.read_parquet(FEATURES_PATH)
    _, _, context_features = tm.prepare_match_matrix(base)
    actual = _frame("actual")
    forecast = _frame("forecast")
    features = [
        c for c in context_features + WEATHER_FEATURES if c in forecast.columns
    ]
    seen: set[str] = set()
    features = [c for c in features if not (c in seen or seen.add(c))]

    X_actual, y_actual, seasons_actual = _arrays(actual, features)
    X_forecast, y_forecast, seasons_forecast = _arrays(forecast, features)
    if not np.array_equal(y_actual, y_forecast) or not np.array_equal(
        seasons_actual, seasons_forecast
    ):
        raise RuntimeError("actual/forecast frames are not row-aligned")

    results: dict[str, dict] = {}
    for name, X_train in (("actual", X_actual), ("forecast", X_forecast)):
        per_season: dict[str, float] = {}
        oof: list[float] = []
        for season in SEASONS:
            train = seasons_actual < season
            test = seasons_actual == season
            if train.sum() < 100 or test.sum() < 20:
                continue
            model = HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
            ).fit(X_train[train], y_actual[train])
            # Inference always serves forecast weather.
            prediction = model.predict(X_forecast[test])
            per_season[str(season)] = round(
                float(mean_absolute_error(y_actual[test], prediction)), 3
            )
            oof.extend((prediction - y_actual[test]).tolist())
        results[name] = {
            "pooled": round(float(np.mean([abs(e) for e in oof])), 3) if oof else None,
            "per_season": per_season,
        }

    actual_result = results["actual"]
    forecast_result = results["forecast"]
    pooled_gain = (
        round(actual_result["pooled"] - forecast_result["pooled"], 3)
        if actual_result["pooled"] is not None
        and forecast_result["pooled"] is not None
        else None
    )
    season_deltas = {
        season: round(forecast_result["per_season"][season] - actual_result["per_season"][season], 3)
        for season in actual_result["per_season"]
        if season in forecast_result["per_season"]
    }
    worst_regression = max(season_deltas.values(), default=0.0)
    passed = bool(
        pooled_gain is not None
        and pooled_gain >= MIN_POOLED_GAIN
        and worst_regression <= MAX_SEASON_REGRESSION
    )
    return {
        "method": (
            "walk-forward 2024-2026; train on actual or historical forecast, "
            "serve on forecast; wildcard total model features"
        ),
        "features": features,
        "actual": actual_result,
        "forecast": forecast_result,
        "pooled_gain": pooled_gain,
        "season_deltas": season_deltas,
        "gate": {
            "min_pooled_gain": MIN_POOLED_GAIN,
            "max_season_regression": MAX_SEASON_REGRESSION,
            "passed": passed,
        },
    }


def main() -> None:
    report = evaluate()
    os.makedirs("reports", exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(
        f"Total weather gate: pooled {report['actual']['pooled']} -> "
        f"{report['forecast']['pooled']} (gain {report['pooled_gain']}); "
        f"passed={report['gate']['passed']}"
    )
    print(f"Season deltas: {report['season_deltas']}")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Total weather gate error: {exc}")
