#!/usr/bin/env python3
"""Historical reconstruction gate for the player-weather multiplier.

The multiplier was a post-model scaling of player projections by the component
models' weather/neutral ratios. It was never gated, and it double-counted
kickers. This script reconstructs the ratios for completed games and evaluates
the multiplier on out-of-fold player projections.

Ratios are built from the component models served on the historical forecast
(the same source live inference uses). Player "projections" are the pre-game
rolling stat lines, and base fantasy points are the walk-forward out-of-fold
predictions. The gate is pre-registered: the adjusted MAE must not worsen any
position group (QB/RB/WR/TE; K is excluded).
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np
import polars as pl

import adjust_player_weather as apw
import component_models as cm
import train_player_models as t
from evaluate_audit_fixes import build_rolling_frame

OUTPUT = "reports/player_weather_gate.json"
SEASONS = (2024, 2025, 2026)
GROUPS = ("QB", "RB", "WR", "TE")


def _neutralize(frame: pl.DataFrame) -> pl.DataFrame:
    values = {
        "wx_outdoor": 0,
        "wx_temp": 60.0,
        "wx_wind": 0.0,
        "wx_gust": 0.0,
        "wx_snow": 0.0,
        "wx_precip": 0.0,
        "wx_wind_15": 0,
        "wx_gust_30": 0,
        "wx_snow_any": 0,
        "wx_cold_32": 0,
    }
    present = {k: v for k, v in values.items() if k in frame.columns}
    return frame.with_columns([pl.lit(v).alias(k) for k, v in present.items()])


def _clip(value: float, lo: float, hi: float) -> float:
    return min(max(value, lo), hi)


def component_ratios() -> dict[str, dict]:
    """Weather/neutral component ratios keyed by game id."""
    os.environ["WEATHER_TRAIN_SOURCE"] = "forecast"
    frame = cm.build_component_frame()
    bundle = joblib.load("models/component_models.joblib")
    features = [c for c in bundle["features"] if c in frame.columns]
    if not features or frame.height == 0:
        return {}
    models = bundle["models"]

    def predict(data: pl.DataFrame) -> dict[str, np.ndarray]:
        X = data.select(
            [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0) for c in features]
        ).to_numpy()
        return {target: models[target].predict(X) for target in models}

    weather = predict(frame)
    neutral = predict(_neutralize(frame))
    ratios: dict[str, dict] = {}
    for index, game_id in enumerate(frame["game_id"].to_list()):
        pass_n = float(neutral["c_pass_yds"][index])
        rush_n = float(neutral["c_rush_yds"][index])
        short_w = float(weather["c_fg_att_short"][index])
        short_n = float(neutral["c_fg_att_short"][index])
        long_w = float(weather["c_fg_att_40p"][index])
        long_n = float(neutral["c_fg_att_40p"][index])
        pass_ratio = (
            _clip(float(weather["c_pass_yds"][index]) / pass_n, 0.90, 1.10)
            if abs(pass_n) > 1e-9
            else 1.0
        )
        rush_ratio = (
            _clip(float(weather["c_rush_yds"][index]) / rush_n, 0.90, 1.10)
            if abs(rush_n) > 1e-9
            else 1.0
        )
        # The same make probabilities weight both sides, so constants are
        # sufficient for the ratio.
        fg_w = 3.0 * (short_w * 0.90 + long_w * 0.75)
        fg_n = 3.0 * (short_n * 0.90 + long_n * 0.75)
        fg_ratio = _clip(fg_w / fg_n, 0.85, 1.10) if abs(fg_n) > 1e-9 else 1.0
        ratios[str(game_id)] = {
            "pass_ratio": round(pass_ratio, 4),
            "rush_ratio": round(rush_ratio, 4),
            "fg_ratio": round(fg_ratio, 4),
        }
    return ratios


def _projection_row(row: dict) -> dict:
    return {
        "projected_pass_yards": row.get("roll_passing_yards"),
        "projected_pass_tds": row.get("roll_passing_tds"),
        "projected_rush_yards": row.get("roll_rushing_yards"),
        "projected_rush_tds": row.get("roll_rushing_tds"),
        "projected_yards": row.get("roll_yards"),
        "projected_tds": row.get("roll_touchdowns"),
        "projected_receptions": row.get("roll_receptions"),
        "projected_targets": row.get("roll_targets"),
    }


def player_rows() -> pl.DataFrame:
    rolling, _ = build_rolling_frame()
    features = t.trained_feature_names()
    oof = t.oof_base_frame(rolling, features, list(SEASONS))
    if oof.height == 0:
        return oof
    keep = [
        c
        for c in (
            "player_id",
            "season",
            "week",
            "position",
            "pos_group",
            "team",
            "game_id",
            "fantasy_points",
            "roll_passing_yards",
            "roll_passing_tds",
            "roll_rushing_yards",
            "roll_rushing_tds",
            "roll_yards",
            "roll_touchdowns",
            "roll_receptions",
            "roll_targets",
        )
        if c in rolling.columns
    ]
    return oof.join(
        rolling.select(keep),
        on=["player_id", "season", "week"],
        how="left",
        suffix="_roll",
    )


def metrics(frame: pl.DataFrame, column: str) -> dict:
    if frame.height == 0:
        return {"n": 0, "mae": None, "bias": None}
    error = frame["fantasy_points"].to_numpy() - frame[column].to_numpy()
    return {
        "n": int(len(error)),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "bias": round(float(np.mean(error)), 4),
    }


def evaluate() -> dict:
    ratios = component_ratios()
    rows = player_rows()
    if rows.height == 0 or not ratios:
        return {"status": "insufficient_data", "rows": int(rows.height)}

    records = []
    for row in rows.iter_rows(named=True):
        group = row.get("pos_group")
        if group not in GROUPS:
            continue
        game_id = str(row.get("game_id") or "")
        ratio = ratios.get(game_id)
        if not ratio:
            continue
        fantasy_ratio = apw.fantasy_ratio(
            row.get("position"),
            _projection_row(row),
            ratio["pass_ratio"],
            ratio["rush_ratio"],
            ratio["fg_ratio"],
        )
        base = float(row["base_pred"])
        records.append(
            {
                "pos_group": group,
                "season": int(row["season"]),
                "fantasy_points": float(row["fantasy_points"]),
                "base_pred": base,
                "adjusted_pred": max(0.0, base * fantasy_ratio),
                "pass_ratio": ratio["pass_ratio"],
                "rush_ratio": ratio["rush_ratio"],
                "applied": abs(fantasy_ratio - 1.0) > 1e-9,
            }
        )

    frame = pl.DataFrame(records)
    by_position = {}
    for group in GROUPS:
        subset = frame.filter(pl.col("pos_group") == group)
        by_position[group] = {
            "base": metrics(subset, "base_pred"),
            "adjusted": metrics(subset, "adjusted_pred"),
        }
        if (
            by_position[group]["base"]["mae"] is not None
            and by_position[group]["adjusted"]["mae"] is not None
        ):
            by_position[group]["delta_mae"] = round(
                by_position[group]["adjusted"]["mae"]
                - by_position[group]["base"]["mae"],
                4,
            )
    pooled = {
        "base": metrics(frame, "base_pred"),
        "adjusted": metrics(frame, "adjusted_pred"),
    }
    if pooled["base"]["mae"] is not None and pooled["adjusted"]["mae"] is not None:
        pooled["delta_mae"] = round(
            pooled["adjusted"]["mae"] - pooled["base"]["mae"], 4
        )
    applied = frame.filter(pl.col("applied")).height
    by_season = {}
    for season in SEASONS:
        subset = frame.filter(pl.col("season") == season)
        by_season[str(season)] = {
            "base": metrics(subset, "base_pred"),
            "adjusted": metrics(subset, "adjusted_pred"),
        }
        if (
            by_season[str(season)]["base"]["mae"] is not None
            and by_season[str(season)]["adjusted"]["mae"] is not None
        ):
            by_season[str(season)]["delta_mae"] = round(
                by_season[str(season)]["adjusted"]["mae"]
                - by_season[str(season)]["base"]["mae"],
                4,
            )
    worst = max(
        (v.get("delta_mae", 0.0) for v in by_position.values() if v.get("delta_mae") is not None),
        default=0.0,
    )
    passed = bool(
        applied > 0
        and worst <= 0.0
        and (pooled.get("delta_mae") or 0.0) < 0.0
    )
    return {
        "status": "evaluated",
        "method": (
            "walk-forward OOF player base predictions; component weather/neutral "
            "ratios served on the historical forecast; rolling pre-game stat lines"
        ),
        "rows": int(frame.height),
        "applied": int(applied),
        "by_position": by_position,
        "by_season": by_season,
        "pooled": pooled,
        "gate": {
            "rule": "adjusted MAE must not worsen any position group; pooled must improve",
            "worst_position_delta": round(worst, 4),
            "passed": passed,
        },
        "note": "K is excluded; the FG model already prices kicker weather.",
    }


def main() -> None:
    report = evaluate()
    os.makedirs("reports", exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(
        f"Player weather gate: {report.get('status')} rows={report.get('rows')} "
        f"applied={report.get('applied')} passed={report.get('gate', {}).get('passed')}"
    )
    for group, values in (report.get("by_position") or {}).items():
        print(
            f"  {group}: base {values['base']['mae']} -> "
            f"adjusted {values['adjusted']['mae']} "
            f"(delta {values.get('delta_mae')})"
        )
    for season, values in (report.get("by_season") or {}).items():
        print(
            f"  {season}: base {values['base']['mae']} -> "
            f"adjusted {values['adjusted']['mae']} "
            f"(delta {values.get('delta_mae')})"
        )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Player weather gate error: {exc}")
        raise
