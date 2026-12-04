#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Walk-forward bake-off: existing player features vs. player-state features.

This is an experimental Phase B script. It does not change production
predictions. For each test season it trains the same model twice:

* ``baseline``: the current 31-feature set from ``models/player_features.json``
* ``state``: the shifted player-state features from
  ``features/player_state_features.parquet`` plus priors and game context

Both models use the same rows, target, and hyper-parameters, so the comparison
isolates the feature set. A naive last-4 rolling average is included as a floor.

Writes ``reports/player_state_backtest.json``.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(__file__))
import train_player_models as t  # noqa: E402

STATE_PATH = "features/player_state_features.parquet"
REPORT_PATH = "reports/player_state_backtest.json"

CONTEXT_COLUMNS = ["is_home", "rest_days", "opp_def_rating", "div_game"]
PRIOR_COLUMNS = [
    "age",
    "draft_round",
    "draft_overall",
    "contract_apy",
    "contract_guaranteed",
    "career_fantasy_points_pg",
]
SITUATION_COLUMNS = [
    "vacated_target_share",
    "vacated_carry_share",
    "is_out",
    "is_questionable",
    "roster_active",
    "practice_ord",
]


def add_encodings(state: pl.DataFrame) -> pl.DataFrame:
    return state.with_columns(
        pl.col("injury_status").is_in(["Out", "Doubtful"]).fill_null(False).alias("is_out"),
        (pl.col("injury_status") == "Questionable").fill_null(False).alias("is_questionable"),
        (pl.col("roster_status") == "ACT").fill_null(False).alias("roster_active"),
        pl.when(pl.col("practice_status") == "Full")
        .then(2.0)
        .when(pl.col("practice_status") == "Limited")
        .then(1.0)
        .when(pl.col("practice_status").is_in(["Did Not Participate In Practice", "DNP"]))
        .then(0.0)
        .otherwise(None)
        .alias("practice_ord"),
        pl.col("change_point_flag").cast(pl.Int8).alias("change_point_flag"),
    )


def state_feature_columns(state: pl.DataFrame, test_season: int) -> list[str]:
    """Keep shifted/prior features that are populated in the test season."""
    candidates = [
        c
        for c in state.columns
        if c.startswith("state_roll_")
        or c.startswith("state_trend_")
        or c.startswith("cusum_")
    ]
    candidates += ["change_point_flag"]
    candidates += [c for c in CONTEXT_COLUMNS if c in state.columns]
    candidates += [c for c in PRIOR_COLUMNS + SITUATION_COLUMNS if c in state.columns]
    test = state.filter(pl.col("season") == test_season)
    keep = []
    for col in candidates:
        if col not in state.columns:
            continue
        coverage = float(test[col].is_not_null().mean())
        if coverage >= 0.10:
            keep.append(col)
    return keep


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = actual - pred
    return {
        "n": int(len(err)),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "bias": round(float(np.mean(err)), 3),
    }


def usable_features(train: pl.DataFrame, features: list[str]) -> list[str]:
    """Drop all-null or constant columns; HGB cannot bin them."""
    X = train.select(features).to_numpy().astype(float)
    keep = []
    for i, name in enumerate(features):
        col = X[:, i]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            continue
        if float(np.nanstd(valid)) == 0.0:
            continue
        keep.append(name)
    return keep


def fit_predict(
    train: pl.DataFrame,
    test: pl.DataFrame,
    features: list[str],
) -> np.ndarray:
    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    model.fit(
        train.select(features).to_numpy().astype(float),
        train["fantasy_points"].to_numpy(),
    )
    return model.predict(test.select(features).to_numpy().astype(float))


def main() -> None:
    base = t.load_player_features()
    base = t.enrich_context(base)
    base = t.add_position_group(base)
    base = t.enrich_defense_rating(base)
    rolling, _ = t.build_rolling(base)
    rolling = rolling.filter(pl.col("games_played") >= 1).filter(
        pl.col("roll_fantasy_points").is_not_null()
    )

    state = pl.read_parquet(STATE_PATH)
    state = add_encodings(state)
    join_cols = [
        "player_id",
        "season",
        "week",
        "team",
        "position",
        "fantasy_points",
        "is_home",
        "rest_days",
        "opp_def_rating",
        "div_game",
    ]
    # rolling already has context; join only the state-specific columns.
    state_cols = ["player_id", "season", "week"]
    state_cols += [
        c
        for c in state.columns
        if c.startswith("state_roll_")
        or c.startswith("state_trend_")
        or c.startswith("cusum_")
        or c in ("change_point_flag", "injury_status", "practice_status", "roster_status")
        or c in PRIOR_COLUMNS
        or c in SITUATION_COLUMNS
    ]
    df = rolling.join(
        state.select(state_cols),
        on=["player_id", "season", "week"],
        how="left",
    )

    baseline_features = t.trained_feature_names()
    rows = []
    fold_summary = []
    for group, positions in t.POSITION_GROUPS.items():
        group_df = df.filter(pl.col("position").is_in(positions))
        if group_df.height < 200:
            continue
        for test_season in (2024, 2025, 2026):
            train = group_df.filter(pl.col("season") < test_season)
            test = group_df.filter(pl.col("season") == test_season)
            if train.height < 100 or test.height < 20:
                continue
            state_features = state_feature_columns(state, test_season)
            state_features += [c for c in CONTEXT_COLUMNS if c in train.columns]
            state_features = [c for c in state_features if c in train.columns]
            if not state_features:
                continue
            state_features = usable_features(train, state_features)
            baseline_fold_features = usable_features(train, baseline_features)
            if not state_features or not baseline_fold_features:
                continue
            state_pred = fit_predict(train, test, state_features)
            base_pred = fit_predict(train, test, baseline_fold_features)
            naive = test["roll_fantasy_points"].to_numpy()
            actual = test["fantasy_points"].to_numpy()
            for i, r in enumerate(test.iter_rows(named=True)):
                rows.append(
                    {
                        "group": group,
                        "season": test_season,
                        "week": int(r["week"]),
                        "player_id": r["player_id"],
                        "player_name": r["player_display_name"],
                        "team": r["team"],
                        "actual": float(actual[i]),
                        "baseline": float(base_pred[i]),
                        "state": float(state_pred[i]),
                        "naive": float(naive[i]),
                        "ove_gap": float(r.get("state_roll_fantasy_points_over_expected") or 0.0),
                    }
                )
            fold_summary.append(
                {
                    "group": group,
                    "test_season": test_season,
                    "train_rows": train.height,
                    "test_rows": test.height,
                    "n_state_features": len(state_features),
                    "baseline": metrics(actual, base_pred),
                    "state": metrics(actual, state_pred),
                    "naive": metrics(actual, naive),
                }
            )

    out = pl.DataFrame(rows)
    if out.height == 0:
        raise SystemExit("No evaluation rows produced")

    def summarise(frame: pl.DataFrame) -> dict:
        actual = frame["actual"].to_numpy()
        return {
            "baseline": metrics(actual, frame["baseline"].to_numpy()),
            "state": metrics(actual, frame["state"].to_numpy()),
            "naive": metrics(actual, frame["naive"].to_numpy()),
        }

    pooled = summarise(out)
    by_position = {
        group: summarise(out.filter(pl.col("group") == group))
        for group in sorted(out["group"].unique().to_list())
    }
    by_season = {
        str(season): summarise(out.filter(pl.col("season") == season))
        for season in sorted(out["season"].unique().to_list())
    }
    by_season_position = {
        str(season): {
            group: summarise(
                out.filter(
                    (pl.col("season") == season) & (pl.col("group") == group)
                )
            )
            for group in sorted(out["group"].unique().to_list())
        }
        for season in sorted(out["season"].unique().to_list())
    }

    herbert = out.filter(pl.col("player_id") == "00-0036355").sort("season", "week")
    herbert_payload = {
        "rows": herbert.height,
        "baseline": metrics(herbert["actual"].to_numpy(), herbert["baseline"].to_numpy())
        if herbert.height
        else None,
        "state": metrics(herbert["actual"].to_numpy(), herbert["state"].to_numpy())
        if herbert.height
        else None,
        "naive": metrics(herbert["actual"].to_numpy(), herbert["naive"].to_numpy())
        if herbert.height
        else None,
        "weekly": herbert.select(
            ["season", "week", "actual", "baseline", "state", "naive"]
        ).to_dicts(),
    }

    def adjusted_metrics(frame: pl.DataFrame, col: str) -> dict:
        return metrics(frame["actual"].to_numpy(), frame[col].to_numpy())

    adjustments = {}
    for lam in (0.2, 0.3, 0.5):
        for threshold in (0.0, 2.0, 3.0):
            label = f"lambda_{lam}_threshold_{threshold}"
            frame = out.with_columns(
                (
                    pl.col("baseline")
                    + pl.when(pl.col("ove_gap").abs() > threshold)
                    .then(lam * pl.col("ove_gap"))
                    .otherwise(0.0)
                ).alias("adjusted")
            )
            adjustments[label] = {
                "pooled": adjusted_metrics(frame, "adjusted"),
                "QB": adjusted_metrics(frame.filter(pl.col("group") == "QB"), "adjusted"),
                "herbert": adjusted_metrics(
                    frame.filter(pl.col("player_id") == "00-0036355"), "adjusted"
                ),
            }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Walk-forward bake-off; state model is experimental and not used in production.",
        "pooled": pooled,
        "by_position": by_position,
        "by_season": by_season,
        "by_season_position": by_season_position,
        "adjustments": adjustments,
        "folds": fold_summary,
        "herbert": herbert_payload,
    }
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote {REPORT_PATH} ({out.height} evaluation rows)")
    print("Pooled:", pooled)
    for group, payload in by_position.items():
        print(group, payload)
    print("Herbert:", {k: v for k, v in herbert_payload.items() if k != "weekly"})


if __name__ == "__main__":
    main()
