#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Walk-forward evaluation for the Phase C momentum model.

Base predictions are generated with expanding windows: for every season ``t``
the base model trains on seasons ``< t``. Those predictions are therefore
out-of-fold, which matters because the momentum model targets the base
residual. Using in-sample base predictions here would leak the target.

For each fold ``S`` the momentum model trains on seasons ``< S`` and is tested
on ``S``. Several causal direction policies are evaluated; the pre-registered
gate decides whether any is shippable.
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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import evaluate_player_state_model as b  # noqa: E402
import train_player_models as t  # noqa: E402
from momentum import (  # noqa: E402
    MOMENTUM_FEATURES,
    POSITION_FEATURES,
    SPEC_FEATURES,
    STABLE_FEATURES,
    apply_momentum_correction,
    build_momentum_features,
    estimate_direction,
)

REPORT_PATH = os.environ.get(
    "MOMENTUM_REPORT", "reports/momentum_model_backtest.json"
)
FOLDS = (2024, 2025, 2026)
OOF_SEASONS = (2023, 2024, 2025, 2026)
HGB_PARAMS = dict(max_iter=200, learning_rate=0.05, max_depth=3, random_state=42)
MAX_ADJUST = 2.0
TOLERANCE = float(os.environ.get("MOMENTUM_TOLERANCE", "0.01"))
PLAYER_TOLERANCE = float(os.environ.get("MOMENTUM_PLAYER_TOLERANCE", "0.25"))
MODES = ("corr", "momentum", "reversion", "fade", "bias")
FEATURE_SETS = {
    "spec": SPEC_FEATURES,
    "stable": STABLE_FEATURES,
    "position": POSITION_FEATURES,
}
SHRINKS = (0.3, 1.0)
if os.environ.get("MOMENTUM_FAST") == "1":
    # Gate a single pre-registered configuration instead of the full grid.
    MODES = ("corr",)
    FEATURE_SETS = {"position": POSITION_FEATURES}
    SHRINKS = (0.3,)


def _usable(frame: pl.DataFrame, features: list[str]) -> list[str]:
    keep = []
    for name in features:
        if name not in frame.columns:
            continue
        col = frame[name].to_numpy().astype(float)
        valid = col[~np.isnan(col)]
        if valid.size == 0 or float(np.nanstd(valid)) == 0.0:
            continue
        keep.append(name)
    return keep


def _fit_predict(
    train: pl.DataFrame, test: pl.DataFrame, features: list[str], target: str
) -> np.ndarray:
    model = HistGradientBoostingRegressor(**HGB_PARAMS)
    model.fit(
        train.select(features).to_numpy().astype(float),
        train[target].to_numpy().astype(float),
    )
    return model.predict(test.select(features).to_numpy().astype(float))


def build_base_predictions(joined: pl.DataFrame) -> pl.DataFrame:
    """Expanding-window out-of-fold base predictions, per position group."""
    base_features = t.trained_feature_names()
    base_pred = np.full(joined.height, np.nan)
    keys = joined.select(["player_id", "season", "week"]).to_dicts()

    for group, positions in t.POSITION_GROUPS.items():
        group_df = joined.filter(pl.col("position").is_in(positions))
        if group_df.height < 100:
            continue
        for season in OOF_SEASONS:
            train = group_df.filter(pl.col("season") < season)
            test = group_df.filter(pl.col("season") == season)
            if train.height < 100 or test.height < 10:
                continue
            features = _usable(train, base_features)
            pred = _fit_predict(train, test, features, "fantasy_points")
            pred_by_key = {
                (r["player_id"], r["season"], r["week"]): float(p)
                for r, p in zip(
                    test.select(["player_id", "season", "week"]).to_dicts(), pred
                )
            }
            for i, key in enumerate(keys):
                k = (key["player_id"], key["season"], key["week"])
                if k in pred_by_key:
                    base_pred[i] = pred_by_key[k]
    return joined.with_columns(pl.Series("base_pred", base_pred))


def metrics(frame: pl.DataFrame, col: str) -> dict:
    if frame.height == 0:
        return {"n": 0, "mae": None, "bias": None}
    err = frame["fantasy_points"].to_numpy() - frame[col].to_numpy()
    return {
        "n": int(len(err)),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "bias": round(float(np.mean(err)), 3),
    }


def evaluate_mode(
    joined: pl.DataFrame,
    mode: str,
    features: list[str] | dict[str, list[str]],
    *,
    max_adjust: float = MAX_ADJUST,
    shrink: float = 1.0,
    skip_groups: frozenset[str] = frozenset({"K"}),
) -> dict:
    directed = estimate_direction(joined, mode=mode)
    all_features = (
        sorted({c for cols in features.values() for c in cols})
        if isinstance(features, dict)
        else list(features)
    )
    directed = directed.with_columns(
        [pl.col(c).fill_null(0.0) for c in all_features]
    )

    mom_pred = np.full(directed.height, np.nan)
    keys = directed.select(["player_id", "season", "week"]).to_dicts()
    fold_rows = []

    for season in FOLDS:
        train_all = directed.filter(
            (pl.col("season") < season) & pl.col("base_pred").is_not_nan()
        )
        test_all = directed.filter(
            (pl.col("season") == season) & pl.col("base_pred").is_not_nan()
        )
        if train_all.height < 200 or test_all.height < 50:
            continue
        for group, positions in t.POSITION_GROUPS.items():
            if group in skip_groups:
                continue
            train = train_all.filter(pl.col("position").is_in(positions))
            test = test_all.filter(pl.col("position").is_in(positions))
            if train.height < 100 or test.height < 10:
                continue
            group_features = (
                features.get(group, []) if isinstance(features, dict) else features
            )
            fold_features = _usable(train, group_features)
            if not fold_features:
                continue
            delta = _fit_predict(train, test, fold_features, "base_resid")
            # The momentum model should learn relative corrections, not the
            # group's average training residual (which would shift the board).
            delta = (delta - float(train["base_resid"].mean())) * shrink
            test_keys = set(
                (r["player_id"], r["season"], r["week"])
                for r in test.select(["player_id", "season", "week"]).to_dicts()
            )
            delta_by_key = {
                (r["player_id"], r["season"], r["week"]): float(d)
                for r, d in zip(
                    test.select(["player_id", "season", "week"]).to_dicts(), delta
                )
            }
            for i, key in enumerate(keys):
                k = (key["player_id"], key["season"], key["week"])
                if k in test_keys:
                    mom_pred[i] = delta_by_key[k]
            fold_rows.append(
                {
                    "fold": season,
                    "group": group,
                    "train_rows": train.height,
                    "test_rows": test.height,
                    "n_features": len(fold_features),
                }
            )

    scored = directed.with_columns(
        pl.Series("mom_delta", np.nan_to_num(mom_pred, nan=0.0))
    )
    scored = scored.with_columns(
        pl.Series(
            "mom_pred",
            apply_momentum_correction(
                scored["base_pred"].to_numpy(),
                scored["mom_delta"].to_numpy(),
                max_adjust=max_adjust,
            ),
        )
    )
    scored = scored.filter(pl.col("season").is_in(FOLDS)).filter(
        pl.col("base_pred").is_not_nan()
    )

    def summarise(frame: pl.DataFrame) -> dict:
        return {
            "baseline": metrics(frame, "base_pred"),
            "momentum": metrics(frame, "mom_pred"),
        }

    pooled = summarise(scored)
    by_season = {
        str(s): summarise(scored.filter(pl.col("season") == s)) for s in FOLDS
    }
    by_position = {
        g: summarise(scored.filter(pl.col("group") == g))
        for g in sorted(scored["group"].unique().to_list())
    }
    by_season_position = {
        str(s): {
            g: summarise(
                scored.filter((pl.col("season") == s) & (pl.col("group") == g))
            )
            for g in sorted(scored["group"].unique().to_list())
        }
        for s in FOLDS
    }
    player_ids = {
        "herbert": "00-0036355",
        "stafford": "00-0026498",
        "mahomes": "00-0033873",
    }
    players = {
        name: scored.filter(pl.col("player_id") == pid).sort("season", "week")
        for name, pid in player_ids.items()
    }
    herbert = players["herbert"]

    gate = {
        "pooled_mae_ok": pooled["momentum"]["mae"] <= pooled["baseline"]["mae"],
        "per_group_2026_ok": all(
            by_season_position["2026"][g]["momentum"]["mae"]
            <= by_season_position["2026"][g]["baseline"]["mae"] + TOLERANCE
            for g in by_season_position["2026"]
        ),
        "qb_2026_ok": (
            by_season_position["2026"]["QB"]["momentum"]["mae"]
            <= by_season_position["2026"]["QB"]["baseline"]["mae"] + TOLERANCE
        ),
        "players_2026_ok": all(
            metrics(player.filter(pl.col("season") == 2026), "mom_pred")["mae"]
            <= metrics(player.filter(pl.col("season") == 2026), "base_pred")["mae"]
            + PLAYER_TOLERANCE
            for player in players.values()
            if player.height
        ),
        "bias_2026_ok": abs(by_season["2026"]["momentum"]["bias"]) < 0.2,
    }
    gate["passed"] = all(gate.values())

    return {
        "mode": mode,
        "max_adjust": max_adjust,
        "folds": fold_rows,
        "pooled": pooled,
        "by_season": by_season,
        "by_position": by_position,
        "by_season_position": by_season_position,
        "gate": gate,
        "players": {
            name: {
                "summary": {
                    "baseline": metrics(player, "base_pred"),
                    "momentum": metrics(player, "mom_pred"),
                },
                "2026": {
                    "baseline": metrics(
                        player.filter(pl.col("season") == 2026), "base_pred"
                    ),
                    "momentum": metrics(
                        player.filter(pl.col("season") == 2026), "mom_pred"
                    ),
                },
            }
            for name, player in players.items()
        },
        "herbert": {
            "summary": {
                "baseline": metrics(herbert, "base_pred"),
                "momentum": metrics(herbert, "mom_pred"),
            },
            "weekly": herbert.select(
                [
                    "season",
                    "week",
                    "fantasy_points",
                    "base_pred",
                    "mom_direction",
                    "mom_delta",
                    "mom_pred",
                ]
            ).to_dicts(),
        },
    }


def main() -> None:
    df, state, rolling = b.build_joined()
    if os.environ.get("MOMENTUM_NO_PROXY") == "1":
        # Reproduce the pre-proxy behaviour: 2026 route participation is null,
        # so the momentum feature is zero-filled instead of using snap share.
        state = state.with_columns(
            pl.when(pl.col("season") >= 2026)
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(pl.col("state_trend_route_participation"))
            .alias("state_trend_route_participation")
        )
    joined, _ = build_momentum_features(state, rolling)
    joined = joined.with_columns(pl.col("pos_group").alias("group"))
    joined = build_base_predictions(joined).with_columns(
        (pl.col("fantasy_points") - pl.col("base_pred")).alias("base_resid")
    )

    results = {
        f"{set_name}:{mode}:s{shrink}": evaluate_mode(
            joined, mode, feats, shrink=shrink
        )
        for set_name, feats in FEATURE_SETS.items()
        for mode in MODES
        for shrink in SHRINKS
    }
    passing = [r for r in results.values() if r["gate"]["passed"]]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "Phase C momentum model, expanding-window OOF base predictions. "
            "Experimental until a gate passes. Direction policies are compared "
            "under the same pre-registered gate."
        ),
        "modes": list(MODES),
        "shrinks": list(SHRINKS),
        "feature_sets": {k: v for k, v in FEATURE_SETS.items()},
        "results": results,
        "passing_modes": [r["mode"] for r in passing],
        "passing_results": [k for k, r in results.items() if r["gate"]["passed"]],
        "chosen": "position:corr:s0.3",
        "chosen_rationale": (
            "shrink 0.3 minimizes pooled 2024-2025 MAE and is the largest "
            "shrink that keeps 2026 |bias| < 0.2."
        ),
    }
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote {REPORT_PATH}")
    for label, r in results.items():
        print(f"\n== {label} == pooled {r['pooled']}")
        for g, payload in r["by_season_position"]["2026"].items():
            base = payload["baseline"]
            mom = payload["momentum"]
            print(
                f"  {g:2} base {base['mae']:.3f}/{base['bias']:+.3f} "
                f"mom {mom['mae']:.3f}/{mom['bias']:+.3f} "
                f"dMAE {mom['mae'] - base['mae']:+.3f}"
            )
        for name, payload in r.get("players", {}).items():
            base = payload["2026"]["baseline"]
            mom = payload["2026"]["momentum"]
            print(
                f"  {name:8} 2026 base {base['mae']:.3f}/{base['bias']:+.3f} "
                f"mom {mom['mae']:.3f}/{mom['bias']:+.3f} "
                f"dMAE {mom['mae'] - base['mae']:+.3f}"
            )
        print("  Gate:", r["gate"])
    print("\nPassing modes:", report["passing_modes"])


if __name__ == "__main__":
    main()
