#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-registered walk-forward gate for the audit fixes.

Compares the frozen 31-feature baseline against the baseline plus the causal
availability and own-team-context features, and checks the pooled interval
calibration. This script is evidence only; promotion is a separate step.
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

REPORT_PATH = f"reports/audit_fix_backtest_{os.environ.get('FEATURE_MODE', 'both')}.json"
FOLDS = (2024, 2025, 2026)
HGB_PARAMS = dict(max_iter=200, learning_rate=0.05, max_depth=3, random_state=42)


def usable_features(train: pl.DataFrame, features: list[str]) -> list[str]:
    keep = []
    for name in features:
        if name not in train.columns:
            continue
        col = train[name].to_numpy().astype(float)
        valid = col[~np.isnan(col)]
        if valid.size == 0 or float(np.nanstd(valid)) == 0.0:
            continue
        keep.append(name)
    return keep


def fit_predict(train: pl.DataFrame, test: pl.DataFrame, features: list[str]) -> np.ndarray:
    model = HistGradientBoostingRegressor(**HGB_PARAMS)
    model.fit(
        train.select(features).to_numpy().astype(float),
        train["fantasy_points"].to_numpy(),
    )
    return model.predict(test.select(features).to_numpy().astype(float))


def metrics(frame: pl.DataFrame, col: str) -> dict:
    if frame.height == 0:
        return {"n": 0, "mae": None, "bias": None, "ci95": None}
    err = frame["fantasy_points"].to_numpy() - frame[col].to_numpy()
    n = len(err)
    ci = 1.96 * float(np.std(err, ddof=1)) / np.sqrt(n) if n > 1 else None
    return {
        "n": int(n),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "bias": round(float(np.mean(err)), 4),
        "ci95": round(float(ci), 4) if ci is not None else None,
    }


def build_rolling_frame() -> tuple[pl.DataFrame, list[str]]:
    os.environ["PLAYER_AUDIT_FIXES"] = "1"
    df = t.load_player_features()
    df = t.enrich_context(df)
    df = t.add_position_group(df)
    df = t.enrich_defense_rating(df)
    rolling, _ = t.build_rolling(df)
    rolling = rolling.filter(pl.col("games_played") >= 1).filter(
        pl.col("roll_fantasy_points").is_not_null()
    )
    features = t.feature_cols(rolling)
    mode = os.environ.get("FEATURE_MODE", "both")
    if mode == "availability":
        features = [c for c in features if c not in t.TEAM_CONTEXT_COLS]
    elif mode == "team":
        features = [c for c in features if c not in t.AVAILABILITY_COLS]
    return rolling, features


def interval_gate(group_df: pl.DataFrame, features: list[str], season: int) -> dict:
    """Coverage for the new pooled offset vs the old single-season offset."""
    data = group_df.filter(pl.col("season") <= season)
    train = data.filter(pl.col("season") < season)
    test = data.filter(pl.col("season") == season)
    cols = usable_features(train, features)
    if train.height < 50 or test.height < 10 or not cols:
        return {"n": 0}
    X_train = train.select(cols).to_numpy().astype(float)
    y_train = train["fantasy_points"].to_numpy()
    X_test = test.select(cols).to_numpy().astype(float)
    y_test = test["fantasy_points"].to_numpy()
    q10 = t._fit_quantile(X_train, y_train, 0.1).predict(X_test)
    q90 = t._fit_quantile(X_train, y_train, 0.9).predict(X_test)
    conformity = np.maximum(q10 - y_test, y_test - q90)
    old_offset = float(np.quantile(conformity, 0.8))
    prior = [s for s in sorted(data["season"].unique().to_list()) if s < season][-2:]
    pooled = t._adaptive_conformity_offset(data, cols, prior, 0.82)
    new_offset = max(pooled, old_offset)
    old_cov = float(np.mean((y_test >= q10 - old_offset) & (y_test <= q90 + old_offset)))
    new_cov = float(np.mean((y_test >= q10 - new_offset) & (y_test <= q90 + new_offset)))
    return {
        "n": int(len(y_test)),
        "old_offset": round(old_offset, 4),
        "new_offset": round(new_offset, 4),
        "old_coverage": round(old_cov, 4),
        "new_coverage": round(new_cov, 4),
    }


def main() -> None:
    rolling, new_features = build_rolling_frame()
    baseline_features = t.trained_feature_names()
    if not baseline_features:
        raise SystemExit("missing models/player_features.json baseline")

    rows = []
    fold_rows = []
    for group, positions in t.POSITION_GROUPS.items():
        group_df = rolling.filter(pl.col("position").is_in(positions))
        for season in FOLDS:
            train = group_df.filter(pl.col("season") < season)
            test = group_df.filter(pl.col("season") == season)
            if train.height < 100 or test.height < 10:
                continue
            base_cols = usable_features(train, baseline_features)
            new_cols = usable_features(train, new_features)
            if not base_cols or not new_cols:
                continue
            base_pred = fit_predict(train, test, base_cols)
            new_pred = fit_predict(train, test, new_cols)
            for i, r in enumerate(test.iter_rows(named=True)):
                rows.append(
                    {
                        "group": group,
                        "season": int(season),
                        "week": int(r["week"]),
                        "player_id": r["player_id"],
                        "team": r.get("team"),
                        "fantasy_points": float(r["fantasy_points"]),
                        "baseline": float(base_pred[i]),
                        "new": float(new_pred[i]),
                        "ret_from_miss": int(r.get("ret_from_miss") or 0),
                    }
                )
            fold_rows.append(
                {
                    "group": group,
                    "season": season,
                    "train_rows": train.height,
                    "test_rows": test.height,
                    "n_baseline_features": len(base_cols),
                    "n_new_features": len(new_cols),
                }
            )

    out = pl.DataFrame(rows)
    if out.height == 0:
        raise SystemExit("no evaluation rows")

    def summarise(frame: pl.DataFrame) -> dict:
        return {"baseline": metrics(frame, "baseline"), "new": metrics(frame, "new")}

    pooled = summarise(out)
    by_season = {str(s): summarise(out.filter(pl.col("season") == s)) for s in FOLDS}
    by_position = {
        g: summarise(out.filter(pl.col("group") == g))
        for g in sorted(out["group"].unique().to_list())
    }
    by_season_position = {
        str(s): {
            g: summarise(out.filter((pl.col("season") == s) & (pl.col("group") == g)))
            for g in sorted(out["group"].unique().to_list())
        }
        for s in FOLDS
    }
    ret = summarise(out.filter(pl.col("ret_from_miss") == 1))
    ret_qb = summarise(
        out.filter((pl.col("ret_from_miss") == 1) & (pl.col("group") == "QB"))
    )
    herbert = out.filter(pl.col("player_id") == "00-0036355")
    herbert_2026 = herbert.filter(pl.col("season") == 2026)

    intervals = {}
    for group, positions in t.POSITION_GROUPS.items():
        group_df = rolling.filter(pl.col("position").is_in(positions))
        intervals[group] = interval_gate(group_df, new_features, 2026)

    # Pre-registered gate.
    g1 = pooled["new"]["mae"] <= pooled["baseline"]["mae"]
    g2 = all(
        by_season_position["2026"][g]["new"]["mae"]
        <= by_season_position["2026"][g]["baseline"]["mae"]
        for g in by_season_position["2026"]
    )
    g3 = all(
        by_position[g]["new"]["mae"] <= by_position[g]["baseline"]["mae"] + 0.01
        for g in by_position
    )
    ret_base = ret["baseline"]
    ret_new = ret["new"]
    g4 = (
        ret_new["mae"] < ret_base["mae"]
        and abs(ret_new["bias"]) <= 0.75 * abs(ret_base["bias"])
    )
    g5 = (
        herbert_2026.height == 0
        or metrics(herbert_2026, "new")["mae"]
        <= metrics(herbert_2026, "baseline")["mae"]
    )
    g6 = abs(by_season["2026"]["new"]["bias"]) < 0.2
    g7 = all(
        v.get("n", 0) == 0
        or (
            0.78 <= v["new_coverage"] <= 0.90
            and (
                v["new_coverage"] >= v["old_coverage"]
                or v["new_coverage"] >= 0.80
            )
        )
        for v in intervals.values()
    )
    gate = {
        "G1_pooled_mae": bool(g1),
        "G2_2026_every_group": bool(g2),
        "G3_pooled_every_group": bool(g3),
        "G4_return_from_miss": bool(g4),
        "G5_herbert_2026": bool(g5),
        "G6_2026_bias": bool(g6),
        "G7_interval_coverage": bool(g7),
    }
    gate["passed"] = all(gate.values())

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Pre-registered gate for the audit fixes; evidence only.",
        "folds": fold_rows,
        "pooled": pooled,
        "by_season": by_season,
        "by_position": by_position,
        "by_season_position": by_season_position,
        "ret_from_miss": ret,
        "ret_from_miss_qb": ret_qb,
        "herbert": summarise(herbert),
        "herbert_2026": summarise(herbert_2026),
        "intervals_2026": intervals,
        "gate": gate,
    }
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote {REPORT_PATH}")
    print("Pooled:", pooled)
    print("2026 by position:")
    for g, payload in by_season_position["2026"].items():
        b, n = payload["baseline"], payload["new"]
        print(
            f"  {g:2} base {b['mae']:.4f}/{b['bias']:+.4f} "
            f"new {n['mae']:.4f}/{n['bias']:+.4f} dMAE {n['mae'] - b['mae']:+.4f}"
        )
    print("Return-from-miss:", ret)
    print("Herbert:", summarise(herbert))
    print("Herbert 2026:", summarise(herbert_2026))
    print("Intervals 2026:", intervals)
    print("Gate:", gate)


if __name__ == "__main__":
    main()
